#!/usr/bin/env python3
"""Phase 1 low-memory streaming preprocessing, deduplication, and dual-split pipeline.

Two-pass disk-backed architecture designed to process all 245 raw Parquet chunks
(~794k molecules) within < 1 GB peak RAM on 8 GB workstations:
  Pass 1: Parallel workers read column-pruned chunks (skipping dense 1D/2D NMR arrays
          and all *_fragments_* columns), serialize 5 modalities, and write compact
          temp chunk Parquet files while the main process tracks only lightweight
          deduplication & scaffold metadata.
  Split : Deterministic global deduplication (canonical non-isomeric SMILES + InChIKey-14),
          Bemis-Murcko scaffold OOD split + random split + strict leakage assertions.
  Pass 2: Stream temp chunks through PyArrow ParquetWriters to emit train_full,
          train_100k, train_50k, val, test_random, test_scaffold, and dataset_stats.json,
          then remove temporary files.
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import shutil
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

from chemqwen.data.chemistry import (
    canonicalize_smiles,
    get_heavy_atom_count,
    get_inchikey_14,
    get_molecular_formula,
    get_murcko_scaffold,
)
from chemqwen.data.prompt_builder import (
    ALL_MODALITIES,
    build_user_prompt,
    sample_modality_subset,
)
from chemqwen.data.serializer import serialize_row

# Strictly read only safe, compact columns (no heavy 1D/2D NMR arrays, no *_fragments_*)
REQUIRED_RAW_COLUMNS = [
    "smiles",
    "molecular_formula",
    "h_nmr_peaks",
    "c_nmr_peaks",
    "hsqc_nmr_peaks",
    "ir_spectra",
    "msms_cfmid_positive_10ev",
    "msms_cfmid_positive_20ev",
    "msms_cfmid_positive_40ev",
    "msms_cfmid_negative_10ev",
    "msms_cfmid_negative_20ev",
    "msms_cfmid_negative_40ev",
]

TRAIN_SCHEMA = pa.schema(
    [
        ("user_prompt", pa.string()),
        ("target_smiles", pa.string()),
        ("molecular_formula", pa.string()),
        ("inchikey_14", pa.string()),
        ("murcko_scaffold", pa.string()),
        ("heavy_atoms", pa.int64()),
        ("include_formula", pa.bool_()),
        ("active_modalities", pa.string()),
    ]
)

EVAL_SCHEMA = pa.schema(
    [
        ("user_prompt", pa.string()),
        ("target_smiles", pa.string()),
        ("molecular_formula", pa.string()),
        ("inchikey_14", pa.string()),
        ("murcko_scaffold", pa.string()),
        ("heavy_atoms", pa.int64()),
        ("include_formula", pa.bool_()),
        ("active_modalities", pa.string()),
        ("h_nmr", pa.string()),
        ("c_nmr", pa.string()),
        ("hsqc", pa.string()),
        ("ir", pa.string()),
        ("msms_pos", pa.string()),
        ("msms_neg", pa.string()),
    ]
)

SPLIT_TRAIN = 0
SPLIT_VAL = 1
SPLIT_TEST_RANDOM = 2
SPLIT_TEST_SCAFFOLD = 3


def _process_chunk_to_temp(
    chunk_idx: int, fpath_str: str, tmp_dir_str: str
) -> tuple[int, list[tuple[int, str, str, str]], dict[str, int]]:
    """Worker: serialize one raw parquet chunk to a temp parquet file and return light meta."""
    fpath = Path(fpath_str)
    tmp_path = Path(tmp_dir_str) / f"chunk_{chunk_idx:04d}.parquet"

    pf = pq.ParquetFile(fpath)
    available = set(pf.schema_arrow.names)
    cols = [c for c in REQUIRED_RAW_COLUMNS if c in available]

    records: list[dict[str, Any]] = []
    meta: list[tuple[int, str, str, str]] = []
    stats = {"raw_rows": 0, "invalid_smiles": 0, "empty_spectra": 0}

    for batch in pf.iter_batches(batch_size=512, columns=cols):
        for row in batch.to_pylist():
            stats["raw_rows"] += 1
            raw_smi = row.get("smiles")
            canon = canonicalize_smiles(raw_smi, isomeric=False)
            if canon is None:
                stats["invalid_smiles"] += 1
                continue
            ik14 = get_inchikey_14(canon)
            if ik14 is None:
                stats["invalid_smiles"] += 1
                continue

            formula = get_molecular_formula(canon) or str(row.get("molecular_formula") or "")
            scaffold = get_murcko_scaffold(canon)
            heavy_atoms = get_heavy_atom_count(canon)
            spectra = serialize_row(row)

            if not any(spectra.values()):
                stats["empty_spectra"] += 1
                continue

            local_idx = len(records)
            records.append(
                {
                    "canonical_smiles": canon,
                    "inchikey_14": ik14,
                    "molecular_formula": formula,
                    "murcko_scaffold": scaffold,
                    "heavy_atoms": heavy_atoms,
                    **spectra,
                }
            )
            meta.append((local_idx, canon, ik14, scaffold))

    if records:
        pq.write_table(pa.Table.from_pylist(records), tmp_path, compression="zstd")
    return chunk_idx, meta, stats


class _BufferedParquetWriter:
    """Streaming ParquetWriter that flushes in fixed row batches to cap RAM."""

    def __init__(self, path: Path, schema: pa.Schema, flush_rows: int = 16384) -> None:
        self.path = path
        self.schema = schema
        self.flush_rows = flush_rows
        self._buffer: list[dict[str, Any]] = []
        self._writer: pq.ParquetWriter | None = None
        self.count = 0

    def append(self, row: dict[str, Any]) -> None:
        self._buffer.append(row)
        self.count += 1
        if len(self._buffer) >= self.flush_rows:
            self.flush()

    def flush(self) -> None:
        if not self._buffer:
            return
        if self._writer is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._writer = pq.ParquetWriter(self.path, self.schema, compression="zstd")
        table = pa.Table.from_pylist(self._buffer, schema=self.schema)
        self._writer.write_table(table)
        self._buffer.clear()

    def close(self) -> None:
        self.flush()
        if self._writer is not None:
            self._writer.close()
            self._writer = None


def build_dataset(
    raw_dir: Path,
    output_dir: Path,
    *,
    max_chunks: int | None = None,
    workers: int = 4,
    seed: int = 42,
    test_scaffold_size: int = 5000,
    test_random_size: int = 5000,
    val_size: int = 5000,
    p_full: float = 0.65,
    p_partial_with_formula: float = 0.25,
) -> dict[str, Any]:
    files = sorted(raw_dir.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files found in {raw_dir}")
    if max_chunks is not None and max_chunks > 0:
        files = files[:max_chunks]

    output_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = output_dir / "_tmp_chunks"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    agg_stats = {
        "chunks_processed": len(files),
        "raw_rows": 0,
        "invalid_smiles": 0,
        "empty_spectra": 0,
        "duplicates_removed": 0,
    }

    # Pass 1: Parallel chunk serialization to temp parquet + light metadata collection
    chunk_meta_by_id: dict[int, list[tuple[int, str, str, str]]] = {}
    with ProcessPoolExecutor(max_workers=max(1, workers)) as executor:
        futures = {
            executor.submit(_process_chunk_to_temp, idx, str(f), str(tmp_dir)): idx
            for idx, f in enumerate(files)
        }
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Pass 1/2: Serializing"):
            cidx, cmeta, cstats = fut.result()
            agg_stats["raw_rows"] += cstats["raw_rows"]
            agg_stats["invalid_smiles"] += cstats["invalid_smiles"]
            agg_stats["empty_spectra"] += cstats["empty_spectra"]
            chunk_meta_by_id[cidx] = cmeta

    # Deterministic global deduplication across chunks (in chunk index order)
    seen_smiles: set[str] = set()
    seen_ik14: set[str] = set()
    scaffold_to_id: dict[str, int] = {}
    # Each entry: (canonical_smiles, chunk_idx, local_idx, ik14, scaffold_id)
    unique_meta: list[tuple[str, int, int, str, int]] = []

    for cidx in range(len(files)):
        for local_idx, canon, ik14, scaffold in chunk_meta_by_id.pop(cidx, []):
            if canon in seen_smiles or ik14 in seen_ik14:
                agg_stats["duplicates_removed"] += 1
                continue
            seen_smiles.add(canon)
            seen_ik14.add(ik14)
            sid = scaffold_to_id.get(scaffold)
            if sid is None:
                sid = len(scaffold_to_id)
                scaffold_to_id[scaffold] = sid
            unique_meta.append((canon, cidx, local_idx, ik14, sid))

    del seen_smiles, seen_ik14
    gc.collect()

    unique_meta.sort(key=lambda x: x[0])
    total_unique = len(unique_meta)
    num_unique_scaffolds = len(scaffold_to_id)
    if total_unique < 50:
        raise RuntimeError(f"Too few unique molecules ({total_unique}) to split.")

    eff_scaffold = min(test_scaffold_size, max(10, int(total_unique * 0.10)))
    eff_random = min(test_random_size, max(10, int(total_unique * 0.10)))
    eff_val = min(val_size, max(10, int(total_unique * 0.10)))

    # 1) Bemis-Murcko scaffold split for OOD test_scaffold
    scaffold_groups: dict[int, list[int]] = defaultdict(list)
    for idx, rec in enumerate(unique_meta):
        scaffold_groups[rec[4]].append(idx)

    # Sort scaffold keys by their original string for full determinism
    id_to_scaffold = {sid: scaf for scaf, sid in scaffold_to_id.items()}
    scaffold_ids_sorted = sorted(scaffold_groups.keys(), key=id_to_scaffold.__getitem__)
    del scaffold_to_id, id_to_scaffold

    rng = random.Random(seed)
    rng.shuffle(scaffold_ids_sorted)

    test_scaffold_idx: list[int] = []
    test_scaffold_sids: set[int] = set()
    for sid in scaffold_ids_sorted:
        group = scaffold_groups[sid]
        if (
            len(test_scaffold_idx) + len(group) > int(eff_scaffold * 1.15)
            and len(test_scaffold_idx) >= int(eff_scaffold * 0.8)
        ):
            continue
        test_scaffold_idx.extend(group)
        test_scaffold_sids.add(sid)
        if len(test_scaffold_idx) >= eff_scaffold:
            break

    del scaffold_groups, scaffold_ids_sorted

    used_idx = set(test_scaffold_idx)
    remaining_idx = [i for i in range(total_unique) if i not in used_idx]
    rng.shuffle(remaining_idx)

    test_random_idx = remaining_idx[:eff_random]
    val_idx = remaining_idx[eff_random : eff_random + eff_val]
    train_idx = remaining_idx[eff_random + eff_val :]

    # Strict leakage assertions on InChIKey-14 and Murcko scaffolds
    train_ik = {unique_meta[i][3] for i in train_idx}
    val_ik = {unique_meta[i][3] for i in val_idx}
    rand_ik = {unique_meta[i][3] for i in test_random_idx}
    scaf_ik = {unique_meta[i][3] for i in test_scaffold_idx}
    assert train_ik.isdisjoint(val_ik), "Data leakage: train ∩ val != ∅"
    assert train_ik.isdisjoint(rand_ik), "Data leakage: train ∩ test_random != ∅"
    assert train_ik.isdisjoint(scaf_ik), "Data leakage: train ∩ test_scaffold != ∅"
    assert val_ik.isdisjoint(rand_ik), "Data leakage: val ∩ test_random != ∅"
    assert val_ik.isdisjoint(scaf_ik), "Data leakage: val ∩ test_scaffold != ∅"
    assert rand_ik.isdisjoint(scaf_ik), "Data leakage: test_random ∩ test_scaffold != ∅"

    train_sids = {unique_meta[i][4] for i in train_idx}
    assert train_sids.isdisjoint(test_scaffold_sids), (
        "Scaffold leakage: scaffold(train) ∩ scaffold(test_scaffold) != ∅"
    )
    del train_ik, val_ik, rand_ik, scaf_ik, train_sids, test_scaffold_sids, used_idx, remaining_idx

    # Build per-chunk routing table: chunk_idx -> {local_idx: (split_code, train_rank)}
    chunk_routing: dict[int, dict[int, tuple[int, int]]] = defaultdict(dict)
    for rank, u_idx in enumerate(train_idx):
        _, cidx, lidx, _, _ = unique_meta[u_idx]
        chunk_routing[cidx][lidx] = (SPLIT_TRAIN, rank)
    for u_idx in val_idx:
        _, cidx, lidx, _, _ = unique_meta[u_idx]
        chunk_routing[cidx][lidx] = (SPLIT_VAL, -1)
    for u_idx in test_random_idx:
        _, cidx, lidx, _, _ = unique_meta[u_idx]
        chunk_routing[cidx][lidx] = (SPLIT_TEST_RANDOM, -1)
    for u_idx in test_scaffold_idx:
        _, cidx, lidx, _, _ = unique_meta[u_idx]
        chunk_routing[cidx][lidx] = (SPLIT_TEST_SCAFFOLD, -1)

    total_train_count = len(train_idx)
    del unique_meta, train_idx, val_idx, test_random_idx, test_scaffold_idx
    gc.collect()

    # Pass 2: Stream temp chunks in randomized chunk order -> write final compressed Parquet splits
    w_train_full = _BufferedParquetWriter(output_dir / "train_full.parquet", TRAIN_SCHEMA)
    w_train_50k = (
        _BufferedParquetWriter(output_dir / "train_50k.parquet", TRAIN_SCHEMA)
        if total_train_count >= 50_000
        else None
    )
    w_train_100k = (
        _BufferedParquetWriter(output_dir / "train_100k.parquet", TRAIN_SCHEMA)
        if total_train_count >= 100_000
        else None
    )
    w_val = _BufferedParquetWriter(output_dir / "val.parquet", EVAL_SCHEMA)
    w_test_random = _BufferedParquetWriter(output_dir / "test_random.parquet", EVAL_SCHEMA)
    w_test_scaffold = _BufferedParquetWriter(output_dir / "test_scaffold.parquet", EVAL_SCHEMA)

    chunk_order = list(range(len(files)))
    random.Random(seed + 99).shuffle(chunk_order)

    prompt_len_min = 10**9
    prompt_len_max = 0
    prompt_len_sum = 0
    full_5_count = 0
    no_formula_count = 0
    sample_train_prompts: list[dict[str, Any]] = []

    try:
        for cidx in tqdm(chunk_order, desc="Pass 2/2: Writing splits"):
            routing = chunk_routing.pop(cidx, None)
            tmp_path = tmp_dir / f"chunk_{cidx:04d}.parquet"
            if not routing or not tmp_path.exists():
                continue

            pf = pq.ParquetFile(tmp_path)
            local_idx = 0
            # Shuffle within each chunk's train rows before writing so adjacent rows are mixed
            chunk_train_buffer: list[tuple[int, dict[str, Any]]] = []

            for batch in pf.iter_batches(batch_size=1024):
                for rec in batch.to_pylist():
                    dest = routing.get(local_idx)
                    local_idx += 1
                    if dest is None:
                        continue
                    split_code, train_rank = dest
                    spectra = {
                        "h_nmr": rec["h_nmr"],
                        "c_nmr": rec["c_nmr"],
                        "hsqc": rec["hsqc"],
                        "ir": rec["ir"],
                        "msms_pos": rec["msms_pos"],
                        "msms_neg": rec["msms_neg"],
                    }
                    if split_code == SPLIT_TRAIN:
                        row_rng = random.Random(seed * 1_000_003 + train_rank)
                        inc_formula, active_mods = sample_modality_subset(
                            row_rng, p_full=p_full, p_partial_with_formula=p_partial_with_formula
                        )
                        up = build_user_prompt(
                            formula=rec["molecular_formula"],
                            spectra=spectra,
                            active_modalities=active_mods,
                            include_formula=inc_formula,
                        )
                        out_row = {
                            "user_prompt": up,
                            "target_smiles": rec["canonical_smiles"],
                            "molecular_formula": rec["molecular_formula"],
                            "inchikey_14": rec["inchikey_14"],
                            "murcko_scaffold": rec["murcko_scaffold"],
                            "heavy_atoms": rec["heavy_atoms"],
                            "include_formula": inc_formula,
                            "active_modalities": ",".join(active_mods),
                        }
                        chunk_train_buffer.append((train_rank, out_row))

                        plen = len(up)
                        prompt_len_min = min(prompt_len_min, plen)
                        prompt_len_max = max(prompt_len_max, plen)
                        prompt_len_sum += plen
                        if inc_formula and active_mods == ALL_MODALITIES:
                            full_5_count += 1
                        if not inc_formula:
                            no_formula_count += 1
                        if len(sample_train_prompts) < 3:
                            sample_train_prompts.append(
                                {
                                    "active_modalities": out_row["active_modalities"],
                                    "include_formula": out_row["include_formula"],
                                    "target_smiles": out_row["target_smiles"],
                                    "user_prompt": up,
                                }
                            )
                    else:
                        up = build_user_prompt(
                            formula=rec["molecular_formula"],
                            spectra=spectra,
                            active_modalities=ALL_MODALITIES,
                            include_formula=True,
                        )
                        eval_row = {
                            "user_prompt": up,
                            "target_smiles": rec["canonical_smiles"],
                            "molecular_formula": rec["molecular_formula"],
                            "inchikey_14": rec["inchikey_14"],
                            "murcko_scaffold": rec["murcko_scaffold"],
                            "heavy_atoms": rec["heavy_atoms"],
                            "include_formula": True,
                            "active_modalities": ",".join(ALL_MODALITIES),
                            **spectra,
                        }
                        if split_code == SPLIT_VAL:
                            w_val.append(eval_row)
                        elif split_code == SPLIT_TEST_RANDOM:
                            w_test_random.append(eval_row)
                        else:
                            w_test_scaffold.append(eval_row)

            random.Random(seed + cidx).shuffle(chunk_train_buffer)
            for train_rank, out_row in chunk_train_buffer:
                w_train_full.append(out_row)
                if w_train_50k is not None and train_rank < 50_000:
                    w_train_50k.append(out_row)
                if w_train_100k is not None and train_rank < 100_000:
                    w_train_100k.append(out_row)
    finally:
        w_train_full.close()
        if w_train_50k is not None:
            w_train_50k.close()
        if w_train_100k is not None:
            w_train_100k.close()
        w_val.close()
        w_test_random.close()
        w_test_scaffold.close()
        shutil.rmtree(tmp_dir, ignore_errors=True)

    summary = {
        **agg_stats,
        "total_unique_molecules": total_unique,
        "unique_murcko_scaffolds": num_unique_scaffolds,
        "splits": {
            "train_full": w_train_full.count,
            "train_50k": w_train_50k.count if w_train_50k is not None else 0,
            "train_100k": w_train_100k.count if w_train_100k is not None else 0,
            "val": w_val.count,
            "test_random": w_test_random.count,
            "test_scaffold": w_test_scaffold.count,
        },
        "train_dropout_observed": {
            "full_5_with_formula_ratio": round(full_5_count / max(1, w_train_full.count), 4),
            "no_formula_ratio": round(no_formula_count / max(1, w_train_full.count), 4),
        },
        "train_prompt_char_len": {
            "min": prompt_len_min if w_train_full.count else 0,
            "mean": round(prompt_len_sum / max(1, w_train_full.count), 1),
            "max": prompt_len_max,
        },
        "leakage_checks_passed": True,
        "sample_train_prompts": sample_train_prompts,
    }

    (output_dir / "dataset_stats.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False)
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build serialized spectral SMILES dataset")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("raw/multimodal_spectroscopic_dataset"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed"),
    )
    parser.add_argument(
        "--max-chunks",
        type=int,
        default=None,
        help="Limit number of raw parquet chunks (useful for smoke tests)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Parallel worker count (4 keeps RAM low on 8GB machines)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-scaffold-size", type=int, default=5000)
    parser.add_argument("--test-random-size", type=int, default=5000)
    parser.add_argument("--val-size", type=int, default=5000)
    args = parser.parse_args()

    summary = build_dataset(
        raw_dir=args.raw_dir,
        output_dir=args.output_dir,
        max_chunks=args.max_chunks,
        workers=args.workers,
        seed=args.seed,
        test_scaffold_size=args.test_scaffold_size,
        test_random_size=args.test_random_size,
        val_size=args.val_size,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
