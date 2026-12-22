#!/usr/bin/env python3
"""Phase 1 dataset preprocessing, serialization, deduplication, and dual-split pipeline.

Streams the 245 raw Parquet chunks with column pruning (skipping huge dense 1D/2D NMR
arrays and all ground-truth *_fragments_* columns), canonicalizes SMILES without
stereochemistry, deduplicates by canonical SMILES and InChIKey-14, creates strict
leakage-free splits (test_scaffold + test_random + val + train_full/100k/50k), and
writes compact Parquet files ready for Hugging Face Hub & Google Colab.
"""

from __future__ import annotations

import argparse
import json
import os
import random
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


def _process_chunk(fpath_str: str) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Worker function: read one raw parquet chunk and return serialized records."""
    fpath = Path(fpath_str)
    pf = pq.ParquetFile(fpath)
    available = set(pf.schema_arrow.names)
    cols = [c for c in REQUIRED_RAW_COLUMNS if c in available]

    records: list[dict[str, Any]] = []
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
    return records, stats


def _format_split_rows(
    records: list[dict[str, Any]],
    *,
    apply_dropout: bool,
    keep_modality_columns: bool,
    seed: int,
    p_full: float,
    p_partial_with_formula: float,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    formatted: list[dict[str, Any]] = []
    for rec in records:
        spectra = {
            "h_nmr": rec["h_nmr"],
            "c_nmr": rec["c_nmr"],
            "hsqc": rec["hsqc"],
            "ir": rec["ir"],
            "msms_pos": rec["msms_pos"],
            "msms_neg": rec["msms_neg"],
        }
        if apply_dropout:
            inc_formula, active_mods = sample_modality_subset(
                rng, p_full=p_full, p_partial_with_formula=p_partial_with_formula
            )
        else:
            inc_formula, active_mods = True, ALL_MODALITIES

        user_prompt = build_user_prompt(
            formula=rec["molecular_formula"],
            spectra=spectra,
            active_modalities=active_mods,
            include_formula=inc_formula,
        )

        out: dict[str, Any] = {
            "user_prompt": user_prompt,
            "target_smiles": rec["canonical_smiles"],
            "molecular_formula": rec["molecular_formula"],
            "inchikey_14": rec["inchikey_14"],
            "murcko_scaffold": rec["murcko_scaffold"],
            "heavy_atoms": rec["heavy_atoms"],
            "include_formula": inc_formula,
            "active_modalities": ",".join(active_mods),
        }
        if keep_modality_columns:
            out.update(spectra)
        formatted.append(out)
    return formatted


def _write_parquet(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows)
    pq.write_table(table, path, compression="zstd")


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

    seen_smiles: set[str] = set()
    seen_ik14: set[str] = set()
    unique_records: list[dict[str, Any]] = []
    agg_stats = {
        "chunks_processed": len(files),
        "raw_rows": 0,
        "invalid_smiles": 0,
        "empty_spectra": 0,
        "duplicates_removed": 0,
    }

    with ProcessPoolExecutor(max_workers=max(1, workers)) as executor:
        futures = {executor.submit(_process_chunk, str(f)): f for f in files}
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Processing chunks"):
            chunk_records, cstats = fut.result()
            agg_stats["raw_rows"] += cstats["raw_rows"]
            agg_stats["invalid_smiles"] += cstats["invalid_smiles"]
            agg_stats["empty_spectra"] += cstats["empty_spectra"]

            for rec in chunk_records:
                smi = rec["canonical_smiles"]
                ik14 = rec["inchikey_14"]
                if smi in seen_smiles or ik14 in seen_ik14:
                    agg_stats["duplicates_removed"] += 1
                    continue
                seen_smiles.add(smi)
                seen_ik14.add(ik14)
                unique_records.append(rec)

    # Sort deterministically by canonical_smiles before shuffling so parallel completion order
    # never affects split reproducibility!
    unique_records.sort(key=lambda r: r["canonical_smiles"])
    total_unique = len(unique_records)
    if total_unique < 50:
        raise RuntimeError(f"Too few unique molecules ({total_unique}) to split.")

    # Auto-scale eval split sizes gracefully for small smoke runs
    eff_scaffold = min(test_scaffold_size, max(10, int(total_unique * 0.10)))
    eff_random = min(test_random_size, max(10, int(total_unique * 0.10)))
    eff_val = min(val_size, max(10, int(total_unique * 0.10)))

    # 1) Bemis-Murcko scaffold split for OOD test_scaffold
    scaffold_groups: dict[str, list[int]] = defaultdict(list)
    for idx, rec in enumerate(unique_records):
        scaffold_groups[rec["murcko_scaffold"]].append(idx)

    rng = random.Random(seed)
    scaffold_keys = sorted(scaffold_groups.keys())
    rng.shuffle(scaffold_keys)

    test_scaffold_idx: list[int] = []
    test_scaffold_set: set[str] = set()
    for scaf in scaffold_keys:
        group = scaffold_groups[scaf]
        # Avoid grabbing one gigantic scaffold that swamps the test set
        if len(test_scaffold_idx) + len(group) > int(eff_scaffold * 1.15) and len(test_scaffold_idx) >= int(eff_scaffold * 0.8):
            continue
        test_scaffold_idx.extend(group)
        test_scaffold_set.add(scaf)
        if len(test_scaffold_idx) >= eff_scaffold:
            break

    used_idx = set(test_scaffold_idx)
    remaining_idx = [i for i in range(total_unique) if i not in used_idx]
    rng.shuffle(remaining_idx)

    test_random_idx = remaining_idx[:eff_random]
    val_idx = remaining_idx[eff_random : eff_random + eff_val]
    train_idx = remaining_idx[eff_random + eff_val :]

    # Strict leakage assertions
    def _ik_set(indices: list[int]) -> set[str]:
        return {unique_records[i]["inchikey_14"] for i in indices}

    train_ik = _ik_set(train_idx)
    val_ik = _ik_set(val_idx)
    rand_ik = _ik_set(test_random_idx)
    scaf_ik = _ik_set(test_scaffold_idx)
    assert train_ik.isdisjoint(val_ik), "Data leakage: train ∩ val != ∅"
    assert train_ik.isdisjoint(rand_ik), "Data leakage: train ∩ test_random != ∅"
    assert train_ik.isdisjoint(scaf_ik), "Data leakage: train ∩ test_scaffold != ∅"
    assert val_ik.isdisjoint(rand_ik), "Data leakage: val ∩ test_random != ∅"
    assert val_ik.isdisjoint(scaf_ik), "Data leakage: val ∩ test_scaffold != ∅"
    assert rand_ik.isdisjoint(scaf_ik), "Data leakage: test_random ∩ test_scaffold != ∅"

    train_scaffolds = {unique_records[i]["murcko_scaffold"] for i in train_idx}
    assert train_scaffolds.isdisjoint(test_scaffold_set), (
        "Scaffold leakage: scaffold(train) ∩ scaffold(test_scaffold) != ∅"
    )

    # Format splits
    train_rows = _format_split_rows(
        [unique_records[i] for i in train_idx],
        apply_dropout=True,
        keep_modality_columns=False,
        seed=seed + 1,
        p_full=p_full,
        p_partial_with_formula=p_partial_with_formula,
    )
    val_rows = _format_split_rows(
        [unique_records[i] for i in val_idx],
        apply_dropout=False,
        keep_modality_columns=True,
        seed=seed + 2,
        p_full=1.0,
        p_partial_with_formula=0.0,
    )
    test_random_rows = _format_split_rows(
        [unique_records[i] for i in test_random_idx],
        apply_dropout=False,
        keep_modality_columns=True,
        seed=seed + 3,
        p_full=1.0,
        p_partial_with_formula=0.0,
    )
    test_scaffold_rows = _format_split_rows(
        [unique_records[i] for i in test_scaffold_idx],
        apply_dropout=False,
        keep_modality_columns=True,
        seed=seed + 4,
        p_full=1.0,
        p_partial_with_formula=0.0,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_parquet(train_rows, output_dir / "train_full.parquet")
    if len(train_rows) >= 50_000:
        _write_parquet(train_rows[:50_000], output_dir / "train_50k.parquet")
    if len(train_rows) >= 100_000:
        _write_parquet(train_rows[:100_000], output_dir / "train_100k.parquet")
    _write_parquet(val_rows, output_dir / "val.parquet")
    _write_parquet(test_random_rows, output_dir / "test_random.parquet")
    _write_parquet(test_scaffold_rows, output_dir / "test_scaffold.parquet")

    # Compute prompt char length stats & modality dropout actual ratios
    prompt_lens = [len(r["user_prompt"]) for r in train_rows]
    full_count = sum(
        1
        for r in train_rows
        if r["include_formula"] and r["active_modalities"] == ",".join(ALL_MODALITIES)
    )
    no_formula_count = sum(1 for r in train_rows if not r["include_formula"])

    summary = {
        **agg_stats,
        "total_unique_molecules": total_unique,
        "unique_murcko_scaffolds": len(scaffold_groups),
        "splits": {
            "train_full": len(train_rows),
            "train_50k": min(len(train_rows), 50_000) if len(train_rows) >= 50_000 else 0,
            "train_100k": min(len(train_rows), 100_000) if len(train_rows) >= 100_000 else 0,
            "val": len(val_rows),
            "test_random": len(test_random_rows),
            "test_scaffold": len(test_scaffold_rows),
        },
        "train_dropout_observed": {
            "full_5_with_formula_ratio": round(full_count / max(1, len(train_rows)), 4),
            "no_formula_ratio": round(no_formula_count / max(1, len(train_rows)), 4),
        },
        "train_prompt_char_len": {
            "min": min(prompt_lens),
            "mean": round(sum(prompt_lens) / len(prompt_lens), 1),
            "max": max(prompt_lens),
        },
        "leakage_checks_passed": True,
        "sample_train_prompts": [
            {
                "active_modalities": r["active_modalities"],
                "include_formula": r["include_formula"],
                "target_smiles": r["target_smiles"],
                "user_prompt": r["user_prompt"],
            }
            for r in train_rows[:3]
        ],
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
        default=min(8, os.cpu_count() or 4),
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
