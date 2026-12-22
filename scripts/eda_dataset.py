#!/usr/bin/env python3
"""Phase 0 EDA script for multimodal_spectroscopic_dataset.

Inspects Parquet schema, modality missingness, peak/array shapes, IR value ranges,
MS/MS structures, RDKit canonicalization & stereochemistry rates, and formula consistency.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

RDLogger.DisableLog("rdApp.*")


def is_empty_value(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, (list, tuple, dict, str)):
        return len(val) == 0
    if isinstance(val, np.ndarray):
        return val.size == 0
    try:
        if np.isnan(val):
            return True
    except (TypeError, ValueError):
        pass
    return False


def summarize_sample_value(val: Any, max_len: int = 240) -> str:
    if isinstance(val, np.ndarray):
        arr = val
        if arr.dtype == object:
            preview = [
                x.tolist() if isinstance(x, np.ndarray) else x for x in arr[:2]
            ]
            s = f"ndarray(obj, shape={arr.shape}, first2={preview})"
        else:
            s = (
                f"ndarray({arr.dtype}, shape={arr.shape}, "
                f"min={float(np.nanmin(arr)):.4g}, max={float(np.nanmax(arr)):.4g})"
            )
    else:
        s = repr(val)
    return s if len(s) <= max_len else s[:max_len] + "..."


def run_eda(raw_dir: Path, sample_chunks: int, output_path: Path) -> dict[str, Any]:
    files = sorted(raw_dir.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files found in {raw_dir}")

    total_rows_all = sum(pq.ParquetFile(f).metadata.num_rows for f in files)
    first_pf = pq.ParquetFile(files[0])
    schema_cols = first_pf.schema_arrow.names

    chosen_files = files[:sample_chunks] if sample_chunks > 0 else files

    modality_cols = [
        c
        for c in schema_cols
        if c not in ("smiles", "molecular_formula")
    ]
    missing_counts = Counter()
    total_sampled = 0
    invalid_smiles = 0
    has_stereo_marker = 0
    formula_mismatch = 0
    canon_smiles_set: set[str] = set()
    heavy_atoms: list[int] = []
    smiles_lengths: list[int] = []
    ir_lengths: Counter[int] = Counter()
    ir_min, ir_max = float("inf"), float("-inf")
    h_peak_counts: list[int] = []
    c_peak_counts: list[int] = []
    hsqc_peak_counts: list[int] = []
    ms_pos_counts: list[int] = []
    ms_neg_counts: list[int] = []
    sample_row_summary: dict[str, str] = {}
    peak_key_samples: dict[str, list[str]] = {}

    for idx, fpath in enumerate(chosen_files):
        df = pq.read_table(fpath).to_pandas()
        if idx == 0 and len(df) > 0:
            row0 = df.iloc[0]
            for col in schema_cols:
                sample_row_summary[col] = summarize_sample_value(row0[col])
            for peak_col in ("h_nmr_peaks", "c_nmr_peaks", "hsqc_nmr_peaks"):
                if peak_col in df.columns:
                    for v in df[peak_col]:
                        if not is_empty_value(v):
                            first_el = v[0]
                            if isinstance(first_el, dict):
                                peak_key_samples[peak_col] = sorted(first_el.keys())
                                break

        for _, row in df.iterrows():
            total_sampled += 1
            smi = row.get("smiles")
            if not isinstance(smi, str) or not smi:
                invalid_smiles += 1
            else:
                if any(ch in smi for ch in ("@", "/", "\\")):
                    has_stereo_marker += 1
                mol = Chem.MolFromSmiles(smi)
                if mol is None:
                    invalid_smiles += 1
                else:
                    canon = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
                    canon_smiles_set.add(canon)
                    heavy_atoms.append(mol.GetNumHeavyAtoms())
                    smiles_lengths.append(len(canon))
                    calc_mf = rdMolDescriptors.CalcMolFormula(mol)
                    raw_mf = row.get("molecular_formula")
                    if raw_mf and raw_mf != calc_mf:
                        formula_mismatch += 1

            for col in modality_cols:
                val = row.get(col)
                if is_empty_value(val):
                    missing_counts[col] += 1
                    continue
                if col == "ir_spectra":
                    arr = np.asarray(val, dtype=np.float32)
                    ir_lengths[int(arr.size)] += 1
                    ir_min = min(ir_min, float(np.nanmin(arr)))
                    ir_max = max(ir_max, float(np.nanmax(arr)))
                elif col == "h_nmr_peaks":
                    h_peak_counts.append(len(val))
                elif col == "c_nmr_peaks":
                    c_peak_counts.append(len(val))
                elif col == "hsqc_nmr_peaks":
                    hsqc_peak_counts.append(len(val))
                elif col == "msms_cfmid_positive_20ev":
                    ms_pos_counts.append(len(val))
                elif col == "msms_cfmid_negative_20ev":
                    ms_neg_counts.append(len(val))

    def quantiles(vals: list[int]) -> dict[str, float]:
        if not vals:
            return {}
        a = np.asarray(vals, dtype=np.float64)
        return {
            "min": float(np.min(a)),
            "p50": float(np.percentile(a, 50)),
            "p90": float(np.percentile(a, 90)),
            "p99": float(np.percentile(a, 99)),
            "max": float(np.max(a)),
            "mean": float(np.mean(a)),
        }

    report = {
        "raw_dir": str(raw_dir),
        "total_parquet_files": len(files),
        "total_rows_all_files": total_rows_all,
        "sampled_files": len(chosen_files),
        "sampled_rows": total_sampled,
        "columns": schema_cols,
        "invalid_smiles_count": invalid_smiles,
        "unique_canonical_nonisomeric_in_sample": len(canon_smiles_set),
        "duplicate_rate_in_sample": round(
            1.0 - len(canon_smiles_set) / max(1, total_sampled - invalid_smiles), 5
        ),
        "stereo_marker_rate": round(has_stereo_marker / max(1, total_sampled), 5),
        "formula_mismatch_count": formula_mismatch,
        "missing_rates": {
            col: round(missing_counts[col] / max(1, total_sampled), 5)
            for col in modality_cols
        },
        "peak_dict_keys": peak_key_samples,
        "ir_spectra_stats": {
            "length_distribution": dict(ir_lengths),
            "min_value": ir_min if ir_min != float("inf") else None,
            "max_value": ir_max if ir_max != float("-inf") else None,
        },
        "distributions": {
            "heavy_atoms": quantiles(heavy_atoms),
            "canonical_smiles_len": quantiles(smiles_lengths),
            "h_nmr_peak_count": quantiles(h_peak_counts),
            "c_nmr_peak_count": quantiles(c_peak_counts),
            "hsqc_peak_count": quantiles(hsqc_peak_counts),
            "msms_cfmid_pos_20ev_peaks": quantiles(ms_pos_counts),
            "msms_cfmid_neg_20ev_peaks": quantiles(ms_neg_counts),
        },
        "sample_row_0": sample_row_summary,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run EDA on multimodal_spectroscopic_dataset")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("raw/multimodal_spectroscopic_dataset"),
    )
    parser.add_argument(
        "--sample-chunks",
        type=int,
        default=5,
        help="Number of parquet chunks to deeply inspect (0 = all chunks)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/eda_report.json"),
    )
    args = parser.parse_args()
    report = run_eda(args.raw_dir, args.sample_chunks, args.output)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
