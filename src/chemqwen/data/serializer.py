"""Structured text serialization for 1H-NMR, 13C-NMR, HSQC, IR, and MS/MS spectra.

Designed for high numerical fidelity and compact token count (~450-900 tokens for all 5
modalities combined) without leaking ground-truth fragment annotations.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.signal import find_peaks, peak_widths


def _safe_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
        return None if np.isnan(f) or np.isinf(f) else f
    except (TypeError, ValueError):
        return None


def parse_j_values(raw_j: Any) -> list[float]:
    """Parse coupling constants J (Hz) from underscore-delimited string or list."""
    if raw_j is None:
        return []
    tokens: list[Any]
    if isinstance(raw_j, str):
        tokens = [t for t in raw_j.strip().split("_") if t]
    elif isinstance(raw_j, (list, tuple, np.ndarray)):
        tokens = list(raw_j)
    else:
        tokens = [raw_j]

    parsed: list[float] = []
    for tok in tokens:
        f = _safe_float(tok)
        if f is not None and f > 0.05:
            parsed.append(round(f, 1))
    parsed.sort(reverse=True)
    return parsed


def serialize_h_nmr(peaks: Any, max_peaks: int = 40) -> str:
    """Serialize 1H-NMR peak list sorted descending by chemical shift (ppm)."""
    if peaks is None or len(peaks) == 0:
        return ""

    entries: list[tuple[float, str]] = []
    for p in peaks:
        if not isinstance(p, dict):
            continue
        delta = _safe_float(p.get("delta"))
        if delta is None:
            delta = _safe_float(p.get("centroid"))
        if delta is None:
            continue

        cat = str(p.get("category") or "").strip()
        j_vals = parse_j_values(p.get("j_values"))
        nh_val = _safe_float(p.get("nH"))

        meta: list[str] = []
        if cat:
            meta.append(cat)
        if j_vals:
            j_str = ",".join(f"{j:.1f}" for j in j_vals[:4])
            meta.append(f"J={j_str}")
        if nh_val is not None and nh_val > 0:
            nh_int = max(1, round(nh_val))
            meta.append(f"{nh_int}H")

        if meta:
            formatted = f"{delta:.2f} ({', '.join(meta)})"
        else:
            formatted = f"{delta:.2f}"
        entries.append((delta, formatted))

    entries.sort(key=lambda x: x[0], reverse=True)
    return "; ".join(s for _, s in entries[:max_peaks])


def serialize_c_nmr(peaks: Any, max_peaks: int = 60) -> str:
    """Serialize 13C-NMR peak shifts (ppm) sorted descending."""
    if peaks is None or len(peaks) == 0:
        return ""

    shifts: list[float] = []
    for p in peaks:
        if isinstance(p, dict):
            d = _safe_float(p.get("delta (ppm)"))
            if d is None:
                d = _safe_float(p.get("delta"))
        else:
            d = _safe_float(p)
        if d is not None:
            shifts.append(d)

    shifts.sort(reverse=True)
    return ", ".join(f"{d:.1f}" for d in shifts[:max_peaks])


def serialize_hsqc(peaks: Any, max_peaks: int = 40) -> str:
    """Serialize 2D HSQC cross-peaks as (13C, 1H[, nH]) sorted by 13C descending."""
    if peaks is None or len(peaks) == 0:
        return ""

    entries: list[tuple[float, float, str]] = []
    for p in peaks:
        if not isinstance(p, dict):
            continue
        c_val = _safe_float(p.get("13C_centroid"))
        h_val = _safe_float(p.get("1H_centroid"))
        if c_val is None or h_val is None:
            continue
        nh_val = _safe_float(p.get("nH"))
        if nh_val is not None and nh_val > 0:
            nh_int = max(1, round(nh_val))
            text = f"({c_val:.1f}, {h_val:.2f}, {nh_int}H)"
        else:
            text = f"({c_val:.1f}, {h_val:.2f})"
        entries.append((c_val, h_val, text))

    entries.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return "; ".join(t for _, _, t in entries[:max_peaks])


def serialize_ir(
    ir_array: Any,
    wn_min: float = 400.0,
    wn_max: float = 4000.0,
    max_peaks: int = 24,
    min_height: float = 0.12,
    min_prominence: float = 0.05,
    min_distance: int = 5,
) -> str:
    """Extract salient IR absorbance peaks with intensity (s/m/w) and width (br/med/sh).

    Verified by EDA: ir_spectra is an ascending 1800-point grid from 400 to 4000 cm-1
    (2.0 cm-1 spacing) with normalized absorbance peaks up to 1.0.
    Outputs peaks sorted descending by wavenumber (4000 -> 400 cm-1).
    """
    if ir_array is None:
        return ""
    arr = np.asarray(ir_array, dtype=np.float32)
    if arr.size < 10:
        return ""

    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    peak_max = float(np.max(arr))
    if peak_max <= 0.0:
        return ""
    arr_norm = arr / peak_max if peak_max > 0 else arr

    peaks, props = find_peaks(
        arr_norm,
        height=min_height,
        distance=min_distance,
        prominence=min_prominence,
    )
    if peaks.size == 0:
        # Fallback to relaxed threshold so no valid IR spectrum becomes empty
        peaks, props = find_peaks(arr_norm, height=0.05, distance=min_distance)
    if peaks.size == 0:
        return ""

    heights = props["peak_heights"]
    step = (wn_max - wn_min) / max(1, arr.size - 1)
    widths_samples = peak_widths(arr_norm, peaks, rel_height=0.5)[0]
    fwhm_cm1 = widths_samples * step
    wavenumbers = wn_min + peaks * step

    # Keep top-K strongest peaks, then sort descending by wavenumber
    if peaks.size > max_peaks:
        top_idx = np.argsort(heights)[::-1][:max_peaks]
        peaks = peaks[top_idx]
        heights = heights[top_idx]
        fwhm_cm1 = fwhm_cm1[top_idx]
        wavenumbers = wavenumbers[top_idx]

    order = np.argsort(wavenumbers)[::-1]
    tokens: list[str] = []
    for idx in order:
        wn = round(float(wavenumbers[idx]))
        h = float(heights[idx])
        w = float(fwhm_cm1[idx])

        int_cls = "s" if h >= 0.65 else ("m" if h >= 0.30 else "w")
        if w >= 10.0:
            tokens.append(f"{wn}({int_cls},br)")
        else:
            tokens.append(f"{wn}({int_cls})")

    return ", ".join(tokens)


def serialize_msms_polarity(
    spectra_list: list[Any],
    max_peaks: int = 18,
    min_rel_intensity: float = 2.0,
    mz_decimals: int = 1,
) -> str:
    """Merge multi-energy MS/MS spectra (e.g. 10/20/40eV) for one polarity.

    Strictly operates on numeric [m/z, intensity] pairs and never reads fragment SMILES.
    """
    merged: dict[float, float] = {}
    for spec in spectra_list:
        if spec is None or len(spec) == 0:
            continue
        pairs: list[tuple[float, float]] = []
        max_int = 0.0
        for item in spec:
            if item is None or len(item) < 2:
                continue
            mz = _safe_float(item[0])
            inten = _safe_float(item[1])
            if mz is None or inten is None or inten <= 0.0:
                continue
            pairs.append((mz, inten))
            max_int = max(max_int, inten)
        if max_int <= 0.0:
            continue

        scale = 100.0 / max_int
        for mz, inten in pairs:
            rel = inten * scale
            if rel < min_rel_intensity:
                continue
            mz_key = round(mz, mz_decimals)
            prev = merged.get(mz_key, 0.0)
            if rel > prev:
                merged[mz_key] = rel

    if not merged:
        return ""

    # Select top-K by relative intensity, then sort descending by m/z
    top_items = sorted(merged.items(), key=lambda x: x[1], reverse=True)[:max_peaks]
    top_items.sort(key=lambda x: x[0], reverse=True)
    return ", ".join(f"{mz:.{mz_decimals}f}({round(rel)})" for mz, rel in top_items)


def serialize_row(row: dict[str, Any]) -> dict[str, str]:
    """Serialize all 5 spectroscopic modalities from a raw dataset row."""
    h_nmr = serialize_h_nmr(row.get("h_nmr_peaks"))
    c_nmr = serialize_c_nmr(row.get("c_nmr_peaks"))
    hsqc = serialize_hsqc(row.get("hsqc_nmr_peaks"))
    ir = serialize_ir(row.get("ir_spectra"))
    msms_pos = serialize_msms_polarity(
        [
            row.get("msms_cfmid_positive_10ev"),
            row.get("msms_cfmid_positive_20ev"),
            row.get("msms_cfmid_positive_40ev"),
        ]
    )
    msms_neg = serialize_msms_polarity(
        [
            row.get("msms_cfmid_negative_10ev"),
            row.get("msms_cfmid_negative_20ev"),
            row.get("msms_cfmid_negative_40ev"),
        ]
    )
    return {
        "h_nmr": h_nmr,
        "c_nmr": c_nmr,
        "hsqc": hsqc,
        "ir": ir,
        "msms_pos": msms_pos,
        "msms_neg": msms_neg,
    }
