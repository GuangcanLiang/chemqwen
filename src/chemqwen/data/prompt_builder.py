"""Prompt formatting and modality-dropout sampling for Qwen3.5-4B post-training."""

from __future__ import annotations

import random

SYSTEM_PROMPT = (
    "You are an expert analytical chemist. Given the available spectroscopic data, "
    "determine the molecular structure and output ONLY the canonical SMILES string "
    "(without stereochemistry). Do not include any explanation."
)

ALL_MODALITIES: tuple[str, ...] = ("h_nmr", "c_nmr", "hsqc", "ir", "msms")

# Realistic partial-spectrum combinations frequently encountered in chemistry labs
PARTIAL_MODALITY_POOL: list[tuple[str, ...]] = [
    ("h_nmr", "c_nmr"),
    ("h_nmr", "c_nmr", "hsqc"),
    ("h_nmr", "c_nmr", "ir"),
    ("h_nmr", "c_nmr", "msms"),
    ("h_nmr", "c_nmr", "hsqc", "ir"),
    ("h_nmr", "c_nmr", "hsqc", "msms"),
    ("h_nmr", "c_nmr", "ir", "msms"),
    ("h_nmr", "hsqc", "ir", "msms"),
    ("h_nmr", "ir", "msms"),
    ("c_nmr", "ir", "msms"),
    ("h_nmr",),
    ("c_nmr",),
    ("msms",),
]

NO_FORMULA_MODALITY_POOL: list[tuple[str, ...]] = [
    ("h_nmr", "c_nmr", "hsqc", "ir", "msms"),
    ("h_nmr", "c_nmr", "hsqc", "msms"),
    ("h_nmr", "c_nmr", "ir", "msms"),
    ("h_nmr", "c_nmr", "hsqc", "ir"),
]

EVAL_ABLATION_CONFIGS: dict[str, tuple[bool, tuple[str, ...]]] = {
    "all5_with_formula": (True, ALL_MODALITIES),
    "all5_no_formula": (False, ALL_MODALITIES),
    "h_c_nmr_with_formula": (True, ("h_nmr", "c_nmr")),
    "h_c_hsqc_with_formula": (True, ("h_nmr", "c_nmr", "hsqc")),
    "h_nmr_only_with_formula": (True, ("h_nmr",)),
    "c_nmr_only_with_formula": (True, ("c_nmr",)),
}


def sample_modality_subset(
    rng: random.Random,
    p_full: float = 0.65,
    p_partial_with_formula: float = 0.25,
) -> tuple[bool, tuple[str, ...]]:
    """Sample (include_formula, active_modalities) for training modality dropout.

    Distribution defaults:
    - 65%: Full 5 modalities + molecular formula
    - 25%: Molecular formula + partial subset (1-4 modalities)
    - 10%: No formula + 4-5 modalities
    """
    u = rng.random()
    if u < p_full:
        return True, ALL_MODALITIES
    if u < p_full + p_partial_with_formula:
        return True, rng.choice(PARTIAL_MODALITY_POOL)
    return False, rng.choice(NO_FORMULA_MODALITY_POOL)


def build_user_prompt(
    formula: str | None,
    spectra: dict[str, str],
    active_modalities: tuple[str, ...] = ALL_MODALITIES,
    include_formula: bool = True,
) -> str:
    """Assemble the structured spectroscopic user prompt."""
    lines: list[str] = []
    if include_formula and formula:
        lines.append(f"Molecular Formula: {formula}")

    active = set(active_modalities)
    if "h_nmr" in active and spectra.get("h_nmr"):
        lines.append(f"1H-NMR (ppm): {spectra['h_nmr']}")
    if "c_nmr" in active and spectra.get("c_nmr"):
        lines.append(f"13C-NMR (ppm): {spectra['c_nmr']}")
    if "hsqc" in active and spectra.get("hsqc"):
        lines.append(f"HSQC (C, H ppm): {spectra['hsqc']}")
    if "ir" in active and spectra.get("ir"):
        lines.append(f"IR (cm-1): {spectra['ir']}")
    if "msms" in active:
        if spectra.get("msms_pos"):
            lines.append(f"MS/MS (+, m/z(rel%)): {spectra['msms_pos']}")
        if spectra.get("msms_neg"):
            lines.append(f"MS/MS (-, m/z(rel%)): {spectra['msms_neg']}")

    lines.append("Predict the canonical SMILES:")
    return "\n".join(lines)


def build_messages(
    user_prompt: str,
    target_smiles: str | None = None,
) -> list[dict[str, str]]:
    """Build standard chat messages list for Qwen3.5 (with enable_thinking=False)."""
    msgs: list[dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    if target_smiles is not None:
        msgs.append({"role": "assistant", "content": target_smiles})
    return msgs
