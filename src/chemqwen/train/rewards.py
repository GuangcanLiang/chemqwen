"""RDKit-verifiable chemistry reward functions for Stage 2 GRPO post-training."""

from __future__ import annotations

import re
from typing import Any

from chemqwen.data.chemistry import (
    canonicalize_smiles,
    get_inchikey_14,
    get_molecular_formula,
    morgan_tanimoto,
)

# Weights sum strictly to 1.0
W_VALID_FORMAT = 0.10
W_FORMULA_MATCH = 0.20
W_TANIMOTO = 0.30
W_EXACT_MATCH = 0.40

_DISALLOWED_PATTERNS = re.compile(r"(<think>|```|\n|\r|\t|\s{2,})", re.IGNORECASE)


def extract_predicted_smiles(completion: str) -> tuple[str, bool]:
    """Extract candidate SMILES from model completion and check clean single-line format.

    Returns (candidate_smiles, is_clean_format).
    """
    if not isinstance(completion, str):
        return "", False
    stripped = completion.strip()
    if not stripped:
        return "", False

    is_clean = not bool(_DISALLOWED_PATTERNS.search(stripped)) and (" " not in stripped)
    if is_clean:
        return stripped, True

    # Fallback extraction for diagnostics/evaluation (still flagged as unclean format)
    # Strip markdown code blocks or take last non-empty whitespace token
    cleaned = re.sub(r"<think>.*?</think>", "", stripped, flags=re.DOTALL).strip()
    cleaned = cleaned.replace("```smiles", "").replace("```", "").strip()
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    if not lines:
        return "", False
    candidate = lines[-1].split()[-1].strip(".,;:\"'`")
    return candidate, False


def score_single_prediction(
    completion: str,
    target_smiles: str,
    target_formula: str | None = None,
    *,
    strict_format_gate: bool = True,
) -> dict[str, float]:
    """Score a single predicted completion against ground-truth canonical SMILES.

    Anti-reward-hacking gate: if strict_format_gate=True and the completion has extra prose
    or is not valid RDKit SMILES, total_reward is strictly 0.0.
    """
    cand_raw, is_clean = extract_predicted_smiles(completion)
    pred_canon = canonicalize_smiles(cand_raw, isomeric=False)
    true_canon = canonicalize_smiles(target_smiles, isomeric=False)

    if pred_canon is None or true_canon is None:
        return {
            "format_clean": float(is_clean),
            "valid": 0.0,
            "formula_match": 0.0,
            "tanimoto": 0.0,
            "exact_match": 0.0,
            "total_reward": 0.0,
        }

    if strict_format_gate and not is_clean:
        return {
            "format_clean": 0.0,
            "valid": 1.0,
            "formula_match": 0.0,
            "tanimoto": 0.0,
            "exact_match": 0.0,
            "total_reward": 0.0,
        }

    pred_formula = get_molecular_formula(pred_canon)
    true_formula = target_formula or get_molecular_formula(true_canon)
    formula_match = float(bool(pred_formula and true_formula and pred_formula == true_formula))

    pred_ik14 = get_inchikey_14(pred_canon)
    true_ik14 = get_inchikey_14(true_canon)
    exact_match = float(
        pred_canon == true_canon
        or (pred_ik14 is not None and true_ik14 is not None and pred_ik14 == true_ik14)
    )

    tanimoto = 1.0 if exact_match == 1.0 else morgan_tanimoto(pred_canon, true_canon)

    total = (
        W_VALID_FORMAT * (1.0 if is_clean else 0.5)
        + W_FORMULA_MATCH * formula_match
        + W_TANIMOTO * tanimoto
        + W_EXACT_MATCH * exact_match
    )
    return {
        "format_clean": float(is_clean),
        "valid": 1.0,
        "formula_match": formula_match,
        "tanimoto": round(tanimoto, 6),
        "exact_match": exact_match,
        "total_reward": round(total, 6),
    }


def _unwrap_completion_text(item: Any) -> str:
    """Handle both plain string and TRL chat-list completion formats."""
    if isinstance(item, str):
        return item
    if isinstance(item, list) and item:
        last = item[-1]
        if isinstance(last, dict) and "content" in last:
            return str(last["content"])
        return str(last)
    if isinstance(item, dict) and "content" in item:
        return str(item["content"])
    return str(item or "")


def chemistry_grpo_reward_func(
    completions: list[Any],
    target_smiles: list[str],
    molecular_formula: list[str] | None = None,
    **kwargs: Any,
) -> list[float]:
    """TRL GRPOTrainer-compatible batch reward function returning list[float] in [0, 1]."""
    formulas = molecular_formula if molecular_formula is not None else [None] * len(target_smiles)
    rewards: list[float] = []
    for comp, tgt_smi, tgt_mf in zip(completions, target_smiles, formulas, strict=True):
        text = _unwrap_completion_text(comp)
        scored = score_single_prediction(
            text, tgt_smi, target_formula=tgt_mf, strict_format_gate=True
        )
        rewards.append(scored["total_reward"])
    return rewards


def _score_batch_components(
    completions: list[Any],
    target_smiles: list[str],
    molecular_formula: list[str] | None = None,
) -> list[dict[str, float]]:
    formulas = molecular_formula if molecular_formula is not None else [None] * len(target_smiles)
    return [
        score_single_prediction(
            _unwrap_completion_text(comp),
            tgt_smi,
            target_formula=tgt_mf,
            strict_format_gate=True,
        )
        for comp, tgt_smi, tgt_mf in zip(completions, target_smiles, formulas, strict=True)
    ]


def reward_valid_format(
    completions: list[Any],
    target_smiles: list[str],
    molecular_formula: list[str] | None = None,
    **kwargs: Any,
) -> list[float]:
    """Weighted clean-format & RDKit validity component in {0.0, 0.10}."""
    return [
        W_VALID_FORMAT if (s["valid"] == 1.0 and s["format_clean"] == 1.0) else 0.0
        for s in _score_batch_components(completions, target_smiles, molecular_formula)
    ]


def reward_formula_match(
    completions: list[Any],
    target_smiles: list[str],
    molecular_formula: list[str] | None = None,
    **kwargs: Any,
) -> list[float]:
    """Weighted molecular formula exact-match component in {0.0, 0.20}."""
    return [
        W_FORMULA_MATCH * s["formula_match"]
        for s in _score_batch_components(completions, target_smiles, molecular_formula)
    ]


def reward_tanimoto(
    completions: list[Any],
    target_smiles: list[str],
    molecular_formula: list[str] | None = None,
    **kwargs: Any,
) -> list[float]:
    """Weighted Morgan Tanimoto similarity component in [0.0, 0.30]."""
    return [
        round(W_TANIMOTO * s["tanimoto"], 6)
        for s in _score_batch_components(completions, target_smiles, molecular_formula)
    ]


def reward_exact_match(
    completions: list[Any],
    target_smiles: list[str],
    molecular_formula: list[str] | None = None,
    **kwargs: Any,
) -> list[float]:
    """Weighted canonical 2D SMILES / InChIKey-14 exact-match component in {0.0, 0.40}."""
    return [
        W_EXACT_MATCH * s["exact_match"]
        for s in _score_batch_components(completions, target_smiles, molecular_formula)
    ]


DECOMPOSED_GRPO_REWARD_FUNCS = [
    reward_valid_format,
    reward_formula_match,
    reward_tanimoto,
    reward_exact_match,
]
