"""Unit tests for Stage 2 GRPO RDKit-verifiable chemistry reward functions."""

from chemqwen.train.rewards import (
    DECOMPOSED_GRPO_REWARD_FUNCS,
    chemistry_grpo_reward_func,
    extract_predicted_smiles,
    score_single_prediction,
)


def test_reward_monotonicity_and_anti_hacking_gate():
    target = "CC(=O)Oc1ccccc1C(=O)O"  # Aspirin, C9H8O4
    formula = "C9H8O4"

    # 1. Invalid SMILES -> strictly 0.0
    s_invalid = score_single_prediction("C1(===invalid", target, formula)
    assert s_invalid["total_reward"] == 0.0
    assert s_invalid["valid"] == 0.0

    # 2. Extra chatter / <think> leak -> strict format gate -> 0.0
    s_chatter = score_single_prediction(f"The answer is {target}", target, formula)
    assert s_chatter["format_clean"] == 0.0
    assert s_chatter["total_reward"] == 0.0

    # 3. Valid molecule, wrong formula -> small reward (0.10 + 0.30 * tanimoto)
    s_wrong_mf = score_single_prediction("c1ccccc1", target, formula)
    assert s_wrong_mf["valid"] == 1.0
    assert s_wrong_mf["formula_match"] == 0.0
    assert 0.10 <= s_wrong_mf["total_reward"] < 0.30

    # 4. Constitutional isomer (same formula C9H8O4, different connectivity)
    isomer = "COC(=O)c1ccccc1C(=O)O"  # C9H8O4 (monomethyl phthalate)
    s_isomer = score_single_prediction(isomer, target, formula)
    assert s_isomer["formula_match"] == 1.0
    assert s_isomer["exact_match"] == 0.0
    assert s_wrong_mf["total_reward"] < s_isomer["total_reward"] < 0.60

    # 5. Exact canonical match (even from non-canonical input order) -> 1.0
    non_canon_aspirin = "O=C(O)c1ccccc1OC(C)=O"
    s_exact = score_single_prediction(non_canon_aspirin, target, formula)
    assert s_exact["exact_match"] == 1.0
    assert s_exact["total_reward"] == 1.0


def test_batch_grpo_reward_handles_chat_and_string_completions():
    targets = ["CCO", "c1ccccc1"]
    formulas = ["C2H6O", "C6H6"]

    # Plain strings
    r_str = chemistry_grpo_reward_func(["OCC", "invalid"], targets, formulas)
    assert r_str == [1.0, 0.0]

    # TRL conversational completion format
    chat_comps = [
        [{"role": "assistant", "content": "OCC"}],
        [{"role": "assistant", "content": "c1ccccc1"}],
    ]
    r_chat = chemistry_grpo_reward_func(chat_comps, targets, formulas)
    assert r_chat == [1.0, 1.0]


def test_extract_predicted_smiles_fallback():
    cand, clean = extract_predicted_smiles("```smiles\nCCO\n```")
    assert cand == "CCO"
    assert clean is False


def test_decomposed_grpo_reward_funcs_sum_matches_total():
    target = "CC(=O)Oc1ccccc1C(=O)O"  # Aspirin, C9H8O4
    formula = "C9H8O4"
    completions = [
        "C1(===invalid",  # invalid SMILES -> 0.0
        f"The answer is {target}",  # chatter -> gated to 0.0
        "c1ccccc1",  # valid, wrong formula
        "COC(=O)c1ccccc1C(=O)O",  # valid, right formula (isomer)
        "O=C(O)c1ccccc1OC(C)=O",  # non-canonical exact match -> 1.0
        [{"role": "assistant", "content": target}],  # TRL chat-list exact match -> 1.0
    ]
    targets = [target] * len(completions)
    formulas = [formula] * len(completions)

    expected_totals = chemistry_grpo_reward_func(completions, targets, formulas)
    component_lists = [fn(completions, targets, formulas) for fn in DECOMPOSED_GRPO_REWARD_FUNCS]

    assert len(component_lists) == 4
    for idx, expected in enumerate(expected_totals):
        summed = sum(comp[idx] for comp in component_lists)
        assert abs(summed - expected) < 1e-5, f"Mismatch at {idx}: {summed} != {expected}"

    # Verify individual component behavior
    valid_fmt, formula_r, tanimoto_r, exact_r = component_lists
    assert valid_fmt == [0.0, 0.0, 0.10, 0.10, 0.10, 0.10]
    assert formula_r == [0.0, 0.0, 0.0, 0.20, 0.20, 0.20]
    assert exact_r == [0.0, 0.0, 0.0, 0.0, 0.40, 0.40]
    assert tanimoto_r[0] == 0.0 and tanimoto_r[1] == 0.0
    assert 0.0 < tanimoto_r[2] < tanimoto_r[3] < 0.30
    assert tanimoto_r[4] == 0.30 and tanimoto_r[5] == 0.30
