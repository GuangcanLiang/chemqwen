"""Unit tests for Phase 4 evaluation metrics and chemistry-aware reranking."""

from chemqwen.eval.evaluate import (
    evaluate_predictions,
    format_markdown_report,
    rerank_candidates,
)


def test_rerank_candidates_filters_invalid_and_prioritizes_formula():
    raw = [
        "invalid_smiles",
        "c1ccccc1",            # C6H6 (wrong formula)
        "COC",                 # C2H6O (matches formula!)
        "OCC",                 # C2H6O (canonicalizes to CCO, matches formula!)
        "CCO",                 # duplicate of OCC
    ]
    reranked = rerank_candidates(raw, expected_formula="C2H6O")
    assert reranked == ["COC", "CCO", "c1ccccc1"]


def test_evaluate_predictions_top1_top5_and_filtering_gain():
    # Item 0: raw top-1 is invalid, but candidate #2 matches formula & target -> filtered Top-1 wins!
    # Item 1: raw top-1 is exact match
    preds = [
        ["not_valid", "c1ccccc1", "OCC"],
        ["c1ccccc1", "Cc1ccccc1"],
    ]
    targets = ["CCO", "c1ccccc1"]
    formulas = ["C2H6O", "C6H6"]
    heavy_atoms = [3, 6]

    metrics = evaluate_predictions(preds, targets, formulas, heavy_atoms, filter_by_formula=True)
    assert metrics["raw_top1"]["exact_match"] == 0.5
    assert metrics["raw_top1"]["validity"] == 0.5
    assert metrics["filtered_reranked"]["top1_exact_match"] == 1.0
    assert metrics["filtered_reranked"]["top5_exact_match"] == 1.0

    md = format_markdown_report({"test_random__all5_with_formula": metrics})
    assert "test_random__all5_with_formula" in md
    assert "100.00%" in md
