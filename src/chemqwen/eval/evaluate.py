"""Phase 4 evaluation pipeline for Base / SFT / GRPO Qwen3.5-4B checkpoints.

Computes Top-1/5/10 Exact Match (canonical 2D SMILES & InChIKey-14), RDKit validity,
molecular formula accuracy, Morgan Tanimoto similarity, chemistry-aware candidate
reranking, heavy-atom complexity stratification, and modality ablation tables.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from chemqwen.data.chemistry import (
    canonicalize_smiles,
    get_inchikey_14,
    get_molecular_formula,
    morgan_tanimoto,
)
from chemqwen.data.prompt_builder import (
    EVAL_ABLATION_CONFIGS,
    build_messages,
    build_user_prompt,
)
from chemqwen.train.rewards import extract_predicted_smiles


def rerank_candidates(
    raw_completions: list[str],
    expected_formula: str | None = None,
) -> list[str]:
    """Deduplicate valid canonical SMILES and prioritize formula-consistent candidates."""
    formula_matched: list[str] = []
    valid_other: list[str] = []
    seen: set[str] = set()

    for comp in raw_completions:
        cand, _ = extract_predicted_smiles(comp)
        canon = canonicalize_smiles(cand, isomeric=False)
        if canon is None or canon in seen:
            continue
        seen.add(canon)
        if expected_formula and get_molecular_formula(canon) == expected_formula:
            formula_matched.append(canon)
        else:
            valid_other.append(canon)

    return formula_matched + valid_other


def evaluate_predictions(
    predictions_per_item: list[list[str]],
    targets: list[str],
    formulas: list[str],
    heavy_atoms: list[int],
    *,
    filter_by_formula: bool = True,
) -> dict[str, Any]:
    """Pure-Python/RDKit metric computation (unit-testable without GPU)."""
    n = len(targets)
    assert n == len(predictions_per_item) == len(formulas) == len(heavy_atoms)

    raw_top1_exact = 0
    raw_top1_valid = 0
    raw_top1_formula = 0
    raw_top1_tanimotos: list[float] = []

    filt_top1_exact = 0
    filt_top5_exact = 0
    filt_top10_exact = 0
    filt_top1_valid = 0
    filt_top1_formula = 0
    filt_top1_tanimotos: list[float] = []

    buckets: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "top1": 0, "top5": 0})

    for preds, tgt_smi, tgt_mf, ha in zip(
        predictions_per_item, targets, formulas, heavy_atoms, strict=True
    ):
        true_canon = canonicalize_smiles(tgt_smi, isomeric=False) or tgt_smi
        true_ik14 = get_inchikey_14(true_canon)

        def _is_match(
            canon: str | None,
            expected_canon: str = true_canon,
            expected_ik14: str | None = true_ik14,
        ) -> bool:
            if canon is None:
                return False
            if canon == expected_canon:
                return True
            ik = get_inchikey_14(canon)
            return bool(ik and expected_ik14 and ik == expected_ik14)

        # Raw Top-1
        first_cand, _ = extract_predicted_smiles(preds[0] if preds else "")
        first_canon = canonicalize_smiles(first_cand, isomeric=False)
        if first_canon is not None:
            raw_top1_valid += 1
            if get_molecular_formula(first_canon) == tgt_mf:
                raw_top1_formula += 1
            if _is_match(first_canon):
                raw_top1_exact += 1
                raw_top1_tanimotos.append(1.0)
            else:
                raw_top1_tanimotos.append(morgan_tanimoto(first_canon, true_canon))
        else:
            raw_top1_tanimotos.append(0.0)

        # Chemistry-filtered & reranked Top-K
        reranked = rerank_candidates(
            preds, expected_formula=tgt_mf if filter_by_formula else None
        )
        top1_canon = reranked[0] if reranked else None
        top1_hit = _is_match(top1_canon)
        top5_hit = any(_is_match(c) for c in reranked[:5])
        top10_hit = any(_is_match(c) for c in reranked[:10])

        if top1_canon is not None:
            filt_top1_valid += 1
            if get_molecular_formula(top1_canon) == tgt_mf:
                filt_top1_formula += 1
            filt_top1_tanimotos.append(
                1.0 if top1_hit else morgan_tanimoto(top1_canon, true_canon)
            )
        else:
            filt_top1_tanimotos.append(0.0)

        filt_top1_exact += int(top1_hit)
        filt_top5_exact += int(top5_hit)
        filt_top10_exact += int(top10_hit)

        bkey = "<=15" if ha <= 15 else ("16-25" if ha <= 25 else ">25")
        buckets[bkey]["n"] += 1
        buckets[bkey]["top1"] += int(top1_hit)
        buckets[bkey]["top5"] += int(top5_hit)

    def _mean(xs: list[float]) -> float:
        return round(sum(xs) / max(1, len(xs)), 4)

    def _median(xs: list[float]) -> float:
        if not xs:
            return 0.0
        s = sorted(xs)
        mid = len(s) // 2
        val = s[mid] if len(s) % 2 == 1 else 0.5 * (s[mid - 1] + s[mid])
        return round(val, 4)

    return {
        "num_examples": n,
        "raw_top1": {
            "exact_match": round(raw_top1_exact / max(1, n), 4),
            "validity": round(raw_top1_valid / max(1, n), 4),
            "formula_match": round(raw_top1_formula / max(1, n), 4),
            "mean_tanimoto": _mean(raw_top1_tanimotos),
            "median_tanimoto": _median(raw_top1_tanimotos),
        },
        "filtered_reranked": {
            "top1_exact_match": round(filt_top1_exact / max(1, n), 4),
            "top5_exact_match": round(filt_top5_exact / max(1, n), 4),
            "top10_exact_match": round(filt_top10_exact / max(1, n), 4),
            "top1_validity": round(filt_top1_valid / max(1, n), 4),
            "top1_formula_match": round(filt_top1_formula / max(1, n), 4),
            "top1_mean_tanimoto": _mean(filt_top1_tanimotos),
            "top1_median_tanimoto": _median(filt_top1_tanimotos),
        },
        "by_heavy_atoms": {
            k: {
                "n": v["n"],
                "top1_exact_match": round(v["top1"] / max(1, v["n"]), 4),
                "top5_exact_match": round(v["top5"] / max(1, v["n"]), 4),
            }
            for k, v in sorted(buckets.items())
        },
    }


def format_markdown_report(results: dict[str, dict[str, Any]]) -> str:
    lines = [
        "| Split / Ablation | N | Raw Top-1 | Filtered Top-1 | Top-5 | Top-10 | Validity | Formula Match | Mean Tanimoto |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for name, res in results.items():
        r1 = res["raw_top1"]
        fr = res["filtered_reranked"]
        lines.append(
            f"| `{name}` | {res['num_examples']} | "
            f"{r1['exact_match']*100:.2f}% | {fr['top1_exact_match']*100:.2f}% | "
            f"{fr['top5_exact_match']*100:.2f}% | {fr['top10_exact_match']*100:.2f}% | "
            f"{r1['validity']*100:.2f}% | {r1['formula_match']*100:.2f}% | "
            f"{fr['top1_mean_tanimoto']:.4f} |"
        )
    return "\n".join(lines)


def run_eval_on_gpu(
    *,
    model_path: str,
    dataset_repo_or_dir: str,
    split_files: list[str],
    ablations: list[str],
    output_dir: Path,
    num_return_sequences: int = 10,
    num_beams: int = 10,
    do_sample: bool = False,
    temperature: float = 0.7,
    batch_size: int = 8,
    max_examples: int | None = None,
    max_seq_length: int = 2560,
    max_new_tokens: int = 128,
) -> dict[str, dict[str, Any]]:
    # Unsloth must be imported before torch/trl/transformers for full kernel patching
    from unsloth import FastLanguageModel  # noqa: I001

    import torch
    from datasets import load_dataset
    from tqdm import tqdm

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_path,
        max_seq_length=max_seq_length,
        dtype=torch.bfloat16,
        load_in_4bit=False,
    )
    FastLanguageModel.for_inference(model)
    # Qwen3.5 returns a multimodal Processor whose positional arg 0 is `images`;
    # always unwrap the underlying text tokenizer for text-only generation.
    text_tok = getattr(tokenizer, "tokenizer", tokenizer)
    text_tok.padding_side = "left"
    if text_tok.pad_token_id is None:
        text_tok.pad_token = text_tok.eos_token

    all_results: dict[str, dict[str, Any]] = {}
    data_path = Path(dataset_repo_or_dir)

    for split_file in split_files:
        split_name = Path(split_file).stem
        if data_path.exists():
            ds = load_dataset("parquet", data_files={"eval": str(data_path / Path(split_file).name)})["eval"]
        else:
            ds = load_dataset(dataset_repo_or_dir, data_files={"eval": split_file})["eval"]

        if max_examples is not None and max_examples > 0:
            ds = ds.select(range(min(max_examples, len(ds))))

        for abl_name in ablations:
            inc_formula, active_mods = EVAL_ABLATION_CONFIGS[abl_name]
            run_key = f"{split_name}__{abl_name}"

            prompts: list[str] = []
            targets: list[str] = []
            formulas: list[str] = []
            heavy_atoms: list[int] = []

            for row in ds:
                if "h_nmr" in row:
                    spectra = {
                        "h_nmr": row.get("h_nmr", ""),
                        "c_nmr": row.get("c_nmr", ""),
                        "hsqc": row.get("hsqc", ""),
                        "ir": row.get("ir", ""),
                        "msms_pos": row.get("msms_pos", ""),
                        "msms_neg": row.get("msms_neg", ""),
                    }
                    up = build_user_prompt(
                        formula=row["molecular_formula"],
                        spectra=spectra,
                        active_modalities=active_mods,
                        include_formula=inc_formula,
                    )
                else:
                    up = row["user_prompt"]

                msgs = build_messages(up, target_smiles=None)
                try:
                    txt = tokenizer.apply_chat_template(
                        msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
                    )
                except TypeError:
                    txt = tokenizer.apply_chat_template(
                        msgs, tokenize=False, add_generation_prompt=True
                    )
                prompts.append(txt)
                targets.append(row["target_smiles"])
                formulas.append(row["molecular_formula"])
                heavy_atoms.append(int(row["heavy_atoms"]))

            preds_per_item: list[list[str]] = []
            for start in tqdm(range(0, len(prompts), batch_size), desc=f"Eval {run_key}"):
                batch_prompts = prompts[start : start + batch_size]
                inputs = text_tok(
                    text=batch_prompts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=max_seq_length - max_new_tokens,
                ).to(model.device)
                prompt_len = inputs["input_ids"].shape[1]

                gen_kwargs: dict[str, Any] = {
                    "max_new_tokens": max_new_tokens,
                    "num_return_sequences": num_return_sequences,
                    "pad_token_id": text_tok.pad_token_id,
                }
                if do_sample:
                    gen_kwargs.update(do_sample=True, temperature=temperature, top_p=0.95)
                else:
                    gen_kwargs.update(do_sample=False, num_beams=max(num_beams, num_return_sequences))

                with torch.no_grad():
                    out = model.generate(**inputs, **gen_kwargs)

                decoded = text_tok.batch_decode(out[:, prompt_len:], skip_special_tokens=True)
                for i in range(len(batch_prompts)):
                    preds_per_item.append(
                        decoded[i * num_return_sequences : (i + 1) * num_return_sequences]
                    )

            metrics = evaluate_predictions(
                preds_per_item,
                targets,
                formulas,
                heavy_atoms,
                filter_by_formula=inc_formula,
            )
            all_results[run_key] = metrics

            # Save first 30 examples for qualitative error analysis
            output_dir.mkdir(parents=True, exist_ok=True)
            samples = []
            for idx in range(min(30, len(targets))):
                reranked = rerank_candidates(
                    preds_per_item[idx], expected_formula=formulas[idx] if inc_formula else None
                )
                top1 = reranked[0] if reranked else ""
                samples.append(
                    {
                        "target_smiles": targets[idx],
                        "formula": formulas[idx],
                        "heavy_atoms": heavy_atoms[idx],
                        "raw_preds": preds_per_item[idx],
                        "reranked_top1": top1,
                        "exact_match": top1 == targets[idx],
                        "tanimoto": round(morgan_tanimoto(top1, targets[idx]), 4) if top1 else 0.0,
                    }
                )
            (output_dir / f"samples_{run_key}.json").write_text(
                json.dumps(samples, indent=2, ensure_ascii=False)
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "eval_metrics.json").write_text(json.dumps(all_results, indent=2))
    md = format_markdown_report(all_results)
    (output_dir / "eval_report.md").write_text(md)
    print("\n" + md)
    return all_results


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate ChemQwen checkpoints")
    parser.add_argument("--model", type=str, required=True, help="HF model or LoRA checkpoint path")
    parser.add_argument("--dataset", type=str, required=True, help="HF dataset repo or local dir")
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["data/test_random.parquet", "data/test_scaffold.parquet"],
    )
    parser.add_argument(
        "--ablations",
        nargs="+",
        default=["all5_with_formula", "all5_no_formula", "h_c_nmr_with_formula"],
        choices=sorted(EVAL_ABLATION_CONFIGS.keys()),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/eval"))
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--do-sample", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-examples", type=int, default=None)
    parser.add_argument("--max-seq-length", type=int, default=2560)
    args = parser.parse_args()

    run_eval_on_gpu(
        model_path=args.model,
        dataset_repo_or_dir=args.dataset,
        split_files=args.splits,
        ablations=args.ablations,
        output_dir=args.output_dir,
        num_return_sequences=args.top_k,
        num_beams=args.top_k,
        do_sample=args.do_sample,
        temperature=args.temperature,
        batch_size=args.batch_size,
        max_examples=args.max_examples,
        max_seq_length=args.max_seq_length,
    )


if __name__ == "__main__":
    main()
