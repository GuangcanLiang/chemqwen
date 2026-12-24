"""Mine medium/hard curriculum prompts for Stage 2 GRPO using Stage 1 SFT Pass@K."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from chemqwen.data.prompt_builder import ALL_MODALITIES, build_messages
from chemqwen.train.rewards import score_single_prediction


def mine_grpo_dataset(
    *,
    model_path: str,
    dataset_repo_or_dir: str,
    train_file: str = "data/train_full.parquet",
    exclude_files: list[str] | None = None,
    pool_offset: int = 310000,
    full_modality_only: bool = True,
    output_path: Path = Path("data/grpo_train.parquet"),
    sample_pool_size: int = 16000,
    target_grpo_size: int = 6000,
    num_samples_per_prompt: int = 8,
    batch_size: int = 16,
    temperature: float = 0.8,
    max_new_tokens: int = 128,
    max_seq_length: int = 2560,
    seed: int = 42,
) -> None:
    # Unsloth must be imported before torch/trl/transformers for full kernel patching
    from unsloth import FastLanguageModel  # noqa: I001

    import pyarrow as pa
    import pyarrow.parquet as pq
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
    text_tok = getattr(tokenizer, "tokenizer", tokenizer)
    text_tok.padding_side = "left"
    if text_tok.pad_token_id is None:
        text_tok.pad_token = text_tok.eos_token

    data_path = Path(dataset_repo_or_dir)

    def _load_split(split_file: str, split_name: str) -> Any:
        if data_path.exists():
            return load_dataset(
                "parquet", data_files={split_name: str(data_path / Path(split_file).name)}
            )[split_name]
        return load_dataset(
            dataset_repo_or_dir, data_files={split_name: split_file}, split=split_name
        )

    ds = _load_split(train_file, "train")

    if exclude_files:
        excluded_ik14: set[str] = set()
        for ex_file in exclude_files:
            ex_ds = _load_split(ex_file, "exclude")
            excluded_ik14.update(ex_ds["inchikey_14"])
        before = len(ds)
        ds = ds.filter(
            lambda batch: [ik not in excluded_ik14 for ik in batch["inchikey_14"]],
            batched=True,
            num_proc=4,
            desc="Excluding seen SFT molecules",
        )
        print(f"[Mine] Excluded {before - len(ds):,} seen molecules -> {len(ds):,} remaining.")

    # Shuffle with the same seed=42 as SFT stages and slice from pool_offset (e.g. 300k+)
    # so Pass@K mining measures genuine out-of-sample difficulty on fresh molecules.
    ds = ds.shuffle(seed=seed)
    start_idx = min(max(0, pool_offset), max(0, len(ds) - 1))
    ds = ds.select(range(start_idx, len(ds)))

    if full_modality_only and "active_modalities" in ds.column_names:
        full_key = ",".join(ALL_MODALITIES)
        ds = ds.filter(
            lambda batch: [
                bool(inc and mods == full_key)
                for inc, mods in zip(batch["include_formula"], batch["active_modalities"], strict=True)
            ],
            batched=True,
            num_proc=4,
            desc="Filtering full-5+formula prompts for GRPO mining",
        )
        print(f"[Mine] Full-5+formula unseen pool available: {len(ds):,}")

    pool = ds.select(range(min(sample_pool_size, len(ds))))

    goldilocks: list[dict[str, Any]] = []  # 0 < pass_rate < 1 (best GRPO signal)
    hard_nonzero: list[dict[str, Any]] = []  # pass_rate == 0, still has Tanimoto/formula variance
    easy_count = 0
    zero_var_count = 0

    goldilocks_early_stop = int(target_grpo_size * 0.85)
    n_hard_cap = target_grpo_size - goldilocks_early_stop

    pbar = tqdm(range(0, len(pool), batch_size), desc="Mining Pass@K")
    for start in pbar:
        batch = pool[start : start + batch_size]
        prompts = []
        for up in batch["user_prompt"]:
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

        inputs = text_tok(
            text=prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_seq_length - max_new_tokens,
        ).to(model.device)
        prompt_len = inputs["input_ids"].shape[1]

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                do_sample=True,
                temperature=temperature,
                top_p=0.95,
                num_return_sequences=num_samples_per_prompt,
                max_new_tokens=max_new_tokens,
                pad_token_id=text_tok.pad_token_id,
            )

        gen_tokens = outputs[:, prompt_len:]
        decoded = text_tok.batch_decode(gen_tokens, skip_special_tokens=True)

        n_items = len(prompts)
        for i in range(n_items):
            group = decoded[i * num_samples_per_prompt : (i + 1) * num_samples_per_prompt]
            tgt_smi = batch["target_smiles"][i]
            tgt_mf = batch["molecular_formula"][i]
            scores = [
                score_single_prediction(g, tgt_smi, target_formula=tgt_mf)
                for g in group
            ]
            pass_rate = sum(s["exact_match"] for s in scores) / len(scores)
            mean_reward = sum(s["total_reward"] for s in scores) / len(scores)
            reward_std = (
                sum((s["total_reward"] - mean_reward) ** 2 for s in scores) / len(scores)
            ) ** 0.5

            record = {
                "user_prompt": batch["user_prompt"][i],
                "target_smiles": tgt_smi,
                "molecular_formula": tgt_mf,
                "heavy_atoms": batch["heavy_atoms"][i],
                "sft_pass_rate": round(pass_rate, 4),
                "sft_mean_reward": round(mean_reward, 4),
                "sft_reward_std": round(reward_std, 4),
            }
            if 0.0 < pass_rate < 1.0:
                goldilocks.append(record)
            elif pass_rate == 1.0:
                easy_count += 1
            elif reward_std > 0.03:
                hard_nonzero.append(record)
            else:
                zero_var_count += 1

        pbar.set_postfix(gold=len(goldilocks), hard=len(hard_nonzero), easy=easy_count)
        if len(goldilocks) >= goldilocks_early_stop and len(hard_nonzero) >= n_hard_cap:
            print(f"[Mine] Early stopping: collected enough goldilocks ({len(goldilocks)}) & hard ({len(hard_nonzero)}).")
            break

    # Compose ~85% goldilocks + ~15% highest-variance hard prompts
    hard_nonzero.sort(key=lambda r: r["sft_reward_std"], reverse=True)
    selected = goldilocks[: max(0, target_grpo_size - min(n_hard_cap, len(hard_nonzero)))]
    selected.extend(hard_nonzero[: target_grpo_size - len(selected)])

    if not selected:
        raise RuntimeError("No GRPO prompts collected — check model_path or pool settings.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(selected), output_path, compression="zstd")
    print(
        f"[Mine] Summary -> Goldilocks(0<Pass<1): {len(goldilocks)}, Hard(std>0.03): {len(hard_nonzero)}, "
        f"Easy(Pass=1): {easy_count}, ZeroVar: {zero_var_count} | "
        f"Saved {len(selected)} GRPO prompts to {output_path}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Mine medium/hard prompts for Stage 2 GRPO")
    parser.add_argument("--model", type=str, required=True, help="Stage 1 SFT LoRA path or HF repo")
    parser.add_argument("--dataset", type=str, required=True, help="HF dataset repo or local dir")
    parser.add_argument("--train-file", type=str, default="data/train_full.parquet")
    parser.add_argument("--exclude-files", nargs="*", default=["data/train_50k.parquet"])
    parser.add_argument(
        "--pool-offset",
        type=int,
        default=310000,
        help="Offset in shuffled unseen train_full (310000 guarantees 0% overlap with Stage 1B+1C)",
    )
    parser.add_argument(
        "--include-partial-modalities",
        action="store_true",
        help="Keep partial-modality rows instead of focusing on full-5+formula",
    )
    parser.add_argument("--output", type=Path, default=Path("data/grpo_train.parquet"))
    parser.add_argument("--pool-size", type=int, default=16000)
    parser.add_argument("--target-size", type=int, default=6000)
    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--max-seq-length", type=int, default=2560)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    mine_grpo_dataset(
        model_path=args.model,
        dataset_repo_or_dir=args.dataset,
        train_file=args.train_file,
        exclude_files=args.exclude_files,
        pool_offset=args.pool_offset,
        full_modality_only=not args.include_partial_modalities,
        output_path=args.output,
        sample_pool_size=args.pool_size,
        target_grpo_size=args.target_size,
        num_samples_per_prompt=args.num_samples,
        batch_size=args.batch_size,
        temperature=args.temperature,
        max_seq_length=args.max_seq_length,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
