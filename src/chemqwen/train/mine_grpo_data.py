"""Mine medium/hard curriculum prompts for Stage 2 GRPO using Stage 1 SFT Pass@K."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from chemqwen.data.prompt_builder import build_messages
from chemqwen.train.rewards import score_single_prediction


def mine_grpo_dataset(
    *,
    model_path: str,
    dataset_repo_or_dir: str,
    train_file: str = "data/train_full.parquet",
    output_path: Path = Path("data/grpo_train.parquet"),
    sample_pool_size: int = 30000,
    target_grpo_size: int = 20000,
    num_samples_per_prompt: int = 8,
    batch_size: int = 16,
    temperature: float = 0.8,
    max_new_tokens: int = 128,
    max_seq_length: int = 2048,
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
    if data_path.exists():
        ds = load_dataset("parquet", data_files={"train": str(data_path / Path(train_file).name)})["train"]
    else:
        ds = load_dataset(dataset_repo_or_dir, data_files={"train": train_file})["train"]

    ds = ds.shuffle(seed=seed)
    pool = ds.select(range(min(sample_pool_size, len(ds))))

    goldilocks: list[dict[str, Any]] = []  # 0 < pass_rate < 1 (best GRPO signal)
    hard_nonzero: list[dict[str, Any]] = []  # pass_rate == 0, still has Tanimoto variance

    for start in tqdm(range(0, len(pool), batch_size), desc="Mining Pass@K"):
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
            elif pass_rate == 0.0 and reward_std > 0.02:
                hard_nonzero.append(record)

    # Compose ~80% goldilocks + ~20% hard prompts with non-zero reward variance
    n_hard_cap = int(target_grpo_size * 0.20)
    hard_nonzero.sort(key=lambda r: r["sft_reward_std"], reverse=True)
    selected = goldilocks[: max(0, target_grpo_size - min(n_hard_cap, len(hard_nonzero)))]
    selected.extend(hard_nonzero[: target_grpo_size - len(selected)])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(selected), output_path, compression="zstd")
    print(
        f"[Mine] Goldilocks: {len(goldilocks)}, Hard(std>0.02): {len(hard_nonzero)} -> "
        f"Saved {len(selected)} GRPO prompts to {output_path}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Mine medium/hard prompts for Stage 2 GRPO")
    parser.add_argument("--model", type=str, required=True, help="Stage 1 SFT LoRA path or HF repo")
    parser.add_argument("--dataset", type=str, required=True, help="HF dataset repo or local dir")
    parser.add_argument("--train-file", type=str, default="data/train_full.parquet")
    parser.add_argument("--output", type=Path, default=Path("data/grpo_train.parquet"))
    parser.add_argument("--pool-size", type=int, default=30000)
    parser.add_argument("--target-size", type=int, default=20000)
    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    mine_grpo_dataset(
        model_path=args.model,
        dataset_repo_or_dir=args.dataset,
        train_file=args.train_file,
        output_path=args.output,
        sample_pool_size=args.pool_size,
        target_grpo_size=args.target_size,
        num_samples_per_prompt=args.num_samples,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
