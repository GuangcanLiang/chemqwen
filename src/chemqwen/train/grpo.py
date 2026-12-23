"""Stage 2: RDKit-verifiable GRPO post-training for Qwen3.5-4B via Unsloth + TRL."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from chemqwen.data.prompt_builder import build_messages
from chemqwen.train.rewards import chemistry_grpo_reward_func
from chemqwen.train.sft import find_latest_checkpoint


def run_grpo(
    *,
    sft_model_path: str,
    grpo_parquet_or_repo: str,
    grpo_file: str = "data/train_50k.parquet",
    output_dir: str = "./checkpoints/grpo_qwen35_4b",
    max_seq_length: int = 2048,
    max_prompt_length: int = 1280,
    max_completion_length: int = 128,
    num_generations: int = 8,
    per_device_train_batch_size: int = 4,
    gradient_accumulation_steps: int = 4,
    learning_rate: float = 5e-6,
    beta: float = 0.04,
    temperature: float = 0.8,
    num_train_epochs: float = 1.0,
    max_steps: int = -1,
    save_steps: int = 200,
    logging_steps: int = 10,
    report_to: str = "wandb",
    run_name: str = "chemqwen-grpo",
    resume_from_checkpoint: str | None = None,
    push_to_hub_repo: str | None = None,
    max_prompts: int | None = None,
    seed: int = 42,
) -> None:
    # Unsloth must be imported before torch/trl/transformers for full kernel patching
    from unsloth import FastLanguageModel  # noqa: I001

    import torch
    from datasets import load_dataset
    from trl import GRPOConfig, GRPOTrainer

    print(f"[GRPO] Loading Stage 1 SFT checkpoint '{sft_model_path}' in BF16...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=sft_model_path,
        max_seq_length=max_seq_length,
        dtype=torch.bfloat16,
        load_in_4bit=False,
    )

    p = Path(grpo_parquet_or_repo)
    if p.is_file():
        ds = load_dataset("parquet", data_files={"train": str(p)})["train"]
    elif p.is_dir():
        ds = load_dataset("parquet", data_files={"train": str(p / Path(grpo_file).name)})["train"]
    else:
        ds = load_dataset(grpo_parquet_or_repo, data_files={"train": grpo_file})["train"]

    if max_prompts is not None and max_prompts > 0:
        ds = ds.select(range(min(max_prompts, len(ds))))

    def _to_grpo_prompt(row: dict[str, Any]) -> dict[str, Any]:
        msgs = build_messages(row["user_prompt"], target_smiles=None)
        try:
            prompt_text = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            prompt_text = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True
            )
        return {
            "prompt": prompt_text,
            "target_smiles": row["target_smiles"],
            "molecular_formula": row["molecular_formula"],
        }

    ds = ds.map(_to_grpo_prompt, num_proc=4, desc="Formatting GRPO prompts")

    grpo_args = GRPOConfig(
        output_dir=output_dir,
        learning_rate=learning_rate,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        beta=beta,
        num_generations=num_generations,
        max_prompt_length=max_prompt_length,
        max_completion_length=max_completion_length,
        temperature=temperature,
        per_device_train_batch_size=per_device_train_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        num_train_epochs=num_train_epochs,
        max_steps=max_steps,
        bf16=True,
        fp16=False,
        optim="adamw_8bit",
        logging_steps=logging_steps,
        save_strategy="steps",
        save_steps=save_steps,
        save_total_limit=3,
        report_to=report_to,
        run_name=run_name,
        seed=seed,
    )

    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=[chemistry_grpo_reward_func],
        args=grpo_args,
        train_dataset=ds,
    )

    resume_arg: bool | str | None = resume_from_checkpoint
    if resume_from_checkpoint == "auto":
        resume_arg = find_latest_checkpoint(output_dir)
        print(f"[Resume] Auto-detected checkpoint: {resume_arg}")

    swanlab_active = False
    if report_to == "swanlab":
        import contextlib
        import io

        import swanlab

        # Suppress SwanLab's Rich OSC-8 hyperlink banner that freezes Colab's cell renderer
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            run = swanlab.init(project="chemqwen", experiment_name=run_name)
        url = getattr(getattr(getattr(run, "public", None), "cloud", None), "experiment_url", None)
        print(f"[SwanLab] Active run '{run_name}' -> {url or 'initialized'}", flush=True)
        swanlab_active = True

    try:
        trainer.train(resume_from_checkpoint=resume_arg)
    finally:
        if swanlab_active:
            import swanlab

            swanlab.finish()

    final_dir = Path(output_dir) / "final_lora"
    final_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    print(f"[GRPO] Saved final LoRA adapter to {final_dir}")

    if push_to_hub_repo:
        print(f"[HF Hub] Pushing final GRPO LoRA adapter to private repo '{push_to_hub_repo}'...")
        model.push_to_hub(push_to_hub_repo, private=True)
        tokenizer.push_to_hub(push_to_hub_repo, private=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2 RDKit-verifiable GRPO for Qwen3.5-4B")
    parser.add_argument("--sft-model", type=str, required=True, help="Stage 1 SFT LoRA path/repo")
    parser.add_argument("--dataset", type=str, required=True, help="GRPO parquet file, dir, or HF repo")
    parser.add_argument("--grpo-file", type=str, default="data/train_50k.parquet")
    parser.add_argument("--output-dir", type=str, default="./checkpoints/grpo_qwen35_4b")
    parser.add_argument("--num-generations", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--beta", type=float, default=0.04)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--max-prompts", type=int, default=None)
    parser.add_argument("--save-steps", type=int, default=200)
    parser.add_argument("--report-to", type=str, default="wandb")
    parser.add_argument("--run-name", type=str, default="chemqwen-grpo")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--push-to-hub", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_grpo(
        sft_model_path=args.sft_model,
        grpo_parquet_or_repo=args.dataset,
        grpo_file=args.grpo_file,
        output_dir=args.output_dir,
        num_generations=args.num_generations,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        beta=args.beta,
        temperature=args.temperature,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        max_prompts=args.max_prompts,
        save_steps=args.save_steps,
        report_to=args.report_to,
        run_name=args.run_name,
        resume_from_checkpoint=args.resume,
        push_to_hub_repo=args.push_to_hub,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
