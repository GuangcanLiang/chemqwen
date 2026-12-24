"""Stage 1: Non-thinking BF16 LoRA SFT for Qwen3.5-4B via Unsloth + TRL."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from chemqwen.data.prompt_builder import build_messages


def _detect_language_linear_targets(model: Any) -> list[str]:
    """Find linear leaf names belonging exclusively to the language backbone.

    Covers standard attention/MLP projections plus Qwen3.5 Gated DeltaNet linear layers
    while strictly excluding vision encoder / merger / lm_head modules.
    """
    from torch import nn

    vision_keywords = ("visual", "vision", "patch_embed", "merger")
    lang_leaves: set[str] = set()
    vision_leaves: set[str] = set()

    for full_name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        leaf = full_name.split(".")[-1]
        if leaf == "lm_head":
            continue
        if any(k in full_name.lower() for k in vision_keywords):
            vision_leaves.add(leaf)
        else:
            lang_leaves.add(leaf)

    # Only include leaf names unique to language layers (avoid colliding with vision leaf names)
    safe_targets = sorted(lang_leaves - vision_leaves)
    if not safe_targets:
        safe_targets = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    return safe_targets


def _assert_vision_frozen_and_log_params(model: Any) -> None:
    """Verify zero vision encoder parameters are trainable and log LoRA breakdown."""
    total_params = 0
    trainable_params = 0
    vision_trainable: list[str] = []
    sample_trainable_modules: set[str] = set()

    for name, param in model.named_parameters():
        total_params += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()
            if any(k in name.lower() for k in ("visual", "vision", "patch_embed", "merger")):
                vision_trainable.append(name)
            parts = name.split(".")
            if len(parts) >= 2:
                sample_trainable_modules.add(parts[-2])

    pct = 100.0 * trainable_params / max(1, total_params)
    print(f"[Params] Trainable: {trainable_params:,} / {total_params:,} ({pct:.3f}%)")
    print(f"[LoRA target leaf modules]: {sorted(sample_trainable_modules)}")
    if vision_trainable:
        raise RuntimeError(
            f"Expected vision layers to stay frozen, but found trainable vision params: "
            f"{vision_trainable[:5]}"
        )
    print("[Check] Verified: 0 vision encoder parameters are trainable.")


def _apply_chat_template_non_thinking(
    tokenizer: Any,
    user_prompt: str,
    target_smiles: str,
) -> str:
    msgs = build_messages(user_prompt, target_smiles=target_smiles)
    try:
        return tokenizer.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=False,
        )


def find_latest_checkpoint(output_dir: str | Path) -> str | None:
    """Return the numerically latest checkpoint-* directory under output_dir."""
    ckpt_dirs = [p for p in Path(output_dir).glob("checkpoint-*") if p.is_dir()]
    if not ckpt_dirs:
        return None

    def _step_num(p: Path) -> int:
        suffix = p.name.rsplit("-", 1)[-1]
        return int(suffix) if suffix.isdigit() else -1

    ckpt_dirs.sort(key=_step_num)
    return str(ckpt_dirs[-1])


def filter_and_slice_train_dataset(
    train_ds: Any,
    *,
    excluded_inchikeys: set[str] | None = None,
    seed: int = 42,
    train_offset: int = 0,
    max_train_samples: int | None = None,
    full_modality_ratio: float | None = None,
) -> Any:
    """Deterministically exclude seen molecules, shuffle, and take [offset : offset + max].

    When full_modality_ratio (in (0, 1]) is provided, slices the unseen tail starting at
    train_offset (preserving zero overlap with earlier stages that consumed [0:train_offset])
    and samples max_train_samples with the requested fraction of full 5-spectra + formula rows.
    """
    from chemqwen.data.prompt_builder import ALL_MODALITIES

    ds = train_ds
    if excluded_inchikeys:
        before = len(ds)
        ds = ds.filter(
            lambda batch: [ik not in excluded_inchikeys for ik in batch["inchikey_14"]],
            batched=True,
            num_proc=4,
            desc="Excluding previously seen molecules",
        )
        print(f"[Data] Excluded {before - len(ds):,} seen molecules -> {len(ds):,} unseen remaining.")

    if max_train_samples is not None and max_train_samples > 0:
        ds = ds.shuffle(seed=seed)
        start = max(0, train_offset)
        if start >= len(ds):
            raise ValueError(f"train_offset ({start}) >= available unseen samples ({len(ds)})")

        if full_modality_ratio is not None:
            if not (0.0 < full_modality_ratio <= 1.0):
                raise ValueError(
                    f"full_modality_ratio must be in (0, 1], got {full_modality_ratio}"
                )
            pool = ds.select(range(start, len(ds)))
            full_key = ",".join(ALL_MODALITIES)
            inc_col = pool["include_formula"]
            mod_col = pool["active_modalities"]
            full_idx: list[int] = []
            partial_idx: list[int] = []
            for idx, (inc, mods) in enumerate(zip(inc_col, mod_col, strict=True)):
                if inc and mods == full_key:
                    full_idx.append(idx)
                else:
                    partial_idx.append(idx)

            want_full = min(len(full_idx), round(max_train_samples * full_modality_ratio))
            want_partial = min(len(partial_idx), max_train_samples - want_full)
            if want_full + want_partial < max_train_samples:
                # Top up from whichever bucket still has remaining rows
                extra_full = min(len(full_idx) - want_full, max_train_samples - want_full - want_partial)
                want_full += extra_full
                extra_partial = min(
                    len(partial_idx) - want_partial, max_train_samples - want_full - want_partial
                )
                want_partial += extra_partial

            selected_idx = full_idx[:want_full] + partial_idx[:want_partial]
            ds = pool.select(selected_idx).shuffle(seed=seed + 7)
            actual_ratio = want_full / max(1, len(ds))
            print(
                f"[Data] Refined unseen slice from [{start:,}:end]: selected {len(ds):,} molecules "
                f"({want_full:,} full-5+formula [{actual_ratio:.1%}] + "
                f"{want_partial:,} partial-modality, seed={seed})."
            )
        else:
            end = min(len(ds), start + max_train_samples)
            ds = ds.select(range(start, end))
            print(
                f"[Data] Selected {len(ds):,} unseen molecules "
                f"(slice [{start:,}:{end:,}], seed={seed})."
            )
    return ds


def run_sft(
    *,
    dataset_repo_or_dir: str,
    train_file: str = "data/train_50k.parquet",
    val_file: str = "data/val.parquet",
    exclude_files: list[str] | None = None,
    max_train_samples: int | None = None,
    train_offset: int = 0,
    full_modality_ratio: float | None = None,
    model_name: str = "unsloth/Qwen3.5-4B",
    output_dir: str = "./checkpoints/sft_qwen35_4b",
    max_seq_length: int = 2048,
    lora_r: int = 32,
    lora_alpha: int = 64,
    num_train_epochs: float = 1.0,
    max_steps: int = -1,
    per_device_train_batch_size: int = 4,
    gradient_accumulation_steps: int = 16,
    learning_rate: float = 2e-4,
    warmup_ratio: float = 0.03,
    save_steps: int = 200,
    eval_steps: int = 200,
    max_eval_samples: int = 1000,
    logging_steps: int = 10,
    report_to: str = "swanlab",
    run_name: str = "chemqwen-sft",
    resume_from_checkpoint: str | None = None,
    push_to_hub_repo: str | None = None,
    seed: int = 42,
) -> None:
    # Unsloth must be imported before torch/trl/transformers for full kernel patching
    from unsloth import FastLanguageModel  # noqa: I001
    from unsloth.chat_templates import train_on_responses_only

    import torch
    from datasets import load_dataset
    from trl import SFTConfig, SFTTrainer

    print(f"[SFT] Loading {model_name} in BF16 (load_in_4bit=False)...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=max_seq_length,
        dtype=torch.bfloat16,
        load_in_4bit=False,
    )

    import inspect

    if getattr(model, "peft_config", None):
        print(
            f"[LoRA] Detected existing LoRA adapter in '{model_name}'; "
            "continuing training in-place (Warm-Start)."
        )
        ft_sig = inspect.signature(FastLanguageModel.for_training)
        if "use_gradient_checkpointing" in ft_sig.parameters:
            FastLanguageModel.for_training(model, use_gradient_checkpointing="unsloth")
        else:
            FastLanguageModel.for_training(model)
        for name, param in model.named_parameters():
            if "lora_" in name.lower():
                param.requires_grad = True
    else:
        target_modules = _detect_language_linear_targets(model)
        print(f"[LoRA] Auto-detected language-only target_modules: {target_modules}")

        peft_kwargs: dict[str, Any] = {
            "r": lora_r,
            "lora_alpha": lora_alpha,
            "lora_dropout": 0,
            "bias": "none",
            "target_modules": target_modules,
            "use_gradient_checkpointing": "unsloth",
            "random_state": seed,
        }
        sig = inspect.signature(FastLanguageModel.get_peft_model)
        if "finetune_vision_layers" in sig.parameters:
            peft_kwargs["finetune_vision_layers"] = False
            peft_kwargs["finetune_language_layers"] = True

        model = FastLanguageModel.get_peft_model(model, **peft_kwargs)
    _assert_vision_frozen_and_log_params(model)

    data_path = Path(dataset_repo_or_dir)

    def _load_split(split_file: str, split_name: str) -> Any:
        if data_path.exists():
            return load_dataset(
                "parquet", data_files={split_name: str(data_path / Path(split_file).name)}
            )[split_name]
        return load_dataset(
            dataset_repo_or_dir, data_files={split_name: split_file}, split=split_name
        )

    # Load train and val separately because val/test retain extra modality columns for ablation
    train_ds = _load_split(train_file, "train")
    val_ds = _load_split(val_file, "validation")

    excluded_ik14: set[str] = set()
    for ex_file in exclude_files or []:
        ex_ds = _load_split(ex_file, "exclude")
        excluded_ik14.update(ex_ds["inchikey_14"])
        print(f"[Data] Loaded {len(ex_ds):,} excluded keys from {ex_file}")

    train_ds = filter_and_slice_train_dataset(
        train_ds,
        excluded_inchikeys=excluded_ik14 or None,
        seed=seed,
        train_offset=train_offset,
        max_train_samples=max_train_samples,
        full_modality_ratio=full_modality_ratio,
    )

    def _format_batch(batch: dict[str, list[Any]]) -> dict[str, list[str]]:
        texts = [
            _apply_chat_template_non_thinking(tokenizer, up, smi)
            for up, smi in zip(batch["user_prompt"], batch["target_smiles"], strict=True)
        ]
        return {"text": texts}

    if max_eval_samples > 0 and len(val_ds) > max_eval_samples:
        val_ds = val_ds.select(range(max_eval_samples))

    train_ds = train_ds.map(
        _format_batch,
        batched=True,
        num_proc=4,
        remove_columns=train_ds.column_names,
        desc="Applying Qwen3.5 chat template (train)",
    )
    val_ds = val_ds.map(
        _format_batch,
        batched=True,
        num_proc=4,
        remove_columns=val_ds.column_names,
        desc="Applying Qwen3.5 chat template (val)",
    )

    print("[Sample 0 formatted text preview]:\n" + train_ds[0]["text"][:600] + "\n...")

    sft_args = SFTConfig(
        output_dir=output_dir,
        dataset_text_field="text",
        max_length=max_seq_length,
        packing=False,
        num_train_epochs=num_train_epochs,
        max_steps=max_steps,
        per_device_train_batch_size=per_device_train_batch_size,
        per_device_eval_batch_size=per_device_train_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=learning_rate,
        lr_scheduler_type="cosine",
        warmup_ratio=warmup_ratio,
        optim="adamw_8bit",
        bf16=True,
        fp16=False,
        logging_steps=logging_steps,
        eval_strategy="steps" if eval_steps > 0 else "no",
        eval_steps=eval_steps if eval_steps > 0 else None,
        save_strategy="steps",
        save_steps=save_steps,
        save_total_limit=3,
        load_best_model_at_end=False,
        report_to=report_to,
        run_name=run_name,
        seed=seed,
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        args=sft_args,
    )

    # Mask prompt tokens so loss is computed ONLY on assistant SMILES + EOS tokens
    trainer = train_on_responses_only(
        trainer,
        instruction_part="<|im_start|>user\n",
        response_part="<|im_start|>assistant\n",
    )

    # Sanity check: print unmasked target tokens for sample 0
    text_tok = getattr(tokenizer, "tokenizer", tokenizer)
    sample_labels = trainer.train_dataset[0]["labels"]
    unmasked_ids = [tok_id for tok_id in sample_labels if tok_id != -100]
    print(
        f"[Loss Mask Check] Unmasked target tokens ({len(unmasked_ids)}): "
        f"{text_tok.decode(unmasked_ids)!r}"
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
    print(f"[SFT] Saved final LoRA adapter to {final_dir}")

    if push_to_hub_repo:
        print(f"[HF Hub] Pushing final LoRA adapter to private repo '{push_to_hub_repo}'...")
        model.push_to_hub(push_to_hub_repo, private=True)
        tokenizer.push_to_hub(push_to_hub_repo, private=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1 BF16 LoRA SFT for Qwen3.5-4B")
    parser.add_argument("--dataset", type=str, required=True, help="HF dataset repo or local dir")
    parser.add_argument("--train-file", type=str, default="data/train_50k.parquet")
    parser.add_argument("--val-file", type=str, default="data/val.parquet")
    parser.add_argument(
        "--exclude-files",
        nargs="*",
        default=None,
        help="Optional parquet files whose inchikey_14 should be excluded (for incremental SFT)",
    )
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--train-offset", type=int, default=0)
    parser.add_argument(
        "--full-modality-ratio",
        type=float,
        default=None,
        help="Optional target ratio in (0, 1] of full 5-spectra+formula rows (e.g. 0.85 for Stage 1C)",
    )
    parser.add_argument("--model-name", type=str, default="unsloth/Qwen3.5-4B")
    parser.add_argument("--output-dir", type=str, default="./checkpoints/sft_qwen35_4b")
    parser.add_argument("--max-seq-length", type=int, default=2048)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--save-steps", type=int, default=200)
    parser.add_argument("--eval-steps", type=int, default=200)
    parser.add_argument("--max-eval-samples", type=int, default=1000)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--report-to", type=str, default="swanlab")
    parser.add_argument("--run-name", type=str, default="chemqwen-sft")
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint path or 'auto'")
    parser.add_argument("--push-to-hub", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_sft(
        dataset_repo_or_dir=args.dataset,
        train_file=args.train_file,
        val_file=args.val_file,
        exclude_files=args.exclude_files,
        max_train_samples=args.max_train_samples,
        train_offset=args.train_offset,
        full_modality_ratio=args.full_modality_ratio,
        model_name=args.model_name,
        output_dir=args.output_dir,
        max_seq_length=args.max_seq_length,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        save_steps=args.save_steps,
        eval_steps=args.eval_steps,
        max_eval_samples=args.max_eval_samples,
        logging_steps=args.logging_steps,
        report_to=args.report_to,
        run_name=args.run_name,
        resume_from_checkpoint=args.resume,
        push_to_hub_repo=args.push_to_hub,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
