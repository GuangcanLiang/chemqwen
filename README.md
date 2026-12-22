# ChemQwen

Post-training **Qwen3.5-4B** for chemical structure elucidation (**Spectra → Canonical SMILES**) on the NeurIPS 2024 `multimodal_spectroscopic_dataset` (~794k molecules, 1H-NMR, 13C-NMR, HSQC, IR, MS/MS).

## Architecture & Workflow

1. **Local Workstation (EDA + Preprocessing + Unit Tests)**
   - Structured text serialization of all 5 modalities (`h_nmr_peaks`, `c_nmr_peaks`, `hsqc_nmr_peaks` with `nH`, `ir_spectra` peak wavenumber + intensity + FWHM width, and CFM-ID positive/negative MS/MS — strictly excluding `*_fragments_*` columns to prevent leakage).
   - RDKit canonicalization without stereochemistry (`isomericSmiles=False`) + global deduplication by canonical SMILES and InChIKey-14.
   - Strict leakage-free dual test split: `test_scaffold` (~5k, unseen Bemis-Murcko scaffolds) + `test_random` (~5k) + `val` (~5k) + nested `train_50k` / `train_100k` / `train_full`.
   - Mixed training modality dropout (65% full 5 spectra + formula, 25% partial subsets + formula, 10% no formula).
2. **Google Colab Stage 1 — Non-Thinking BF16 LoRA SFT (`notebooks/01_colab_sft.ipynb`)**
   - Unsloth + TRL `SFTTrainer` with `load_in_4bit=False` (BF16 LoRA, vision layers frozen), `enable_thinking=False`, `train_on_responses_only`, Google Drive auto-resume checkpoints, and HF Hub private model push.
3. **Google Colab Stage 2 — RDKit-Verifiable GRPO (`notebooks/02_colab_grpo.ipynb`)**
   - Pass@8 curriculum mining (`0 < Pass@8 < 1`) followed by `GRPOTrainer` using composite verifiable reward: clean RDKit validity (`0.10`) + formula match (`0.20`) + Morgan Tanimoto (`0.30`) + canonical 2D exact match (`0.40`).
4. **Google Colab Phase 4 — Evaluation (`notebooks/03_colab_eval.ipynb`)**
   - Top-1/5/10 exact match, RDKit validity, formula accuracy, Morgan Tanimoto, chemistry-aware reranking, heavy-atom complexity buckets, and modality ablations on both `test_random` and `test_scaffold`.

## Quickstart (Local)

```bash
# 1. Sync local Python 3.12 environment
uv sync

# 2. Run unit tests
uv run pytest -v tests/

# 3. Inspect raw dataset
uv run python scripts/eda_dataset.py --sample-chunks 5

# 4. Smoke-build on 3 chunks first
uv run python scripts/build_dataset.py --max-chunks 3 --output-dir data/processed_smoke

# 5. Full build across all 245 chunks (~794k molecules)
uv run python scripts/build_dataset.py --output-dir data/processed

# 6. Upload processed dataset to private HF Hub repo
uv run python scripts/push_to_hf.py --data-dir data/processed --repo-id <YOUR_HF_USER>/chemqwen-spectra-smiles --tier full
```
