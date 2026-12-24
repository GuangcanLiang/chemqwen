# ChemQwen

Post-training **Qwen3.5-4B** (hybrid Gated DeltaNet + Attention) for chemical structure elucidation (**Multimodal Spectra → Canonical 2D SMILES**) on the NeurIPS 2024 `multimodal_spectroscopic_dataset` (~794k molecules across 1H-NMR, 13C-NMR, HSQC, IR, and MS/MS).

---

## Benchmark Results (N = 200 per split, `all5_with_formula`)

All checkpoints share the exact same BF16 LoRA (`r=32`, `alpha=64`, 64.9M trainable language-only params / 1.41%, **0 trainable vision params**), non-thinking chat template (`enable_thinking=False`), and leakage-free `test_random` + `test_scaffold` (unseen Bemis-Murcko scaffolds) evaluation sets.

| Stage | Unseen Molecules | Val Loss | `test_random` Greedy / Filt Top-1 / **Top-5** | `test_scaffold` Greedy / Filt Top-1 / **Top-5** | Raw Valid / Formula | Mean Tanimoto (Top-5 Rerank) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Base `Qwen3.5-4B` (Zero-shot) | 0 | — | `0.0%` / `0.0%` / `0.0%` | `0.0%` / `0.0%` / `0.0%` | `75.5%` / `1.5%` | `0.1254` |
| Stage 1A: `sft_50k` | 50k | `0.3150` | `12.0%` / `12.5%` / `19.0%` | `7.0%` / `10.5%` / `12.5%` | `95.0%` / `29.0%` | `0.4489` |
| Stage 1B: `sft_150k` (Warm-Start) | 150k | `~0.205` | `24.0%` / `25.0%` / `32.5%` | `19.0%` / `21.0%` / `26.5%` | `92.5%` / `49.5%` | `0.5845` |
| **Stage 1C: `sft_300k` (Refined 85% Full-5) 🏆** | **300k** | **`~0.149`** | **`33.0%` / `35.5%` / `45.0%`** | **`35.0%` / `35.5%` / `44.5%`** | `95.0%` / **`63.5%`** | **`0.6815`** |
| Stage 2: `grpo_300k` (v1, 400 steps, `β=0`) | 300k + 1.6k RL | — | `30.5%` / `31.0%` / `37.5%` | `31.0%` / `32.5%` / `41.5%` | **`97.5%`** / `63.5%` | `0.6538` |

### Heavy-Atom Complexity & Modality Ablation Breakdown (`sft_300k` vs `grpo_300k`)

- **Small molecules (`HA ≤ 15`)**: `sft_300k` reaches **`69.1%` Top-1 / `71.4%` Top-5** on `test_random` and **`75.0%` Top-1 / `83.3%` Top-5** on `test_scaffold`; `grpo_300k` further lifts Greedy exact match on `HA ≤ 15` across all 3 ablations (`all5`: `59.5% → 61.9%`, `all5_no_formula`: `52.4% → 54.8%`, `1H+13C NMR`: `42.9% → 52.4%`, **+9.5%**).
- **Medium drug-like molecules (`HA 16–25`)**: `sft_300k` achieves **`36.7%` Top-1 / `46.8%` Top-5** (`test_random`) and **`35.6%` Top-1 / `48.5%` Top-5** (`test_scaffold`).
- **Large drug molecules (`HA > 25`)**: `sft_300k` climbs from `0.0%` (50k) → `16.5%` Top-5 (150k) → **`29.1%` Top-5** (300k).
- **No-formula blind elucidation (`all5_no_formula`, Greedy)**: `sft_300k` reaches **`25.5%`** (`test_random`) and **`23.0%`** (`test_scaffold`), confirming genuine multi-modal spectral reasoning beyond formula lookup.

### Key Empirical & Engineering Findings

1. **Zero-Truncation Spectral Context (`max_seq_length=2560`)**: Qwen3.5's digit-by-digit tokenization makes full 5-modality spectral prompts 1,100–1,972 tokens long; setting `max_seq_length=1024` silently truncated >31% of prompts, whereas `2560` eliminated truncation completely.
2. **BF16 LoRA for Qwen3.5 Gated DeltaNet**: Dynamically attaching BF16 LoRA (`load_in_4bit=False`) across all 12 language-only linear projections (including DeltaNet `in_proj_*` / `out_proj`) while freezing all vision parameters (`0` trainable vision params) gave smooth, stable convergence (`grad_norm ≈ 0.9–1.1`) and strong cross-scaffold generalization (`test_scaffold` Greedy Top-1 `35.0%` surpassing `test_random` `33.0%`).
3. **Stage 2 GRPO v1 Post-Mortem (Why `sft_300k` Beat `grpo_300k` Overall)**:
   - **Proxy Reward Hacking on `Pass@8 = 0` Large Molecules**: Without filtering out all-wrong groups, GRPO reinforced wrong-but-high-Tanimoto molecules on `HA > 25`, lifting `Validity` (`95.0% → 97.5%`) and Greedy `Tanimoto` (`0.6384 → 0.6409`) while dropping `HA > 25` Exact Match (`16.5% → 10.1%`).
   - **KL-Free Sampling Entropy Collapse**: Running `beta=0.0` (needed because TRL's `disable_adapter()` reverts unmerged LoRA to the 0%-accuracy base model) shrank output diversity (`Top-5`: `45.0% → 37.5%`).
   - **v2 Fix Roadmap**: (1) Scale SFT across the remaining ~400k unseen molecules first (val loss at 300k was still dropping steeply at `0.149`); (2) for GRPO v2, `merge_and_unload()` SFT weights before attaching a fresh RL LoRA so true KL (`beta=0.02–0.04`) anchors to SFT, strictly mine `0 < Pass@8 < 1` Goldilocks prompts, and gate/remove Tanimoto on zero-exact-match groups (or introduce short chemistry CoT reasoning).

---

## Architecture & Workflow

1. **Local Workstation (EDA + Streaming Preprocessing + Unit Tests)**
   - Structured text serialization of all 5 modalities (`h_nmr_peaks`, `c_nmr_peaks`, `hsqc_nmr_peaks` with `nH`, calibrated `ir_spectra` wavenumber/intensity/FWHM width, and merged CFM-ID positive/negative MS/MS — strictly excluding `*_fragments_*` columns to prevent leakage).
   - RDKit non-isomeric canonicalization (`isomericSmiles=False`) + global deduplication by canonical SMILES and InChIKey-14 (794,386 raw rows → 772,610 unique 2D molecules, 212,267 unique Bemis-Murcko scaffolds).
   - Strict leakage-free dual test split: `test_scaffold` (5,201), `test_random` (5,000), `val` (5,000), and nested `train_50k` / `train_100k` / `train_full` (757,409).
2. **Google Colab Stage 1 — Non-Thinking BF16 LoRA SFT (`notebooks/01_colab_sft.ipynb`)**
   - Unsloth + TRL `SFTTrainer` with progressive Warm-Start, `--exclude-files` + `--train-offset` + `--full-modality-ratio`, Google Drive `--resume auto`, SwanLab tracking, and HF Hub private model push.
3. **Google Colab Stage 2 — RDKit-Verifiable GRPO (`notebooks/02_colab_grpo.ipynb`)**
   - Pass@8 curriculum mining (`mine_grpo_data.py`) + 4-component decomposed RDKit reward functions (`rewards.py`) + `GRPOTrainer` (`grpo.py`) with unwrapped pure-text tokenizer for Qwen3.5.
4. **Google Colab Phase 4 — Evaluation (`notebooks/03_colab_eval.ipynb`)**
   - Top-1/5/10 exact match, RDKit validity, formula accuracy, Morgan Tanimoto, chemistry-aware formula reranking, heavy-atom complexity buckets, and modality ablations.

## Quickstart (Local)

```bash
# 1. Sync local Python 3.12 environment
uv sync

# 2. Run linter & unit tests (18 tests)
uv run ruff check src scripts tests
uv run pytest -v tests/

# 3. Inspect raw dataset
uv run python scripts/eda_dataset.py --sample-chunks 5

# 4. Smoke-build on 3 chunks first
uv run python scripts/build_dataset.py --max-chunks 3 --output-dir data/processed_smoke

# 5. Full build across all 245 chunks (~794k molecules, ~5.5 min)
uv run python scripts/build_dataset.py --output-dir data/processed

# 6. Upload processed dataset to HF Hub
uv run python scripts/push_to_hf.py --data-dir data/processed --repo-id <YOUR_HF_USER>/chemqwen-spectra-smiles --tier full
```
