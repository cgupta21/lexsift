# LEXSIFT — Phase 13A Report: Detection Model Improvement Feasibility

**Date:** 2026-12-07  
**Live Production Baseline:** `v1.0.0-beta.5` (`7d63cfcc6bb2826b0b70d48ca24abe86bb8fa6cc`, unchanged)  
**Experimental Hybrid Candidate:** `12bca26ee58b54ee78bcce0e0ee1db59ccfe7a03` (retained; `passageF1 = 81.60%`, `boundaryIoU = 65.93%`)  
**Archived Evaluated Holdout:** `phase12f-holdout-v1.0.0` (`n = 1,367`) locked in [ARCHIVE_LOCK.json](file:///c:/CG_PROJECT/Lexsift/research/results/phase12f2/ARCHIVE_LOCK.json) (`doNotReuseForTrainingOrCalibration: true`)  
**Controlled Training Recommendation:** **GO for Phase 13B** (conditioned on building a fresh, multi-style training corpus and a brand-new untouched `>= 1,000`-human independent holdout; **NO-GO** for repeating B2's unconstrained fine-tuning or calibration-only promotion)

---

## 1. Detection Failure & Generator-Family Gap Analysis

### 1.1 Findings from Aggregate Holdout Results (`phase12f2_report.json`)
- **Discrimination Is Already High, Margin Thresholding Is the Bottleneck:** On `phase12f-holdout-v1.0.0`, `hybrid` achieved **`AUROC = 0.9888`** all-input (`0.9931` on `>=50w`) and **`99.39%` selective accuracy**, yet missed `37.20%` of AI (`25.59%` on `>=50w`) and abstained on `24.29%` of human samples (`22.19%` on `>=50w`).
- **Primary Driver of Recall Shortfall — Generator Shift:** `llama32_3b_instruct` achieved **`81.20%`** AI recall (`[0.7590, 0.8556]`), whereas newer 2025 `qwen3_4b_instruct_2507` dropped to **`44.40%`** (`[0.3837, 0.5060]`).
- **Secondary Drivers — Safeguards & Style/Length Margin Compression (Confirmed on Separate `phase12b` Dev Data, [diagnostics.json](file:///c:/CG_PROJECT/Lexsift/research/results/phase13a/diagnostics.json)):**
  - `<50w` mandatory abstention accounted for `96 / 184` AI abstentions (`78` AI + `18` human `<50w` in Phase 12F.2) and cannot be relaxed.
  - On separate `phase12b` `selSplit` (`n=304`), `short_<100w` AI margins collapsed to `mean = +1.937` (`median = +0.644`) vs `+8.223` (`100-299w`) and `+9.128` (`300-799w`).
  - Style margin shifts on `phase12b` `selSplit`: `informal` human (`mean = +0.197`) and `professional` human (`mean = +0.136`) sit inside the uncertain band (`-0.069` median vs `-4.196` for `academic` human), while `opinion` AI (`mean = +2.801`) trails `academic` AI (`+8.580`).

---

## 2. Calibration Feasibility (Separate Development Data Only)

Evaluated on `phase12b` `calSplit=148 -> selSplit=197` (`phase12d_report.json`, zero Phase 12F holdout exposure):
- `prod_platt` (`0.5552, -0.8457`, `thrHuman=0.2907, thrAi=0.9769`): `aiRecall = 0.6283`, `humanRecog = 0.5714`, `explicitFpr = 0.0`, `ECE = 0.0813`, `Brier = 0.1184`.
- `isotonic` (`calSelected 0.40, 0.94`): cut `ECE` to `0.0531` and `Brier` to `0.1032`, lifting `humanRecog` to **`0.7381`** (`explicitFpr = 0.0`), **but dropped `aiRecall` by `11.50` pp (`0.6283 -> 0.5133`)**.
- `length_aware_platt` (`<150w` vs `>=150w`): cut `ECE` to `0.0563`, `Brier` to `0.1034`, `selAcc = 0.9800`, **but dropped `aiRecall` to `0.4602` at `prodThresholds` (and introduced `1` FP `0.0119` at `calSelected 0.40, 0.94`)**.
- **Conclusion:** **Calibration alone cannot meet all four general detection targets (`>=80%` AI recall, `>=90%` H-recog, `>=85%` coverage, `<=1%` FPR upper CI)** on modern `Qwen3`-class text; controlled representation improvement via fine-tuning is needed.

---

## 3. Previous B2 Failure Analysis ([phase07_finetune_rtx4050.py](file:///c:/CG_PROJECT/Lexsift/research/phase07_finetune_rtx4050.py))

- **Confirmed Causes:**
  1. **Unconstrained Overfitting on Small Legacy Split:** Trained `974` samples (`571` AI / `403` human) for `3` fixed epochs (`lr=2e-5`, top 4 encoder layers `~28M+` params unfrozen) without dev-loss early stopping or best-checkpoint selection (`43.12s`).
  2. **Severe Domain Collapse Already Visible in Phase 07:** On `phase07_dev_eval`, B2 reached `98.99%` on `ai_clean` but collapsed to **`35.56%` recall (`ECE=0.3595`) on `mage_ai`** and **`58.14%` specificity (`ECE=0.2657`, `FPR=2.33%`) on `mage_human`**. On unseen `phase12b` `selSplit` (`phase07_dev_train` excluded), B2 dropped to `AUROC = 0.6495` (`aiRecall = 0.2389`, `humanRecog = 0.0476`).
  3. **Quantization Was NOT the Primary Cause (Confirmed):** FP32 B2 (`AUROC = 0.6507`, `aiRecall = 0.1858`) failed identically to INT8 B2 (`AUROC = 0.6495`), though INT8/FP32 diverged up to `maxAbsProbDiff = 0.461`.
- **Hypotheses:** Unfreezing 4 full Transformer layers on `<1,000` samples overwrote generalizable RoBERTa features with `phase07_dev_train` lexical shortcuts; lack of diverse modern generators (`Qwen3`, `Llama-3.2`) and `50-149w` / `informal` / `personal` styles prevented generalization.

---

## 4. Training Dataset Design & Shortages

- **Eligible Legacy Pool:** `phase12b_corpus.jsonl` (`2,434` dev records: `1,024 raw_ai`, `1,019 human`, `151 paraphrased_ai`, `120 ai_assisted_human`, `120 mixed_authorship`), heavily skewed toward `academic` (`943`) and `conversational` (`531`), and **severely under-represented in `technical` (`38`), `creative` (`81`), `informal` (`116`), `personal` (`167`), and modern `2025+` generators (`0` `Qwen3` / `0` `Llama-3.2`)**.
- **Phase 13B Collection Plan (Strict Isolation from `phase12f_holdout` & `release_holdout.jsonl`):**
  - Generate `~1,600–2,000` fresh training/dev samples equally across `Qwen3-4B-Instruct-2507` and `Llama-3.2-3B-Instruct`, prioritizing `informal`, `conversational`, `creative`, `personal`, `technical`, `professional`, `50–149w` short inputs, and `paraphrased_ai` + `ai_assisted_human` + `mixed_authorship` controls, paired with matched verified pre-2022 human texts.
  - Group strictly by `author_id`, `source_doc_id`, `prompt_family`, and `lineage_group` across `train / cal / dev_eval`.
  - **Limitation:** Training with only two local `3B–4B` `Q4_K_M` generator families risks overfitting to Qwen3/Llama-3.2 artifacts unless regularized and evaluated against unseen generator families if later acquired.

---

## 5. RTX 4050 Fine-Tuning Feasibility & Hybrid Engine Preservation

- **Local Checkpoint Verified:** `fakespot-ai/roberta-base-ai-text-detection-v1` (`f9cdb14d1f8b105f597d80fa7b56f20c6ea0e9db`) is cached locally (`model.safetensors = 475.51 MB`, `tokenizer.json = 3.39 MB`; `124,647,170` total params, `592,130` classifier-head params, `14,767,874` top-2-layers + head params).
- **Recommended Strategy (Fits `6 GB` VRAM Comfortably):**
  - **LoRA (`r=8, alpha=16` on `query,value` + classifier head, `~1.0–1.5M` trainable params)** OR **top-1/top-2 layer + head fine-tuning (`14.77M` params)** with **FP16/BF16 AMP**, `batch_size=8` + `grad_accum=4` (effective batch `32`), `lr=1e-4` (LoRA) / `5e-6` (top-2), cosine decay with `10%` warmup, **label smoothing (`0.05`)**, and **early stopping on dev `AUROC` + `FPR <= 0.5%`**!
  - **Estimated Resources:** `~2.4–3.2 GB` peak VRAM (`< 6 GB` limit), `~1.0 GB` disk for checkpoints + ONNX FP32/INT8 exports, `~15–25 min` training time for `~2,500` samples on RTX 4050.
  - **Quantization Gate:** Mandatory FP32 vs dynamic INT8 parity check (`maxAbsProbDiff` + `AUROC` delta) before any candidate selection.
- **Hybrid Engine Preservation:** Retain `hybrid_510_adap256_lex013` (`12bca26ee58b54ee78bcce0e0ee1db59ccfe7a03`) unchanged on `beta.5` safeguards; future browser latency (`1956.84 ms` mean vs `1113.43 ms` fixed) can be reduced via WebGPU execution where supported or batched WASM window inference without weakening heterogeneity or `<50w` abstention.

---

## 6. Future Independent Validation & Prospective Sample-Size Plan

- **Prospective Human Sample Size for `FPR 95% CI Upper Bound <= 1.0%`:**
  - `0` FPs -> min `379` | `1` FP -> min `560` | `2` FPs -> min `722` | `3` FPs -> min `874` | `4` FPs -> min `1,019` | `5` FPs -> min `1,161`.
  - Given observed `0.45%` baseline FPR (`3/667`), target **`n >= 1,000–1,200` brand-new untouched pre-2022 human samples** (strictly disjoint from `phase12f_holdout` and `phase13_train`) alongside `~600` AI and `~300` derivative/mixed controls.

---

## 7. GO / NO-GO Recommendation

**GO for Phase 13B (Controlled Training & New Dataset Preparation)** using LoRA/top-2 fine-tuning with strict leakage isolation, early stopping, and a brand-new `>= 1,000`-human independent holdout. Live `v1.0.0-beta.5` remains untouched.
