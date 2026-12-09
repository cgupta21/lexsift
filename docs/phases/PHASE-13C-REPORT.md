# LEXSIFT — Phase 13C Report: Controlled Model Fine-Tuning

**Date:** 2026-12-07  
**Live Production Baseline:** `v1.0.0-beta.5` (`7d63cfcc6bb2826b0b70d48ca24abe86bb8fa6cc`, unchanged)  
**Training Corpus:** `phase13b-train-v1.0.0` (`2,264` `train_fit`, `401` `train_es`, `571` `cal.jsonl`, `569` `dev_eval.jsonl`; `0` holdout overlap)  
**Selected Candidate:** **`T2_seed2` / `T2` (`LoRA r=8, alpha=16 Q/V + head`, `887,042` trainable params)**  
**Phase 13D Recommendation:** **GO for Phase 13D ONNX Export, Quantization Parity & Untouched Holdout Validation**

---

## 1. Pre-Training Safety Gates ([safety_gates.json](file:///c:/CG_PROJECT/Lexsift/research/results/phase13c/safety_gates.json))

- **44 `"other"` Style Reconciliation:** All `44` records originate from `legacy_phase12b` (`train: 29, cal: 8, dev_eval: 7`).
- **Holdout & Control Isolation:** `holdoutHashOverlap = 0` (`phase12f_holdout` + `release_holdout.jsonl` excluded; `ARCHIVE_LOCK.json` intact); `328` non-binary `controls.jsonl` records (`123` overlapping groups with `train`) kept strictly separate from binary metrics.
- **Shortcut Audit (`train.jsonl`):** `humanMeanWords = 202.0` vs `aiMeanWords = 185.9`; `humanMultiParaRate = 0.4397` vs `aiMultiParaRate = 0.2577`.
- **Hardware:** `NVIDIA GeForce RTX 4050 Laptop GPU` (`6.0 GB` VRAM), `288.1 GB` free disk, FP16 AMP smoke-tested before each run (`<= 1.90 GB` < `4.5 GB` limit).

---

## 2. Controlled Candidate Comparison (`dev_eval.jsonl`, `n = 569` all / `511` `>= 50w`)

Conditional `T4` was **not needed / skipped** because `T2` already exceeded `0.80` dev AI recall (`0.9331`). All trained candidates started from the original Fakespot RoBERTa checkpoint (`f9cdb14d1f8b105f597d80fa7b56f20c6ea0e9db`), calibrated strictly on `cal.jsonl`:

| Candidate | Trainable Params | Peak VRAM (MB) | Runtime (s) | Overall AI Recall | Overall FPR (FP / 283) | Elig `>=50w` AI Recall | Elig `>=50w` H-Recog | Elig `>=50w` Cov | Elig AUROC | Overall ECE / Brier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `T0` (`prod_cal`) | `0` | `0.0` | `0.0` | `0.5944` | `0.0` (`0`) | `0.6320` | `0.8430` | `0.7436` | `0.9817` | `0.0310 / 0.0665` |
| `T0` (`cal_fitted`) | `0` | `0.0` | `0.0` | `0.6993` | `0.0035` (`1`) | `0.7435` | `0.5289` | `0.6477` | `0.9817` | `0.0419 / 0.0682` |
| `T1` (`head_only`) | `592,130` | `685.45` | `139.65` | `0.7378` | `0.0` (`0`) | `0.7844` | `0.8347` | `0.8160` | `0.9906` | `0.0344 / 0.0481` |
| **`T2`** (`LoRA seed1`) | `887,042` | `1979.14` | `314.90` | `0.8776` | `0.0035` (`1`) | `0.9331` | `0.8760` | `0.9159` | `0.9941` | `0.0444 / 0.0498` |
| **`T2_seed2`** (`LoRA seed2`) | `887,042` | `1982.14` | `262.34` | **`0.9021`** | **`0.0` (`0`)** | **`0.9591`** | **`0.9463`** | **`0.9589`** | **`0.9952`** | **`0.0279 / 0.0279`** |
| `T3` (`layer.11+head`) | `7,680,002` | `789.95` | `126.14` | `0.6748` | `0.0` (`0`) | `0.7175` | `0.7521` | `0.7417` | `0.9887` | `0.0429 / 0.0551` |

*(Note: `T3` degraded below `T1` and `T0` on eligible recall and is rejected as an inferior configuration.)*

---

## 3. Priority Subgroup Diagnostics (`dev_eval.jsonl`, `cal_fitted`)

| Subgroup (`n`) | `T0` AI Rec / H-Recog | `T1` AI Rec / H-Recog | `T2` AI Rec / H-Recog | `T2_seed2` AI Rec / H-Recog |
| :--- | :---: | :---: | :---: | :---: |
| `qwen3_4b_instruct_2507` (`70`) | `0.6143 / —` | `0.8714 / —` | **`1.0000 / —`** | **`1.0000 / —`** |
| `llama32_3b_instruct` (`46`) | `0.9783 / —` | `0.9783 / —` | `0.9783 / —` | **`1.0000 / —`** |
| `paraphrased_ai` (`66`) | `0.7727 / —` | `0.7879 / —` | **`0.9848 / —`** | **`0.9848 / —`** |
| `50-99w` (`104`) | `0.4833 / 0.3409` | `0.6167 / 0.7045` | `0.8667 / 0.9091` | **`0.9333 / 0.9091`** |
| `100-149w` (`120`) | `0.7361 / 0.4167` | `0.7778 / 0.7708` | `0.9444 / 0.8958` | **`0.9722 / 0.9375`** |
| `informal` (`54`) | `0.7273 / 0.3438` | `0.7727 / 0.5625` | `0.8182 / 0.8125` | **`0.9091 / 0.8125`** |
| `conversational` (`118`) | `0.8070 / 0.4754` | `0.7895 / 0.6721` | `0.8772 / 0.7049` | **`0.9123 / 0.7541`** |
| `creative` (`51`) | `0.6333 / 0.5238` | `0.7333 / 0.8571` | `1.0000 / 0.9524` | **`1.0000 / 0.9048`** |
| `personal` (`53`) | `0.3750 / 0.2889` | `0.8750 / 0.4444` | `1.0000 / 0.5111` | **`1.0000 / 0.5111`** |
| `technical` (`28`) | `0.7692 / 0.4000` | `0.7692 / 0.8667` | `1.0000 / 0.8667` | **`1.0000 / 0.8667`** |
| `professional` (`51`) | `0.5909 / 0.4828` | `0.7273 / 0.7931` | `0.9545 / 0.7586` (`1` FP) | **`0.9545 / 0.9655`** (`0` FP) |
| `academic` (`125`) | `0.8780 / 0.6279` | `0.8902 / 0.9302` | `0.9512 / 0.7907` | **`0.9634 / 1.0000`** (`0` FP) |

---

## 4. Training Curves, Calibration & Checkpoint Checksums

- **`T2` (`seed=20261207`):** Epochs 1–6 `train_loss`: `0.2233 -> 0.0457`, `es_auroc`: `0.9864 -> 0.9926`. Platt: `coef=0.386992, intercept=-1.133484, thrHuman=0.5224, thrAi=0.9507`. Checkpoint (`476.70 MB`): `e721c066b970715c24b898e5065e3b86e7e7234ea3e53e5d878c90f40418c597`.
- **`T2_seed2` (`seed=20261208`):** Epochs 1–5 (early stopped at Epoch 5, best Epoch 3 `es_auroc=0.9958`, `train_loss=0.1025 -> 0.0390`). Platt: `coef=0.614572, intercept=-0.806978, thrHuman=0.5028, thrAi=0.8967`. Checkpoint (`476.70 MB`): `aa1d575bf2412ffb3c2369514fb0ab6a78715f8eac82de5f1ad89e9bea873e90`.

---

## 5. Selected Candidate & GO / NO-GO for Phase 13D

- **Selected Candidate:** **`T2_seed2` (`LoRA r=8, alpha=16 Q/V + head`)** — clears every preregistered development criterion with **`0` false positives (`0/283`, Wilson 95% CI `[0.0, 0.0134]`)**, **`95.91%` eligible AI recall**, **`94.63%` eligible human recognition**, **`0.9952` AUROC**, **`0.0279` ECE**, **`100%` Qwen3 & Llama-3.2 recall**, and **`100%` academic human recognition**.
- **Important Caveat:** `dev_eval.jsonl` is development data (`283` human samples), not a population FPR proof.
- **Recommendation:** **GO for Phase 13D** — merge LoRA weights into base RoBERTa, export FP32 & dynamic INT8 ONNX, verify FP32-vs-INT8 & Python-vs-WASM parity, and evaluate on a **brand-new untouched `>= 1,200`-human independent holdout**.
