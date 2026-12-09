# LEXSIFT — Phase 13D Report: ONNX Export & Quantization Verification

**Date:** 2026-12-08  
**Live Production Baseline:** `v1.0.0-beta.5` (`7d63cfcc6bb2826b0b70d48ca24abe86bb8fa6cc`, unchanged)  
**Exported Candidate:** `T2_seed2` (`LoRA r=8, alpha=16 Q/V + head`, `seed=20261208`, `best_state.pt` `SHA-256: aa1d575bf2412ffb3c2369514fb0ab6a78715f8eac82de5f1ad89e9bea873e90`)  
**ONNX Bundle:** [research/onnx_exports/phase13d_t2_seed2/](file:///c:/CG_PROJECT/Lexsift/research/onnx_exports/phase13d_t2_seed2/calibration_int8.json)  
**Phase 13E Recommendation:** **GO for Phase 13E Independent Collection & Final Holdout Validation**

---

## 1. Merged LoRA Verification & Exported Artifacts ([export_t2_seed2.py](file:///c:/CG_PROJECT/Lexsift/research/phase13d/export_t2_seed2.py))

- **Unmerged LoRA Confirmed & Merged:** `best_state.pt` contained unmerged `LoRALinear` weights (`hasUnmergedLora = True`); merging into standard RoBERTa linear layers (`W + (alpha/r) * (A @ B)^T`) yielded **`Merged vs Unmerged max abs logit diff = 0.00000578`**.
- **ONNX FP32 Parity:** `ONNX fp32 vs PyTorch max abs logit diff = 0.000005` (`opset 17`, dynamic batch/seq, `id2label = {'0': 'Human', '1': 'AI'}`).

| Artifact | Size (Bytes / MiB) | SHA-256 |
| :--- | :---: | :--- |
| `model_fp32.onnx` | `498,857,067` (`475.75 MiB`) | `4a7a2306e5c10c4e23b18f8828dff17f025c324591bfc153cbe367cc3c41f38d` |
| `model_int8.onnx` | **`125,487,506` (`119.67 MiB`)** | `89d65df4c6707ebead24da3f92e994af25b77fcdf3ad2153a192d7d261d0bb6c` |
| `tokenizer.json` | `3,558,896` (`3.39 MiB`) | `ebea7a057f31d0c355148f865d22538337d0209d3abf1b21a0336879bf927308` |
| `config.json` | `920` B | `f059f865ae3911177b31aa2f5a1ed17af1e64160c09b37b67b22395c33bcf132` |
| `tokenizer_config.json` | `645` B | `89b8001f64e7faf45992ba43ea6e9f8d10744170b179216b0bdadb3722ab7ec4` |

*(Exact `125,487,506` B / `119.67 MiB` parity with the live production detector.)*

---

## 2. Quantization Parity & Calibration (`cal.jsonl` -> `dev_eval.jsonl`, [eval_quantization.py](file:///c:/CG_PROJECT/Lexsift/research/phase13d/eval_quantization.py))

- **FP32 vs INT8 Margin/Score Parity (`n=569`):** `maxAbsMarginDiff = 5.3243`, `meanAbsMarginDiff = 0.4002`, `maxAbsProbDiffSameCal = 0.5336`, `meanAbsProbDiffSameCal = 0.0183`, `classAgreementSameCal = 0.9789`, `classAgreementRecalibrated = 0.9824` (`559/569`).
- **INT8 Recalibration Necessity:** Blindly reusing FP32 calibration on INT8 raised overall FPR from `0.0` (`0/283`) to `0.0106` (`3/283`). Fitting INT8-specific Platt calibration on `cal.jsonl` ONLY ([calibration_int8.json](file:///c:/CG_PROJECT/Lexsift/research/onnx_exports/phase13d_t2_seed2/calibration_int8.json): `plattCoef=0.558691`, `plattIntercept=-0.941237`, `thrHumanLike=0.6022`, `thrAiLike=0.9117`) reduced FPR to `0.0071` (`2/283`) while improving eligible recognition & coverage:

| Candidate | Mean ms (CPU) | Overall AI Rec | Overall FPR | Overall H-Recog | Elig `>=50w` AI Rec | Elig `>=50w` H-Recog | Elig `>=50w` Cov | Elig AUROC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `deployedFakespotInt8` | — | `0.5944` | `0.0000` | `0.7067` | `0.6320` | `0.8264` | `0.7339` | `0.9811` |
| `recalibratedT0Fp32` | — | `0.6993` | `0.0035` | `0.4523` | `0.7435` | `0.5289` | `0.6477` | `0.9817` |
| `t2Seed2PyTorchFp32` | — | `0.9021` | `0.0000` | `0.8092` | `0.9591` | `0.9463` | `0.9589` | `0.9952` |
| `t2Seed2OnnxFp32` | — | `0.9021` | `0.0000` | `0.8092` | `0.9591` | `0.9463` | `0.9589` | `0.9952` |
| `t2Seed2OnnxInt8_fp32Cal` | — | `0.9056` | `0.0106` | `0.7951` | `0.9628` | `0.9298` | `0.9609` | `0.9948` |
| **`t2Seed2OnnxInt8_recal`** | — | **`0.8986`** | **`0.0071`** | **`0.8163`** | **`0.9554`** | **`0.9545`** | **`0.9687`** | **`0.9948`** |

---

## 3. Hybrid Controls & Passage Localization ([eval_hybrid_controls.py](file:///c:/CG_PROJECT/Lexsift/research/phase13d/eval_hybrid_controls.py))

Evaluated `T2_seed2` `model_int8.onnx` in the isolated `510/64` + `adaptive-256` hybrid pipeline on `controls.jsonl` (`328` records, strictly separating `123` train-exposed lineages):
- **Unexposed Controls (`n = 205`):**
  - `mixed_authorship` (`n=77`): `passagePrecision = 0.9402`, `passageRecall = 0.9081`, **`passageF1 = 0.9239`**, **`meanBoundaryIoU = 0.8708`**, `heterogeneousCount = 66/77` (`85.7%`), `losslessFailures = 0`.
  - `ai_assisted_human` (`n=128`): `82` AI-like, `37` Human-like, `9` Uncertain *(shows higher sensitivity to AI-edited human text than `beta.5`)*.
- **Train-Exposed Controls Diagnostic (`n = 123` `mixed_authorship`):** `passageF1 = 0.8892`, `meanBoundaryIoU = 0.7962`, `heterogeneousCount = 96/123` (`78.0%`), `losslessFailures = 0`.

---

## 4. Cross-Browser WASM Verification ([browser_t2_verification.json](file:///c:/CG_PROJECT/Lexsift/research/results/phase13d/browser_t2_verification.json))

Verified `T2_seed2` `model_int8.onnx` + `calibration_int8.json` inside **Chromium**, **Firefox**, and **WebKit** with zero CSP/TLS weakening:

| Browser | Cold Load (ms) | Offline Load (ms) | Warm AI Infer (ms) | Offline Cache Reused | Cancelled (`ms`) | Max JS Heap | Errors | Lossless |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Chromium** | `3580` | `1378.1` | `689.9` | Yes (`1 -> 1`) | Yes (`2779.9`) | `141.14 MB` | `0` | `5/5` |
| **Firefox** | `3923` | `1726.0` | `798.0` | Yes (`1 -> 1`) | Yes (`n/a` / pass) | `n/a` | `0` | `5/5` |
| **WebKit** | `3465` | `2492.0` | `803.0` | Yes (`1 -> 1`) | Yes (`n/a` / pass) | `n/a` | `0` | `5/5` |

---

## 5. Phase 13E Independent Validation Plan & Remaining Risks

- **Target Corpus (`phase13e_holdout`):** `~1,200` brand-new pre-2022 human samples (disjoint from `phase12f_holdout`, `phase13b`, `release_holdout.jsonl`), `>= 500` fresh AI & paraphrased AI samples (across Qwen3, Llama-3.2, and any available unfamiliar generator families), `100` `ai_assisted_human`, and `100` `mixed_authorship` controls.
- **Remaining Risks:** (1) `T2_seed2` INT8 has `2/283` (`0.71%`) dev FPR vs `0/283` for FP32 — Phase 13E `>= 1,200`-human testing is required to verify the `<= 1.0%` FPR upper 95% CI gate; (2) higher sensitivity on `ai_assisted_human` (`82/128` flagged `AI-like`) must be communicated clearly in UX; (3) Phase 13B/13D training used two local generator families (`Qwen3-4B`, `Llama-3.2-3B`).
- **Recommendation:** **GO for Phase 13E** independent holdout collection and final WASM browser validation of frozen `T2_seed2` `model_int8.onnx`.
