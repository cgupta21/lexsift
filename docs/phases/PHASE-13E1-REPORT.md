# LEXSIFT — Phase 13E.1 Report: Independent Validation Readiness

**Date:** 2026-12-08  
**Live Production Baseline:** `v1.0.0-beta.5` (`7d63cfcc6bb2826b0b70d48ca24abe86bb8fa6cc`, unchanged)  
**Selected Candidate:** `T2_seed2` ONNX INT8 (`model_int8.onnx`, `125,487,506` B, `SHA-256: 89d65df4c6707ebead24da3f92e994af25b77fcdf3ad2153a192d7d261d0bb6c`)  
**Phase 13E.2 Recommendation:** **GO for Phase 13E.2 Final Independent Validation**

---

## 1. Phase 13D Measurement Reconciliation ([phase13d_reconciliation.json](file:///c:/CG_PROJECT/Lexsift/research/results/phase13e1/phase13d_reconciliation.json))

- **Identical Metric Denominators Confirmed:** All 6 candidates in [quantization_comparison.json](file:///c:/CG_PROJECT/Lexsift/research/results/phase13d/quantization_comparison.json) (`deployedFakespotInt8`, `recalibratedT0Fp32`, `t2Seed2PyTorchFp32`, `t2Seed2OnnxFp32`, `t2Seed2OnnxInt8_fp32Cal`, `t2Seed2OnnxInt8_recal`) were evaluated on the exact same `dev_eval.jsonl` denominators: **Overall `n = 569`** (`283` human, `286` AI) and **Eligible `>=50w` `n = 511`** (`242` human, `269` AI).
- **10 FP32 vs INT8 Verdict Disagreements (`559/569 = 98.24%` agreement):**
  - `6` occurred on human records (`3` FP32 `Uncertain` -> INT8 `Human-like`, `1` FP32 `Uncertain` -> INT8 `AI-like`, `1` FP32 `Human-like` -> INT8 `AI-like`, `1` FP32 `Uncertain` -> INT8 `Human-like`) and `4` on AI records (`2` FP32 `AI-like` -> INT8 `Uncertain`, `1` FP32 `Uncertain` -> INT8 `AI-like`, `1` FP32 `Uncertain` -> INT8 `Human-like`).
- **2 INT8 Human False Positives (`2/283 = 0.71%`):**
  - Both (`leg_96f39cb4f64a_0`, `299w`, `int8Prob=0.9266`; `leg_dcf6ca59376f_0`, `197w`, `int8Prob=0.9306`) are `legacy:mage_test:dialogsum` scripted `Person1: / Person2:` dialogues. On `leg_dcf6ca59376f_0`, dynamic INT8 quantization shifted the logit margin by `5.3243` (`fp32Prob=0.4533` -> `int8Prob=0.9306`).
- **Threshold-Adjacent Score Differences (`+-0.05` of `0.6022` / `0.9117`):** `n = 17` records; `meanAbsProbDiff = 0.087314`, `maxAbsProbDiff = 0.477305` (the `leg_dcf6ca59376f_0` outlier).
- **Full-Precision INT8 Calibration Confirmed ([calibration_int8.json](file:///c:/CG_PROJECT/Lexsift/research/onnx_exports/phase13d_t2_seed2/calibration_int8.json)):** `method: "platt"`, `plattCoef: 0.558691`, `plattIntercept: -0.941237`, `thrHumanLike: 0.6022`, `thrAiLike: 0.9117`, `minRecommendedWords: 50`.
- **Control Lineage Audit (`controls.jsonl`):**
  - All **`128/128` `ai_assisted_human`** controls have **zero** overlap with `train.jsonl` and `cal.jsonl`.
  - Of the **`77` `mixed_authorship`** controls labeled "unexposed" by primary-key matching in Phase 13D, **63 shared secondary `source_doc_id`/`author_id`/`prompt_family` or `cal.jsonl` lineage**, leaving **`14` strictly unexposed** across all provenance fields and splits. Phase 13E.1 replaces these with **`100` newly constructed, strictly isolated `mixed_authorship` controls**.

---

## 2. Experimental Application Worker & Cross-Browser Verification

Integrated `T2_seed2` ONNX INT8 and frozen calibration into an isolated experimental worker and engine preserving all production safeguards:
- **Worker:** [hybridExperimentalWorker.ts](file:///c:/CG_PROJECT/Lexsift/src/experimental/hybridExperimentalWorker.ts)
- **Engine:** [hybridExperimentalEngine.ts](file:///c:/CG_PROJECT/Lexsift/src/experimental/hybridExperimentalEngine.ts)
- **Frozen Candidate Identity:**
  - Base Hybrid Commit: `12bca26ee58b54ee78bcce0e0ee1db59ccfe7a03` + Phase 13E.1 isolated worker files
  - Model: `model_int8.onnx` (`125,487,506` B, `SHA-256: 89d65df4c6707ebead24da3f92e994af25b77fcdf3ad2153a192d7d261d0bb6c`)
  - Tokenizer: `tokenizer.json` (`3,558,896` B, `SHA-256: ebea7a057f31d0c355148f865d22538337d0209d3abf1b21a0336879bf927308`)

Verified via [verify_worker_candidate.mjs](file:///c:/CG_PROJECT/Lexsift/research/phase13e1/verify_worker_candidate.mjs) using `lexsift-model-cache-v1` Cache Storage & SHA-256 verification ([worker_browser_verification.json](file:///c:/CG_PROJECT/Lexsift/research/results/phase13e1/worker_browser_verification.json)):

| Browser | Cold Load (ms) | Offline Cache Load (ms) | Offline Reused | Integrity Reject | Cancel (`ABORTED`) | Lossless | Console Errors |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Chromium** | `1625.9` | `826.4` | Yes (`1 -> 1`) | Yes (`INTEGRITY_MISMATCH`) | Yes | `5/5` | `0` |
| **Firefox** | `2700.0` | `1150.0` | Yes (`1 -> 1`) | Yes (`INTEGRITY_MISMATCH`) | Yes | `5/5` | `0` |
| **WebKit** | `2149.0` | `1724.0` | Yes (`1 -> 1`) | Yes (`INTEGRITY_MISMATCH`) | Yes | `5/5` | `0` |

*(Chromium main-thread JS heap peak: `9.54 MB`, since ONNX Runtime WASM executes inside the Web Worker.)*

---

## 3. Independent Phase 13E Holdout Corpus ([manifest.json](file:///c:/CG_PROJECT/Lexsift/research/datasets/phase13e_holdout/manifest.json), [dataset_quality_audit.json](file:///c:/CG_PROJECT/Lexsift/research/results/phase13e1/dataset_quality_audit.json))

Frozen **`phase13e-holdout-v1.0.0`** contains **`1,998` total records** (exceeding the `>= 1,900` target; **no inference run in Phase 13E.1**; zero detector-score selection):

| Split / File | Records | Target | SHA-256 | Sources & Composition |
| :--- | :---: | :---: | :--- | :--- |
| [phase13e_human.jsonl](file:///c:/CG_PROJECT/Lexsift/research/datasets/phase13e_holdout/phase13e_human.jsonl) | **`1,200`** | `1,200` | `06f6af4b82a9bd8151c5eb04af34c82db387a17543eb5ea48c96350e754f9e43` | `750` pre-2022 StackExchange (`11` new sites, CC-BY-SA-4.0) + `450` `liamdugan/raid` human (`news`, `books`, `abstracts`, MIT) |
| [phase13e_ai.jsonl](file:///c:/CG_PROJECT/Lexsift/research/datasets/phase13e_holdout/phase13e_ai.jsonl) | **`598`** | `>= 500` | `ce0a48d03997dac2faca7d157cdb0d1e6dd528ba07a7f047b857fb06babb3b17` | `400` unfamiliar RAID generators (`gpt4:120`, `chatgpt:100`, `mistral-chat:75`, `gpt3:45`, `cohere-chat:30`, `mpt-chat:30`, raw & paraphrased) + `198` local (`qwen3_4b:98`, `llama32_3b:100`, new prompts) |
| [phase13e_ai_assisted.jsonl](file:///c:/CG_PROJECT/Lexsift/research/datasets/phase13e_holdout/phase13e_ai_assisted.jsonl) | **`100`** | `100` | `aeb0684a4bfd2e343467b78c647daaddb2316c19b6a2c7dc556813257f6b84e7` | `20` each across `grammar_correction`, `spelling_correction`, `light_proofreading`, `stylistic_editing`, `substantial_rewriting` (preserving original human text & instruction) |
| [phase13e_mixed.jsonl](file:///c:/CG_PROJECT/Lexsift/research/datasets/phase13e_holdout/phase13e_mixed.jsonl) | **`100`** | `100` | `fd496a512eb7c194dcfe3e89e01100b248aa229c9ff0019d8074ceaa68196c61` | Strictly isolated human + AI segments with exact character `passage_boundaries` |

- **Leakage & Diversity Verification:** `0` exact collisions with prior datasets (`phase12f_holdout`, `release_holdout.jsonl`, `phase13b`, `phase13c_splits`, `phase12b_corpus.jsonl`, etc.), `0` 5-gram Jaccard `>= 0.65` near-duplicates, `0` internal duplicates, `1,072` unique human authors (`0.8933` author diversity ratio).
- **Shortcut & Domain Check:** Human `meanWords = 279.2` (`hasMarkdownRate = 0.0017`), AI `meanWords = 146.8` (`hasMarkdownRate = 0.0`). Note: `liamdugan/raid` AI samples skew `academic` (`424/598`) and shorter (`mean 146.8w`), which will be explicitly stratified in Phase 13E.2 subgroup reporting.
- **AI-Assisted Product Risk:** Kept strictly separate from pure binary classification; Phase 13E.2 will diagnose `AI-like` / `Human-like` / `Uncertain` rates across all 5 edit levels without claiming AI-assistance detection.

---

## 4. Preregistered Validation Protocol ([validation_protocol_13e.json](file:///c:/CG_PROJECT/Lexsift/research/phase13e1/validation_protocol_13e.json))

- **Authoritative Path:** Actual browser WASM execution via `HybridExperimentalEngine` + `hybridExperimentalWorker.ts` (`lexsift-model-cache-v1`), paired against `v1.0.0-beta.5` on identical inputs.
- **Acceptance Gates:** Eligible AI recall `>= 80%`, Eligible human recognition `>= 90%`, Eligible coverage `>= 85%`, Passage F1 `>= 80%`, Boundary IoU `>= 60%`, Human FPR upper 95% Wilson CI `<= 1.0%` (with 2,000-resample cluster bootstrap for dependent `source_doc_id`/`author_id`/`prompt_family` groups).
- **Status:** **GO for Phase 13E.2** (ready for owner review before running final holdout inference).
