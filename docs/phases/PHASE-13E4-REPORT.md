# LEXSIFT — Phase 13E.4 Report: Independent Safety Validation

**Date:** 2026-12-08  
**Live Production Baseline:** `v1.0.0-beta.5` (`7d63cfcc6bb2826b0b70d48ca24abe86bb8fa6cc`, unchanged)  
**Evaluated Candidate:** `T2_seed2 ONNX INT8` (`model_int8.onnx`, `125,487,506` B, `SHA-256: 89d65df4c6707ebead24da3f92e994af25b77fcdf3ad2153a192d7d261d0bb6c`)  
**Frozen Thresholds:** Document `0.5000 / 0.9700`, Passage `0.5000 / 0.9500`, Platt `coef=0.558691, intercept=-0.941237`  
**Frozen Holdout:** `phase13e4-holdout-v1.0.0` (`2,000` records, now **ARCHIVED & LOCKED** in [ARCHIVE_LOCK.json](file:///c:/CG_PROJECT/Lexsift/research/results/phase13e4/ARCHIVE_LOCK.json))  
**Final Recommendation:** **NO-GO** *(5/8 gates passed; `humanFprUpper95WilsonCi = 1.42% > 1.0%`, `passageF1 = 74.29% < 80%`, `boundaryIou = 48.91% < 60%`)*

---

## 1. Frozen Candidate & Dataset Identities

- **Candidate Code Checksums:** [hybridInferenceHarness.ts](file:///c:/CG_PROJECT/Lexsift/src/experimental/hybridInferenceHarness.ts) (`db67b044...`), [hybridExperimentalWorker.ts](file:///c:/CG_PROJECT/Lexsift/src/experimental/hybridExperimentalWorker.ts) (`24690b8b...`), [hybridExperimentalEngine.ts](file:///c:/CG_PROJECT/Lexsift/src/experimental/hybridExperimentalEngine.ts) (`6575e12c...`), `tokenizer.json` (`ebea7a05...`).
- **Pre-Freeze Verification:** `npm run typecheck` (`0` errors), `vitest run src/experimental/hybridInferenceHarness.test.ts` (`5/5` passed, including separate `0.5000/0.9700` doc vs `0.5000/0.9500` passage boundary test), and cross-browser smoke test ([verify_worker_candidate.mjs](file:///c:/CG_PROJECT/Lexsift/research/phase13e1/verify_worker_candidate.mjs)) passed in **Chromium**, **Firefox**, and **WebKit** (`0` errors, offline cache reuse, `INTEGRITY_MISMATCH`, `ABORTED`).
- **Phase 13E.3 Exclusion Documentation ([dataset_quality_audit.json](file:///c:/CG_PROJECT/Lexsift/research/results/phase13e4/dataset_quality_audit.json)):** Initial `650` human and `240` AI safety-dev samples were partitioned purely by slice index (`600` human + `200` AI for binary eval; `40` human + `40` AI routed to `safety_dev_mixed`; `10` human unused; zero detector-score filtering).
- **Phase 13E.4 Holdout (`2,000` records, [manifest.json](file:///c:/CG_PROJECT/Lexsift/research/datasets/phase13e4_holdout/manifest.json)):** `1,200` human (`750` pre-2022 StackExchange across 12 new sites + `350` `liamdugan/raid` human + `100` `knkarthick/dialogsum` scripted dialogues), `600` AI (`400` unfamiliar RAID generators + `200` local `Qwen3-4B`/`Llama-3.2-3B` with new prompts), `100` `ai_assisted_human` (`20` per edit level), `100` `mixed_authorship`. **Isolation verified across `33` prior files:** `0` exact collisions, `0` 5-gram near-duplicates, `0` docId collisions, `0` RAID prompt collisions, `1,036` unique human authors (`0.8633` diversity).

---

## 2. Paired Chromium WASM Classification Metrics (`n = 1,800` Binary: `1,200` Human, `600` AI)

All `1,800` binary records had `word_count >= 50` (Overall == Eligible).

| Metric | `v1.0.0-beta.5` (Baseline) | `T2_seed2` Safety-Recovered | Candidate 95% Wilson CI |
| :--- | :---: | :---: | :---: |
| **AI Recall (`TP / 600`)** | `0.8233` (`494/600`) | **`0.9683`** (`581/600`) | `[0.9511, 0.9796]` |
| **Human Recognition (`TN / 1,200`)** | `0.7442` (`893/1200`) | **`0.9225`** (`1107/1200`) | `[0.9060, 0.9363]` |
| **Explicit Human FPR (`FP / 1,200`)** | `0.0067` (`8/1200`) | `0.0075` (`9/1200`) | **`[0.0040, 0.0142]`** |
| **AI -> Human-like FN** | `4/600` (`0.67%`) | `1/600` (`0.17%`) | — |
| **Uncertain Rate (Human / AI)** | `0.2492` (`299`) / `0.1700` (`102`) | `0.0700` (`84`) / `0.0300` (`18`) | — |
| **Classification Coverage** | `0.7772` (`1399/1800`) | **`0.9433`** (`1698/1800`) | `[0.9317, 0.9531]` |
| **Selective Accuracy / Overall Correct** | `0.9914` / `0.7706` | **`0.9941`** / **`0.9378`** | — |
| **AUROC / AUPRC** | `0.9900` / `0.9838` | **`0.9991`** / **`0.9983`** | — |
| **ECE / Brier Score** | `0.1246` / `0.0762` | **`0.0652`** / **`0.0382`** | — |

- **Generator Recall (`Baseline -> Candidate`):** `gpt4` (`0.8750 -> 0.9917`), `chatgpt` (`0.9000 -> 0.9900`), `gpt3` (`0.8889 -> 0.9556`), `mistral-chat` (`0.8667 -> 0.9467`), `cohere-chat` (`0.9667 -> 1.0000`), `mpt-chat` (`1.0000 -> 1.0000`), `qwen3_4b` (`0.4100 -> 0.9000`), `llama32_3b` (`0.9400 -> 0.9900`); `raw_ai` (`0.8767 -> 0.9744`), `paraphrased_ai` (`0.6882 -> 0.9529`).

---

## 3. Independent Safety & Scripted-Dialogue Discovery

- **Overall Human FPR:** `9 / 1,200 = 0.75%` (Wilson 95% CI `[0.40%, 1.42%]`; `author_id` cluster-bootstrap `[0.25%, 1.32%]` across `1,036` clusters).
- **Scripted Dialogues Drive Majority of FPs:**
  - **`scripted_dialogue` (`knkarthick/dialogsum`, `n=100`):** Candidate **`5/100` (`5.00%` FPR)**, `74.0%` human recognition; Baseline **`8/100` (`8.00%` FPR)** (all 8 baseline FPs came from scripted dialogues!).
  - **Non-scripted human (`n=1,100`):** Candidate **`4/1,100` (`0.36%` FPR)**, `93.91%` human recognition (`stackexchange_rpg: 3`, `stackexchange_chess: 1`).

---

## 4. Passage Safety (`100` Mixed-Authorship + `1,200` Pure-Human Docs)

| Metric | `v1.0.0-beta.5` (Baseline) | `T2_seed2` (`0.5000 / 0.9500`) |
| :--- | :---: | :---: |
| **Passage Precision / Recall / F1** | `0.7910` / `0.4277` / `0.5552` | `0.7500` / `0.7360` / **`0.7429`** *(FAIL `< 0.80`)* |
| **Mean Boundary IoU** | `0.2405` | **`0.4891`** *(FAIL `< 0.60`)* |
| **Mixed Char-Level False Highlight** | `0.2123` (`6,686 / 31,487`) | `0.4613` (`14,524 / 31,487`) |
| **Pure-Human Docs Highlighted (`n=1,200`)** | `0.0067` (`8/1200`, `[0.0034, 0.0131]`) | `0.0225` (`27/1200`, `[0.0155, 0.0325]`) |
| **Lossless / Offset Corruption** | `0` / `0` | **`0` / `0`** |

---

## 5. AI-Assisted Human Writing (`n = 100`) & Browser Performance (`n = 2,000`)

- **AI-Assisted Diagnostics:** Minor editing (`spelling_correction: 0/20`, `grammar_correction: 0/20`, `light_proofreading: 0/20` `AI-like`; `0` shifts from original human sources) produced **zero** false `AI-like` verdicts! Heavy editing (`stylistic_editing: 9/20`, `substantial_rewriting: 15/20` `AI-like`) shifted verdicts as expected.
- **Browser Performance (Chromium WASM, `0` console/page errors, `0` technical failures):** Cold load `1957.4 ms` (baseline) vs `1441.8 ms` (candidate); warm latency `mean 1246.65 ms` / `p95 3177.5 ms` (baseline) vs `mean 2029.31 ms` / `p95 5462.1 ms` (candidate); `21.91%` passage window reuse (`736 / 3,359`); max main-thread heap `10.68 MB`.

---

## 6. Acceptance-Gate Matrix & Recommendation

| Gate | Target | Observed | Result |
| :--- | :---: | :---: | :---: |
| Eligible AI Recall | `>= 80.0%` | `96.83%` | **PASS** |
| Eligible Human Recognition | `>= 90.0%` | `92.25%` | **PASS** |
| Eligible Classification Coverage | `>= 85.0%` | `94.33%` | **PASS** |
| **Human FPR Upper 95% Wilson CI** | **`<= 1.00%`** | **`1.42%` (`9/1,200`)** | **FAIL** |
| **Passage F1** | **`>= 80.0%`** | **`74.29%`** | **FAIL** |
| **Boundary IoU** | **`>= 60.0%`** | **`48.91%`** | **FAIL** |
| Source Reconstruction & Technical Failures | `== 0` | `0` | **PASS** |

**Recommendation: `NO-GO`** — Retain `v1.0.0-beta.5` in production. Next improvement path requires **targeted training-data inclusion of scripted dialogues** (which caused `5/9` candidate FPs and `8/8` baseline FPs) and **paragraph-level / finer passage boundary modeling** rather than further threshold tuning. Stopping for owner review.
