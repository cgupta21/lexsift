# LEXSIFT — Phase 13E.6B Report: Independent Document-Only Validation

**Date:** 2026-12-08  
**Live Production Baseline:** `v1.0.0-beta.5` (`7d63cfcc6bb2826b0b70d48ca24abe86bb8fa6cc`, unchanged)  
**Evaluated Candidate:** `T2_seed2 ONNX INT8` Document-Only (`model_int8.onnx`, `125,487,506` B, `SHA-256: 89d65df4c6707ebead24da3f92e994af25b77fcdf3ad2153a192d7d261d0bb6c`)  
**Frozen Protocol:** [validation_protocol_13e6b.json](file:///c:/CG_PROJECT/Lexsift/research/phase13e6a/validation_protocol_13e6b.json) (`SHA-256: ec5a11543a9f04effebdaed2bac1dfe3a4f0013e88d0e78c92292cae3e8c2150`)  
**Frozen Holdout:** `phase13e6b-holdout-v1.0.0` (`1,917` records, now **ARCHIVED & LOCKED** in [ARCHIVE_LOCK.json](file:///c:/CG_PROJECT/Lexsift/research/results/phase13e6b/ARCHIVE_LOCK.json))  
**Final Recommendation:** **NO-GO** *(5/6 gates passed; `humanFprUpper95WilsonCi = 1.09%` (`6/1,200`) vs `<= 1.00%` — stop further model optimization for owner review)*

---

## 1. Frozen Snapshot & Calibration Count Reconciliation

- **Candidate Checksums Confirmed:** [docOnlyExperimentalWorker.ts](file:///c:/CG_PROJECT/Lexsift/src/experimental/docOnlyExperimentalWorker.ts) (`6f249a66...`), [docOnlyExperimentalEngine.ts](file:///c:/CG_PROJECT/Lexsift/src/experimental/docOnlyExperimentalEngine.ts) (`420e6b69...`), `model_int8.onnx` (`89d65df4...`), `tokenizer.json` (`ebea7a05...`).
- **`cal.jsonl` `526` vs `571` Reconciled:** `cal.jsonl` contains **`571` overall records** (`262` human, `309` AI) and **`497` eligible `>= 50w` records** (`220` human, `277` AI; `74` records `< 50w`). The `526` figure cited in Phase 13E.3 prose was an earlier stale count; all actual Phase 13E.6A calibration sweeps ran on the full `571`-record file.

---

## 2. Independent Holdout Provenance & Audit ([dataset_quality_audit.json](file:///c:/CG_PROJECT/Lexsift/research/results/phase13e6b/dataset_quality_audit.json))

- **`1,917` total records** ([manifest.json](file:///c:/CG_PROJECT/Lexsift/research/datasets/phase13e6b_holdout/manifest.json)):
  - **`1,200` human:** `110` `scripted_dialogue` (`dialogsum` `test`/`validation`), `130` `natural_conversational`, `330` `academic`, `225` `professional`, `130` `personal`, `275` `creative`+`technical` (`966` unique human authors, `0.8050` diversity).
  - **`597` AI:** `400` unfamiliar `liamdugan/raid` generators (`gpt4: 120`, `chatgpt: 100`, `mistral-chat: 75`, `gpt3: 45`, `cohere-chat: 30`, `mpt-chat: 30`) + `197` local (`llama32_3b: 100`, `qwen3_4b: 97`, including `40` AI scripted dialogues).
  - **`100` `ai_assisted_human`** (`20` per edit level, preserving `original_human_text`) + **`20` `dialogue_stress_controls`**.
- **Isolation Verified Across `41` Prior Files:** `0` exact text collisions, `0` `docId` collisions, `0` RAID prompt collisions, `0` internal duplicates, `2` minor 5-gram shingle overlaps (`0.11%`).

---

## 3. Paired Chromium WASM Classification Metrics (`n = 1,797` Binary: `1,200` Human, `597` AI)

All `1,797` binary records had `word_count >= 50` (Overall == Eligible). Passage metrics are outside this document-only scope.

| Metric | `v1.0.0-beta.5` (Baseline) | `T2_seed2` Doc-Only Candidate | Candidate 95% Wilson CI |
| :--- | :---: | :---: | :---: |
| **AI Recall (`TP / 597`)** | `0.7923` (`473/597`) | **`0.8844`** (`528/597`) | `[0.8563, 0.9076]` |
| **Human Recognition (`TN / 1,200`)** | `0.7617` (`914/1200`) | **`0.9367`** (`1124/1200`) | `[0.9214, 0.9491]` |
| **Explicit Human FPR (`FP / 1,200`)** | **`0.0008`** (`1/1200`) | `0.0050` (`6/1200`) | **`[0.0023, 0.0109]`** |
| **AI -> Human-like FN** | `1/597` (`0.17%`) | `5/597` (`0.84%`) | — |
| **Uncertain Rate (Human / AI)** | `0.2375` (`285`) / `0.2060` (`123`) | `0.0583` (`70`) / `0.1072` (`64`) | — |
| **Classification Coverage** | `0.7730` (`1389/1797`) | **`0.9254`** (`1663/1797`) | `[0.9124, 0.9367]` |
| **Selective Accuracy / Overall Correct** | `0.9986` / `0.7718` | **`0.9934`** / **`0.9193`** | — |
| **AUROC / AUPRC** | `0.9943` / `0.9893` | **`0.9973`** / **`0.9957`** | — |
| **ECE / Brier Score** | `0.1263` / `0.0756` | **`0.0609`** / **`0.0392`** | — |

- **Grouped Safety (`966` Author Clusters):** 2,000-resample cluster-bootstrap 95% CI: FPR **`[0.17%, 0.92%]`**, Human Recognition `[92.22%, 95.10%]`.
- **6 Human False Positives Breakdown:** `liamdugan/raid:train:abstracts: 2`, `stackexchange_interpersonal: 1`, `datascience: 1`, `pm: 1`, `freelancing: 1` (`academic: 3`, `professional: 2`, `conversational: 1`; `150-299w: 4`, `50-99w: 1`, `100-149w: 1`).
- **Generators (`Baseline -> Candidate`):** `gpt4` (`0.8667 -> 0.9750`), `chatgpt` (`0.9500 -> 0.9900`), `mistral-chat` (`0.8800 -> 1.0000`), `mpt-chat` (`1.0000 -> 1.0000`), `gpt3` (`0.3556 -> 0.7333`), `cohere-chat` (`0.4667 -> 0.6667`), `qwen3_4b` (`0.5258 -> 0.7835`), `llama32_3b` (`0.9700 -> 0.7800`, lowered by 20 AI dialogues); `raw_ai` (`0.8087 -> 0.8542`), `paraphrased_ai` (`0.7468 -> 0.9684`).

---

## 4. Scripted Dialogue Safeguard, Stress Controls, AI-Assisted & Latency

- **Scripted-Dialogue Subgroup (`110` human, `40` AI):** Candidate had **`0/110` (`0.00%`) human FPs** (`73.64%` human recognition, vs `beta.5` `1/110` FP and `11.82%` human recognition); `0/40` AI recall (`40/40` abstained `Uncertain`, AUROC `0.9934`).
- **Dialogue Stress Controls (`n=20`: `Alice:/Bob:`, `Q:/A:`, `Host:/Guest:`, `Dr. Chen:/Patient:`):** **`20/20` (`100%`) triggered** the generalized safeguard with **`0/20` (`0.00%`) FPs** (`70.0%` human recognition; `beta.5` had `1/20` FP).
- **AI-Assisted Human (`n=100`):** `spelling_correction`, `grammar_correction`, and `light_proofreading` produced **`0/60` `AI-like` verdicts** (`0` shifts from originals); `stylistic_editing` (`9/20`) and `substantial_rewriting` (`19/20`) shifted verdicts to `AI-like`.
- **Browser Performance (`n=1,897`, Chromium WASM, `0` errors):** Cold load `1960.2 ms` (baseline) vs `1879.0 ms` (candidate); warm latency `mean 1565.10 ms` / `p95 3795.3 ms` (baseline) vs **`mean 1562.92 ms` / `p95 3827.6 ms`** (candidate); max main-thread heap `13.64 MB`.

---

## 5. Acceptance-Gate Matrix & Final Recommendation

| Gate | Target | Observed | Result |
| :--- | :---: | :---: | :---: |
| Eligible AI Recall | `>= 80.0%` | `88.44%` (`528/597`) | **PASS** |
| Eligible Human Recognition | `>= 90.0%` | `93.67%` (`1,124/1,200`) | **PASS** |
| Eligible Classification Coverage | `>= 85.0%` | `92.54%` (`1,663/1,797`) | **PASS** |
| **Human FPR Upper 95% Wilson CI** | **`<= 1.00%`** | **`1.09%` (`6/1,200`)** | **FAIL** |
| Mean Warm Inference Latency | `<= 2,000 ms` | `1,562.92 ms` | **PASS** |
| Browser Technical Failures | `== 0` | `0` | **PASS** |

**Recommendation: `NO-GO`** — Retain `v1.0.0-beta.5` in production. Although `T2_seed2` passed 5 of 6 gates, eliminated scripted-dialogue FPs (`0/110` + `0/20` stress), and matched `beta.5` latency (`1562.92 ms`), `6/1,200` (`0.50%`) human FPs yielded a `1.09%` upper 95% Wilson CI (`1` FP above the `<= 5/1,200` threshold). Per Phase 13E.6B protocol, `phase13e6b-holdout-v1.0.0` is **archived and locked** ([ARCHIVE_LOCK.json](file:///c:/CG_PROJECT/Lexsift/research/results/phase13e6b/ARCHIVE_LOCK.json)), and further model optimization is stopped for owner review.
