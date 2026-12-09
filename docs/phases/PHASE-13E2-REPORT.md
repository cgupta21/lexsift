# LEXSIFT — Phase 13E.2 Report: Final Independent Model Validation

**Date:** 2026-12-08  
**Live Production Baseline:** `v1.0.0-beta.5` (`7d63cfcc6bb2826b0b70d48ca24abe86bb8fa6cc`, unchanged)  
**Evaluated Candidate:** `T2_seed2 ONNX INT8` (`model_int8.onnx`, `125,487,506` B, `SHA-256: 89d65df4c6707ebead24da3f92e994af25b77fcdf3ad2153a192d7d261d0bb6c`)  
**Frozen Base Commit:** `12bca26ee58b54ee78bcce0e0ee1db59ccfe7a03` + Phase 13E.1 isolated worker ([hybridExperimentalWorker.ts](file:///c:/CG_PROJECT/Lexsift/src/experimental/hybridExperimentalWorker.ts))  
**Frozen Holdout:** `phase13e-holdout-v1.0.0` (`1,998` records, now **ARCHIVED & LOCKED** in [ARCHIVE_LOCK.json](file:///c:/CG_PROJECT/Lexsift/research/results/phase13e2/ARCHIVE_LOCK.json))  
**Final Recommendation:** **NO-GO** *(7/8 gates passed; mandatory human FPR upper 95% Wilson CI gate failed at `2.96%` vs `<= 1.0%`)*

---

## 1. Readiness Gates & Authoritative Evaluation Path

All mandatory readiness checks passed prior to holdout inference ([readiness_checks.json](file:///c:/CG_PROJECT/Lexsift/research/results/phase13e2/readiness_checks.json)):
- `npm run typecheck` (`tsc -b --noEmit`) passed with exit code `0`.
- `phase13e-holdout-v1.0.0` (`1,998` records) verified `0` text-hash collisions and `0` secondary lineage-key collisions against all prior datasets.
- Authoritative evaluation executed in **real headless Chromium ONNX Runtime Web WASM** ([run_paired_browser_eval.mjs](file:///c:/CG_PROJECT/Lexsift/research/phase13e2/run_paired_browser_eval.mjs)) via Cache Storage (`lexsift-model-cache-v1`) and SHA-256 verification on all `1,998` records (`+ 100` paired `original_human_text` sources), with `0` console/page errors and `0` technical failures.

---

## 2. Paired Classification Metrics (`n = 1,798` Binary: `1,200` Human, `598` AI)

All `1,798` binary records were `>= 50` words, so Overall and Eligible (`>= 50w`) denominators are identical (`1,798` total: `1,200` human, `598` AI). Abstentions are never counted as correct.

| Metric | `v1.0.0-beta.5` (Baseline) | `T2_seed2 ONNX INT8` (Candidate) | Candidate 95% Wilson CI |
| :--- | :---: | :---: | :---: |
| **AI Recall (`TP / 598`)** | `0.8194` (`490/598`) | **`0.9783`** (`585/598`) | `[0.9632, 0.9873]` |
| **Human Recognition (`TN / 1,200`)** | `0.7758` (`931/1200`) | **`0.9100`** (`1092/1200`) | `[0.8925, 0.9249]` |
| **Explicit Human FPR (`FP / 1,200`)** | **`0.0000`** (`0/1200`) | **`0.0200`** (`24/1200`) | **`[0.0135, 0.0296]`** |
| **Human False Negatives (AI -> Human-like)** | `3/598` (`0.50%`) | `3/598` (`0.50%`) | — |
| **Uncertain Rate (Human / AI)** | `0.2242` (`269`) / `0.1756` (`105`) | `0.0700` (`84`) / `0.0167` (`10`) | — |
| **Classification Coverage** | `0.7920` (`1424/1798`) | **`0.9477`** (`1704/1798`) | `[0.9364, 0.9571]` |
| **Selective Accuracy** | `0.9979` (`1421/1424`) | `0.9842` (`1677/1704`) | — |
| **Overall Correct Rate** | `0.7903` (`1421/1798`) | `0.9327` (`1677/1798`) | — |
| **AUROC / AUPRC** | `0.9959` / `0.9943` | **`0.9980`** / **`0.9968`** | — |
| **ECE / Brier Score** | `0.1094` / `0.0496` | **`0.0737`** / **`0.0438`** | — |

- **Paired Verdict Changes:** On Human (`n=1,200`): `192` `Uncertain -> Human-like`, `900` `Human-like -> Human-like`, `55` `Uncertain -> Uncertain`, `29` `Human-like -> Uncertain`, **`22` `Uncertain -> AI-like`**, **`2` `Human-like -> AI-like`**. On AI (`n=598`): `490` `AI-like -> AI-like`, `94` `Uncertain -> AI-like`, `10` `Uncertain -> Uncertain`, `2` `Human-like -> Human-like`, `1` `Uncertain -> Human-like`, `1` `Human-like -> AI-like`.

---

## 3. Independent Safety Assessment (`1,200` Human Samples)

- **Observed Human FPR:** **`24 / 1,200 = 2.00%`** (vs `0 / 1,200` for `v1.0.0-beta.5`; target required `<= 5 / 1,200` for upper 95% Wilson CI `<= 1.0%`).
- **Uncertainty:** Wilson 95% CI `[1.35%, 2.96%]`; **2,000-resample cluster-bootstrap 95% CI** grouped by `author_id` (`1,072` clusters): FPR `[1.25%, 2.85%]`, Human Recognition `[89.32%, 92.64%]`.
- **False Positives by Source, Style & Length:** Distributed across **13 distinct sources** (`stackexchange_academia_pre2022: 4`, `liamdugan/raid:train:news: 3`, `stackexchange_boardgames_pre2022: 3`, `stackexchange_bicycles: 2`, `writers: 2`, `english: 2`, `softwareengineering: 2`, `raid:abstracts: 1`, `workplace: 1`, `cooking: 1`, `photography: 1`, `philosophy: 1`, `history: 1`), **7 writing styles** (`academic: 6`, `technical: 5`, `professional: 4`, `informal: 4`, `creative: 2`, `conversational: 2`, `opinion: 1`), and **all length buckets** (`300-799w: 9`, `150-299w: 6`, `50-99w: 5`, `100-149w: 4`).
- **Root Cause:** Although `T2_seed2` achieved higher ranking separation (`AUROC = 0.9980` vs `0.9959`), its tighter abstention band (`thrAiLike = 0.9117` vs `0.9769` in `beta.5`) pushed `24` human samples across the explicit `AI-like` boundary.

---

## 4. Generator, Length & Writing-Style Subgroups

- **Strong Generalization Beyond Training Generators:** Gains were **not** limited to `Qwen3` (`0.6020 -> 0.9796`) and `Llama-3.2` (`0.9800 -> 1.0000`). Unfamiliar `liamdugan/raid` generator families improved dramatically: `gpt4` (`0.9167 -> 1.0000`, `n=120`), `chatgpt` (`0.8200 -> 0.9800`, `n=100`), `gpt3` (`0.4444 -> 0.8889`, `n=45`), `mistral-chat` (`0.9067 -> 1.0000`, `n=75`), `cohere-chat` (`0.7667 -> 0.8667`, `n=30`), `mpt-chat` (`1.0000 -> 1.0000`, `n=30`).
- **Raw vs Paraphrased AI:** `raw_ai` (`n=428`): `0.8528 -> 0.9743` (`[0.9546, 0.9856]`); `paraphrased_ai` (`n=170`): `0.7353 -> 0.9882` (`[0.9581, 0.9968]`).
- **Length Buckets (`Candidate AI Recall / Human Recog / Human FPR`):** `50-99w` (`n=302`): `0.9419 / 0.8538 / 0.0385`; `100-149w` (`n=417`): `0.9966 / 0.8968 / 0.0317`; `150-299w` (`n=613`): `0.9881 / 0.9452 / 0.0113`; `300-799w` (`n=466`): `0.9804 / 0.8867 / 0.0217`. *(No `800+w` binary records in holdout.)*
- **Writing Styles (`Candidate AI Recall / Human Recog / Human FPR`):** `academic` (`n=709`): `0.9741 / 0.9333 / 0.0211`; `professional` (`n=249`): `1.0000 / 0.8978 / 0.0178`; `technical` (`n=239`): `1.0000 / 0.9070 / 0.0233`; `creative` (`n=234`): `1.0000 / 0.9143 / 0.0095`; `informal` (`n=171`): `0.9615 / 0.8966 / 0.0276`; `conversational` (`n=86`): `1.0000 / 0.8833 / 0.0333`; `opinion` (`n=84`): `1.0000 / 0.9000 / 0.0167`; `personal` (`n=26` AI-only): `0.9615` AI recall.

---

## 5. Mixed-Authorship Localization (`n = 100` Isolated Controls)

- **Passage Precision / Recall / F1:** `0.7270` / `0.9172` / **`0.8111`** (`>= 0.80` PASS)
- **Mean Boundary IoU:** **`0.6628`** (`>= 0.60` PASS)
- **False-Human-Highlight Rate:** `0.6299` (`62.99%` of human characters overlapped by `AI-like` passage windows)
- **Heterogeneous Detection & Doc Verdicts:** `13/100` flagged heterogeneous (`AI-like: 74`, `Uncertain: 18`, `Human-like: 8`)
- **Reconstruction Integrity:** `0` lossless failures, `0` invalid or overlapping source offsets.

---

## 6. AI-Assisted Human Writing (`n = 100`, 20 per Edit Level)

Kept strictly separate from binary metrics; compared against paired `original_human_text` verdicts:
- **Minor editing did NOT significantly trigger false AI verdicts:**
  - `spelling_correction` (`20`): `Human-like: 16`, `Uncertain: 4`, **`AI-like: 0`** (`0` shifts to `AI-like` from original)
  - `light_proofreading` (`20`): `Human-like: 14`, `Uncertain: 5`, **`AI-like: 1`** (`0` shifts to `AI-like` from original `AI-like: 1`)
  - `grammar_correction` (`20`): `Human-like: 11`, `Uncertain: 6`, **`AI-like: 3`** (`+1` shift from original `AI-like: 2`)
- **Heavy AI editing strongly shifted verdicts toward `AI-like`:**
  - `stylistic_editing` (`20`): **`AI-like: 16`**, `Uncertain: 3`, `Human-like: 1` (`14` shifted to `AI-like` from non-AI originals)
  - `substantial_rewriting` (`20`): **`AI-like: 17`**, `Uncertain: 3`, `Human-like: 0` (`13` shifted to `AI-like` from non-AI originals)

---

## 7. Browser Performance (`1,998` Paired Records, Chromium WASM)

- **Cold Load:** Baseline `1946.1 ms` (`init 1893 ms`) vs Candidate `1976.9 ms` (`init 1930 ms`).
- **Warm Inference Latency:** Baseline `mean 1101.89 ms` (`median 732.3 ms`, `p95 3290.9 ms`, `max 15842.0 ms`) vs Candidate `mean 1712.80 ms` (`median 1123.2 ms`, `p95 5124.8 ms`, `max 24567.8 ms`).
- **Window Reuse & Memory:** `2,311` document windows + `3,033` passage windows (`1,046` reused = `34.49%` reuse rate); max main-thread JS heap `12.11 MB`; `0` technical failures, `0` console/page errors.

---

## 8. Final Acceptance-Gate Matrix & Recommendation

| Gate | Target | Observed | Result |
| :--- | :---: | :---: | :---: |
| Eligible AI Recall | `>= 80.0%` | `97.83%` | **PASS** |
| Eligible Human Recognition | `>= 90.0%` | `91.00%` | **PASS** |
| Eligible Classification Coverage | `>= 85.0%` | `94.77%` | **PASS** |
| **Human FPR Upper 95% Wilson CI** | **`<= 1.00%`** | **`2.96%` (`24/1,200`)** | **FAIL** |
| Passage F1 | `>= 80.0%` | `81.11%` | **PASS** |
| Boundary IoU | `>= 60.0%` | `66.28%` | **PASS** |
| Source Reconstruction Corruption | `== 0` | `0` | **PASS** |
| Browser Technical Failures | `== 0` | `0` | **PASS** |

**Recommendation: `NO-GO`** — Retain `v1.0.0-beta.5` in production. Per Phase 13E.2 protocol, `phase13e-holdout-v1.0.0` is now **archived and locked** ([ARCHIVE_LOCK.json](file:///c:/CG_PROJECT/Lexsift/research/results/phase13e2/ARCHIVE_LOCK.json)) and must never be reused for training, calibration, threshold tuning, or candidate selection. Stopping for owner review.
