# LEXSIFT — Phase 13 Final Research Report

**Date:** 2026-12-09  
**Live Production Baseline:** `v1.0.0-beta.5` (`7d63cfcc6bb2826b0b70d48ca24abe86bb8fa6cc`, **retained**)  
**Preserved Research Candidate:** `T2_seed2` ONNX INT8 Document-Only (`model_int8.onnx`, `125,487,506` B, `SHA-256: 89d65df4c6707ebead24da3f92e994af25b77fcdf3ad2153a192d7d261d0bb6c`)  
**Phase 13 Closure Status:** **Concluded — `NO-GO` for Production Promotion** *(model optimization stopped per frozen validation protocol)*

---

## 1. Executive Summary

Phase 13 investigated controlled LoRA fine-tuning, INT8 quantization, hybrid vs document-only inference, and multi-round independent Chromium ONNX Runtime Web WASM validation to overcome the recall and coverage limitations of `v1.0.0-beta.5` (`fakespot-ai/roberta-base-ai-text-detection-v1` INT8).

While `T2_seed2` ONNX INT8 delivered major gains in AUROC (`0.9973–0.9991`), AI recall (`88.44%–97.83%`), human recognition (`91.00%–93.67%`), and classification coverage (`92.54%–94.77%`), **every independent holdout evaluation (`13E.2`, `13E.4`, `13E.6B`) failed the mandatory `<= 1.00%` upper 95% Wilson confidence bound on human false-positive rate (FPR)**. Under the preregistered stop condition, **Phase 13 research is concluded** and **`v1.0.0-beta.5` is retained in production**.

---

## 2. Training & Quantization Achievements (Phases 13A–13D)

- **Controlled LoRA Fine-Tuning ([PHASE-13C-REPORT.md](file:///c:/CG_PROJECT/Lexsift/docs/phases/PHASE-13C-REPORT.md)):** Trained `T2_seed2` (`LoRA r=8, alpha=16` on Q/V + classification head, `887,042` trainable parameters, `seed=20261208`) from the original Fakespot checkpoint on `phase13b-train-v1.0.0` (`<= 1.98 GB` peak VRAM on RTX 4050). On `dev_eval.jsonl` (`n=569`), `T2_seed2` FP32 achieved `0.9591` eligible AI recall, `0.9463` eligible human recognition, `0.9952` AUROC, and `0/283` human FPs.
- **INT8 Export & Recalibration ([PHASE-13D-REPORT.md](file:///c:/CG_PROJECT/Lexsift/docs/phases/PHASE-13D-REPORT.md)):** Merged LoRA weights (`max abs logit diff = 0.00000578`), exported ONNX FP32 (`498,857,067` B), and quantized to `125,487,506` B (`119.67 MiB`) `model_int8.onnx` (exact size parity with `beta.5`). INT8-specific Platt recalibration on `cal.jsonl` (`plattCoef=0.558691`, `plattIntercept=-0.941237`) preserved `0.9948` AUROC (`0.9554` eligible AI recall, `0.9545` eligible human recognition, `2/283` dev FPs).

---

## 3. Independent Chromium WASM Validation History (`13E.2`, `13E.4`, `13E.6B`)

All three independent holdouts were evaluated in **real headless Chromium ONNX Runtime Web WASM** using Cache Storage (`lexsift-model-cache-v1`) and SHA-256 verification, with `0` console/page errors and `0` technical failures:

| Phase / Architecture | Binary `n` (H / AI) | AI Recall | Human Recog | Coverage | AUROC | Explicit Human FPR (FP / 1,200) | Wilson 95% CI | Gate Result |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **13E.2** (`T2_seed2` Hybrid `0.6022/0.9117`) | `1,798` (`1200 / 598`) | `97.83%` | `91.00%` | `94.77%` | `0.9980` | `2.00%` (`24/1,200`) | `[1.35%, 2.96%]` | **NO-GO** (`1/8` failed) |
| **13E.4** (`T2_seed2` Hybrid `0.50/0.97`, pas `0.50/0.95`) | `1,800` (`1200 / 600`) | `96.83%` | `92.25%` | `94.33%` | `0.9991` | `0.75%` (`9/1,200`) | `[0.40%, 1.42%]` | **NO-GO** (`3/8` failed) |
| **13E.6B** (`T2_seed2` **Doc-Only** `0.6022/0.97`, dlg `0.995`) | `1,797` (`1200 / 597`) | `88.44%` | `93.67%` | `92.54%` | `0.9973` | `0.50%` (`6/1,200`) | **`[0.23%, 1.09%]`** | **NO-GO** (`1/6` failed) |
| **`v1.0.0-beta.5` (Paired on 13E.6B)** | `1,797` (`1200 / 597`) | `79.23%` | `76.17%` | `77.30%` | `0.9943` | **`0.08%` (`1/1,200`)** | **`[0.01%, 0.47%]`** | **Retained** |

*(Detailed reports: [PHASE-13E2-REPORT.md](file:///c:/CG_PROJECT/Lexsift/docs/phases/PHASE-13E2-REPORT.md), [PHASE-13E4-REPORT.md](file:///c:/CG_PROJECT/Lexsift/docs/phases/PHASE-13E4-REPORT.md), [PHASE-13E6B-REPORT.md](file:///c:/CG_PROJECT/Lexsift/docs/phases/PHASE-13E6B-REPORT.md).)*

---

## 4. Architecture & Key Technical Findings

1. **Document-Only Architecture (Option B):**
   - In Phase 13E.5 ([PHASE-13E5-REPORT.md](file:///c:/CG_PROJECT/Lexsift/docs/phases/PHASE-13E5-REPORT.md)), passage heterogeneity overrides downgraded `7` pure-human dev documents to `Uncertain` while adding `+42.5%` CPU latency (`207.61 ms` vs `145.65 ms`).
   - Separating document-only inference ([docOnlyExperimentalWorker.ts](file:///c:/CG_PROJECT/Lexsift/src/experimental/docOnlyExperimentalWorker.ts)) matched `beta.5` browser latency (`1562.92 ms` vs `1565.10 ms` mean warm across `1,897` Chromium WASM records) and passed `5/6` gates in Phase 13E.6B.
2. **Remaining False-Positive Safety Failure:**
   - Even after eliminating scripted-dialogue FPs (`0/110` + `0/20` stress), `6/1,200` non-dialogue human prose samples (`liamdugan/raid:train:abstracts: 2`, `stackexchange_interpersonal: 1`, `datascience: 1`, `pm: 1`, `freelancing: 1`) triggered `AI-like` verdicts (`0.50%` observed FPR, `1.09%` upper 95% Wilson CI — `1` FP above the `<= 5/1,200` ceiling for `<= 1.00%`).
3. **Zero Scripted-Dialogue AI Recall Limitation:**
   - Raising `thrAiLike` to `0.9950` for generalized speaker-turn dialogues (`>= 3` turns) eliminated human dialogue FPs (`0/110` and `20/20` renamed-speaker stress controls), but caused `40/40` AI-generated scripted dialogues to abstain as `Uncertain` (`0.00%` scripted-dialogue AI recall).
4. **Experimental Passage-Localization Findings:**
   - `adaptive-256` passage windowing failed in Phase 13E.4 (`Passage F1 = 74.29%`, `Boundary IoU = 48.91%`, `27/1,200` pure-human docs highlighted).
   - Phase 13E.5 diagnosed the root cause: `39/82` (`47.56%`) of `adaptive-256` windows crossed human/AI paragraph boundaries. Evaluating `T2_seed2` on **pure `\n\n` paragraph splits** yielded **`Passage F1 = 0.9625`**, **`Boundary IoU = 0.9487`** on `54` isolated mixed dev controls — preserved as research only, since synthetic `\n\n` boundaries do not solve intra-paragraph mixed authorship or PDF/DOCX paragraph fragmentation.

---

## 5. Reasons for Retaining `v1.0.0-beta.5`

1. **Demonstrated Human-Safety Margin:** Across `3,600` combined independent human samples (`13E.2` + `13E.4` + `13E.6B`), `v1.0.0-beta.5` produced `9/3,600` (`0.25%`) FPs (`0/1,200`, `8/1,200` scripted dialogues, `1/1,200`) vs `39/3,600` (`1.08%`) for `T2_seed2` variants.
2. **No Gate-Passing Replacement:** Neither hybrid nor document-only `T2_seed2` met the mandatory `<= 1.00%` upper 95% Wilson CI FPR gate on a fresh independent benchmark.
3. **Production Stability:** Live `https://lexsift.pages.dev` (`v1.0.0-beta.5`) and Hugging Face distribution (`cgupta21/lexsift-roberta-onnx-int8`) remain untouched and operational with explicit `< 50`-word / `< 300`-word / dialogue safeguards.

---

## 6. Preserved Research Candidate Identity, Archive Locks & Uncommitted Files

- **Preserved Trained Checkpoint:** `research/weights/phase13c/T2_seed2/best_state.pt` (`499,850,954` B, `SHA-256: aa1d575bf2412ffb3c2369514fb0ab6a78715f8eac82de5f1ad89e9bea873e90`)
- **Preserved ONNX & Tokenizer:**
  - `research/onnx_exports/phase13d_t2_seed2/model_int8.onnx` (`125,487,506` B, `SHA-256: 89d65df4c6707ebead24da3f92e994af25b77fcdf3ad2153a192d7d261d0bb6c`)
  - `research/onnx_exports/phase13d_t2_seed2/tokenizer.json` (`3,558,896` B, `SHA-256: ebea7a057f31d0c355148f865d22538337d0209d3abf1b21a0336879bf927308`)
  - `research/onnx_exports/phase13d_t2_seed2/calibration_int8.json` (`plattCoef=0.558691, plattIntercept=-0.941237, minRecommendedWords=50`)
- **Preserved Experimental Workers:**
  - Document-only: [docOnlyExperimentalWorker.ts](file:///c:/CG_PROJECT/Lexsift/src/experimental/docOnlyExperimentalWorker.ts) (`6f249a66...`), [docOnlyExperimentalEngine.ts](file:///c:/CG_PROJECT/Lexsift/src/experimental/docOnlyExperimentalEngine.ts) (`420e6b69...`)
  - Hybrid: [hybridExperimentalWorker.ts](file:///c:/CG_PROJECT/Lexsift/src/experimental/hybridExperimentalWorker.ts), [hybridExperimentalEngine.ts](file:///c:/CG_PROJECT/Lexsift/src/experimental/hybridExperimentalEngine.ts), [hybridInferenceHarness.ts](file:///c:/CG_PROJECT/Lexsift/src/experimental/hybridInferenceHarness.ts)
- **Verified Holdout Archive Locks (DO NOT REUSE FOR TRAINING/CALIBRATION/TUNING):**
  - [research/results/phase12f2/ARCHIVE_LOCK.json](file:///c:/CG_PROJECT/Lexsift/research/results/phase12f2/ARCHIVE_LOCK.json)
  - [research/results/phase13e2/ARCHIVE_LOCK.json](file:///c:/CG_PROJECT/Lexsift/research/results/phase13e2/ARCHIVE_LOCK.json)
  - [research/results/phase13e4/ARCHIVE_LOCK.json](file:///c:/CG_PROJECT/Lexsift/research/results/phase13e4/ARCHIVE_LOCK.json)
  - [research/results/phase13e6b/ARCHIVE_LOCK.json](file:///c:/CG_PROJECT/Lexsift/research/results/phase13e6b/ARCHIVE_LOCK.json)
- **Uncommitted Files Requiring Preservation (`git status -s`):**
  - Modified tracked files: `.gitignore`, `research/phase12f1/validation_protocol.json`, `src/experimental/hybridBrowserEntry.ts`, `src/experimental/hybridInferenceHarness.ts`, `src/experimental/hybridInferenceHarness.test.ts`
  - Untracked phase reports: `docs/phases/PHASE-12A-REPORT.md` through `PHASE-13E6B-REPORT.md` + `PHASE-13-FINAL-REPORT.md`
  - Untracked research scripts & results: `research/phase12a/`–`research/phase13e6b/`, `research/results/phase12b_validation/`–`research/results/phase13e6b/`
  - Untracked experimental workers/entries: `src/experimental/docOnly*.ts`, `src/experimental/hybridExperimental*.ts`, `src/experimental/paired*.ts`, `experimental-*.html`
  - *(Note: `dist-13e2-paired/`, `dist-13e4-paired/`, `dist-13e6a-doc-only/`, `dist-13e6b-paired/`, `dist-t2-worker-e2e/` are local Vite test-build outputs.)*
