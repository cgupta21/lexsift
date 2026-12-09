# LEXSIFT — Development Roadmap

## Phase 01 — Approved UI & Animation Prototype (Completed)
- Dark-theme local-first workspace (`#17171A`, `#C9A85C`, `#FF2E7E`).
- Lexical Engine canvas visualization with fixed-length slider-crank piston linkages, proportional gear rotation ratios, and conveyor belt.
- Local TXT/Markdown file loading, drag-and-drop, word/character counters, and multi-view navigation (`Detector`, `How it works`, `Benchmarks`, `Engine manager`, `Privacy`).

## Phase 02A — Production Frontend Foundation (Completed)
- Migrated prototype to React 19 + strict TypeScript + Vite.
- Separated UI components, canvas animation engine, extraction logic, React hooks, types, and styles.
- Preserved exact UI, brand palette, logos, favicons, app icons, and Lexical Engine behavior.
- Added lifecycle cleanup (`ResizeObserver`, `IntersectionObserver`, `matchMedia`, `visibilitychange`, `requestAnimationFrame`).
- Established clean `DocumentExtractor` and `InferenceEngine` interfaces without fake AI scores.
- Verified with `tsc --noEmit`, ESLint, Vitest, Vite production build, and Playwright desktop/mobile E2E tests.

## Phase 02B — GitHub Repository Setup & CI (Completed)
- Initialized Git repository on `main`, configured `.gitignore`, pinned Node.js `26.13.1` in `.nvmrc`, and included `package-lock.json`.
- Added GitHub Actions CI workflow (`.github/workflows/ci.yml`) running `npm ci`, `typecheck`, `lint`, `test`, and `build`.
- Published public repository to `https://github.com/cgupta21/lexsift` with owner-confirmed live Cloudflare Pages deployment at `https://lexsift.pages.dev`.

## Phase 03A — AI Detection Research & Feasibility (Completed)
- Evaluated 8 candidate models for license, size, token limits, label polarity, and browser compatibility (`MODEL-EVALUATION.md`, `MODEL-LICENSES.md`).
- Built a deduplicated `2,036`-sample calibration/test suite from RAID, MAGE, HC3, and JFLEG and ran local PyTorch GPU/CPU benchmarks (`BENCHMARK-RESULTS.md`).
- Verified ONNX FP32/INT8 export and numerical parity (`fakespot-ai/roberta-base-ai-text-detection-v1`: 119.67 MB INT8, 60.46 ms CPU, zero AUROC loss on parity subset).
- Recommended `fakespot-ai/roberta-base-ai-text-detection-v1` (Apache-2.0) for Phase 03B, with mandatory calibration, short-text uncertainty handling, and external zero-cost model hosting.

## Phase 03B — Primary Detection Engine & Calibration (Completed)
- Implemented deterministic RoBERTa detection engine (`research/detector_engine.py`) with label verification, Fakespot `clean_text`, token coverage reporting, and unit tests (`research/test_detector_engine.py`).
- Built group-isolated `calibration_v2` / `test_v2` / untouched `release_holdout` splits (`research/validate_robustness.py`), diagnosed MAGE domain FPRs, evaluated paraphrased & human-edited AI, and established a 50-word minimum input threshold.
- Selected Platt scaling via calibration-only 5-fold GroupKFold CV (`CALIBRATION-REPORT.md`), achieving `0.18%` held-out FPR (`0.9769` AI-like / `0.2907` Human-like) with `24.44%` `Uncertain` abstention.
- Validated full-suite (`n = 1,289`) FP32 vs INT8 ONNX parity (`98.29%` agreement, `119.67 MB` INT8, `84.21 ms` CPU) and expanded `src/types/inference.ts` for Phase 04 browser integration.

## Phase 04A — Real Browser Inference (Completed)
- Implemented dedicated Web Worker inference (`src/workers/inferenceWorker.ts`) using pinned `onnxruntime-web@1.31.1` and `@huggingface/transformers@4.3.2` with SHA-256 integrity verification, `AbortSignal` cancellation, and WebGPU-to-WASM fallback.
- Replicated Fakespot `clean_text`, Platt calibration (`0.5552 / -0.8457`), and input safeguards (`<50` word abstention, `50–149` word warning, non-Latin script & dialogue checks, truncation coverage) in `src/inference/textPreprocessor.ts`.
- Verified INT8 Platt calibration on `test_v2` (`0.36%` FPR, `0.9614` AUROC, `0.0249` ECE) and passed real browser E2E tests in Chromium, Firefox, and WebKit (`BROWSER-INFERENCE-REPORT.md`).
- Kept experimental inference disabled in the public production build (`VITE_ENABLE_EXPERIMENTAL_INFERENCE=false`).

## Phase 04B — Model Distribution & Offline Caching (Completed)
- Prepared verified Hugging Face Hub distribution bundle (`research/hf_dist_bundle/` via `research/prepare_hf_bundle.py`) with Apache-2.0 license, attribution, and SHA-256 checksums.
- Resolved Cloudflare Pages 25 MiB limit using minimal `onnxruntime-web/wasm` (`14.16 MiB`) and added automated `npm run check:assets` gate to CI.
- Implemented persistent Cache Storage (`src/inference/modelCache.ts`) with SHA-256 verification, corrupt cache recovery, quota checks, deduplication, and model removal, plus versioned app-shell Service Worker (`public/sw.js`).
- Verified full offline reload, offline model init, offline inference, corrupt cache recovery, and removal across Chromium, Firefox, and WebKit (`OFFLINE-VERIFICATION-REPORT.md`).

## Phase 04C — Remote Model Distribution (Completed)
- Published `research/hf_dist_bundle/` (`119.67 MB` INT8 ONNX, tokenizer, Apache-2.0 `LICENSE`, attribution) to `https://huggingface.co/cgupta21/lexsift-roberta-onnx-int8` at immutable commit `7462f5bce6b317b8468c304069d5f302bad15b60`.
- Verified anonymous downloads, `Origin: https://lexsift.pages.dev` CORS headers, and SHA-256 integrity.
- Configured revision-pinned URL in `src/inference/modelManifest.ts` and `public/model-manifest.json`, switched worker tokenizer initialization to in-memory `RobertaTokenizer` from Cache Storage, and verified remote install + offline inference in Chromium, Firefox, and WebKit (`PHASE-04C-REPORT.md`).

## Phase 05A — PDF & DOCX Document Extraction (Completed)
- Implemented worker-offloaded local PDF (`pdfjs-dist@6.5.438`) and DOCX (`mammoth@1.13.1`) extraction (`src/workers/extractionWorker.ts`) with page/paragraph mappings, cancellation, progress, and scanned-page detection.
- Added `%PDF-` / `PK\x03\x04` signature validation, Central Directory ZIP-bomb defense (`<= 50 MiB` decompressed, `<= 100:1` ratio), and safe plain-text HTML parsing (`src/extraction/docxHtmlParser.ts`).
- Verified all 9 PDF/DOCX fixtures across Chromium, Firefox, and WebKit (`DOCUMENT-EXTRACTION-REPORT.md`, `PHASE-05A-REPORT.md`).

## Phase 05B — Client-Side OCR & Additional Formats (Completed)
- Implemented client-side English OCR via pinned `tesseract.js@7.0.0` (`public/ocr-runtime/`) for `.png`, `.jpg`/`.jpeg`, `.webp`, scanned PDFs, and mixed scanned+text PDFs (`MAX_OCR_PAGES = 20`), plus safe local `.rtf` extraction (`src/extraction/rtfExtractor.ts`).
- Added conservative image preprocessing (`src/extraction/imagePreprocessor.ts`), explicit consent-gated offline caching (`lexsift-ocr-cache-v1`, `10.42 MiB` `eng.traineddata.gz`) isolated from `lexsift-model-cache-v1`, and `< 60%` OCR-confidence AI abstention (`InputPanel`).
- Verified across Chromium (`6.5s`), Firefox (`9.1s`), and WebKit (`6.9s`) offline E2E (`e2e/ocr_and_rtf.spec.ts`), `check:assets` (`30` files <= `25 MiB`), and unit tests (`OCR-EXTRACTION-REPORT.md`, `PHASE-05B-REPORT.md`).

## Phase 06 — Long-Document Segmentation, Aggregation & Release Validation (Completed — Holdout Deferred)
- Replaced the temporary `380`-word guard with exact `RobertaTokenizer` overlapping windowing (`510` content tokens, `64`-token overlap, sentence-boundary preference, `MAX_DOCUMENT_WINDOWS = 120`) in `src/inference/longDocumentAggregator.ts` and `src/workers/inferenceWorker.ts`.
- Validated deduplicated coverage-weighted logit-margin Platt aggregation (`cov_logit_platt`, `0.0%` FPR and `64.52%` recall on `test_v2` long suite), heterogeneous mixed-content detection, extraction-quality propagation, and `PassageEvidence` generation (`LONG-DOCUMENT-ANALYSIS.md`, `AGGREGATION-VALIDATION.md`, `PHASE-06-REPORT.md`).
- Verified across Chromium, Firefox, and WebKit (`e2e/long_document_analysis.spec.ts`, `e2e/ocr_and_rtf.spec.ts`) while keeping `VITE_ENABLE_EXPERIMENTAL_INFERENCE=false` and `release_holdout.jsonl` untouched.
- **Phase 06A Closure**: Fixed `e2e/offline_cache.spec.ts` redirect-chain accounting (passing in Chromium `7.8s` and Firefox `11.5s`), enforced `120`-window `< 75%` coverage abstention + unprocessed-token warnings, mapped `PassageEvidence` offsets to original extracted text (`30/30` unit tests passing), and validated the `60%` OCR safeguard (`PHASE-06-REPORT.md`).

## Phase 07 — Detection Accuracy & Reliability Improvements (Completed — Production Weights Preserved)
- Conducted systematic domain/length/OCR failure analysis (`DETECTION-FAILURE-ANALYSIS.md`), built leak-free `dev_train`/`dev_cal`/`dev_eval` partitions (`0` overlap, `release_holdout.jsonl` untouched), and evaluated Experiments A–F including RTX 4050 fine-tuning (`ACCURACY-EXPERIMENTS.md`, `MODEL-COMPARISON.md`, `PHASE-07-REPORT.md`).
- Preserved `cgupta21/lexsift-roberta-onnx-int8` as production candidate because Exp F's dynamic INT8 export drifted to `1.78%` FPR without INT8-aware recalibration; integrated `#Person1#:` dialogue guard (`textPreprocessor.ts`) and verified repeated-text/Unicode/multi-page passage offsets (`31/31` unit tests, `typecheck`, `lint`, `build`, `check:assets` passing).
- **Phase 07A Quantization Recovery (Completed — Baseline Retained)**: Reconciled `388/398` match and `5.58%` `test_v2` FPR, evaluated INT8-specific Platt/Temperature/Isotonic calibration plus per-channel and selective quantization across all `398` `phase07_dev_eval` records (`QUANTIZATION-ANALYSIS.md`, `QUANTIZATION-EXPERIMENTS.md`, `PHASE-07A-REPORT.md`). Compact (`<= 150 MiB`) INT8 variants remained at `1.78%–2.37%` FPR while embedding-excluded selective INT8 (`0.59%` FPR) grew to `272.02 MiB`; retained the validated `119.67 MiB` production baseline.
- **Phase 07B Final Optimization & Selection (Completed — Stop Condition Applied)**: Investigated C0's `3` false positives (`pubmed`, `cnn`, `xsum`), tested conservative `0`-FP INT8 calibration (`B1`: `1.18%` FPR), Exp D linguistic blend (`B2`: `79.48%` recall, `0.0601` ECE), and static QDQ (`B3`: `0.4582` AUROC). Retained `cgupta21/lexsift-roberta-onnx-int8` (`119.67 MiB`) with full abstention safeguards (`FINAL-MODEL-OPTIMIZATION.md`, `MODEL-SELECTION-REPORT.md`, `PHASE-07B-REPORT.md`).

## Phase 08 — Passage Highlighting & Analysis Reports (Completed)
- Implemented non-overlapping passage span resolution (`src/inference/passageHighlighter.ts`, forcing overlapping disagreements to `Uncertain` and marking unanalysed tails) and accessible `PassageViewerDialog` (`#FF2E7E` AI-like, `#C9A85C` Human-like, neutral grey Uncertain/Unanalysed, filters, page selector, Prev/Next navigation).
- Extended `ResultsPanel` with span distribution counts, token/word/char coverage, model revision/limitations, `Copy summary`, and `Clear results`.
- Implemented 100% client-side offline export in PDF (pure-TS PDF 1.4), JSON, CSV (formula-injection neutralized), and TXT with `includeOriginalText` excluded by default (`src/reporting/reportExporter.ts`, `ExportReportDialog.tsx`).
- Verified via `35/35` unit tests, `typecheck`, `lint`, `build`, `check:assets` (`30` files `<= 25 MiB`), and Chromium/Firefox offline Phase 08 E2E (`PASSAGE-HIGHLIGHTING.md`, `REPORT-EXPORT.md`, `PHASE-08-REPORT.md`).

## Phase 09 — Final Accuracy, Security & Performance Validation (Completed — CONDITIONAL GO)
- Added Cloudflare Pages CSP/security headers (`public/_headers`), verified `0` prod vulnerabilities (`npm audit --omit=dev`), validated exported PDFs via `pdfjs-dist` (`35/35` unit tests, `31` dist files `<= 25 MiB`), and recorded complete PNG/JPEG/WebP/mixed-PDF OCR CER/WER metrics.
- Executed one-time frozen `release_holdout.jsonl` (`n = 447`) evaluation: `0.0%` FPR (`[0.0%, 1.88%]`), `59.76%` AI recall (`85.71%` on `>= 300w`), `64.43%` coverage, `0.9698` AUROC, `0.0257` ECE (`FINAL-ACCURACY-REPORT.md`, `SECURITY-AUDIT.md`, `PERFORMANCE-BENCHMARK.md`, `RELEASE-READINESS.md`, `PHASE-09-REPORT.md`).
- **Release Decision**: **CONDITIONAL GO** — public extraction workspace ready; keep `VITE_ENABLE_EXPERIMENTAL_INFERENCE=false` until recall/coverage targets and WebKit offline-cache E2E are met.
- **Phase 09A Blocker Closure (Completed)**: Closed WebKit verification via same-origin streaming server (`e2e/webkit_same_origin_closure.spec.ts` passed in Chromium `13.5s`, Firefox `16.2s`, WebKit `14.8s` with `0` skips), verified realistic-font OCR (`0.0` CER/WER, `95%` confidence, `2,407 ms`, downstream `AI-LIKE`), added `#experimental-disclosure` (`300+` English words recommended), and verified `35/35` unit tests + `31` `dist/` assets `<= 25 MiB` (`PHASE-09A-REPORT.md`). Limited experimental opt-in mode is technically ready; general public AI inference remains disabled.

## Phase 10 — Official Experimental Production Release (`v1.0.0-beta.1`, Completed)
- Configured `1.0.0-beta.1` (`package.json`, `CHANGELOG.md`, `README.md`), enabled opt-in experimental inference availability (`VITE_ENABLE_EXPERIMENTAL_INFERENCE !== 'false'`, inactive by default until explicit consent), and pushed `73ba38fe5964eafa6128b68fabbed431e3873632` + annotated tag `v1.0.0-beta.1` (`e1fec2cb6bb0e950c0eb0ecba13632e1fc289649`) to GitHub.
- Verified live `https://lexsift.pages.dev` deployment (`index-qhQ5aJ4z.js`, CSP headers, `0` automatic model downloads, `390x844` responsive, local DOCX extraction, offline reload, `0` CSP/console errors in Chromium & WebKit; `PHASE-10-REPORT.md`).
- **Phase 10A Release Closure (Completed)**: Confirmed `v1.0.0-beta.1` tag points to `73ba38fe5964eafa6128b68fabbed431e3873632`, `https://lexsift.pages.dev` serves identical bundle `index-qhQ5aJ4z.js` after docs commit `97ae7d9`, and documented private-repo CI/prerelease owner actions plus live HF `143 KB/s` `300s` WebKit download timeout (`PHASE-10-REPORT.md`).
- **Phase 10B–10D Production Hotfix, Backend Feasibility & UX Closure (`v1.0.0-beta.2`, Completed)**:
  - Fixed production `/ort-wasm/` `Unexpected token '<'` (`879b171`) and verified live `https://lexsift.pages.dev` inference (`AI-LIKE`, `0.990`) plus poisoned-cache recovery (`0` model re-downloads).
  - Evaluated isolated FastAPI + ONNX Runtime CPU prototype (`backend/`) under Render `512 MB / 0.1 CPU` constraints (`8/8` parity, `386.97 MB` peak RSS, `5.16–10.47 s` projected `0.1 CPU` warm latency) -> **NO-GO** for free tier; retained client-side architecture and preserved `backend/` unlinked.
  - Added workspace auto-continuation, worker error guards, genuine download progress, and removed unavailable model placeholder cards (`v1.0.0-beta.2`, `4/4` desktop & mobile workspace E2E).
- **Phase 10F Consolidated UX, SEO & Production Polish (`v1.0.0-beta.3`, Completed)**:
  - Added 4-decimal threshold clarity & borderline/safeguard guidance (`classificationGuidance.ts`), `< 300`-word guidance, pure Markdown formatting span absorption (`passageHighlighter.ts`), single-source `APP_VERSION`, SEO/OG/Twitter metadata + `og-preview.png`, `<noscript>` fallback, build-versioned `dist/sw.js` shell cache, Cloudflare `public/_headers` caching, tightened CSP (removed unused `cdn.jsdelivr.net`), accessibility/reduced-motion CSS, and `docs/{phases,research,security,release}/` organization.
  - Investigated WASM threading (`crossOriginIsolated: false`, `numThreads: 1`, `2616 ms` warm) and retained single-threaded WASM after confirming HF/Tessdata lack `CORP: cross-origin` and WebKit lacks `COEP: credentialless`.
- **Phase 10G Independent Audit Corrections (`v1.0.0-beta.4`, Completed)**:
  - Centralized benchmark metadata (`benchmarkMetadata.ts`), updated `MethodView` and `BenchmarksView`, fixed `EngineView` mobile overflow (`320–1280px`), added `60s` download inactivity timeout + rolling ETA (`modelCache.ts`), `inputRevision` stale-analysis guards, `ORT_RUNTIME_VERSION` `/ort-wasm/` cache versioning, `Try sample text` with overwrite confirmation, `useDialogFocus` modal focus restoration, and CI `npm audit --omit=dev` + Playwright smoke tests (`docs/phases/PHASE-10G-REPORT.md`).

## Phase 02B — Extended Local Document Extraction (Planned)
- Implement `DocumentExtractor` adapters for PDF, DOCX, RTF, and client-side OCR (PNG/JPG) while preserving the 5 MiB / 500k character safety bounds or updated streaming limits.
- Register new extractors in `src/extraction/textExtractor.ts` without modifying UI components.

## Phase 03 — On-Device Neural Inference & Tokenization (Planned)
- Evaluate candidate models (RoBERTa, ModernBERT) for size, quantization, and WebGPU/WASM runtime compatibility.
- Implement `InferenceEngine` using Web Workers so tokenization and neural inference never block the main UI thread.
- Add model download/cache management in the `Engine manager` view with integrity verification.

## Phase 04 — Calibration, Passage Evidence & Benchmarking (Planned)
- Implement token-aware windowing, probability calibration, and uncertainty bands (`Human-like`, `AI-like`, `Uncertain`).
- Enable `View passages` and `Export report` controls once validated inference is connected.
- Populate `Benchmarks` with reproducible evaluation metrics (false positive rate, AI recall, calibration curves, dataset sizes, and known limitations).

## Phase 11–13 — Experimental Inference, Model Improvement & Independent Validation (Concluded — `v1.0.0-beta.5` Retained)
- **Production Release (`v1.0.0-beta.5`)**: Retained as the live production baseline (`cgupta21/lexsift-roberta-onnx-int8`, `119.67 MiB` INT8 ONNX, single-threaded WASM, Cache Storage + SHA-256 verification).
- **Phase 12 (Hybrid & Benchmark Readiness)**: Validated LEX-013 Markdown preprocessing, LEX-007 word-aligned source mapping, and isolated hybrid inference (`PHASE-12E-REPORT.md` through `PHASE-12F2-REPORT.md`); `phase12f_holdout` archived & locked (`NO-GO` for general detection).
- **Phase 13 (Controlled LoRA Fine-Tuning & Independent Safety Validation — Concluded with Promotion Blocked)**:
  - Trained `T2_seed2` (`LoRA r=8, alpha=16 Q/V + head`), exported/quantized `119.67 MiB` `model_int8.onnx` with INT8-specific Platt calibration, and evaluated across three fresh independent Chromium WASM holdouts (`13E.2`, `13E.4`, `13E.6B`, all archived & locked).
  - Separated document-only inference (`13E.5`–`13E.6B`: `88.44%` AI recall, `93.67%` human recognition, `92.54%` coverage, `1562.92 ms` mean warm latency, `0/110` scripted-dialogue FPs) from experimental paragraph-level localization research (`F1 = 0.9625`, `IoU = 0.9487` on `\n\n` splits).
  - **Closure Decision (`NO-GO`)**: Promotion to production is **blocked** because `6/1,200` (`0.50%`) human FPs yielded a `1.09%` upper 95% Wilson CI (exceeding the mandatory `<= 1.00%` safety gate) and scripted-dialogue AI recall dropped to `0/40` under the `0.9950` safeguard. Further model optimization is stopped (`docs/phases/PHASE-13-FINAL-REPORT.md`).
