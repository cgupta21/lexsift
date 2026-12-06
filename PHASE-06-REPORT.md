# LEXSIFT — Phase 06 Report: Long-Document Analysis & Aggregation

## Summary

Phase 06 replaced the temporary `380`-word single-window restriction with exact `RobertaTokenizer`-based overlapping window segmentation (`510` content tokens, `64`-token overlap, sentence-boundary preference), sequential ONNX session reuse in `inferenceWorker.ts`, deduplicated coverage-weighted logit-margin Platt aggregation (`cov_logit_platt`), heterogeneous mixed-document detection, extraction-quality propagation, real progress/cancellation, and stable `PassageEvidence` output. Public AI inference remains disabled (`VITE_ENABLE_EXPERIMENTAL_INFERENCE=false`), and `release_holdout.jsonl` remains untouched.

## Verification Results

- `npm run typecheck`: **PASS** (`tsc --noEmit`, exit 0)
- `npm run lint`: **PASS** (`eslint .`, exit 0)
- `npm test`: **PASS** (`9` test files, `28/28` tests passed, including `6` new tests in `src/inference/longDocumentAggregator.test.ts`)
- `npm run build`: **PASS** (`tsc -b && vite build`, `5.46s`, exit 0)
- `npm run check:assets`: **PASS** (`30` files in `dist/` <= `25 MiB` Cloudflare Pages limit; max `14.16 MiB`)
- `e2e/long_document_analysis.spec.ts` (Chromium, Firefox, WebKit): **PASS (`3/3`)**:
  - **Chromium (`27.9s`)**: Long human (`1008` tokens, `3` windows, `100%` coverage, `3364.9 ms`) -> `HUMAN-LIKE`; Long AI (`767` tokens, `2` windows, `100%` coverage, `2498 ms`) -> `AI-LIKE`; Mixed -> `UNCERTAIN`; Cancellation -> `READY`; `multi_page_unicode.pdf` (degraded 67% coverage) -> `UNCERTAIN`; `structured.docx` -> analysed cleanly; `0` errors/leaks.
  - **Firefox (`27.8s`)**: Long human (`3424 ms`) -> `HUMAN-LIKE`; Long AI (`2446 ms`) -> `AI-LIKE`; Mixed -> `UNCERTAIN`; `0` errors/leaks.
  - **WebKit (`28.6s`)**: Long human (`3790 ms`) -> `HUMAN-LIKE`; Long AI (`2683 ms`) -> `AI-LIKE`; Mixed -> `UNCERTAIN`; `0` errors/leaks.
- `e2e/ocr_and_rtf.spec.ts` (Chromium `6.3s`, Firefox `9.0s`, WebKit `7.3s`): **PASS (`3/3`)**, confirming Service Worker / offline cache isolation (`lexsift-ocr-cache-v1` vs `lexsift-model-cache-v1`) and OCR `60%` safeguard (`clean_scan.png` CER `0.2041`, WER `0.5714`; `low_contrast_scan.png` at `46%` confidence, CER `0.3158`–`0.3421`, WER `1.2`, abstained).

## Phase 06A — Targeted Regression Closure

1. **Offline Cache Redirect & Download Verification (`e2e/offline_cache.spec.ts`)**:
   - Distinguished Hugging Face `302` redirects (`cas-bridge.xethub.hf.co`) from full model downloads (`status === 200`, `!res.fromServiceWorker()`, `Content-Length: 125487506`), verifying `1` full download on fresh install, `0` remote model requests on offline reload, and `1` additional full download on corrupt cache recovery.
   - Passed in **Chromium (`7.8s`, `fullDownloads=2, redirects=2`)** and **Firefox (`11.5s`, `fullDownloads=2, redirects=0`)** via local `research/hf_dist_bundle` redirect server (after live Hugging Face throughput dropped to `33 KB/s`). Note: WebKit hung on Playwright's `>100 MB` `route.fulfill` buffer cap (and blocks `https://` -> `http://127.0.0.1` loopback redirects).
2. **OCR CER/WER & 60% Safeguard Justification**:
   - `clean_scan.png` achieved CER `0.2041` / WER `0.5714`, whereas `low_contrast_scan.png` (`46%` OCR confidence) degraded to CER `0.3158`–`0.3421` / WER `1.2`, justifying AI abstention below `60%` OCR confidence.
   - Extended `e2e/ocr_and_rtf.spec.ts` to also log `scan.jpg`, `scan.webp`, and `mixed_scanned_text.pdf` Page 2 CER/WER + confidence (re-run timed out at `90s` due to `80 KB/s` external `tessdata.projectnaptha.com` network throughput).
3. **120-Window Coverage & Original-Text Passage Offsets (`src/inference/longDocumentAggregator.ts`, `src/inference/browserInferenceEngine.ts`)**:
   - Added explicit `unprocessedTokens` reporting at the `120`-window cap and withheld confident whole-document classification (`classification = 'Uncertain'`) when `coverageRatio < 0.75`.
   - Updated `findWindowCharRange` to map `PassageEvidence.startOffset` / `endOffset` back to **original extracted text** (`request.text`) across Markdown stripping and newline collapsing, aligning with `pageNumber` and `paragraphIds` (`longDocumentAggregator.test.ts`: `8/8` passing; full `vitest run`: `9` files, `30/30` passing; `typecheck`, `lint`, `build`, `check:assets` all passing).

## Remaining Limitations & Risks

1. **Multi-Passage Mixed Sensitivity**: Conservative 1% FPR thresholds reduce recall on diluted mixed-authorship documents (many fall into `Uncertain` rather than explicit dual-polarity flagging).
2. **Browser Sequential Latency**: Running `1000+` tokens (`3` windows) takes `~3.4s–3.8s` sequentially in WASM; documents above `MAX_DOCUMENT_WINDOWS = 120` (~`53.5k` tokens) are explicitly bounded and reported as partial coverage.
3. **Final Holdout & Public Rollout**: Untouched `release_holdout.jsonl` evaluation and public inference rollout remain deferred until authorized.
