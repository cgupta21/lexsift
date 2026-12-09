# Changelog

## v1.0.0-beta.6 (2026-12-09) — Results UI, Accessibility & Documentation Release

Note: The production detection model (`fakespot-ai/roberta-base-ai-text-detection-v1` INT8) and calibration thresholds remain unchanged.

### Improved
- **Detection Results Action Buttons**: Enhanced `View passages`, `Export report`, and `Copy summary` in `ResultsPanel.tsx` and `global.css` with stronger visual hierarchy (gold-filled primary `Export report`, gold-outlined secondary actions), minimal inline SVG icons, smooth `180ms` hover/active transitions, `Copied` confirmation with checkmark, accessible `#report-actions-hint` explanations when actions are unavailable, and `44px` minimum mobile touch targets.
- **Footer Documentation Links**: Added direct access to Detection methodology (`Method`), Model limitations (`Benchmarks`), Privacy (`PrivacyDialog`), and developer GitHub (`https://github.com/cgupta21`) in `Footer.tsx`.

### Documentation
- Rewrote `README.md` with accurate architecture, benchmarks, system requirements, and development instructions.
- Added `LICENSE` (MIT), `PRIVACY.md`, `SECURITY.md`, `CONTRIBUTING.md`, `THIRD_PARTY_NOTICES.md`, and `MODEL_CARD.md`.

## v1.0.0-beta.5 (2026-12-07) — TypeScript Maintenance Release

### Fixed
- **TypeScript `ArrayBuffer` Narrowing in Tests**: Preserved `new Uint8Array(payload).buffer` in `src/inference/modelCache.test.ts` so `sha256Hex` receives `ArrayBuffer` rather than `ArrayBufferLike` under `tsc -b --noEmit`.

## v1.0.0-beta.4 (2026-12-07) — Phase 10G Independent Audit Corrections

### Fixed
- **Method & Benchmarks Views**: Replaced obsolete `"planned"` / `"Not evaluated"` text in `MethodView` and `BenchmarksView` with accurate descriptions of the live extraction/OCR/WASM pipeline and centralized `release_holdout.jsonl` (`n = 447`) and controlled OCR metrics (`src/inference/benchmarkMetadata.ts`).
- **Mobile Overflow (`320px–430px`)**: Fixed `EngineView` `390px -> 431px` horizontal expansion by wrapping `.panel-title`, `.models article`, `.tag`, and long filenames cleanly in `src/styles/global.css`.
- **Download Inactivity Timeout & Rolling ETA**: Added a configurable `60s` chunk inactivity timeout in `src/inference/modelCache.ts` (`fetchBufferWithProgress`) with clean timer/reader/abort cleanup, rolling MB/s speed, and indeterminate-until-ready ETA display in `InputPanel`.
- **Stale Input Protection**: Added `inputRevision` tracking in `useDocumentInput` and ref snapshots in `InputPanel` so editing, clearing, replacing files, or switching modes during model/OCR setup cancels automatic analysis continuation.
- **WASM Runtime Cache Versioning**: Versioned `/ort-wasm/` entries in `lexsift-model-cache-v1` against `ORT_RUNTIME_VERSION` (`_ort_runtime_version.json`), refreshing incompatible runtime assets while preserving `model_int8.onnx`, tokenizers, and `lexsift-ocr-cache-v1`; removed dead `/ort-wasm/` branch in `public/sw.js`.
- **Modal Focus Management**: Added shared `useDialogFocus` hook for `PrivacyDialog`, `PassageViewerDialog`, and `ExportReportDialog` to manage initial focus and restore focus to the trigger element on close.

### Added
- **Try Sample Text**: Added a `Try sample text` button (`src/inference/sampleDemoText.ts`, 320+ original demonstration words, clearly marked not benchmark evidence) with overwrite confirmation when user text is already present.
- **Strengthened CI**: Added `npm audit --omit=dev` and Playwright desktop/mobile production smoke tests (`e2e/lexsift.spec.ts`, `e2e/document_extraction.spec.ts`) to `.github/workflows/ci.yml`.

## v1.0.0-beta.3 (2026-12-06) — Consolidated UX, SEO & Production Polish

### Improved
- **Classification Clarity & Results Presentation**: Displayed exact 4-decimal calibrated thresholds (`Human-like <= 0.2907`, `Uncertain 0.2907–0.9769`, `AI-like >= 0.9769`), threshold-based vs. non-threshold safeguard explanations, contextual borderline guidance, single-window granularity notices, consistent 4-decimal report exports/clipboard summaries, and removed redundant `ABSTAINED` / duplicate verdict labels.
- **Short-Text & Markdown Mapping**: Extended short-text guidance to `< 300` words while preserving `< 50`-word mandatory abstention; absorbed pure Markdown formatting markers (`#`, `**`, `*`, `-`, `` ` ``, ```` ``` ````) into adjacent analysed spans without concealing genuinely unanalysed prose.
- **Production Terminology & Single-Source Version**: Replaced `prototype` / `Frontend preview` wording with `Beta · v1.0.0-beta.3` derived from `package.json` (`APP_VERSION`), plus `Runs entirely in your browser`, `No document uploads`, `No account required`, and `On-device AI analysis`.
- **SEO, Social Preview & PWA Manifest**: Added canonical URL, Open Graph, Twitter `summary_large_image` metadata, `1200x630` `public/assets/og-preview.png`, `<noscript>` fallback, and updated `public/manifest.webmanifest` (`id`, `start_url`, `scope`, `maskable` `512x512` icon).
- **Service Worker, Cloudflare Headers, CSP & Accessibility**: Injected build-versioned `SHELL_CACHE_NAME` into `dist/sw.js` during `vite build` (preserving `lexsift-model-cache-v1` and `lexsift-ocr-cache-v1`), added `immutable` caching for `/assets/*` and `must-revalidate` for mutable files in `public/_headers`, removed unused `https://cdn.jsdelivr.net` from CSP `connect-src`, improved `:focus-visible`, `:disabled`, footer contrast/readability, and `prefers-reduced-motion` support, and organized historical `.md` reports under `docs/`.

## v1.0.0-beta.2 (2026-12-06) — Production WASM Hotfix & Workspace UX Closure

### Fixed
- **Production ONNX Runtime WASM (`Unexpected token '<'`)**: Bundled `ort-wasm-simd-threaded.mjs` and `ort-wasm-simd-threaded.wasm` (`14.16 MiB`) into `dist/ort-wasm/` via `vite.config.ts` so Cloudflare Pages serves valid WASM/JS assets instead of SPA `index.html` fallback.
- **Poisoned Cache Recovery**: Added `/ort-wasm/` payload validation (`text/html` rejection and `\0asm` magic-byte check) and automatic healing in `src/inference/modelCache.ts` without invalidating or re-downloading cached `model_int8.onnx` weights.
- **Worker Error & Stalled Loading Guards**: Added `error` and `messageerror` listeners in `BrowserInferenceEngine` (`loadModel` and `analyse`) and duplicate-call guards in `useBrowserInference` to prevent indefinite loading states.

### Improved
- **Seamless Workspace AI & OCR Initialization**: Added explicit-consent inline AI (`#workspace-init-ai-btn`) and OCR (`#workspace-init-ocr-btn`) controls directly in the Detector `InputPanel` with genuine MB/percentage download progress, cancellation, retry, automatic analysis continuation once initialized, and automatic image/scan re-extraction after OCR setup. **Engine manager** is now optional for normal analysis.
- **Clearer Status & No Misleading Placeholders**: Removed unavailable `ModernBERT` placeholder card from `EngineView`, updated `ResultsPanel` empty-state messaging, and distinguished local cache storage (`INSTALLED (CACHED) — NOT LOADED`) from runtime readiness (`READY`).

## v1.0.0-beta.1 (2026-12-06) — Official Experimental Release

### Added
- **Client-Side Document Extraction**: Local Web Worker extraction for `.txt`, `.md`, `.pdf` (`pdfjs-dist@6.5.438`), `.docx` (`mammoth@1.13.1` + ZIP-bomb pre-scan), `.rtf`, and `.png`/`.jpg`/`.webp`/scanned PDFs (`tesseract.js@7.0.0` English OCR with conservative preprocessing and `< 60%` confidence abstention).
- **Opt-In Browser AI Detection**: `fakespot-ai/roberta-base-ai-text-detection-v1` dynamic INT8 ONNX (`119.67 MiB`, SHA-256 verified, immutable Hugging Face revision `7462f5bce6b317b8468c304069d5f302bad15b60`) running inside a dedicated ONNX Runtime Web WASM worker (`lexsift-model-cache-v1`), inactive by default until explicit user consent in **Engine manager**.
- **Long-Document Segmentation & Aggregation**: Exact `RobertaTokenizer` overlapping windows (`510` content tokens, `64`-token overlap, `MAX_DOCUMENT_WINDOWS=120`), deduplicated `cov_logit_platt` aggregation, heterogeneous mixed-passage detection, and extraction-quality propagation.
- **Passage Highlighting & Offline Report Export**: Disjoint span resolver (`#FF2E7E` AI-like, `#C9A85C` Human-like, neutral grey Uncertain/Unanalysed), accessible `PassageViewerDialog` with filters and page/passage navigation, and offline client-side PDF, JSON, CSV (formula-injection safe), and TXT exports excluding original text by default.
- **Security & Offline Support**: Cloudflare Pages CSP & security headers (`public/_headers`), isolated Service Worker caches (`lexsift-shell-v1`, `lexsift-model-cache-v1`, `lexsift-ocr-cache-v1`), and `0` production dependency vulnerabilities.

### Known Limitations
- Experimental AI inference is recommended for **300+ English words**. On `release_holdout.jsonl` (`n = 447`), holdout FPR is `0.0%` (`[0.0%, 1.88%]`), but overall recall (`59.76%`) and coverage (`64.43%`) are below general-release targets (`85.71%` recall / `83.02%` coverage on `>= 300`-word documents).
