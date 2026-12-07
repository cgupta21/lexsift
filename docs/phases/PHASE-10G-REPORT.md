# LEXSIFT — Phase 10G Report: Independent Audit Corrections (`v1.0.0-beta.4`)

## Summary

- **Target Version**: `1.0.0-beta.4` (from `v1.0.0-beta.3` at inspected commit `5fcf6fcbf1b6c9c666b19b137ab148fe88ae34f8`)
- **Production URL**: `https://lexsift.pages.dev/`

## Implemented Corrections

1. **Method & Benchmarks Views (`src/inference/benchmarkMetadata.ts`, `MethodView.tsx`, `BenchmarksView.tsx`, `EngineView.tsx`)**:
   - Removed obsolete `"planned"` / `"Not evaluated"` wording and centralized holdout (`release_holdout.jsonl`, `n = 447`: `0.0%` FPR `[0.0%, 1.88%]`, `59.76%` overall AI recall `[53.52%, 65.69%]`, `85.71%` on `>=300w`, `64.43%` coverage, `0.9698` AUROC, `0.0257` ECE) and controlled OCR (`realistic_clean_scan.png`: `0.0` CER/WER, `95%` confidence, `< 60%` abstention) metrics.
2. **Mobile Overflow (`src/styles/global.css`)**:
   - Fixed `.panel-title`, `.models article`, `.tag`, and long-filename wrapping so all 4 views (`Detector`, `How it works`, `Benchmarks`, `Engine manager`) fit cleanly with `0` horizontal overflow at `320`, `360`, `390`, `430`, `768`, and `1280`px.
3. **Download Reliability & ETA (`src/inference/modelCache.ts`, `InputPanel.tsx`)**:
   - Added configurable `60s` inactivity timeout (`DEFAULT_DOWNLOAD_INACTIVITY_TIMEOUT_MS`) with clean timer, reader, and `AbortController` cleanup, preserving manual cancellation and slow-but-progressing streams.
   - Added rolling download speed (`bytesPerSecond`) and `estimatedRemainingSeconds` (indeterminate until sufficient samples arrive).
4. **Stale Input Protection (`src/hooks/useDocumentInput.ts`, `InputPanel.tsx`)**:
   - Added `inputRevision` tracking so editing, clearing, replacing files, or switching tabs during AI/OCR setup suppresses automatic continuation on stale input.
5. **WASM Runtime Cache Versioning (`src/inference/modelManifest.ts`, `src/inference/modelCache.ts`, `public/sw.js`)**:
   - Added `_ort_runtime_version.json` (`ORT_RUNTIME_VERSION`) checks so runtime upgrades refresh `/ort-wasm/` entries while preserving cached `model_int8.onnx`, tokenizers, and `lexsift-ocr-cache-v1`. Removed unreachable `/ort-wasm/` branch in `public/sw.js`.
6. **Onboarding (`src/inference/sampleDemoText.ts`, `InputPanel.tsx`)**:
   - Added `Try sample text` (`351` English words / `2,608` characters verified in UI `#count`, explicitly not benchmark evidence) with inline overwrite confirmation when existing text is present.
7. **Accessibility (`src/hooks/useDialogFocus.ts`, `PrivacyDialog.tsx`, `PassageViewerDialog.tsx`, `ExportReportDialog.tsx`)**:
   - Centralized modal open/close, initial focus, and trigger focus restoration across all dialogs.
8. **GitHub CI (`.github/workflows/ci.yml`)**:
   - Added `npm audit --omit=dev` and Playwright desktop/mobile smoke tests (`e2e/lexsift.spec.ts`, `e2e/document_extraction.spec.ts`).

## Verification Results

- `npm run typecheck`, `npm run lint`, `npm test` (`12` files, `39/39` tests), `npm run build`, and `npm run check:assets` (`35` files `<= 25 MiB`): **PASS** (`task-2431`).
- `e2e/workspace_init.spec.ts`: **`4/4` PASS** across `[desktop]` and `[mobile]` (`task-2437`).
- Multi-viewport (`320, 360, 390, 430, 768, 1280`px across all 4 views), stale-input protection, and cross-browser modal focus (`chromium`, `firefox`, `webkit`): **PASS** (`task-2440`; WebKit keyboard `Enter` -> `#close-privacy` -> `Escape` -> `#privacy-btn` focus restoration verified).
- **CI Smoke & Audit Closure (`task-2485`, `task-2497`)**: `npm audit --omit=dev` (`0` vulnerabilities), `npx playwright test e2e/lexsift.spec.ts e2e/document_extraction.spec.ts --workers=1` (`6/6` passed across `[desktop]` and `[mobile]` in `10.2s`), `typecheck`, `lint`, `39/39` unit tests, and `build` passed.
- Physical mobile hardware was not tested (verified via desktop responsive emulation).
