# LEXSIFT — Phase 02A Report

## Scope & Summary

Phase 02A converted the approved HTML, CSS, and JavaScript prototype into a strict TypeScript + React 19 + Vite production frontend foundation while preserving the exact UI, brand palette (`#C9A85C`, `#17171A`, `#FF2E7E`), logos, favicons, app icons, and Lexical Engine behavior. No AI model weights, fake detection scores, backend, database, paid API, or external tracking were added.

## Architecture Implemented

- **Types (`src/types/`)**
  - `workspace.ts`: `ViewId`, `InputMode`, `TextMetrics`.
  - `extraction.ts`: `ExtractionStatus`, `ExtractionResult`, `DocumentExtractor` interface.
  - `inference.ts`: `ModelDescriptor`, `RuntimeCapabilities`, `InferenceRequest`, `PassageEvidence`, `DetectionReport`, `InferenceEngine` interface.
  - `engineAnimation.ts`: `EngineStage`, `GearSpec`, `CrankLinkage`, `EngineState`.
- **Animation Engine (`src/engine/lexicalEngine.ts`)**
  - Preserves exact 3-gear geometry (`r = 32, 25, 23`; `teeth = 16, 13, 12`) and proportional counter-rotation ratios (`midGear.angle = -(leftGear.angle * leftGear.r) / midGear.r`, `rightGear.angle = (leftGear.angle * leftGear.r) / rightGear.r`).
  - Preserves fixed-length slider-crank piston linkages (`CRANK_RADIUS = 12`, `CONNECTING_ROD_LENGTH = 51`) for both outer gears and conveyor belt token rendering.
  - Keeps the middle-gear sinusoidal wave removed.
- **Extraction & Inference Interfaces (`src/extraction/`, `src/inference/`)**
  - `textExtractor.ts`: `plainTextExtractor` (`DocumentExtractor`), `extractLocalDocument`, `countTextMetrics`, `formatTextMetrics`, 5 MiB file limit, and 500,000-character limit.
  - `runtimeCapabilities.ts`: `detectRuntimeCapabilities` (WebGPU/WASM exposure check), `CANDIDATE_MODELS`, and `UnconnectedInferenceEngine` (`InferenceEngine`).
- **Hooks (`src/hooks/`)**
  - `useLexicalEngineCanvas.ts`: Manages `requestAnimationFrame`, `ResizeObserver`, `IntersectionObserver`, `prefers-reduced-motion`, and `visibilitychange`, cleaning up all observers, listeners, and animation frames on unmount.
  - `useDocumentInput.ts`: Manages paste/file modes, race-safe async file reads, word/character metrics, and clearing.
- **UI Components (`src/components/`)**
  - `Header.tsx`, `DetectorView.tsx`, `LexicalEngineCanvas.tsx`, `InputPanel.tsx`, `ResultsPanel.tsx`, `MethodView.tsx`, `BenchmarksView.tsx`, `EngineView.tsx`, `Footer.tsx`, `PrivacyDialog.tsx`.
- **Static Assets (`public/`)**
  - All SVG/PNG/ICO logos, favicons, Apple touch icon, `icon-192.png`, `icon-512.png`, and `manifest.webmanifest` preserved and emitted into `dist/`.

## Verification Results

1. **TypeScript (`npm run typecheck` / `tsc --noEmit`)**: Passed (0 errors).
2. **ESLint (`npm run lint`)**: Passed (0 errors, 0 warnings).
3. **Unit & Component Tests (`npm test` / `vitest run`)**: Passed — 4 test files, 9/9 tests passed:
   - `src/engine/lexicalEngine.test.ts` (2 tests): Gear rotation ratios and fixed connecting-rod length across full 360° crank rotation.
   - `src/extraction/textExtractor.test.ts` (5 tests): Word/character counting, `.txt`/`.md` local extraction, unsupported format rejection, >5 MiB file rejection, >500k character rejection.
   - `src/components/LexicalEngineCanvas.test.tsx` (1 test): Pause/resume toggle and unmount cleanup of `ResizeObserver`, `IntersectionObserver`, `matchMedia` listener, and `visibilitychange` listener.
   - `src/App.test.tsx` (1 test): View navigation, text input/clear counters, and disabled analysis/export controls.
4. **Production Build (`npm run build` / `tsc -b && vite build`)**: Passed — emitted `dist/index.html`, CSS (`8.21 kB`), JS (`243.01 kB`), `dist/manifest.webmanifest`, and all 11 icon/logo files in `dist/assets/`.
5. **Playwright E2E (`npm run test:e2e` against `vite preview` on `127.0.0.1:4173`)**: All 4 tests passed across `desktop` (`1280x800`) and `mobile` (`390x844`):
   - Zero console errors, zero page errors, zero HTTP >= 400 asset responses.
   - Logo images loaded (`complete: true`, `naturalWidth > 0`).
   - Zero horizontal overflow (`scrollWidth <= innerWidth`) across all 4 views on both desktop and mobile.
   - Privacy dialog open/close verified.
   - Lexical Engine canvas rendered, animated over time, stabilized when paused, resumed cleanly, and local text input + `.txt` file extraction updated counters and preview.
   - *Note*: On Windows, the Playwright `webServer` preview process remained open after all 4 tests reported `ok` and was terminated after collecting the test results.

## Remaining Limitations (Intentional for Phase 02A)

- No neural classifier weights are bundled or downloaded; `Analyse content`, `View passages`, and `Export report` remain disabled.
- PDF, DOCX, RTF, and OCR extractors are not implemented yet; only local `.txt` and `.md` files are extracted.
- Benchmarks remain unmeasured (`—`) until real model evaluation is performed in later phases.
