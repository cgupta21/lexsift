# LEXSIFT — Phase 04A Report

## Summary

Phase 04A implemented genuine client-side browser inference for `fakespot-ai/roberta-base-ai-text-detection-v1` (INT8 ONNX, `119.67 MB`, revision `f9cdb14d1f8b105f597d80fa7b56f20c6ea0e9db`) inside a dedicated Web Worker using `onnxruntime-web@1.31.1` and `@huggingface/transformers@4.3.2`, gated behind `VITE_ENABLE_EXPERIMENTAL_INFERENCE=true` so the public production build keeps experimental inference disabled.

## Implemented Components

- **Model Manifest & Feature Flag**: [public/model-manifest.json](file:///c:/CG_PROJECT/Lexsift/public/model-manifest.json), [src/inference/modelManifest.ts](file:///c:/CG_PROJECT/Lexsift/src/inference/modelManifest.ts).
- **Preprocessing, Calibration & Safeguards**: [src/inference/textPreprocessor.ts](file:///c:/CG_PROJECT/Lexsift/src/inference/textPreprocessor.ts) (Fakespot `clean_text` parity, Platt calibration `0.5552 / -0.8457`, `<50` word abstention, `50–149` word warning, non-Latin script check, dialogue/fragment safeguard, truncation coverage).
- **Web Worker & Main-Thread Engine**: [src/workers/inferenceWorker.ts](file:///c:/CG_PROJECT/Lexsift/src/workers/inferenceWorker.ts), [src/inference/browserInferenceEngine.ts](file:///c:/CG_PROJECT/Lexsift/src/inference/browserInferenceEngine.ts), [src/hooks/useBrowserInference.ts](file:///c:/CG_PROJECT/Lexsift/src/hooks/useBrowserInference.ts).
- **UI Integration (Feature-Gated)**: [src/components/EngineView.tsx](file:///c:/CG_PROJECT/Lexsift/src/components/EngineView.tsx), [src/components/InputPanel.tsx](file:///c:/CG_PROJECT/Lexsift/src/components/InputPanel.tsx), [src/components/ResultsPanel.tsx](file:///c:/CG_PROJECT/Lexsift/src/components/ResultsPanel.tsx), [src/components/LexicalEngineCanvas.tsx](file:///c:/CG_PROJECT/Lexsift/src/components/LexicalEngineCanvas.tsx) (UI unchanged when flag is `false`).
- **Parity Fixtures & Validation**: [research/generate_browser_fixtures.py](file:///c:/CG_PROJECT/Lexsift/research/generate_browser_fixtures.py) → [research/fixtures/browser_parity_fixtures.json](file:///c:/CG_PROJECT/Lexsift/research/fixtures/browser_parity_fixtures.json), [research/results/int8_calibration_validation.json](file:///c:/CG_PROJECT/Lexsift/research/results/int8_calibration_validation.json).

## Verification Results

1. **TypeScript (`npm run typecheck`)**: Passed (`0` errors).
2. **ESLint (`npm run lint`)**: Passed (`0` errors, `0` warnings).
3. **Unit Tests (`npm test`)**: Passed — `5` test files, `11/11` tests passed (including Python-to-browser `cleanText`, softmax, Platt calibration, and input safeguard parity).
4. **Cross-Browser E2E (`playwright.experimental.config.ts`)**: Passed in **Chromium, Firefox, and WebKit** (`3/3` passed in `36.2s`):
   - Verified SHA-256 integrity, WASM init (`1.8–2.5s`), cold (`878–949 ms`) and warm (`34–72 ms`) latency, WebGPU fallback to WASM in Chromium, `<50` word abstention, `>512` token coverage reporting, worker unload cleanup, `0` external network requests, and `0` console/page errors.
5. **Public Production Build (`npm run build`)**: Passed with `EXPERIMENTAL_INFERENCE_ENABLED = false`.

## Remaining Limitations (Deferred to Phase 04B)

- Persistent browser caching (IndexedDB / Cache API) and external zero-cost CDN hosting for `model_int8.onnx` (`119.67 MB`) and `ort-wasm` `.wasm` assets (`>25 MiB` in `dist/assets/`) are not yet wired for public Cloudflare Pages deployment.
- Live hardware WebGPU adapter execution requires a GPU-enabled browser context (headless Chromium fell back to WASM).
- `medium_human_50_149` (a 77-word literary/human prose fixture) was scored `0.987` (`AI-like`) by the model, illustrating the known elevated FPR on `50–149` word texts documented in Phase 03B.
