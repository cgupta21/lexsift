# LEXSIFT — Browser Inference Report (Phase 04A)

## Selected Model & Runtime Stack

- **Model**: `fakespot-ai/roberta-base-ai-text-detection-v1` (Apache-2.0)
- **Revision**: `f9cdb14d1f8b105f597d80fa7b56f20c6ea0e9db`
- **Artifact**: `model_int8.onnx` (`125,487,506` bytes / `119.67 MB`, SHA-256 `b2302357b2e704b66ac5133032169d55b39cf88d068c3244388dab29b22dc051`)
- **Pinned Browser Dependencies**: `onnxruntime-web@1.31.1`, `@huggingface/transformers@4.3.2`
- **Execution Architecture**: Dedicated ES module Web Worker (`src/workers/inferenceWorker.ts`) with lazy runtime loading, single-threaded WASM (`ort.env.wasm.numThreads = 1`), WebGPU probe + automatic WASM fallback, `AbortController` cancellation, and `session.release()` / `worker.terminate()` cleanup.

## INT8 Platt Calibration Validation (`research/generate_browser_fixtures.py`)

Validated on the full Phase 03B held-out `test_v2` set (`n = 1,289`) using full-precision Platt parameters (`coef = 0.5552`, `intercept = -0.8457`, `thr_ai = 0.9769`, `thr_human = 0.2907`):

- **Brier Score**: `0.0723` (vs PyTorch FP32 `0.0717`)
- **ECE (10 bins)**: `0.0249` (vs PyTorch FP32 `0.0214`)
- **AUROC**: `0.9614` (vs PyTorch FP32 `0.9632`)
- **All Lengths (`n = 1,289`)**: Achieved FPR **`0.36%`** (`0.0036`), AI Recall `62.76%` (`0.6276`), Classification Coverage `75.41%` (`0.7541`).
- **Recommended Length (`>= 50` words, `n = 1,091`)**: Achieved FPR **`0.49%`** (`0.0049`), AI Recall `66.28%` (`0.6628`).

## Cross-Browser E2E Measurements (`e2e/browser_inference.spec.ts`)

Tested against the local production bundle (`VITE_ENABLE_EXPERIMENTAL_INFERENCE=true`) on `127.0.0.1:4179`:

| Browser | WASM Init + SHA-256 | Cold Latency | Warm Latency | `long_ai_style_ge150` (Browser vs Py) | `medium_human_50_149` (Browser vs Py) | External Requests | Console/Page Errors |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Chromium** | `1,805 ms` | `880 ms` | `50 ms` | `0.987` vs `0.987895` (`AI-LIKE`) | `0.987` vs `0.976696` (`AI-LIKE`) | `0` | `0` |
| **Firefox** | `1,799 ms` | `878 ms` | `34 ms` | `0.987` vs `0.987895` (`AI-LIKE`) | `0.987` vs `0.976696` (`AI-LIKE`) | `0` | `0` |
| **WebKit** | `2,456 ms` | `949 ms` | `72 ms` | `0.987` vs `0.987895` (`AI-LIKE`) | `0.987` vs `0.976696` (`AI-LIKE`) | `0` | `0` |

### WebGPU Evaluation (Chromium)

- When `webgpu` was selected in headless Chromium, `onnxruntime-web` reported `Failed to get GPU adapter. You may need to enable flag "--enable-unsafe-webgpu" if you are using Chrome.` and **fell back gracefully to WASM** in `1,653 ms` (SHA-256 verified) with zero unhandled exceptions.
- **Conclusion**: WASM is the reliable cross-browser baseline across Chromium, Firefox, and WebKit (`34–72 ms` warm latency); WebGPU remains opportunistic with automatic WASM fallback.

## External Distribution Feasibility (Preview for Phase 04B)

- **Cloudflare Pages**: Cannot host `model_int8.onnx` (`119.67 MB`) directly in `dist/` due to the 25 MiB per-file limit (note: `onnxruntime-web` `.wasm` binaries in `dist/assets/` are also `26.86 MB` and `29.52 MB` when bundled, so Phase 04B should serve `.wasm` from CDN or keep WASM assets under 25 MiB).
- **Zero-Cost Options**: Hugging Face Hub public model repo (CORS enabled, Apache-2.0 compatible) or Cloudflare R2 free tier (10 GB/month, zero egress, configurable CORS).
