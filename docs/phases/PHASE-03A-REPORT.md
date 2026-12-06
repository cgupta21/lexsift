# LEXSIFT — Phase 03A Report

## Production & Repository Context

- **Production URL (Owner-Confirmed)**: `https://lexsift.pages.dev` (Cloudflare Pages deployment verified live).
- **GitHub Repository**: `https://github.com/cgupta21/lexsift` (`main`).
- **UI & Production Inference Status**: Approved UI untouched; no production inference integrated in Phase 03A.

## Summary of Work Completed

1. **Isolated Research Environment**: Created `research/.venv` (excluded from Git via `.gitignore`) with Python 3.13.17, PyTorch `2.14.1+cu126` (RTX 4050 Laptop GPU), Transformers `5.26.0`, Datasets `5.2.0`, ONNX `1.23.2`, and ONNX Runtime `1.32.0`.
2. **Model & License Audit (`research/inspect_models.py`)**: Audited 8 candidate models across Hugging Face Hub; documented licenses, parameter counts, token limits, weight sizes, and label mappings in `MODEL-LICENSES.md` and `MODEL-EVALUATION.md`.
3. **Deduplicated Benchmark Suite (`research/build_benchmark_suite.py`)**: Built a `2,036`-sample deduplicated suite (`509` calibration, `1,527` test, `0` overlap) from `liamdugan/raid`, `yaful/MAGE` (`test`), `Hello-SimpleAI/HC3`, and `jhu-clsp/jfleg`.
4. **Genuine Local PyTorch Benchmarking (`research/run_benchmarks.py`)**: Evaluated all 6 available candidate detectors on GPU and CPU, computing accuracy, precision, recall, F1, AUROC, FPR, FNR, Recall@1%/5% FPR, confusion matrices, 95% CIs, RAM/VRAM, and latencies (`BENCHMARK-RESULTS.md`).
5. **Browser Feasibility (`research/test_browser_feasibility.py`)**: Tested ONNX opset 17 export and INT8 dynamic quantization, measuring model size, numerical parity, accuracy/AUROC retention, and CPU latency.

## Recommendation

**Recommended Primary Candidate for Phase 03B**: **`fakespot-ai/roberta-base-ai-text-detection-v1`** (Apache-2.0)

- **Why**:
  - Best uncontaminated overall accuracy (`0.8710`) and AUROC (`0.9593`, 95% CI `0.9505–0.9673`) across `1,527` test samples.
  - Lowest non-native English false-positive rate among strong detectors (`2.50%` on `jfleg` vs `39.17%` for `GeorgeDrayson/modernbert-ai-detection-raid-mage` and `35.83%` for `openai-roberta`).
  - Strongest academic/professional (`0.9985` AUROC) and long-text (`0.9989` AUROC) performance.
  - Quantizes cleanly to **119.67 MB ONNX INT8** with **zero AUROC/accuracy loss** (`0.9996` / `0.9550` on the 200-sample parity check) and **60.46 ms** CPU single-sample latency.
  - Permissive **Apache-2.0** license.

## Observed Limitations & Failures

1. **Short Text & MAGE Domain Shift**: `fakespot-ai/roberta-base-ai-text-detection-v1` degrades on short text (`<150` words: Acc `0.8003`, AUROC `0.8878`) and `mage_test` (`0.5978` Acc, `0.4533` FPR). Threshold calibration and an "Uncertain" band (especially for short inputs) are mandatory in Phase 03B+.
2. **Paraphrase Slice Gap**: Streaming the first 100k rows of `liamdugan/raid` yielded `114` adversarial/perturbed samples (`human_edited_like`) but `0` `paraphrase` rows; dedicated paraphrase evaluation is still needed.
3. **ModernBERT Quantization & Calibration Issues**: `rasbt/ai-text-detector-modernbert` had `0.8780` FNR and degraded under INT8 (`-0.0648` AUROC); `AICodexLab/answerdotai-ModernBERT-base-ai-detector` had `0.6340` FPR; `GeorgeDrayson/modernbert-ai-detection-raid-mage` had `32.22%` OOD FPR (`39.17%` on non-native English).
4. **Unavailable / Unlicensed Models**: `desklib/ai-text-detection-v1.01` was inaccessible; `Hello-SimpleAI/chatgpt-detector-roberta` lacked an explicit license and collapsed OOD (`0.5330` Acc).
5. **Cloudflare Pages 25 MiB Limit**: 119.67 MB INT8 ONNX weights exceed Cloudflare Pages' per-file limit and must be fetched client-side from Hugging Face Hub / Cloudflare R2 / GitHub Releases upon explicit user opt-in.
