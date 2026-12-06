# LEXSIFT — Model Comparison (Phase 07)

| Candidate | Format / Size | Mean Latency | FPR (`dev_eval`) | AI Recall (`dev_eval`) | Human Spec. (`dev_eval`) | Coverage | AUROC | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Production Candidate** (`fakespot-roberta-int8`, Phase 03B Platt) | INT8 ONNX (`119.67 MB`) | `~108 ms` CPU / `~1.1s` per WASM window | **`0.0%`** | `63.64%` (`85.54%` on `test_v2`) | `83.93%` | `76.03%` | `0.9676` | **Preserved** (validated, `0%` FPR on `dev_eval` & Phase 06 long docs) |
| **Exp F FP32** (RTX 4050 fine-tuned top 4 layers) | PyTorch / ONNX FP32 (`475.79 MB`) | GPU `68s` train | `0.59%` | **`81.66%`** | **`89.35%`** | **`88.19%`** | **`0.9862`** | **Too large for browser** (`475.79 MB > 25 MiB` / cache budget) |
| **Exp F INT8** (Dynamic INT8 ONNX export) | INT8 ONNX (`119.74 MB`) | `103.11 ms` mean | `1.78%` | `82.97%` | `86.98%` | `87.44%` | `0.9826` | **Not promoted** (INT8 recalibrated FPR `1.78% > 1%`) |
| **Exp F Selective INT8** (`excl. emb+L10+L11+cls`, Isotonic) | INT8 ONNX (`272.02 MB`) | `114.55 ms` mean | **`0.59%`** | **`81.22%`** | `88.17%` | `87.19%` | `0.9783` | **Not promoted** (`272.02 MB` exceeds `150 MiB` browser budget) |
| **B1: Conservative C0 INT8** (`0`-FP cal thr `0.9372`) | INT8 ONNX (`119.74 MB`) | `103.11 ms` mean | `1.18%` | `80.79%` | `86.98%` | `85.93%` | `0.9826` | **Not promoted** (`FPR 1.18% > 1%`) |
| **B2: C0 INT8 + Exp D Linguistic** (`thr 0.9992`) | INT8 ONNX (`119.74 MB`) | — | `0.59%` | `79.48%` | `85.21%` | `83.92%` | `0.9836` | **Not promoted** (`Recall < 80%`, `ECE 0.0601`) |
| **B3: Static INT8 QDQ** (`100` cal samples) | INT8 ONNX (`119.75 MB`) | `251.14 ms` mean | `0.0%` | `1.31%` | `1.18%` | `3.27%` | `0.4582` | **Rejected** (Static QDQ attention collapse) |

## Selection Decision

Keep the validated `cgupta21/lexsift-roberta-onnx-int8` model + Phase 03B Platt calibration as the active browser model. Phase 07A confirmed that compact (`<= 150 MiB`) post-training quantized variants of Exp F exceed `1%` FPR (`1.78%–2.37%`) on `phase07_dev_eval`, while embedding-excluded selective quantization (`272.02 MB`) exceeds browser size limits (`QUANTIZATION-ANALYSIS.md`, `QUANTIZATION-EXPERIMENTS.md`).
