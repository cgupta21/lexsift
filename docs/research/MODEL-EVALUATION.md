# LEXSIFT — Model Evaluation (Phase 03A)

## Candidate Model Metadata (`research/inspect_models.py`)

| Model ID | Available | Params | Repo Weight Size | Max Tokens | `id2label` | Prebuilt ONNX |
| --- | --- | --- | --- | --- | --- | --- |
| `fakespot-ai/roberta-base-ai-text-detection-v1` | Yes | 124,647,170 | 951.09 MB (`safetensors` + `bin`; ~475.5 MB single) | 514 (512 eff.) | `{'0': 'Human', '1': 'AI'}` | No |
| `rasbt/ai-text-detector-modernbert` | Yes | 149,606,402 | 285.37 MB (BF16) | 8,192 | `{'0': 'HUMAN', '1': 'AI'}` | No |
| `AICodexLab/answerdotai-ModernBERT-base-ai-detector` | Yes | 149,606,402 | 570.72 MB (FP32) | 8,192 | `None` (`LABEL_0`/`LABEL_1`) | No |
| `GeorgeDrayson/modernbert-ai-detection-raid-mage` | Yes | 149,606,402 | 570.72 MB (FP32) | 8,192 | `None` (`LABEL_0`/`LABEL_1`) | No |
| `openai-community/roberta-base-openai-detector` | Yes | 125,237,762 | 955.56 MB (`safetensors` + `bin`; ~477.8 MB single) | 514 (512 eff.) | `{'0': 'Fake', '1': 'Real'}` | No |
| `Hello-SimpleAI/chatgpt-detector-roberta` | Yes | 124,647,170 | 475.56 MB | 514 (512 eff.) | `{'0': 'Human', '1': 'ChatGPT'}` | No |
| `andreas122001/roberta-academic-detector` | Yes | 124,647,684 | 951.08 MB | 514 (512 eff.) | `{'0': 'human-produced', '1': 'machine-generated'}` | No |
| `desklib/ai-text-detection-v1.01` | No | — | — | — | — | — |

## Label & Tokenization Verification

- `openai-community/roberta-base-openai-detector` uses **inverted labels** (`0 = Fake`, `1 = Real`), verified via `config.json` and calibration polarity (`human_mean = 0.114`, `ai_mean = 0.517` for `index=0`).
- `AICodexLab/answerdotai-ModernBERT-base-ai-detector` and `GeorgeDrayson/modernbert-ai-detection-raid-mage` omit semantic `id2label` names (`LABEL_0` / `LABEL_1`); calibration polarity confirmed `index=1` corresponds to AI for both.
- RoBERTa models truncate at 512 tokens (requiring chunked windowing in Phase 03B+ for long documents), whereas ModernBERT supports up to 8,192 tokens natively (benchmarked at 1,024 tokens).

## Browser Feasibility (`research/test_browser_feasibility.py`)

Measured on `n=200` test samples using ONNX opset 17 export and `onnxruntime` dynamic INT8 quantization (`CPUExecutionProvider`):

| Model | PyTorch FP32 AUROC / Acc | ONNX FP32 Size | ONNX FP32 AUROC / Acc | ONNX FP32 CPU Latency | ONNX INT8 Size | ONNX INT8 AUROC / Acc | INT8 Mean Abs Diff | ONNX INT8 CPU Latency |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `fakespot-ai/roberta-base-ai-text-detection-v1` | `0.9996` / `0.9550` | 475.75 MB | `0.9996` / `0.9550` | 119.90 ms | **119.67 MB** | **`0.9996` / `0.9550`** | `0.014434` | **60.46 ms** |
| `rasbt/ai-text-detector-modernbert` | `0.8293` / `0.7650` | 571.33 MB | `0.8293` / `0.7650` | 169.28 ms | 143.73 MB | `0.7645` / `0.7800` | `0.123284` | 101.38 ms |
| `openai-community/roberta-base-openai-detector` | `0.9853` / `0.9550` | 475.75 MB | `0.9853` / `0.9550` | 121.01 ms | 119.67 MB | `0.9857` / `0.9600` | `0.013085` | 57.99 ms |

### Key Browser & Distribution Findings

1. **Quantization Robustness**: `fakespot-ai/roberta-base-ai-text-detection-v1` compresses from 475.75 MB to **119.67 MB** in INT8 with **zero AUROC/accuracy loss** and a **~2x CPU speedup** (`60.46 ms`), whereas `rasbt/ai-text-detector-modernbert` suffered a **-0.0648 AUROC drop** under dynamic INT8 quantization.
2. **Transformers.js / WASM / WebGPU**: RoBERTa-base ONNX models are maturely supported in `@huggingface/transformers` (Transformers.js v3) across both **WASM** (universal fallback) and **WebGPU** (GPU acceleration when exposed).
3. **Zero-Cost Cloudflare Pages Distribution**: Cloudflare Pages enforces a **25 MiB per-file static asset limit**, so a 119.67 MB ONNX INT8 model **cannot** be bundled in `dist/`. The zero-cost compatible strategy is hosting the quantized ONNX model and tokenizer on **Hugging Face Hub** (or **Cloudflare R2** free tier, 10 GB/month, or **GitHub Releases**), loaded directly by the browser via Transformers.js with browser Cache API / IndexedDB persistence after the user explicitly opts in from `Engine manager`.
