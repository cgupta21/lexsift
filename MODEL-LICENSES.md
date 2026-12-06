# LEXSIFT — Model & Dataset Licenses (Phase 03A)

## Candidate Models

| Model ID | Architecture | License | Explicit License Status | Commercial / Distribution Notes |
| --- | --- | --- | --- | --- |
| `fakespot-ai/roberta-base-ai-text-detection-v1` | RoBERTa-base (124.6M) | `apache-2.0` | Verified on HF Hub | Permissive; allows redistribution, quantization, and browser deployment with attribution & NOTICE preservation. |
| `rasbt/ai-text-detector-modernbert` | ModernBERT-base (149.6M) | `apache-2.0` | Verified on HF Hub | Permissive; allows redistribution and quantization. |
| `AICodexLab/answerdotai-ModernBERT-base-ai-detector` | ModernBERT-base (149.6M) | `apache-2.0` | Verified on HF Hub | Permissive; generic `LABEL_0`/`LABEL_1` config requires explicit label mapping. |
| `GeorgeDrayson/modernbert-ai-detection-raid-mage` | ModernBERT-base (149.6M) | `apache-2.0` | Verified on HF Hub | Permissive; trained on RAID & MAGE (cannot use RAID/MAGE as uncontaminated test). |
| `openai-community/roberta-base-openai-detector` | RoBERTa-base (125.2M) | `mit` | Verified on HF Hub | Permissive; note inverted labels (`0=Fake`, `1=Real`). |
| `andreas122001/roberta-academic-detector` | RoBERTa-base (124.6M) | `openrail` | Verified on HF Hub | Responsible AI License (use-based restrictions apply). |
| `Hello-SimpleAI/chatgpt-detector-roberta` | RoBERTa-base (124.6M) | Undeclared (`None`) | Missing explicit license | **Not recommended for production** due to missing explicit model-card license and HC3-only scope. |
| `desklib/ai-text-detection-v1.01` | — | Unavailable | Repository inaccessible (`404`/gated) | Excluded from local evaluation. |

## Benchmark Datasets Used

- `liamdugan/raid` (RAID): Publicly accessible benchmark corpus for machine-generated text detection across domains and adversarial perturbations.
- `yaful/MAGE`: Publicly accessible machine-generated text benchmark (`test` split used).
- `Hello-SimpleAI/HC3`: Human-ChatGPT Comparison Corpus (`all.jsonl`).
- `jhu-clsp/jfleg`: Public English learner (ESL) correction corpus used strictly as a human-written non-native English false-positive stress test.
