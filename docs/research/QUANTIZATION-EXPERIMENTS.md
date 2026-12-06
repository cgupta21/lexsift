# LEXSIFT — Quantization Recovery Experiments (Phase 07A)

Evaluated on **all `387` `phase07_dev_cal`** (calibration & `1%`-FPR threshold selection) and **all `398` `phase07_dev_eval`** (`169` human, `229` AI) records via native ONNX Runtime CPU:

| Candidate | Size (`MiB`) | Mean / p95 Latency (`ms`) | Cal Method | `max_prob_diff` | FPR (`<=1%`) | AI Recall (`>=80%`) | Human Spec. | Coverage (`>=75%`) | AUROC | ECE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **FP32 Baseline** (Fine-tuned) | `475.79` | — | Platt | `0.0000` | `0.59%` | `81.66%` | `89.35%` | `88.19%` | `0.9862` | `0.0395` |
| **C0: Dynamic INT8** (Recalibrated) | `119.74` | `103.1 / —` | Platt | `0.4986` | `1.78%` | `82.97%` | `86.98%` | `87.44%` | `0.9826` | `0.0347` |
| **C0: Dynamic INT8** (Recalibrated) | `119.74` | `103.1 / —` | Temp / Iso | — | `1.78%` | `82.97%` | `86.98% / 81.66%` | `87.44% / 83.92%` | `0.9826 / 0.9783` | `0.0593 / 0.0317` |
| **C1: Per-Channel INT8** | `120.02` | `103.3 / —` | Platt / Iso | `0.4351` | `2.37%` | `82.53%` | `87.57%` | `87.94%` | `0.9835 / 0.9784` | `0.0336 / 0.0368` |
| **C2: Selective** (`excl. emb+L10+L11+cls`) | **`272.02`** | `114.6 / —` | Platt | `0.3792` | `1.18%` | `82.10%` | `88.17%` | `87.94%` | `0.9847` | `0.0300` |
| **C2: Selective** (`excl. emb+L10+L11+cls`) | **`272.02`** | `114.6 / —` | Isotonic | — | **`0.59%`** | `81.22%` | `88.17%` | `87.19%` | `0.9783` | `0.0283` |
| **C3: Selective** (`excl. L11+cls`) | `140.23` | — | Platt / Iso | `0.4019` | `2.37%` | `82.53%` | `87.57%` | `87.94%` | `0.9835 / 0.9785` | `0.0346 / 0.0390` |
| **C4: Selective** (`excl. L10+L11+cls`) | `160.44` | — | Platt / Iso | `0.4055` | `2.37%` | `82.53%` | `86.98% / 85.80%` | `87.69% / 87.19%` | `0.9835 / 0.9782` | `0.0341 / 0.0342` |

## Acceptance Decision

- **No quantized fine-tuned candidate met all acceptance targets**: every compact (`<= 150 MiB`) candidate (`C0`, `C1`, `C3`) exhibited `1.78%–2.37%` FPR (`> 1.0%`), while `C2` (Isotonic, `0.59%` FPR) required `272.02 MiB` (exceeding the `~150 MiB` browser budget).
- Per Phase 07A Section 5 & Section 8, **the existing validated production baseline (`cgupta21/lexsift-roberta-onnx-int8`, `119.67 MiB`) is retained**.
