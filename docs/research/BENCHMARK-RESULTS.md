# LEXSIFT — Benchmark Results (Phase 03A)

## Environment & Dataset Audit

- **Hardware**: NVIDIA GeForce RTX 4050 Laptop GPU (6,141 MiB VRAM, CUDA), local CPU single-sample latency measured separately.
- **Software**: Python 3.13.17, PyTorch `2.14.1+cu126`, Transformers `5.26.0`, ONNX Runtime `1.32.0`.
- **Dataset Construction (`research/build_benchmark_suite.py`)**:
  - Raw collected: `2,040` samples across `liamdugan/raid`, `yaful/MAGE` (`test` split), `Hello-SimpleAI/HC3` (`all.jsonl`), and `jhu-clsp/jfleg` (`test` split).
  - Global normalized-text SHA-256 deduplication removed `4` duplicates -> `2,036` unique samples.
  - Disjoint stratified split: **Calibration = 509 samples**, **Test = 1,527 samples** (`0` overlap).
  - Test distribution: `raid` (`657`), `mage_test` (`450`), `hc3` (`300`), `jfleg` (`120`); `765` Human / `762` AI; `741` Short (<150 words) / `786` Long (>=150 words); `1,028` Academic/Professional; `262` Unseen Generators; `120` Non-Native English (ESL human); `114` Perturbed/Human-edited-like AI.

## Overall Test Performance (`n = 1,527`, threshold = `0.5`)

| Model | Acc (95% CI) | Prec | Rec | F1 | AUROC (95% CI) | FPR (95% CI) | FNR (95% CI) | R@1%FPR (Cal / Oracle) | R@5%FPR (Cal / Oracle) | CPU Mean (p95) | GPU ms/sample | Peak VRAM / RAM Δ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `fakespot-ai/roberta-base-ai-text-detection-v1` | **0.8710** (`0.8532–0.8869`) | 0.8553 | 0.8924 | **0.8735** | **0.9593** (`0.9505–0.9673`) | 0.1503 (`0.1268–0.1774`) | 0.1076 (`0.0875–0.1316`) | `0.7388` / `0.7625` | `0.8071` / `0.8136` | **125.92 ms** (373.69 ms) | 15.76 ms | 753.0 MB / 239.7 MB |
| `GeorgeDrayson/modernbert-ai-detection-raid-mage` *(RAID/MAGE contaminated)* | `0.9260`* (`0.9118–0.9381`) | 0.8717 | 0.9987 | 0.9309* | `0.9966`* (`0.9946–0.9984`) | 0.1464 (`0.1231–0.1732`) | 0.0013 | `0.9803`* / `0.9423`* | `0.9895`* / `0.9869`* | 230.22 ms (606.28 ms) | 37.19 ms | 1,158.7 MB / 24.4 MB |
| `openai-community/roberta-base-openai-detector` | `0.7197` (`0.6967–0.7417`) | 0.8436 | 0.5381 | 0.6571 | `0.7940` (`0.7703–0.8158`) | 0.0993 (`0.0801–0.1226`) | 0.4619 | `0.4239` / `0.3819` | `0.5039` / `0.5026` | 125.42 ms (380.69 ms) | 16.07 ms | 752.5 MB / 32.7 MB |
| `Hello-SimpleAI/chatgpt-detector-roberta` *(HC3 contaminated)* | `0.6228`* (`0.5982–0.6468`) | 0.7541 | 0.3622 | 0.4894 | `0.7183`* (`0.6940–0.7434`) | 0.1176 (`0.0967–0.1424`) | 0.6378 | `0.1509` / `0.1706` | `0.2913` / `0.3084` | 124.81 ms (374.35 ms) | 16.14 ms | 752.5 MB / 0.0 MB |
| `AICodexLab/answerdotai-ModernBERT-base-ai-detector` | `0.5783` (`0.5533–0.6028`) | 0.5542 | 0.7913 | 0.6519 | `0.6825` (`0.6558–0.7112`) | **0.6340** (`0.5993–0.6674`) | 0.2087 | `0.2769` / `0.1076` | `0.3845` / `0.3451` | 197.52 ms (599.90 ms) | 36.93 ms | 1,158.7 MB / 28.3 MB |
| `rasbt/ai-text-detector-modernbert` | `0.5232` (`0.4982–0.5482`) | 0.6118 | 0.1220 | 0.2035 | `0.6068` (`0.5787–0.6352`) | 0.0771 (`0.0603–0.0982`) | **0.8780** | `0.0118` / `0.0118` | `0.0630` / `0.0879` | 137.97 ms (472.98 ms) | 15.17 ms | 694.1 MB / 27.8 MB |

*\* Asterisk marks models evaluated on datasets included in their own training corpora.*

### Confusion Matrices (`[[TN, FP], [FN, TP]]` at `0.5` threshold)
- `fakespot-ai/roberta-base-ai-text-detection-v1`: `TN=650, FP=115, FN=82, TP=680`
- `GeorgeDrayson/modernbert-ai-detection-raid-mage`: `TN=653, FP=112, FN=1, TP=761`
- `openai-community/roberta-base-openai-detector`: `TN=689, FP=76, FN=352, TP=410`
- `Hello-SimpleAI/chatgpt-detector-roberta`: `TN=675, FP=90, FN=486, TP=276`
- `AICodexLab/answerdotai-ModernBERT-base-ai-detector`: `TN=280, FP=485, FN=159, TP=603`
- `rasbt/ai-text-detector-modernbert`: `TN=706, FP=59, FN=669, TP=93`

## Uncontaminated Out-of-Distribution (OOD) Check

- `GeorgeDrayson/modernbert-ai-detection-raid-mage` (excluding RAID & MAGE -> `hc3` + `jfleg`, `n=420`): Accuracy drops to **`0.7929`** (`0.7515–0.8289`) and FPR jumps to **`32.22%`** (`87/270` human samples flagged as AI, including `39.17%` on `jfleg` non-native English).
- `Hello-SimpleAI/chatgpt-detector-roberta` (excluding HC3 -> `n=1,227`): Accuracy drops to **`0.5330`** (`0.5050–0.5608`), AUROC **`0.5742`**.

## Slice Analysis (`fakespot-ai/roberta-base-ai-text-detection-v1`)

| Slice | `n` | Accuracy / Metric | AUROC | FPR (Human) | Recall (AI) |
| --- | --- | --- | --- | --- | --- |
| `academic_professional` | 1,028 | Acc `0.9553` | `0.9985` | `0.0876` | `0.9944` |
| `non_native_english` (`jfleg`) | 120 | Human-only | — | **`0.0250`** (`0.0085–0.0709`) | — |
| `unseen_generator` | 262 | AI-only | — | — | `0.9924` (`0.9726–0.9979`) |
| `human_edited_like` (RAID perturbations) | 114 | AI-only | — | — | `1.0000` (`0.9674–1.0000`) |
| `short` (<150 words) | 741 | Acc `0.8003` | `0.8878` | `0.1654` | `0.7589` |
| `long` (>=150 words) | 786 | Acc `0.9377` | `0.9989` | `0.1333` | `0.9977` |
| `raid` | 657 | Acc `0.9939` | `0.9999` | `0.0037` | `0.9922` |
| `hc3` | 300 | Acc `0.9700` | `0.9992` | `0.0600` | `1.0000` |
| `mage_test` | 450 | Acc `0.5978` | `0.6845` | `0.4533` | `0.6489` |

*Note on `paraphrased` slice*: Shuffled streaming of the first 100,000 rows of `liamdugan/raid` yielded `114` perturbed/adversarial samples (`human_edited_like`) but `0` `attack == 'paraphrase'` rows; dedicated paraphrase evaluation remains a gap to address in Phase 03B calibration.
