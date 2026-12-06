# LEXSIFT — Accuracy & Reliability Experiments (Phase 07)

## 1. Leak-Free Dataset Partitions (`research/build_phase07_partitions.py`)

Combined `calibration_v2.jsonl` (`436`) + `test_v2.jsonl` (`1,323`) = **`1,759`** deduplicated records (`0` exact or `5-gram` Jaccard `>= 0.5` overlap; `0` `group_key` overlap across splits; `release_holdout.jsonl` untouched):
- `phase07_dev_train.jsonl`: `974` records (model/feature fitting only)
- `phase07_dev_cal.jsonl`: `387` records (Platt calibration & `1%`-FPR threshold selection)
- `phase07_dev_eval.jsonl`: `398` records (`388` matched in precomputed logits; `229` AI / `169` Human — strictly held-out independent development evaluation)

## 2. Incremental Experiment Results on `phase07_dev_eval`

| Experiment | FPR (`<=1%`) | AI Recall (`>=80%`) | Precision | Human Spec. | Coverage (`>=75%`) | AUROC | ECE | Decision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Baseline** (Phase 03B Frozen INT8) | `0.0%` | `63.64%` | `100.0%` | `83.93%` | `76.03%` | `0.9676` | `0.0304` | **Kept as production baseline** |
| **Exp A**: Refitted Platt (`0.4968, -0.9905`) + `thr=0.9311` | `1.79%` | `75.00%` | `98.21%` | `83.33%` | `82.47%` | `0.9676` | `0.0324` | **Rejected** (FPR `> 1%`) |
| **Exp A + Guard** (`<50w` / dialogue abstain) | `1.79%` | `74.09%` | `98.19%` | `58.93%` | `70.10%` | `0.9676` | `0.0324` | **Rejected** (`<50w` abstain hurts coverage) |
| **Exp B**: Length-aware Platt | `1.79%` | `70.91%` | `98.11%` | `58.93%` | `68.04%` | `0.9668` | `0.0243` | **Rejected** (FPR `> 1%`, lower AUROC) |
| **Exp D**: RoBERTa + 5 Linguistic Features | `0.0%` | `67.73%` | `100.0%` | `59.52%` | `65.72%` | **`0.9691`** | **`0.0185`** | **Promising ECE/AUROC**; kept in research |
| **Exp E**: RoBERTa + TF-IDF Secondary Classifier | `1.19%` | `77.73%` | `98.84%` | `57.74%` | `70.62%` | `0.9673` | `0.0447` | **Rejected** (FPR `> 1%`, worse ECE) |
| **Exp F (FP32)**: RTX 4050 Top-4-Layer Fine-Tune | **`0.59%`** | **`81.66%`** | `99.47%` | **`89.35%`** | **`88.19%`** | **`0.9862`** | `0.0395` | **Strong FP32 candidate** |
| **Exp F (INT8)**: Dynamic INT8 ONNX (unrecalibrated) | `1.78%` | `83.41%` | — | `87.57%` | `88.19%` | `0.9826` | — | **Deferred** (INT8 FPR `1.78% > 1%`) |

## 3. Integrated Improvements

- **Dialogue Structure Guard (`src/inference/textPreprocessor.ts`)**: Extended `isDialogueOrShortFragment` to detect `#Person1#:` speaker-turn markers (addressing the `65.22%` FPR failure on `dialogsum`).
- **Passage Offset & 120-Window Safeguards (`src/inference/longDocumentAggregator.ts`)**: Verified original-text offsets across repeated text, Unicode, Markdown, and multi-page documents; enforced `< 75%` coverage abstention at the `120`-window limit.
- **Rejected Weight Replacement**: Preserved `cgupta21/lexsift-roberta-onnx-int8` as production baseline because Exp F's dynamic INT8 quantization shifted `max_prob_diff` to `0.5274` and FPR to `1.78%` without INT8-aware recalibration.
