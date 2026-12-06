# LEXSIFT — Final Model Optimization (Phase 07B)

## 1. Targeted Failure Analysis of C0 (`119.74 MiB`)

- **C0's `3` False Positives on `phase07_dev_eval` (`3/169 = 1.78%`)**:
  1. `mage_test:pubmed` (`103` words, `prob_int8 = 0.9803`): dense biomedical prose (`RNA sequencing`, `STAT5A`/`STAT5B`).
  2. `mage_test:cnn` (`476` words, `prob_int8 = 0.9422`): formal news reporting (`survey shows`).
  3. `mage_test:xsum` (`396` words, `prob_int8 = 0.9241`): formal science/news reporting (`diagnosing the condition`).
- **Missing Coverage**: Under `C0` (`thr_ai = 0.8873, thr_h = 0.2058`), `12.56%` (`50/398`) fell in `Uncertain` (`coverage = 87.44%`); under `C2` (Isotonic, `272.02 MiB`), `12.81%` (`51/398`) fell in `Uncertain` (`coverage = 87.19%`).

## 2. Final Optimization Experiments (`research/phase07b_final_experiments.py`)

Evaluated on `phase07_dev_cal` (`n = 387`, threshold selection) -> `phase07_dev_eval` (`n = 398`, `169` human, `229` AI):

| Experiment | Size (`MiB`) | FPR (95% CI) | AI Recall (95% CI) | Precision | Human Spec. | Coverage | AUROC | ECE | Decision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **B1: Conservative C0 INT8** (`0`-FP cal thr `0.9372`) | `119.74` | `1.18%` (`[0.33%, 4.21%]`) | `80.79%` (`[75.19%, 85.36%]`) | `98.93%` | `86.98%` | `85.93%` | `0.9826` | `0.0347` | **Rejected** (`FPR > 1%`) |
| **B2: C0 INT8 + Exp D Linguistic** (`0`-FP thr `0.9992`) | `119.74` | `0.59%` (`[0.10%, 3.28%]`) | `79.48%` (`[73.78%, 84.20%]`) | `99.45%` | `85.21%` | `83.92%` | `0.9836` | `0.0601` | **Rejected** (`Recall < 80%`, `ECE 0.0601`) |
| **B3: Static INT8 QDQ** (`100` cal samples) | `119.75` | `0.0%` (`[0.0%, 2.22%]`) | `1.31%` (`[0.45%, 3.78%]`) | `100.0%` | `1.18%` | `3.27%` | `0.4582` | `0.0276` | **Rejected** (Attention collapsed) |

### B1 Per-Slice Breakdown (`phase07_dev_eval`, `n = 398`)

- `human` (`n=97`): FPR `0.0%` (`[0.0%, 3.81%]`), specificity `100.0%`, coverage `100.0%`.
- `non_native_english` (`n=29`): FPR `0.0%` (`[0.0%, 11.70%]`), specificity `100.0%`, coverage `100.0%`.
- `mage_human` (`n=43`): FPR **`4.65%`** (`[1.28%, 15.46%]`), specificity `48.84%`, coverage `53.49%`.
- `ai_clean` (`n=99`): recall `98.99%` (`[94.50%, 99.82%]`).
- `machine_perturbed_ai` (`n=19`): recall `100.0%` (`[83.18%, 100.0%]`).
- `paraphrased_ai` (`n=37`): recall `94.59%` (`[82.30%, 98.50%]`).
- `human_edited_ai` (`n=29`): recall `62.07%` (`[44.00%, 77.31%]`).
- `mage_ai` (`n=45`): recall `33.33%` (`[21.36%, 47.93%]`).
