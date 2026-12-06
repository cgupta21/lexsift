# LEXSIFT — Quantization Analysis (Phase 07A)

## 1. Baseline Metric Reconciliation (`5.58%` vs `0.0%` & `388` vs `398` Records)

- **Why `388` of `398` records matched in Phase 07**: `calibration_v2_predictions.jsonl` (`429`) and `test_v2_predictions.jsonl` (`1,289`) totaled `1,718` records out of `1,759` (`7` skipped in `cal` + `34` skipped in `test` during Phase 03B `clean_text`/hash matching). The `10` unmatched `phase07_dev_eval` records comprised `6` `ai_clean`, `3` `machine_perturbed_ai`, and `1` `human` (`117–442` words). In Phase 07A, **all `398` `phase07_dev_eval` and `387` `phase07_dev_cal` records** were scored directly via ONNX without exclusions.
- **Why baseline `test_v2` FPR was `5.58%` vs `0.0%` on `phase07_dev_eval`**: Phase 03B's `thrAiLike = 0.9769` was fit on `calibration_v2`, whereas `test_v2` concentrated out-of-distribution `mage_test:dialogsum` (`15/23` FP), `mage_test:roct` (`5/11` FP), and `mage_test:pubmed` (`4/28` FP).

## 2. FP32 vs INT8 Drift Root Cause (`research/results/phase07a_quantization_results.json`)

- **Overall Disagreement**: Dynamic INT8 quantization (`model_int8.onnx`, `119.74 MB`) recalibrated directly on `phase07_dev_cal` (`coef=0.7028, intercept=-2.1879, thr_ai=0.8873`) produced **`5` classification disagreements out of `398`** (`1.26%`) vs FP32 (`475.79 MB`): `['paraphrased_ai', 'mage_ai', 'mage_ai', 'mage_human', 'mage_human']`.
- **False Positive Drift**: All `3` INT8 false positives on `phase07_dev_eval` (`3/169` = **`1.78%` FPR**) occurred in `mage_human`, compared to `1/169` (`0.59%`) in FP32.
- **Sensitive Operators**: Excluding only `classifier` + `layer.11` (`140.23 MB`) or `layer.10+11+classifier` (`160.44 MB`) did **not** eliminate the `mage_human` FPR drift (`2.37%` FPR). Only excluding `embeddings` alongside `layer.10+11+classifier` (`272.02 MB`) reduced `max_prob_diff` from `0.4986` -> `0.3792` and restored `0.59%` FPR (under Isotonic calibration), demonstrating that RoBERTa's `50,265 x 768` embedding table (`~147 MB` FP32) and lower-layer activations carry the sensitivity driving `mage_human` boundary flips.
