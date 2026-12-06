# Calibration & Uncertainty Report (Phase 03B)

## Methodology (`research/calibrate_detector.py`)

- **Calibration Split**: `calibration_v2` (`n = 436` raw, disjoint by `group_key` from `test_v2` and `release_holdout`).
- **Selection Protocol**: 5-fold `GroupKFold` cross-validation on `calibration_v2` only. Final test set (`test_v2`, `n = 1,289` valid after cleaning) was never used for fitting or threshold selection.
- **Methods Evaluated**: Uncalibrated softmax, Temperature scaling (`T = 1.8838`), Platt scaling (`coef = 0.5552`, `intercept = -0.8457`), and Isotonic regression.

## Calibration Comparison

| Method | Cal CV Brier | Cal CV ECE | Test Brier | Test ECE | Test AUROC |
| --- | --- | --- | --- | --- | --- |
| Uncalibrated | `0.0715` | `0.0507` | `0.0824` | `0.0648` | `0.9632` |
| Temperature Scaling (`T=1.8838`) | `0.0685` | `0.0548` | `0.0779` | `0.0535` | `0.9632` |
| **Platt Scaling** *(Selected)* | **`0.0646`** | **`0.0300`** | **`0.0717`** | **`0.0214`** | `0.9632` |
| Isotonic Regression | `0.0673` | `0.0330` | `0.0729` | `0.0368` | `0.9612` |

## Platt Reliability Diagram (`test_v2`, `n = 1,289`)

| Probability Bin | Count | Mean Predicted | Empirical Positive Fraction |
| --- | --- | --- | --- |
| `0.0–0.1` | 401 | `0.0366` | `0.0549` |
| `0.1–0.2` | 78 | `0.1375` | `0.1410` |
| `0.2–0.3` | 33 | `0.2500` | `0.2424` |
| `0.3–0.4` | 26 | `0.3470` | `0.4231` |
| `0.4–0.5` | 27 | `0.4476` | `0.5556` |
| `0.5–0.6` | 22 | `0.5518` | `0.5909` |
| `0.6–0.7` | 29 | `0.6459` | `0.5172` |
| `0.7–0.8` | 24 | `0.7551` | `0.6667` |
| `0.8–0.9` | 42 | `0.8496` | `0.7381` |
| `0.9–1.0` | 607 | `0.9793` | `0.9736` |

## Three-Class Thresholds & Held-Out Test Performance

- **Thresholds (fitted on `calibration_v2` only)**:
  - `AI-like`: `p_platt >= 0.9769` (conformal 1% FPR target on calibration human samples)
  - `Human-like`: `p_platt <= 0.2907` (5% FNR target on calibration AI samples)
  - `Uncertain`: `0.2907 < p_platt < 0.9769`

| Evaluation Scope | `n` | Coverage | Abstention (`Uncertain`) | Achieved FPR (All Human, 95% CI) | Achieved FNR (All AI, 95% CI) | Recall (All AI, 95% CI) | Decided Precision | Decided Recall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| All Lengths (`test_v2`) | 1,289 | `75.56%` | `24.44%` | **`0.18%`** (`0.0003–0.0101`) | `5.59%` (`0.0415–0.0750`) | `63.03%` (`0.5947–0.6645`) | `99.78%` | `91.85%` |
| `>= 50` Words | 1,091 | `75.62%` | `24.38%` | **`0.25%`** (`0.0004–0.0138`) | `4.23%` (`0.0296–0.0601`) | `66.42%` (`0.6280–0.6986`) | `99.78%` | `94.01%` |
