# Model Card — LEXSIFT Production Detector (`v1.0.0-beta.6`)

> **Important Notice**: Detection scores are statistical estimates of linguistic patterns, **not** proof of authorship, plagiarism, or misconduct. LEXSIFT should never be used as the sole basis for academic penalties, employment decisions, or formal accusations.

## Model Details

- **Origin**: `fakespot-ai/roberta-base-ai-text-detection-v1`
- **Pinned Upstream Revision**: `f9cdb14d1f8b105f597d80fa7b56f20c6ea0e9db`
- **Hosted Artifact**: `cgupta21/lexsift-roberta-onnx-int8` (commit `7462f5bce6b317b8468c304069d5f302bad15b60`)
- **Architecture**: RoBERTa-base sequence classifier (`512` max tokens)
- **Quantization**: Dynamic INT8 ONNX (`model_int8.onnx`)
- **Download Size**: `119.67 MiB` (`125,487,506` bytes)
- **SHA-256**: `b2302357b2e704b66ac5133032169d55b39cf88d068c3244388dab29b22dc051`
- **Supported Language**: English
- **License**: Apache-2.0

## Calibration & Classification Thresholds

- **Windowing**: Overlapping `510`-token content windows with `64`-token overlap (`MAX_DOCUMENT_WINDOWS = 120`), aggregated via deduplicated `cov_logit_platt`.
- **Calibration**: Platt scaling (`coef = 0.5552`, `intercept = -0.8457`).
- **Decision Bands**:
  - **Human-like**: calibrated score `<= 0.2907`
  - **Uncertain**: `0.2907 < score < 0.9769`
  - **AI-like**: calibrated score `>= 0.9769`
- **Minimum Input Safeguards**:
  - Inputs under `50` words trigger mandatory abstention (`Uncertain`).
  - Scanned/OCR inputs with mean confidence `< 60%` automatically abstain.

## Independent Production Benchmark (`release_holdout.jsonl`, `n = 447`)

Evaluated on `447` independent records (`201` Human / `246` AI):

| Metric | Result | Notes |
| --- | --- | --- |
| Human False-Positive Rate (FPR) | `0.0%` (`0/201`) | 95% CI `[0.0%, 1.88%]` |
| Precision | `100.0%` | — |
| Overall AI Recall | `59.76%` | 95% CI `[53.52%, 65.69%]` |
| AI Recall (`>= 300` words, `n = 53`) | `85.71%` | Recommended minimum length |
| AI Recall (`100–299` words) | `63.46%` | — |
| AI Recall (`< 100` words) | `32.73%` | — |
| Overall Coverage | `64.43%` (`288/447`) | `159` abstained; `83.02%` on `>= 300` words |
| AUROC / ECE | `0.9698` / `0.0257` | — |

## Known Limitations & Risks

- **Short Text**: Reliability drops significantly below `300` words (and especially `< 150` words).
- **False Positives & Negatives**: Formal, formulaic, or non-native human writing can score higher; modern, paraphrased, or human-edited AI text can evade detection.
- **Scripted Dialogue**: Scripted or conversational dialogue formatting can behave unpredictably.
- **Paraphrased & AI-Assisted Writing**: Lightly edited or paraphrased text cannot be reliably separated into exact percentages of human vs. AI authorship.
- **Non-English & Poor Scans**: Non-English text and degraded OCR scans are unsupported.

## Appropriate vs. Inappropriate Use

- **Appropriate**: Exploratory linguistic inspection, educational demonstrations, and triaging long-form English drafts alongside human review.
- **Inappropriate**: Automated grading, academic disciplinary action, hiring/employment screening, or any high-stakes decision without independent human evidence.
