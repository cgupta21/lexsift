# LEXSIFT — Multi-Window Aggregation Validation (Phase 06)

## 1. Evaluation Scope (Development & Calibration Data Only)

- **Datasets Used**: `research/datasets/calibration_v2.jsonl` (`436` records, `18` native `>512`-token documents) and `research/datasets/test_v2.jsonl` (`1,323` records, `66` native `>512`-token documents), augmented with controlled multi-passage concatenated human (`concat_human_4`), AI (`concat_ai_4`), and mixed-position (`mixed_start`, `mixed_middle`, `mixed_end`) documents.
- **Holdout Isolation**: `research/datasets/release_holdout.jsonl` was **not** accessed.
- **Script & Artifact**: `research/evaluate_long_doc_aggregation.py` -> `research/results/phase06_aggregation_eval.json`.

## 2. Window Size & Overlap Comparison (`calibration_v2` Long Suite, `cov_logit_platt`)

`humans_n = 28`, `ais_n = 30`, `mixed_n = 45`:

| Window Config | FPR (`thrAiLike=0.9769`) | AI Recall | Human Specificity | 1% Cal Threshold | Mixed Heterogeneity Recall |
| --- | --- | --- | --- | --- | --- |
| `(510, overlap=0)` | `0.0%` | `83.33%` | `71.43%` | `0.6587` | `17.78%` |
| **`(510, overlap=64)`** | **`0.0%`** | **`83.33%`** | **`71.43%`** | `0.6941` | **`22.22%`** |
| `(510, overlap=128)` | `0.0%` | `80.00%` | `60.71%` | `0.7055` | `22.22%` |
| `(384, overlap=64)` | `0.0%` | `90.00%` | `42.86%` | `0.9639` | `22.22%` |

- `(510, overlap=64)` preserves `71.43%` human specificity (vs `42.86%` for `384`-token windows and `60.71%` for `128`-token overlap) while improving mixed-passage heterogeneity recall over `overlap=0` (`22.22%` vs `17.78%`).

## 3. Aggregation Method Comparison (`test_v2` Long Suite, `(510, overlap=64)`)

`humans_n = 44`, `ais_n = 62`, `mixed_n = 45`:

| Aggregation Method | FPR (`thrAiLike=0.9769`) | AI Recall | Human Specificity | `fpr_few_windows` (<=2) | `fpr_many_windows` (3+) |
| --- | --- | --- | --- | --- | --- |
| `naive_prob_mean` | `0.0%` | `48.39%` | `68.18%` | `0.0%` | `0.0%` |
| `cov_prob_mean` | `0.0%` | `58.06%` | `77.27%` | `0.0%` | `0.0%` |
| **`cov_logit_platt`** | **`0.0%`** | **`64.52%`** | **`79.55%`** | **`0.0%`** | **`0.0%`** |
| `max_prob` | **`2.27%`** (exceeds 1%) | `83.87%` | `59.09%` | `3.70%` | `0.0%` |

### Key Findings

1. **Deduplicated Coverage-Weighted Logit Aggregation (`cov_logit_platt`)**: Assigning each token position `1 / coverCount[i]` prevents double counting in overlapping regions, and averaging logit margins before applying Platt calibration avoids probability-averaging compression (`64.52%` recall vs `48.39%` for `naive_prob_mean`) while maintaining `0.0%` document-level FPR (`thr_1pct_cal = 0.9653` on `test_v2`).
2. **Multi-Window False-Positive Inflation**: `max_prob` violates the 1% FPR target (`2.27%` overall, `3.70%` on `<=2`-window subset) and drops human specificity to `59.09%`. Coverage-weighted logit aggregation (`cov_logit_platt`) keeps `fpr_few_windows = 0.0%` and `fpr_many_windows = 0.0%`.
3. **Heterogeneous Documents**: Documents containing both `AI-like` and `Human-like` windows (or `>= 0.55` eligible probability spread) are flagged `heterogeneous = true` and classified `Uncertain` rather than issuing a misleading whole-document verdict.
4. **Known Limitation**: On short/single-paragraph AI insertions inside 4-passage human documents (`mixed_n = 45`), window-level `thrAiLike = 0.9769` + `thrHumanLike = 0.2907` detects strict dual-polarity heterogeneity in `22.22%` (`cal`) / `6.67%` (`test`) of cases because single-window RoBERTa signals can sit in the `Uncertain` band; remaining mixed documents conservatively resolve to document-level `Uncertain` rather than false-positive `AI-like`.
