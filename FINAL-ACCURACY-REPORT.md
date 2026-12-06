# LEXSIFT — Final Accuracy Report (`release_holdout.jsonl`, Phase 09)

## 1. Frozen Production Pipeline

Evaluated **once** (`research/evaluate_release_holdout.py` -> `research/results/phase09_release_holdout_eval.json`) after all implementation edits were complete:
- **Model**: `fakespot-ai/roberta-base-ai-text-detection-v1`, rev `f9cdb14d1f8b105f597d80fa7b56f20c6ea0e9db`, dynamic INT8 ONNX (`119.67 MiB`, SHA-256 `b2302357b2e704b66ac5133032169d55b39cf88d068c3244388dab29b22dc051`).
- **Calibration**: Phase 03B Platt (`coef=0.5552`, `intercept=-0.8457`, `thrAiLike=0.9769`, `thrHumanLike=0.2907`).
- **Preprocessing & Aggregation**: `cleanMarkdown` + `cleanText`, `< 50` words / dialogue / non-Latin guards, `510`-token windows with `64`-token overlap (`MAX_WINDOWS = 120`), deduplicated `cov_logit_platt`, heterogeneous mixed-passage `Uncertain` abstention.

## 2. Overall Holdout Results (`n = 447`, `201` Human, `246` AI)

- **FPR**: **`0.0%`** (`0/201`, 95% CI `[0.0%, 1.88%]`) — **Meets `<= 1%` target**
- **Precision**: **`100.0%`** (`147/147`)
- **AI Recall**: **`59.76%`** (`147/246`, 95% CI `[53.52%, 65.69%]`) — **Below `>= 80%` target**
- **Human Specificity**: **`65.17%`** (`131/201`)
- **Classification Coverage**: **`64.43%`** (`288/447`, `159` abstained) — **Below `>= 75%` target**
- **AUROC / Brier / ECE**: **`0.9698`** / **`0.0654`** / **`0.0257`**
- **Abstention Breakdown**: `<50w`: `60`, empty after clean: `5`, dialogue guard: `4`, heterogeneous windows: `2`, remaining `Uncertain` band: `88`.

## 3. Breakdown by Length & Slice

| Partition | `n` (`H`/`A`) | FPR (95% CI) | AI Recall (95% CI) | Human Spec. | Coverage | AUROC |
| --- | --- | --- | --- | --- | --- | --- |
| `long_>=300w` | `53` (`18`/`35`) | `0.0%` (`[0.0%, 17.59%]`) | **`85.71%`** (`[70.62%, 93.74%]`) | `77.78%` | **`83.02%`** | **`0.9937`** |
| `medium_100_299w` | `278` (`122`/`156`) | `0.0%` (`[0.0%, 3.05%]`) | `63.46%` (`[55.67%, 70.61%]`) | `85.25%` | `75.90%` | `0.9670` |
| `short_<100w` | `116` (`61`/`55`) | `0.0%` (`[0.0%, 5.92%]`) | `32.73%` (`[21.81%, 45.90%]`) | `21.31%` | `28.45%` | `0.9747` |
| `ai_clean` | `103` (`0`/`103`) | — | `81.55%` (`[72.98%, 87.86%]`) | — | `81.55%` | — |
| `machine_perturbed_ai` | `23` (`0`/`23`) | — | `82.61%` (`[62.86%, 93.02%]`) | — | `86.96%` | — |
| `paraphrased_ai` | `40` (`0`/`40`) | — | `40.00%` (`[26.35%, 55.40%]`) | — | `40.00%` | — |
| `human_edited_ai` | `32` (`0`/`32`) | — | `31.25%` (`[17.95%, 48.57%]`) | — | `50.00%` | — |
| `mage_ai` | `48` (`0`/`48`) | — | `37.50%` (`[25.22%, 51.64%]`) | — | `43.75%` | — |
| `human` | `119` (`119`/`0`) | `0.0%` (`[0.0%, 3.13%]`) | — | `89.92%` | `89.92%` | — |
| `mage_human` | `50` (`50`/`0`) | `0.0%` (`[0.0%, 7.14%]`) | — | `48.00%` | `48.00%` | — |
| `non_native_english` | `32` (`32`/`0`) | `0.0%` (`[0.0%, 10.72%]`) | — | `0.0%` | `0.0%` (`32/32 <50w`) | — |

## 4. Reconciling Baseline FPR Discrepancy

Phase 07's `5.58%` `test_v2` FPR reflected unguarded predictions on out-of-distribution `mage_test:dialogsum`, `roct`, and `pubmed`. On `release_holdout.jsonl` (`n = 447`, `201` human), the frozen pipeline achieved **`0.0%` FPR** (`[0.0%, 1.88%]`); however, the upper 95% confidence bound (`1.88%`) exceeds `1.0%` due to holdout sample size (`n = 201` humans), and high conservatism reduced overall recall to `59.76%`.
