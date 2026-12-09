# LEXSIFT — Phase 12C Report: Inference Window & Aggregation Optimization

- **Baseline Release**: `v1.0.0-beta.5` (`7d63cfcc6bb2826b0b70d48ca24abe86bb8fa6cc`)
- **Corpus**: `phase12b-v1.0.0` (`development` split, SHA-256 `73a2fd1865e3f81efed01d8f1bee5ceb9efc94db018c19bd92b9c20e29dac1be`)
- **Frozen Model**: `fakespot-ai/roberta-base-ai-text-detection-v1` (rev `f9cdb14d1f8b105f597d80fa7b56f20c6ea0e9db`, `model_int8.onnx` INT8, unchanged Platt calibration `0.5552`, `-0.8457`, thresholds `0.2907` / `0.9769`)
- **Runtime**: `onnxruntime==1.32.0` (`CPUExecutionProvider`, `4` intra-op threads for research throughput), `tokenizers==0.23.3`, seed `2026`

---

## 1. Baseline Error & Denominator Investigation

- **4 Baseline Errors (`phase12b_validation`)**: All `4` (`leg_40617b20d9f5_0` 155w, `leg_a94bf3fa7f68_0` 413w, `leg_2e87ebd240ab_0` 233w, `leg_287c6c085b9b_0` 399w) were single-line `raw_ai` academic abstracts prefixed with `"> "`. Production `cleanMarkdown` (`^>.*$`) strips blockquote lines completely, triggering intentional `InputValidationError("Input contained only markup or whitespace with no analyzable text.")` (no ONNX Runtime crash).
- **Metric Denominators**: Out of `446` validation records (`358` pure-binary + `88` non-binary), `147` binary abstentions (`61` human + `86` AI, including the `4` validation errors) plus `60` non-binary abstentions (`5` `ai_assisted_human` + `55` `mixed_authorship`) equal `207` total `Uncertain` outputs (`insufficient_length: 77`, `uncertain_threshold_band: 109`, `heterogeneous_windows: 17`, `inference_error: 4`).

---

## 2. Ranked Candidate Comparison (`development` stratified slice, `n = 220`: `160` binary + `60` mixed)

| Rank / Candidate | Seg / Win / Overlap | Aggregation | AI Recall | Explicit FPR | Coverage | Passage F1 | Boundary IoU | Mean Latency |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **1. `W256_O0_adap_cov`** | `adaptive` (`256/0` multi-para, `510/64` single-para) | `cov_logit_platt` | **`0.4725`** | **`0.0000`** | **`0.5306`** | **`0.7173`** | **`0.5646`** | **`202.67 ms`** |
| **2. `W510_O64_fixed_cov` (Baseline)** | `fixed` (`510/64`) | `cov_logit_platt` | `0.4835` | `0.0000` | `0.5374` | `0.6108` | `0.3685` | `227.52 ms` |
| **3. `W256_O0_para_med`** | `paragraph` (`256/0`) | `median_logit_platt` | `0.4505` | `0.0000` | `0.4558` | `0.7173` | `0.5646` | `159.75 ms` |
| **4. `W384_O0_fixed_cov`** | `fixed` (`384/0`) | `cov_logit_platt` | `0.4615` | `0.0000` | `0.4558` | `0.6441` | `0.4178` | `179.95 ms` |
| **5. `W384_O64_fixed_cov`** | `fixed` (`384/64`) | `cov_logit_platt` | `0.4505` | `0.0000` | `0.4490` | `0.6669` | `0.4366` | `202.94 ms` |
| **6. `W256_O64_fixed_cov`** | `fixed` (`256/64`) | `cov_logit_platt` | `0.4066` | `0.0000` | `0.4422` | `0.7334` | `0.5330` | `194.37 ms` |
| **7. `W256_O0_fixed_cov`** | `fixed` (`256/0`) | `cov_logit_platt` | `0.4066` | `0.0000` | `0.4286` | `0.6804` | `0.4729` | `162.34 ms` |
| **8. `W256_O0_para_cov`** | `paragraph` (`256/0`) | `cov_logit_platt` | `0.3956` | `0.0000` | `0.4218` | `0.7173` | `0.5646` | `155.38 ms` |
| **9. `W256_O0_para_het`** | `paragraph` (`256/0`) | `heterogeneity_strict` | `0.3956` | `0.0000` | `0.4082` | `0.7173` | `0.5646` | `158.72 ms` |
| **10. `W256_O0_para_tier`** | `paragraph` (`256/0`) | `two_tier_evidence` | `0.3846` | `0.0000` | `0.4150` | `0.7173` | `0.5646` | `167.78 ms` |
| **11. `W128_O0_fixed_cov`** | `fixed` (`128/0`) | `cov_logit_platt` | `0.2967` | `0.0000` | `0.2993` | `0.6602` | `0.4955` | `140.76 ms` |
| **12. `W256_O0_sent_cov`** | `sentence` (`256/0`) | `cov_logit_platt` | `0.2308` | `0.0000` | `0.4422` | `0.5580` | `0.3477` | `159.98 ms` |

- **Paired Lineage-Grouped Bootstrap 95% CI (`W256_O0_adap_cov` vs. `W510_O64_fixed_cov`, `B = 300`)**:
  - `boundaryIoUDiff95CI`: **`[+0.1098, +0.2953]`** (`+0.1961` gain)
  - `explicitFprDiff95CI`: **`[0.0, 0.0]`** (zero FPR increase)
  - `aiRecallDiff95CI`: `[-0.0338, 0.0]` (`0.4725` vs `0.4835`)
  - `aiF1Diff95CI`: `[-0.0307, 0.0]`

---

## 3. Mixed-Authorship & Short-Text Diagnostics

- **Mixed-Authorship (`33` controlled scenarios)**:
  - `alternating_paragraphs` (`360w`, 4 alternating paragraphs): `W510_O64_fixed_cov` collapsed all 4 paragraphs into 1 window (`het=False, F1=0.0, IoU=0.0`), whereas `W256_O0_para_cov` / `para_het` flagged `het=True` and achieved **`F1=0.685, IoU=0.5209`**.
  - On `10%–50%` AI-proportion splices (`300w` total), human-majority signal pulled document verdict to `Human-like` (`IoU=0.0`), showing that `256`-token windows improve multi-paragraph localization but **sub-256-token `0.9769` thresholds miss short AI insertions without candidate-specific recalibration**.
- **Short-Text Diagnostics**:
  - `< 50w` (`n = 60`): `98.33%` single-window, `100%` abstained (`meanProb`: `human=0.1322`, `raw_ai=0.5456`).
  - `50–99w` (`n = 100`): `98.0%` single-window, `39.0%` abstained (`meanProb`: `human=0.2796`, `paraphrased_ai=0.7959`, `raw_ai=0.8542`).
  - **Finding**: Over `98%` of `< 100w` inputs fit in a single window; window-size changes cannot solve single-window `< 100w` detection failures.

---

## 4. Limitations, Unresolved Blockers & Recommended Phase 12D Scope

- **Calibration Note**: Changing segmentation/windowing (`W256_O0_adap_cov`) alters window logit distributions and requires candidate-specific recalibration in Phase 12D before any production adoption. Native Python ONNX latency (`202.67 ms` mean) does not represent browser WASM or mobile latency.
- **Unresolved Release Blocker**: **`0 / 400` independent `final_holdout` human samples** (plus `-40` `paraphrased_ai` and `-72` `ai_assisted_human`) remain uncollected; a new independent final holdout must be collected before any future model/pipeline release.
- **Recommended Phase 12D Scope**:
  1. Recalibrate `W256_O0_adap_cov` (and evaluate candidate `B2` / short-text `50–150w` calibration) on an isolated calibration partition.
  2. Fix `cleanMarkdown` blockquote stripping (`> ` prefix vs stripping entire line) in a separate approved UX/preprocessing task.
  3. Collect external independent `final_holdout` data.
