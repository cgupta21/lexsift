# LEXSIFT — Phase 12B Report: Dataset Collection & Production Baseline

- **Baseline Production Release**: `v1.0.0-beta.5` (`7d63cfcc6bb2826b0b70d48ca24abe86bb8fa6cc`)
- **Frozen Corpus**: `research/datasets/phase12b_corpus.jsonl` (`phase12b-v1.0.0`, SHA-256 `73a2fd1865e3f81efed01d8f1bee5ceb9efc94db018c19bd92b9c20e29dac1be`)
- **Manifest**: `research/datasets/phase12b_manifest.json` (`0` quarantined, `0` cross-split leakage errors)
- **Previous `release_holdout.jsonl`**: Untouched / not opened or evaluated.

---

## 1. Legacy Dataset Inventory & Deduplication

Across the 7 eligible legacy files (`phase07_dev_train.jsonl`, `phase07_dev_cal.jsonl`, `phase07_dev_eval.jsonl`, `calibration.jsonl`, `calibration_v2.jsonl`, `test.jsonl`, `test_v2.jsonl`):
- **Total raw rows**: `5,554`
- **Unique `text_hash` records**: `2,680` (`2,874` exact duplicates removed)
- **Labels**: `1,181` Human (`0`), `1,499` AI (`1`)
- **Provenance & Licensing**:
  - `mage_test` (`956`): `Apache-2.0 (yaful/MAGE)`
  - `raid` (`876`): `MIT (liamdugan/raid)`
  - `hc3` (`400`): `CC-BY-SA-4.0 (Hello-SimpleAI/HC3)`
  - `raid_paraphrase` (`160`): `MIT (gregH/raid_paraphrase_test)`
  - `jfleg` (`160`): `CC-BY-SA-4.0 (jhu-clsp/jfleg)`
  - `mixset` (`128`): `MIT (ONE-Lab/MixSet)`
- **Exposure Limitation**: All `2,680` legacy records have prior Phase 07 training, calibration, or evaluation exposure; **none are treated as independent final holdout data**.

---

## 2. Phase 12B Corpus Counts vs. Collection Targets

| Authorship Category | Actual (`phase12b-v1.0.0`) | Target | Shortfall |
| --- | ---: | ---: | ---: |
| `human` | `1,181` | `600` | `0` |
| `raw_ai` | `1,211` | `600` | `0` |
| `paraphrased_ai` | `160` | `200` | `40` |
| `ai_assisted_human` | `128` | `200` | `72` |
| `mixed_authorship` (controlled paragraph splices) | `200` | `200` | `0` |
| **Total Corpus** | **`2,880`** | **`1,800`** | **`112` (category-specific)** |
| **Independent `final_holdout` Human** | **`0`** | **`400`** | **`400` (requires new external data)** |

- **Partitions** (connected-component grouped by `group_key` + `5-gram Jaccard >= 0.70`, `0` leakage):
  - `development`: `2,434` records
  - `validation`: `446` records (`358` pure binary, `8` `ai_assisted_human`, `80` `mixed_authorship`)

---

## 3. Production Baseline Measurements (`validation`, `n = 446`)

Verified browser/Python parity (`8/8` fixtures, `0` token mismatches, `maxLogitDiff=0.0`, `maxProbDiff=0.0`).

### Pure Binary (`n = 358`: `162` Human, `196` AI)
- **AI Precision**: `0.9898` (`97/98`)
- **Effective AI Recall**: `0.4949` (`97/196`, 95% CI `[0.4257, 0.5643]`); Selective Recall: `0.8818` (`97/110`)
- **AI F1**: `0.6599`
- **Explicit FPR**: `0.0062` (`1/162`, 95% CI `[0.0011, 0.0341]`)
- **Human Recognition Rate**: `0.6173` (`100/162`, 95% CI `[0.5405, 0.6886]`)
- **Explicit FNR**: `0.0663` (`13/196`)
- **Effective AI Miss Rate (incl. abstentions)**: `0.5051` (`99/196`)
- **Abstention Rates**: Overall `0.4106` (`147/358`), Human `0.3765` (`61/162`), AI `0.4388` (`86/196`)
- **Classification Coverage**: `0.5894` (95% CI `[0.5377, 0.6391]`)
- **Selective Accuracy**: `0.9336` (95% CI `[0.8917, 0.9601]`)
- **AUROC / AUPRC / Brier / ECE**: `0.8808` / `0.9118` / `0.1617` / `0.1192`
- **Abstention Reasons (`n = 446` incl. non-binary)**: `uncertain_threshold_band: 109`, `insufficient_length: 77`, `heterogeneous_windows: 17`, `inference_error: 4` (empty/markup-only).
- **Long-Document Latency (`n = 55`, `>=500w` or `>1` window)**: mean `790.99 ms`, max `1,998.26 ms`.

### Non-Binary & Mixed-Content Localization
- `ai_assisted_human` (`n = 8`): `2` AI-like, `1` Human-like, `5` Uncertain (`62.5%` abstention, mean prob `0.8275`).
- `mixed_authorship` (`n = 80`): `14` AI-like, `11` Human-like, `55` Uncertain (`68.75%` abstention, `17.5%` `heterogeneous` flag rate, mean prob `0.7194`).
- **Passage Localization (`n = 80`)**: Precision `0.7984`, Recall `0.5073`, F1 `0.6204`, Mean Boundary IoU `0.2671`.

### Writing Style & Length Breakdown (Style vs. Length Investigation)
- **By Length**: `extended_>=800w` recall `1.0000` (`AUROC 1.0`), `long_300_799w` recall `0.9394` (`AUROC 1.0`), `medium_100_299w` recall `0.7089` (`AUROC 0.9815`), `short_<100w` recall `0.0864` (`AUROC 0.7086`).
- **Style × Length Cross-Tab**:
  - `opinion` (`cmv`/`imdb`): `100%` recall at `>= 300w` (`n = 8`), `41.7%` at `100–299w` (`n = 24`), `1.5%` at `< 100w` (`n = 66`, dominated by short `cmv_machine_continuation_t0_3b`/`t0_11b` at `3.45%–3.85%` recall).
  - `conversational` (`reddit_eli5`/`dialogsum`): `95.0%` recall at `100–299w` (`n = 20`), `16.7%` at `< 100w` (`n = 6`).
  - `academic`: `91.07%` overall recall (`92.3%` at `300–799w`, `88.0%` at `100–299w`).
  - **Finding**: Measured recall degradation is primarily driven by **short input length (`< 100w`) and short machine-continuation generators (`t0_3b`/`t0_11b`)** rather than conversational/opinion style at `>= 300w`. Longer `informal` (`n=2` AI), `technical` (`n=2` binary), `creative` (`n=7`), and `personal` (`n=14`) validation slices remain underrepresented.

---

## 4. Weaknesses, Shortages & Recommended Phase 12C Scope

- **Identified Weaknesses**:
  1. High effective AI miss rate (`50.51%`) on `short_<100w` and `cmv_machine_continuation` inputs (`t0_3b`/`t0_11b`).
  2. Coarse mixed-authorship localization (`meanBoundaryIoU = 0.2671`, `heterogeneousFlagRate = 17.5%`) because `510`-token windows span across adjacent human and AI paragraphs in short splices.
  3. Underrepresented validation samples in `informal`, `technical`, `creative`, `personal`, `paraphrased_ai` (`-40`), `ai_assisted_human` (`-72`), and `0 / 400` independent `final_holdout` human samples.
- **Recommended Phase 12C Scope**:
  1. Collect new independent human (`>= 400`), paraphrased AI (`+40`), AI-assisted human (`+72`), and `>= 300w` informal/technical/creative/personal samples (external or owner-supplied, zero prior model exposure) to populate `final_holdout` and balance validation slices.
  2. Evaluate paragraph/sub-window localization or candidate `B2` calibration on `development`/`validation` splits to improve mixed-content `meanBoundaryIoU` and `100–299w` recall without raising FPR.
