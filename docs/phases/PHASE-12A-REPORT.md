# LEXSIFT — Phase 12A Report: Detection Quality Benchmark Infrastructure

- **Baseline Production Release**: `v1.0.0-beta.5` (`7d63cfcc6bb2826b0b70d48ca24abe86bb8fa6cc`)
- **Schema Version**: `1.0.0`
- **Frozen Model Preserved**: `fakespot-ai/roberta-base-ai-text-detection-v1` (rev `f9cdb14d1f8b105f597d80fa7b56f20c6ea0e9db`, `model_int8.onnx` SHA-256 `b2302357b2e704b66ac5133032169d55b39cf88d068c3244388dab29b22dc051`)

---

## 1. Existing Infrastructure Inventory

- **Reused**:
  - `backend/pipeline.py` (`RobertaOnnxEngine`): Exact Python ONNX Runtime CPU + `tokenizers` implementation of `cleanMarkdown`, `cleanText`, `validateAndAssessInput`, `buildTokenWindows`, `computeDeduplicatedTokenWeights`, Platt calibration (`0.5552`, `-0.8457`, `0.2907` / `0.9769`), and abstention rules.
  - `research/hf_dist_bundle/`: Frozen INT8 ONNX model and tokenizer assets.
  - `research/fixtures/browser_parity_fixtures.json` & `research/fixtures/phase06_e2e_samples.json`: Parity and E2E fixtures.
  - `research/build_phase07_partitions.py`: Prior `ngrams_5` and `group_key` partition-isolation pattern.
- **Missing Capabilities Implemented in `research/phase12a/`**:
  - Versioned dataset schema supporting all 5 authorship categories, 9 writing styles, 4 length buckets, passage-level authorship boundaries, provenance/licensing, and `is_exploratory` holdout guards.
  - Multi-field cross-split leakage and 5-gram Jaccard near-duplicate validation.
  - Abstention-aware metrics (`effectiveAiMissRate`, `selectiveAccuracy`, `riskCoverageCurve`, Wilson 95% CIs, `auroc`, `auprc`, `brierScore`, `ece`), separate `ai_assisted_human` / `mixed_authorship` evaluation, and character-level passage precision/recall/F1/IoU.

---

## 2. Implemented Files

- `research/phase12a/__init__.py`
- `research/phase12a/schema.py` — Versioned schema (`SCHEMA_VERSION = "1.0.0"`), `COLLECTION_TARGETS`, `validate_record`, `detect_near_duplicates`, `validate_split_isolation`, `summarize_dataset_inventory`.
- `research/phase12a/runner.py` — `verify_browser_parity` and `run_benchmark_records` reusing `backend.pipeline.RobertaOnnxEngine`.
- `research/phase12a/metrics.py` — `compute_binary_metrics`, `compute_non_binary_category_metrics`, `compute_passage_metrics`, `compute_grouped_metrics`.
- `research/phase12a/report.py` — `build_report_payload` and `write_reports` (`benchmark_report.json`, `benchmark_summary.csv`, `per_sample.csv`).
- `research/phase12a/cli.py` — Reproducible CLI blocking `final_holdout` by default.
- `research/phase12a/test_phase12a.py` — Unit and integration tests.

---

## 3. Actual Dataset Availability vs. Collection Targets

- **Phase 12A v1.0.0 Dataset**: **`0` curated samples** currently collected in the new Phase 12A schema (`0 / 1,800` target: `0/600` `human`, `0/600` `raw_ai`, `0/200` `paraphrased_ai`, `0/200` `ai_assisted_human`, `0/200` `mixed_authorship`).
- **Existing Legacy Research Datasets** (`research/datasets/`, untouched; `release_holdout.jsonl` not accessed):
  - `phase07_dev_train.jsonl` (`974`), `phase07_dev_cal.jsonl` (`387`), `phase07_dev_eval.jsonl` (`398`), `calibration.jsonl` (`509`), `calibration_v2.jsonl` (`436`), `test.jsonl` (`1,527`), `test_v2.jsonl` (`1,323`). These legacy files lack `passage_boundaries`, `ai_assisted_human`/`mixed_authorship` categories, and Phase 12A `writing_style` coverage across all 8 domains.

---

## 4. Reproducible Commands

```powershell
# 1. Run Phase 12A unit & integration tests
research\.venv\Scripts\python.exe -m unittest research.phase12a.test_phase12a -v

# 2. Run Phase 12A benchmark CLI on a versioned JSONL dataset (development split)
research\.venv\Scripts\python.exe -m research.phase12a.cli `
  --input <path-to-dataset.jsonl> `
  --dataset-version <version-tag> `
  --split development `
  --out-dir research\results\phase12a
```

---

## 5. Verification Results

- **Unit & Integration Tests (`research.phase12a.test_phase12a`)**: **`4/4` PASS (`3.33s`)** — schema validation, exploratory-in-holdout rejection, cross-split leakage & 5-gram near-duplicate detection, abstention-aware & passage-level metrics, browser parity (`8/8` fixtures, `0` token mismatches, `maxLogitDiff=0.0`, `maxProbDiff=0.0`), and JSON/CSV report generation.
- **CLI Development-Fixture Run (`phase06_e2e_samples.json`, `n = 2`)**: `parity: 8/8`, `e2e_human` -> `Uncertain` (`prob=0.0122`, heterogeneous), `e2e_ai` -> `AI-like` (`prob=0.9897`), `effectiveAiMissRate=0.0`, `classificationCoverage=0.5`, `selectiveAccuracy=1.0`, outputs written to `benchmark_report.json`, `benchmark_summary.csv`, `per_sample.csv`.

---

## 6. Limitations & Recommended Phase 12B Scope

- **Limitations**: No new curated Phase 12A corpus has been collected yet; legacy `research/datasets/` lack passage-level boundary annotations and full domain/length-bucket balance.
- **Recommended Phase 12B Scope**:
  1. Collect and license-audit legally reusable `human` (`600`), `raw_ai` (`600`), `paraphrased_ai` (`200`), `ai_assisted_human` (`200`), and `mixed_authorship` (`200`) samples across all 8 writing styles and 4 length buckets.
  2. Enforce `validate_split_isolation` across `development`, `calibration`, `validation`, and locked `final_holdout`.
  3. Run the frozen `v1.0.0-beta.5` model and candidate `B2` on `development` / `validation` splits using `research.phase12a.cli` to diagnose style-specific and mixed-authorship failure modes before any model or aggregation change.
