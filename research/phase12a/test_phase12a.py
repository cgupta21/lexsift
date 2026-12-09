"""Unit and integration tests for Phase 12A benchmark infrastructure."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from backend.pipeline import (
    MAX_DOCUMENT_WINDOWS,
    MIN_CONFIDENT_WINDOW_TOKENS,
    WINDOW_CONTENT_TOKENS,
    WINDOW_OVERLAP_TOKENS,
    RobertaOnnxEngine,
)
from research.phase12a.metrics import (
    compute_binary_metrics,
    compute_non_binary_category_metrics,
    compute_passage_metrics,
)
from research.phase12a.report import build_report_payload, write_reports
from research.phase12a.runner import run_benchmark_records, verify_browser_parity
from research.phase12a.schema import (
    SchemaValidationError,
    detect_near_duplicates,
    summarize_dataset_inventory,
    validate_record,
    validate_split_isolation,
)

ROOT = Path(__file__).resolve().parent.parent.parent


def _make_record(
    rec_id: str,
    text: str,
    *,
    category: str = "human",
    style: str = "academic",
    split: str = "development",
    author_id: str | None = None,
    source_doc_id: str | None = None,
    prompt_family: str | None = None,
    paraphrase_lineage: str | None = None,
    is_exploratory: bool = False,
    boundaries: list[dict[str, object]] | None = None,
) -> dict[str, object]:
    return {
        "id": rec_id,
        "text": text,
        "authorship_category": category,
        "writing_style": style,
        "split": split,
        "is_exploratory": is_exploratory,
        "provenance": {
            "source": "unit-test-fixture",
            "license": "CC-BY-4.0",
            "author_id": author_id,
            "source_doc_id": source_doc_id,
            "prompt_family": prompt_family,
            "paraphrase_lineage": paraphrase_lineage,
            "generator": "gpt-4" if category != "human" else None,
            "revision": "v1",
        },
        "passage_boundaries": boundaries or [],
    }


class TestPhase12A(unittest.TestCase):
    def test_schema_validation_and_holdout_exploratory_guard(self) -> None:
        valid = validate_record(
            _make_record("r1", "A clear human essay about municipal water engineering.")
        )
        self.assertEqual(valid.authorship_category, "human")
        self.assertEqual(valid.length_bucket, "short_<100w")

        with self.assertRaises(SchemaValidationError):
            validate_record(
                _make_record(
                    "r2",
                    "Exploratory sample",
                    split="final_holdout",
                    is_exploratory=True,
                )
            )

        with self.assertRaises(SchemaValidationError):
            validate_record(
                _make_record(
                    "r3",
                    "Mixed text without boundaries",
                    category="mixed_authorship",
                    boundaries=[],
                )
            )

        with self.assertRaises(SchemaValidationError):
            validate_record(
                _make_record(
                    "r4",
                    "Short",
                    category="mixed_authorship",
                    boundaries=[{"start_char": 0, "end_char": 99, "authorship_label": "ai"}],
                )
            )

    def test_split_isolation_and_near_duplicate_detection(self) -> None:
        r_dev = validate_record(
            _make_record(
                "d1",
                "One two three four five six seven eight nine ten eleven twelve.",
                author_id="auth-1",
                split="development",
            )
        )
        r_val_leak_author = validate_record(
            _make_record(
                "v1",
                "Completely different text content with zero overlapping words at all.",
                author_id="auth-1",
                split="validation",
            )
        )
        errors = validate_split_isolation([r_dev, r_val_leak_author])
        self.assertTrue(any("author_id" in e for e in errors))

        r_dup = validate_record(
            _make_record(
                "v2",
                "One two three four five six seven eight nine ten eleven.",
                author_id="auth-2",
                split="validation",
            )
        )
        dups = detect_near_duplicates([r_dev, r_dup], threshold=0.65)
        self.assertEqual(len(dups), 1)
        self.assertEqual(dups[0]["type"], "near_duplicate_5gram")
        leak_errors = validate_split_isolation([r_dev, r_dup], near_dup_threshold=0.65)
        self.assertTrue(any("near_duplicate_5gram" in e for e in leak_errors))

    def test_metrics_abstention_passage_and_non_binary(self) -> None:
        preds = [
            {
                "id": "h1",
                "authorship_category": "human",
                "classification": "Human-like",
                "calibratedAiProb": 0.1,
                "heterogeneous": False,
                "passageBoundaries": [],
                "passages": [],
            },
            {
                "id": "h2",
                "authorship_category": "human",
                "classification": "Uncertain",
                "calibratedAiProb": 0.5,
                "heterogeneous": False,
                "passageBoundaries": [],
                "passages": [],
            },
            {
                "id": "a1",
                "authorship_category": "raw_ai",
                "classification": "AI-like",
                "calibratedAiProb": 0.99,
                "heterogeneous": False,
                "passageBoundaries": [],
                "passages": [],
            },
            {
                "id": "a2",
                "authorship_category": "paraphrased_ai",
                "classification": "Uncertain",
                "calibratedAiProb": 0.6,
                "heterogeneous": False,
                "passageBoundaries": [],
                "passages": [],
            },
            {
                "id": "m1",
                "authorship_category": "mixed_authorship",
                "classification": "Uncertain",
                "calibratedAiProb": 0.55,
                "heterogeneous": True,
                "passageBoundaries": [{"start_char": 100, "end_char": 200, "authorship_label": "ai"}],
                "passages": [{"startOffset": 100, "endOffset": 180, "classification": "AI-like"}],
            },
        ]
        bm = compute_binary_metrics(preds)
        # Uncertain is treated as abstention, never counted as TP or TN
        self.assertEqual(bm["count"], 4)
        self.assertEqual(bm["tp"], 1)
        self.assertEqual(bm["tn"], 1)
        self.assertEqual(bm["abstainedAi"], 1)
        self.assertEqual(bm["abstainedHuman"], 1)
        self.assertEqual(bm["aiRecall"], 0.5)
        self.assertEqual(bm["effectiveAiMissRate"], 0.5)
        self.assertEqual(bm["classificationCoverage"], 0.5)
        self.assertEqual(bm["selectiveAccuracy"], 1.0)
        self.assertIsNotNone(bm["auroc"])
        self.assertIsNotNone(bm["auprc"])

        nb = compute_non_binary_category_metrics(preds)
        self.assertEqual(nb["mixed_authorship"]["count"], 1)
        self.assertEqual(nb["mixed_authorship"]["heterogeneousFlagRate"], 1.0)

        pm = compute_passage_metrics(preds)
        self.assertEqual(pm["documentsEvaluated"], 1)
        self.assertEqual(pm["passagePrecision"], 1.0)
        self.assertEqual(pm["passageRecall"], 0.8)
        self.assertAlmostEqual(pm["meanBoundaryIoU"], 0.8, places=4)

    def test_end_to_end_runner_parity_and_report_generation(self) -> None:
        samples = json.loads(
            (ROOT / "research" / "fixtures" / "phase06_e2e_samples.json").read_text("utf-8")
        )
        r_h = validate_record(
            _make_record("fx_human", samples["human"], category="human", author_id="fx-h")
        )
        r_a = validate_record(
            _make_record("fx_ai", samples["ai"], category="raw_ai", prompt_family="fx-a")
        )
        records = [r_h, r_a]
        inv = summarize_dataset_inventory(records)
        self.assertEqual(inv["totalActual"], 2)
        self.assertEqual(inv["totalTarget"], 1800)

        engine = RobertaOnnxEngine()
        engine.load()
        parity = verify_browser_parity(
            engine, ROOT / "research" / "fixtures" / "browser_parity_fixtures.json"
        )
        self.assertEqual(parity["fixturesMatched"], parity["fixturesTotal"])
        self.assertEqual(parity["tokenMismatches"], 0)
        self.assertEqual(parity["maxLogitDiff"], 0.0)
        self.assertEqual(parity["maxProbDiff"], 0.0)

        preds = run_benchmark_records(engine, records)
        payload = build_report_payload(
            dataset_version="phase06-e2e-fixture",
            records=records,
            predictions=preds,
            parity=parity,
            split_isolation_errors=[],
        )
        with tempfile.TemporaryDirectory() as tmp:
            paths = write_reports(payload, Path(tmp))
            self.assertTrue(paths["json"].is_file())
            self.assertTrue(paths["summary_csv"].is_file())
            self.assertTrue(paths["per_sample_csv"].is_file())

    def test_metric_edge_cases_and_boundary_validation(self) -> None:
        # 1. All samples abstained & no positive predictions
        all_abstained = [
            {
                "id": "ab1",
                "authorship_category": "human",
                "classification": "Uncertain",
                "calibratedAiProb": 0.5,
                "passageBoundaries": [{"start_char": 0, "end_char": 10, "authorship_label": "ai"}],
                "passages": [],
            },
            {
                "id": "ab2",
                "authorship_category": "raw_ai",
                "classification": "Uncertain",
                "calibratedAiProb": 0.6,
                "passageBoundaries": [],
                "passages": [],
            },
        ]
        bm = compute_binary_metrics(all_abstained)
        self.assertEqual(bm["classificationCoverage"], 0.0)
        self.assertEqual(bm["selectiveAccuracy"], 0.0)
        self.assertEqual(bm["aiPrecision"], 0.0)
        self.assertEqual(bm["effectiveAiMissRate"], 1.0)

        # Empty passage predictions against ground-truth boundaries
        pm = compute_passage_metrics(all_abstained)
        self.assertEqual(pm["passagePrecision"], 0.0)
        self.assertEqual(pm["passageRecall"], 0.0)
        self.assertEqual(pm["passageF1"], 0.0)

        # 2. Missing class (only human) -> AUROC/AUPRC None
        only_human = [
            {
                "id": "oh1",
                "authorship_category": "human",
                "classification": "Human-like",
                "calibratedAiProb": 0.1,
            }
        ]
        bm_oh = compute_binary_metrics(only_human)
        self.assertIsNone(bm_oh["auroc"])
        self.assertIsNone(bm_oh["auprc"])

        # 3. Overlapping passage boundaries rejected
        with self.assertRaises(SchemaValidationError):
            validate_record(
                _make_record(
                    "ov1",
                    "01234567890123456789",
                    category="mixed_authorship",
                    boundaries=[
                        {"start_char": 0, "end_char": 12, "authorship_label": "human"},
                        {"start_char": 8, "end_char": 18, "authorship_label": "ai"},
                    ],
                )
            )

    def test_long_doc_heterogeneous_short_abstention_and_error_parity(self) -> None:
        self.assertEqual(WINDOW_CONTENT_TOKENS, 510)
        self.assertEqual(WINDOW_OVERLAP_TOKENS, 64)
        self.assertEqual(MIN_CONFIDENT_WINDOW_TOKENS, 64)
        self.assertEqual(MAX_DOCUMENT_WINDOWS, 120)

        samples = json.loads(
            (ROOT / "research" / "fixtures" / "phase06_e2e_samples.json").read_text("utf-8")
        )
        # Long document (> 510 tokens, overlapping windows)
        long_ai = f"{samples['ai']}\n\n{samples['ai']}"
        # Heterogeneous document (human + ai splice)
        mixed = f"{samples['human']}\n\n{samples['ai']}"
        # Short text (< 50 words)
        short = "Short human sentence for abstention check."
        # Invalid markup-only input -> inference error telemetry
        markup_err = "```python\nprint(1)\n```"

        recs = [
            validate_record(_make_record("p_long", long_ai, category="raw_ai")),
            validate_record(
                _make_record(
                    "p_mix",
                    mixed,
                    category="mixed_authorship",
                    boundaries=[
                        {"start_char": 0, "end_char": len(samples["human"]), "authorship_label": "human"},
                        {"start_char": len(samples["human"]) + 2, "end_char": len(mixed), "authorship_label": "ai"},
                    ],
                )
            ),
            validate_record(_make_record("p_short", short, category="human")),
            validate_record(_make_record("p_err", markup_err, category="human")),
        ]

        engine = RobertaOnnxEngine()
        engine.load()
        outs = run_benchmark_records(engine, recs)
        by_id = {o["id"]: o for o in outs}

        self.assertGreater(by_id["p_long"]["windowCount"], 1)
        self.assertEqual(by_id["p_long"]["classification"], "AI-like")
        self.assertTrue(by_id["p_mix"]["heterogeneous"])
        self.assertEqual(by_id["p_mix"]["classification"], "Uncertain")
        self.assertIn("heterogeneous_windows", by_id["p_mix"]["abstentionReasons"])
        self.assertEqual(by_id["p_short"]["classification"], "Uncertain")
        self.assertIn("insufficient_length", by_id["p_short"]["abstentionReasons"])
        self.assertIsNotNone(by_id["p_err"]["error"])
        self.assertIn("inference_error", by_id["p_err"]["abstentionReasons"])


if __name__ == "__main__":
    unittest.main()
