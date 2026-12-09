"""Targeted Phase 12C regression tests for segmentation, aggregation, and baseline errors."""

from __future__ import annotations

import unittest

from backend.pipeline import InputValidationError, RobertaOnnxEngine, validate_and_assess_input
from research.phase12c.strategies import (
    ExperimentConfig,
    _split_segments_with_tokens,
    run_experiment_on_text,
)


class TestPhase12C(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.engine = RobertaOnnxEngine()
        cls.engine.load()

    def test_single_line_blockquote_triggers_expected_validation_error(self) -> None:
        # Reproduces the exact 4 Phase 12B baseline errors caused by cleanMarkdown stripping '^>.*$'
        raw = "> We propose a linear framework for region-based image segmentation and inpainting."
        with self.assertRaises(InputValidationError):
            validate_and_assess_input(raw)

    def test_paragraph_and_sentence_segmentation_preserve_coverage(self) -> None:
        p1 = " ".join(["First human paragraph explaining municipal water engineering practices."] * 12)
        p2 = " ".join(["Second synthetic paragraph describing algorithmic signal processing pipelines."] * 12)
        doc = f"{p1}\n\n{p2}"

        for mode in ("fixed", "sentence", "paragraph", "adaptive"):
            wins, total = _split_segments_with_tokens(self.engine, doc, mode, 128, 0)
            self.assertGreaterEqual(len(wins), 2, f"Expected multi-window split for {mode}")
            covered = set()
            for w in wins:
                self.assertLessEqual(len(w["tokenIds"]), 128)
                covered.update(range(w["tokenStart"], w["tokenEnd"]))
            self.assertEqual(len(covered), total, f"Full token coverage broken for {mode}")

    def test_aggregation_and_passage_offsets(self) -> None:
        p1 = " ".join(["Morning coffee tasted bitter while rain tapped the wooden window frame."] * 10)
        p2 = " ".join(["Furthermore, comprehensive optimization frameworks systematically enhance throughput."] * 10)
        doc = f"{p1}\n\n{p2}"
        for agg in ("cov_logit_platt", "median_logit_platt", "heterogeneity_strict", "two_tier_evidence"):
            cfg = ExperimentConfig(f"test_{agg}", "paragraph", 128, 0, agg)
            res = run_experiment_on_text(self.engine, doc, cfg)
            self.assertIn(res["classification"], {"AI-like", "Human-like", "Uncertain"})
            for p in res["passages"]:
                self.assertGreaterEqual(p["startOffset"], 0)
                self.assertLessEqual(p["endOffset"], len(doc))
                self.assertLessEqual(p["startOffset"], p["endOffset"])


if __name__ == "__main__":
    unittest.main()
