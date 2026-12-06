"""Unit tests for research/detector_engine.py."""

from __future__ import annotations

import unittest

from detector_engine import (
    MAX_MODEL_TOKENS,
    MODEL_ID,
    MODEL_REVISION,
    DetectorValidationError,
    RobertaDetectionEngine,
)


class TestRobertaDetectionEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.engine = RobertaDetectionEngine(device="cpu")

    def test_model_identity_and_labels(self) -> None:
        self.assertEqual(self.engine.model_id, MODEL_ID)
        self.assertEqual(self.engine.revision, MODEL_REVISION)
        self.assertEqual(self.engine.human_index, 0)
        self.assertEqual(self.engine.ai_index, 1)

    def test_deterministic_inference(self) -> None:
        sample = "This is a straightforward human-written paragraph discussing everyday weather and coffee."
        p1 = self.engine.predict(sample)
        p2 = self.engine.predict(sample)
        self.assertEqual(p1.raw_logits, p2.raw_logits)
        self.assertAlmostEqual(p1.prob_ai, p2.prob_ai, places=7)
        self.assertAlmostEqual(p1.prob_human + p1.prob_ai, 1.0, places=6)
        self.assertFalse(p1.truncated)
        self.assertEqual(p1.token_coverage, 1.0)

    def test_truncation_and_coverage_reporting(self) -> None:
        long_text = " ".join(["Precision document intelligence evaluation"] * 300)
        pred = self.engine.predict(long_text)
        self.assertTrue(pred.truncated)
        self.assertGreater(pred.total_tokens, MAX_MODEL_TOKENS)
        self.assertEqual(pred.analyzed_tokens, MAX_MODEL_TOKENS)
        self.assertLess(pred.token_coverage, 1.0)
        self.assertGreater(pred.token_coverage, 0.0)

    def test_structured_validation_errors(self) -> None:
        with self.assertRaises(DetectorValidationError) as ctx_empty:
            self.engine.predict("   \n\t  ")
        self.assertEqual(ctx_empty.exception.code, "EMPTY_INPUT")

        with self.assertRaises(DetectorValidationError) as ctx_markup:
            self.engine.predict("```python\nprint('hi')\n```")
        self.assertEqual(ctx_markup.exception.code, "EMPTY_AFTER_CLEANING")


if __name__ == "__main__":
    unittest.main()
