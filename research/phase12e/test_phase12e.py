from __future__ import annotations

import json
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from research.phase12e.collect_holdout import _norm_hash
from research.phase12e.explanations import build_result_explanation
from research.phase12e.hybrid import run_hybrid_inference
from research.phase12e.source_mapping import (
    map_window_to_source_offsets_lex007,
    resolve_passage_spans_lex007,
    snap_to_word_boundaries,
)


class TestLex007SourceMapping(unittest.TestCase):
    def test_no_mid_word_boundaries_and_punctuation_preserved(self) -> None:
        text = "Alpha beta gamma, delta epsilon! Zeta."
        # Cut intentionally inside 'beta' (7..9) and 'epsilon' (26..30)
        s, e = snap_to_word_boundaries(text, 7, 30)
        self.assertEqual(text[s:e], "beta gamma, delta epsilon!")

    def test_repeated_paragraphs_map_monotonically(self) -> None:
        para = "This exact paragraph repeats identically in multiple sections of the document."
        text = f"{para}\n\nMiddle unique section with different words.\n\n{para}"
        s1, e1 = map_window_to_source_offsets_lex007(para, text, 0, 0, 12, 30)
        s2, e2 = map_window_to_source_offsets_lex007(para, text, e1, 18, 30, 30)
        self.assertEqual(s1, 0)
        self.assertGreater(s2, e1)
        self.assertEqual(text[s2:e2], para)

    def test_resolve_spans_non_overlapping_lossless_and_unanalysed_visible(self) -> None:
        text = "First passage words here.\n\nUnanalysed middle prose stays visible.\n\nLast passage words here."
        passages = [
            {"windowIndex": 0, "startOffset": 0, "endOffset": 25, "calibratedAiProb": 0.99, "classification": "AI-like"},
            {"windowIndex": 1, "startOffset": 67, "endOffset": len(text), "calibratedAiProb": 0.05, "classification": "Human-like"},
        ]
        spans = resolve_passage_spans_lex007(text, passages)
        self.assertEqual("".join(sp["text"] for sp in spans), text)
        prev_end = 0
        for sp in spans:
            self.assertEqual(sp["startOffset"], prev_end)
            prev_end = sp["endOffset"]
        unanalysed = [sp for sp in spans if sp["label"] == "Unanalysed" and not sp["formattingOnly"]]
        self.assertEqual(len(unanalysed), 1)
        self.assertIn("Unanalysed middle prose", unanalysed[0]["text"])

    def test_unicode_and_markdown_span_reconstruction(self) -> None:
        text = "> Café naïve résumé — **important** point.\n\nSecond paragraph."
        passages = [
            {"windowIndex": 0, "startOffset": 2, "endOffset": 42, "calibratedAiProb": 0.1, "classification": "Human-like"},
        ]
        spans = resolve_passage_spans_lex007(text, passages)
        self.assertEqual("".join(sp["text"] for sp in spans), text)


class _FakeEncoded:
    def __init__(self, ids: list[int]) -> None:
        self.ids = ids


class _FakeTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> _FakeEncoded:
        words = text.split()
        return _FakeEncoded([i + 10 for i, _ in enumerate(words)])

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return " ".join(f"w{i}" for i in ids)


class _FakeSession:
    def __init__(self, logit_fn) -> None:
        self._logit_fn = logit_fn
        self.calls = 0

    def run(self, _outputs, inputs):
        self.calls += 1
        n_toks = int(inputs["input_ids"].shape[1]) - 2
        lg = self._logit_fn(self.calls, n_toks)
        return [np.array([lg], dtype=np.float32)]


class TestHybridInference(unittest.TestCase):
    def test_below_50_words_abstains_and_skips_passages(self) -> None:
        engine = mock.Mock()
        engine.tokenizer = _FakeTokenizer()
        engine.session = _FakeSession(lambda _c, _n: (2.0, -2.0))
        res = run_hybrid_inference(engine, "Short sample with only eight words total.")
        self.assertIsNone(res["error"])
        self.assertEqual(res["classification"], "Uncertain")
        self.assertTrue(res["selectiveSkipped"])
        self.assertEqual(res["passages"], [])

    def test_window_reuse_and_heterogeneity_safeguard(self) -> None:
        # Single-paragraph 80-word text reuses the 510-window directly (0 new passage calls)
        p1 = " ".join(f"word{i}" for i in range(80))
        engine = mock.Mock()
        engine.tokenizer = _FakeTokenizer()
        engine.session = _FakeSession(lambda _c, _n: (-3.0, 4.0))
        res = run_hybrid_inference(engine, p1)
        self.assertEqual(res["docWindowsRun"], 1)
        self.assertEqual(res["passageWindowsReused"], 1)
        self.assertEqual(res["passageWindowsNew"], 0)

        # Two-paragraph 365-word text (>256 tokens) splits into 2 distinct adaptive windows: Human + AI -> heterogeneous=True
        pa = " ".join(f"alpha{i}" for i in range(180))
        pb = " ".join(f"beta{i}" for i in range(185))
        p2 = f"{pa}\n\n{pb}"
        # Call 1 = doc window (Human), Call 2 = pas1 (Human), Call 3 = pas2 (AI)
        logits_seq = [(4.0, -3.0), (4.0, -3.0), (-4.0, 5.0)]
        engine2 = mock.Mock()
        engine2.tokenizer = _FakeTokenizer()
        engine2.session = _FakeSession(lambda c, _n: logits_seq[min(c - 1, len(logits_seq) - 1)])
        res2 = run_hybrid_inference(engine2, p2)
        self.assertTrue(res2["heterogeneous"])
        self.assertEqual(res2["classification"], "Uncertain")


class TestExplanationsAndHoldout(unittest.TestCase):
    def test_all_seven_explanation_states(self) -> None:
        states = [
            build_result_explanation(classification="Uncertain", calibrated_prob=0.99, word_count=30).state,
            build_result_explanation(classification="Uncertain", calibrated_prob=0.5, word_count=120, heterogeneous=True).state,
            build_result_explanation(classification="Uncertain", calibrated_prob=0.5, word_count=400, coverage_ratio=0.5).state,
            build_result_explanation(classification="Uncertain", calibrated_prob=0.95, word_count=350).state,
            build_result_explanation(classification="Uncertain", calibrated_prob=None, word_count=0, error_code="INVALID_INPUT").state,
            build_result_explanation(classification="Uncertain", calibrated_prob=None, word_count=0, error_code="INFERENCE_FAILED").state,
        ]
        self.assertEqual(
            states,
            [
                "below_50_words_abstention",
                "heterogeneous_passage_evidence",
                "insufficient_coverage_abstention",
                "borderline_uncertain",
                "input_validation_failure",
                "technical_inference_error",
            ],
        )
        short_adv = build_result_explanation(classification="AI-like", calibrated_prob=0.98, word_count=120)
        self.assertIsNotNone(short_adv.shortTextNote)
        self.assertIsNotNone(short_adv.borderlineNote)
        self.assertIn("not the percentage of AI-written words", short_adv.scoreDisclaimer)

    def test_holdout_manifest_not_evaluated(self) -> None:
        manifest_path = Path("research/datasets/phase12e_holdout_pending/manifest.json")
        if manifest_path.exists():
            m = json.loads(manifest_path.read_text("utf-8"))
            self.assertFalse(m["evaluatedDuringPhase12E"])
            self.assertGreater(m["totalCollectedHumanSamples"], 0)
        self.assertEqual(_norm_hash("Hello   World!"), _norm_hash("hello world!"))


if __name__ == "__main__":
    unittest.main()
