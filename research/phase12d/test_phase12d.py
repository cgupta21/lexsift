from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from backend.pipeline import clean_markdown
from research.phase12d.calibration import (
    _sigmoid,
    apply_isotonic,
    evaluate_calibrated_probs,
    fit_isotonic,
    fit_length_aware_platt,
    fit_platt,
    fit_temperature,
)
from research.phase12d.partitions import build_phase12d_splits
from research.phase12d.preprocessing import (
    clean_markdown_lex013,
    validate_and_assess_input_lex013,
)
from unittest import mock

import research.phase12d.runner as runner_mod
from research.phase12a.schema import BenchmarkRecord


class TestLex013Preprocessing(unittest.TestCase):
    def test_single_and_multiline_blockquotes_preserved(self) -> None:
        text = "> First quoted line.\n> Second quoted line."
        cleaned = clean_markdown_lex013(text)
        self.assertEqual(cleaned, "First quoted line.\nSecond quoted line.")

    def test_nested_blockquotes_preserved(self) -> None:
        text = "> Outer\n>> Nested quote\n>>> Deeply nested"
        cleaned = clean_markdown_lex013(text)
        self.assertEqual(cleaned, "Outer\nNested quote\nDeeply nested")

    def test_plain_greater_than_symbols_preserved(self) -> None:
        text = ">50% of respondents agreed.\n>>> Bitwise or prompt line"
        cleaned = clean_markdown_lex013(text)
        self.assertIn("50% of respondents agreed.", cleaned)
        self.assertIn("Bitwise or prompt line", cleaned)
        # Original clean_markdown deleted the entire line
        self.assertEqual(clean_markdown(text).strip(), "")

    def test_mixed_markdown_and_paragraphs(self) -> None:
        text = "# Heading\n\n> Quoted **bold** claim with [link](https://example.com).\n\nNormal paragraph."
        cleaned = clean_markdown_lex013(text)
        self.assertIn("Heading", cleaned)
        self.assertIn("Quoted bold claim with link.", cleaned)
        self.assertIn("Normal paragraph.", cleaned)

    def test_academic_abstract_blockquote_recovered(self) -> None:
        abstract = (
            "> "
            + " ".join(["We investigate empirical neural scaling laws across diverse corpora."] * 10)
        )
        self.assertEqual(clean_markdown(abstract), "")
        assessment = validate_and_assess_input_lex013(abstract)
        self.assertGreaterEqual(assessment.word_count, 60)
        self.assertIn("We investigate empirical neural scaling laws", assessment.cleaned_text)


class TestPhase12dPartitions(unittest.TestCase):
    def test_zero_train_exposure_and_zero_group_leakage(self) -> None:
        splits = build_phase12d_splits()
        cal_split = splits["calSplit"]
        sel_split = splits["selSplit"]
        self.assertGreater(splits["trainExposedExcluded"], 0)
        self.assertGreater(len(cal_split), 100)
        self.assertGreater(len(sel_split), 200)

        for rec in cal_split + sel_split:
            self.assertNotIn("phase07_dev_train", rec.prior_exposure or "")

        def gk(r):
            return r.source_doc_id or r.prompt_family or r.paraphrase_lineage or r.id

        cal_groups = {gk(r) for r in cal_split}
        sel_groups = {gk(r) for r in sel_split}
        self.assertEqual(cal_groups & sel_groups, set())


class TestPhase12dCalibration(unittest.TestCase):
    def test_calibration_methods_and_short_text_abstention(self) -> None:
        logits = [-3.0, -2.0, -1.0, 0.5, 1.5, 2.5, 3.0, 4.0]
        labels = [0, 0, 0, 0, 1, 1, 1, 1]
        wcs = [120, 80, 200, 90, 180, 250, 300, 400]

        a, b = fit_platt(logits, labels)
        platt_probs = [_sigmoid(a * z + b) for z in logits]
        self.assertTrue(all(0.0 < p < 1.0 for p in platt_probs))
        self.assertLess(platt_probs[0], platt_probs[-1])

        temp = fit_temperature(logits, labels)
        self.assertGreaterEqual(temp, 0.5)

        iso = fit_isotonic(logits, labels)
        iso_probs = [apply_isotonic(z, iso) for z in logits]
        self.assertEqual(iso_probs, sorted(iso_probs))

        len_params = fit_length_aware_platt(logits, labels, wcs)
        self.assertIn("lt150", len_params)
        self.assertIn("ge150", len_params)

        metrics = evaluate_calibrated_probs(
            [0.99, 0.01, 0.99, 0.01],
            [1, 0, 1, 0],
            [20, 25, 120, 140],
            0.2907,
            0.9769,
        )
        self.assertEqual(metrics["counts"]["absH"], 1)
        self.assertEqual(metrics["counts"]["absA"], 1)
        self.assertEqual(metrics["counts"]["tp"], 1)
        self.assertEqual(metrics["counts"]["tn"], 1)


class TestPhase12dCheckpoints(unittest.TestCase):
    def test_checkpoint_resume_without_recomputing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_dir = Path(tmp)
            cand = runner_mod.get_candidates()[0]
            ckpt = ckpt_dir / f"{cand.id}__sel.jsonl"
            expected = {"id": "s1", "error": None, "margin": 1.2}
            ckpt.write_text(json.dumps(expected) + "\n", encoding="utf-8")
            rec = mock.Mock(id="s1")
            with mock.patch.object(runner_mod, "CKPT_DIR", ckpt_dir):
                rows = runner_mod._run_candidate_on_records(cand, [rec], "sel")
            self.assertEqual(rows, [expected])


if __name__ == "__main__":
    unittest.main()
