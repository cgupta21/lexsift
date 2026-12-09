"""Parity-verified Phase 12A benchmark runner reusing backend.pipeline.RobertaOnnxEngine."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import onnxruntime as ort
import tokenizers

from backend.pipeline import (
    PRIMARY_MODEL_ID,
    PRIMARY_MODEL_REVISION,
    InputValidationError,
    RobertaOnnxEngine,
    validate_and_assess_input,
)
from research.phase12a.schema import BenchmarkRecord


def _softmax_ai(logit_human: float, logit_ai: float) -> float:
    m = max(logit_human, logit_ai)
    eh = math.exp(logit_human - m)
    ea = math.exp(logit_ai - m)
    return round(ea / (eh + ea), 6)


def _derive_abstention_reasons(
    record: BenchmarkRecord,
    result: dict[str, Any],
) -> list[str]:
    if result["classification"] != "Uncertain":
        return []
    reasons: list[str] = []
    if result["wordCount"] < 50:
        reasons.append("insufficient_length")
    warnings = result.get("warnings") or []
    if any("non-Latin" in w for w in warnings):
        reasons.append("non_latin_script")
    if result.get("heterogeneous"):
        reasons.append("heterogeneous_windows")
    cov = result.get("tokenCoverage") or {}
    if cov.get("truncated") and float(cov.get("coverageRatio", 1.0)) < 0.75:
        reasons.append("significant_unprocessed")
    if not reasons:
        reasons.append("uncertain_threshold_band")
    return reasons


def verify_browser_parity(engine: RobertaOnnxEngine, fixtures_path: Path) -> dict[str, Any]:
    """Verifies Python ONNX Runtime parity against browser_parity_fixtures.json."""
    fixtures = json.loads(fixtures_path.read_text(encoding="utf-8"))
    matched = 0
    token_mismatches = 0
    max_logit_diff = 0.0
    max_prob_diff = 0.0

    for fx in fixtures:
        text = fx["text"]
        if "expected_error" in fx:
            try:
                validate_and_assess_input(text)
                raise AssertionError(f"Expected validation error for fixture {fx['id']}")
            except InputValidationError:
                matched += 1
                continue

        sg = validate_and_assess_input(text)
        if sg.cleaned_text != fx["cleaned_text"] or sg.word_count != fx["word_count"]:
            raise AssertionError(f"Preprocessing mismatch on fixture {fx['id']}")

        assert engine.tokenizer is not None
        enc = engine.tokenizer.encode(sg.cleaned_text, add_special_tokens=False)
        tok_ids = [0, *enc.ids[:510], 2]
        if "input_ids" in fx and tok_ids != fx["input_ids"]:
            token_mismatches += 1

        res = engine.analyse(text)
        if "logits" in fx:
            max_logit_diff = max(
                max_logit_diff,
                abs(res["aggregatedLogits"][0] - fx["logits"][0]),
                abs(res["aggregatedLogits"][1] - fx["logits"][1]),
            )
        if "calibrated_ai_prob" in fx:
            max_prob_diff = max(
                max_prob_diff,
                abs(res["calibratedAiProbability"] - fx["calibrated_ai_prob"]),
            )
        matched += 1

    return {
        "fixturesMatched": matched,
        "fixturesTotal": len(fixtures),
        "tokenMismatches": token_mismatches,
        "maxLogitDiff": round(max_logit_diff, 6),
        "maxProbDiff": round(max_prob_diff, 6),
    }


def run_benchmark_records(
    engine: RobertaOnnxEngine,
    records: list[BenchmarkRecord],
) -> list[dict[str, Any]]:
    """Runs the frozen ONNX pipeline over BenchmarkRecord items and records full telemetry."""
    runtime_version = f"onnxruntime=={ort.__version__};tokenizers=={tokenizers.__version__}"
    outputs: list[dict[str, Any]] = []

    for rec in records:
        t0 = time.perf_counter()
        try:
            res = engine.analyse(rec.text)
            lh, la = res["aggregatedLogits"]
            raw_softmax = _softmax_ai(lh, la)
            reasons = _derive_abstention_reasons(rec, res)
            window_offsets = [
                {
                    "windowIndex": p["windowIndex"],
                    "tokenStart": p["tokenStart"],
                    "tokenEnd": p["tokenEnd"],
                    "startOffset": p["startOffset"],
                    "endOffset": p["endOffset"],
                }
                for p in res["passages"]
            ]
            outputs.append(
                {
                    "id": rec.id,
                    "split": rec.split,
                    "authorship_category": rec.authorship_category,
                    "writing_style": rec.writing_style,
                    "length_bucket": rec.length_bucket,
                    "generator": rec.generator or "none",
                    "modelId": PRIMARY_MODEL_ID,
                    "modelRevision": PRIMARY_MODEL_REVISION,
                    "runtimeVersion": runtime_version,
                    "inputChars": len(rec.text),
                    "wordCount": res["wordCount"],
                    "tokenCount": res["tokenCoverage"]["totalTokens"],
                    "windowCount": res["windowCount"],
                    "windowOffsets": window_offsets,
                    "rawLogits": [lh, la],
                    "rawSoftmaxAiProb": raw_softmax,
                    "calibratedAiProb": res["calibratedAiProbability"],
                    "classification": res["classification"],
                    "heterogeneous": res["heterogeneous"],
                    "abstentionReasons": reasons,
                    "passages": res["passages"],
                    "passageBoundaries": [
                        {
                            "start_char": b.start_char,
                            "end_char": b.end_char,
                            "authorship_label": b.authorship_label,
                        }
                        for b in rec.passage_boundaries
                    ],
                    "processingTimeMs": res["inferenceTimeMs"],
                    "error": None,
                }
            )
        except Exception as exc:
            outputs.append(
                {
                    "id": rec.id,
                    "split": rec.split,
                    "authorship_category": rec.authorship_category,
                    "writing_style": rec.writing_style,
                    "length_bucket": rec.length_bucket,
                    "generator": rec.generator or "none",
                    "modelId": PRIMARY_MODEL_ID,
                    "modelRevision": PRIMARY_MODEL_REVISION,
                    "runtimeVersion": runtime_version,
                    "inputChars": len(rec.text),
                    "wordCount": rec.word_count,
                    "tokenCount": rec.token_count or 0,
                    "windowCount": 0,
                    "windowOffsets": [],
                    "rawLogits": None,
                    "rawSoftmaxAiProb": None,
                    "calibratedAiProb": None,
                    "classification": "Uncertain",
                    "heterogeneous": False,
                    "abstentionReasons": ["inference_error"],
                    "passages": [],
                    "passageBoundaries": [],
                    "processingTimeMs": round((time.perf_counter() - t0) * 1000.0, 2),
                    "error": str(exc),
                }
            )

    return outputs
