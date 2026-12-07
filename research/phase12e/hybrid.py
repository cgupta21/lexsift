"""Experimental Hybrid Inference Engine (510/64 document + adaptive-256 passage evidence)."""

from __future__ import annotations

import re
import time
from typing import Any

import numpy as np

from backend.pipeline import (
    MAX_DOCUMENT_WINDOWS,
    MIN_CONFIDENT_WINDOW_TOKENS,
    PLATT_COEF,
    PLATT_INTERCEPT,
    THR_AI_LIKE,
    THR_HUMAN_LIKE,
    InputValidationError,
    RobertaOnnxEngine,
    _sigmoid,
    apply_platt_calibration,
    build_token_windows,
    compute_deduplicated_token_weights,
)
from research.phase12d.preprocessing import clean_text_lex013, validate_and_assess_input_lex013
from research.phase12e.source_mapping import (
    map_window_to_source_offsets_lex007,
    resolve_passage_spans_lex007,
)


def _build_adaptive_passage_windows_lex013(
    engine: RobertaOnnxEngine,
    raw_text: str,
    window_tokens: int = 256,
) -> tuple[list[dict[str, Any]], int]:
    """Builds paragraph-aware 256-token windows using LEX-013 cleaned text."""
    assert engine.tokenizer is not None
    cleaned = clean_text_lex013(raw_text.strip())
    full_ids = list(engine.tokenizer.encode(cleaned, add_special_tokens=False).ids)
    total_tokens = len(full_ids)

    paras = [u.strip() for u in re.split(r"\n\s*\n+", raw_text) if u.strip()]
    if len(paras) < 2:
        wins, _ = build_token_windows(
            full_ids,
            window_content_tokens=510,
            overlap_tokens=64,
            max_windows=MAX_DOCUMENT_WINDOWS,
        )
        return wins, total_tokens

    unit_token_lists: list[list[int]] = []
    for p in paras:
        cp = clean_text_lex013(p)
        if not cp:
            continue
        ids = list(engine.tokenizer.encode(cp, add_special_tokens=False).ids)
        if ids:
            unit_token_lists.append(ids)

    if not unit_token_lists:
        wins, _ = build_token_windows(
            full_ids,
            window_content_tokens=window_tokens,
            overlap_tokens=0,
            max_windows=MAX_DOCUMENT_WINDOWS,
        )
        return wins, total_tokens

    windows: list[dict[str, Any]] = []
    cursor = 0
    current_ids: list[int] = []
    current_start = 0

    for ids in unit_token_lists:
        if len(windows) >= MAX_DOCUMENT_WINDOWS:
            break
        if len(ids) > window_tokens:
            if current_ids:
                windows.append(
                    {
                        "windowIndex": len(windows),
                        "tokenStart": current_start,
                        "tokenEnd": current_start + len(current_ids),
                        "tokenIds": current_ids,
                    }
                )
                current_ids = []
            sub_wins, _ = build_token_windows(
                ids,
                window_content_tokens=window_tokens,
                overlap_tokens=0,
                max_windows=MAX_DOCUMENT_WINDOWS - len(windows),
            )
            for sw in sub_wins:
                windows.append(
                    {
                        "windowIndex": len(windows),
                        "tokenStart": cursor + sw["tokenStart"],
                        "tokenEnd": cursor + sw["tokenEnd"],
                        "tokenIds": sw["tokenIds"],
                    }
                )
            cursor += len(ids)
            current_start = cursor
        elif len(current_ids) + len(ids) > window_tokens and current_ids:
            windows.append(
                {
                    "windowIndex": len(windows),
                    "tokenStart": current_start,
                    "tokenEnd": current_start + len(current_ids),
                    "tokenIds": current_ids,
                }
            )
            current_start = cursor
            current_ids = list(ids)
            cursor += len(ids)
        else:
            if not current_ids:
                current_start = cursor
            current_ids.extend(ids)
            cursor += len(ids)

    if current_ids and len(windows) < MAX_DOCUMENT_WINDOWS:
        windows.append(
            {
                "windowIndex": len(windows),
                "tokenStart": current_start,
                "tokenEnd": current_start + len(current_ids),
                "tokenIds": current_ids,
            }
        )

    return windows, max(total_tokens, cursor)


def _infer_window_logits(engine: RobertaOnnxEngine, token_ids: list[int]) -> tuple[float, float]:
    assert engine.session is not None
    bos = 0
    eos = 2
    input_ids = np.array([[bos] + token_ids + [eos]], dtype=np.int64)
    attention_mask = np.ones_like(input_ids, dtype=np.int64)
    logits = engine.session.run(
        ["logits"],
        {"input_ids": input_ids, "attention_mask": attention_mask},
    )[0][0]
    return float(logits[0]), float(logits[1])


def run_hybrid_inference(
    engine: RobertaOnnxEngine,
    raw_text: str,
    *,
    enable_window_reuse: bool = True,
    skip_passages_below_min_words: bool = True,
) -> dict[str, Any]:
    """Runs Phase 12E Hybrid Inference with shared ONNX session & tokenizer.

    - Document-level classification: 510-token windows, 64-token overlap.
    - Passage-level evidence: Adaptive paragraph-aware 256-token windows + LEX-007 source mapping.
    - Document classification and passage evidence stay strictly decoupled, while preserving
      heterogeneity safeguards.
    """
    t0 = time.perf_counter()
    try:
        safeguards = validate_and_assess_input_lex013(raw_text)
    except InputValidationError as exc:
        return {
            "error": str(exc),
            "wordCount": 0,
            "classification": "Uncertain",
            "calibratedAiProb": None,
            "margin": None,
            "heterogeneous": False,
            "passages": [],
            "spans": [],
            "docWindowsRun": 0,
            "passageWindowsTotal": 0,
            "passageWindowsReused": 0,
            "passageWindowsNew": 0,
            "selectiveSkipped": True,
            "docInferenceMs": 0.0,
            "passageInferenceMs": 0.0,
            "totalMs": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    assert engine.tokenizer is not None
    cleaned = safeguards.cleaned_text
    full_ids = list(engine.tokenizer.encode(cleaned, add_special_tokens=False).ids)
    total_tokens = len(full_ids)

    # 1. Document-level 510/64 inference
    t_doc = time.perf_counter()
    doc_wins, skipped_tokens = build_token_windows(
        full_ids,
        window_content_tokens=510,
        overlap_tokens=64,
        max_windows=MAX_DOCUMENT_WINDOWS,
    )
    logit_cache: dict[tuple[int, ...], tuple[float, float]] = {}
    doc_logits: list[tuple[float, float]] = []
    for w in doc_wins:
        key = tuple(w["tokenIds"])
        if enable_window_reuse and key in logit_cache:
            lg = logit_cache[key]
        else:
            lg = _infer_window_logits(engine, w["tokenIds"])
            logit_cache[key] = lg
        doc_logits.append(lg)

    weights = compute_deduplicated_token_weights(doc_wins)
    w_sum = sum(weights) or 1.0
    agg_h = sum(lg[0] * wt for lg, wt in zip(doc_logits, weights)) / w_sum
    agg_a = sum(lg[1] * wt for lg, wt in zip(doc_logits, weights)) / w_sum
    doc_margin = agg_a - agg_h
    doc_prob = apply_platt_calibration(agg_h, agg_a)

    analyzed_unique = sum(1 for wt in weights if wt > 0)
    coverage_ratio = (len(set(idx for w in doc_wins for idx in range(w["tokenStart"], w["tokenEnd"]))) / total_tokens) if total_tokens else 0.0
    low_coverage = coverage_ratio < 0.75

    if doc_prob >= THR_AI_LIKE:
        doc_class = "AI-like"
    elif doc_prob <= THR_HUMAN_LIKE:
        doc_class = "Human-like"
    else:
        doc_class = "Uncertain"

    if safeguards.insufficient_length or safeguards.unsupported_language or low_coverage:
        doc_class = "Uncertain"

    doc_ms = (time.perf_counter() - t_doc) * 1000.0

    # 2. Passage-level adaptive 256-token inference (selective + window reuse)
    t_pas = time.perf_counter()
    passages: list[dict[str, Any]] = []
    reused_count = 0
    new_count = 0
    selective_skipped = False

    if skip_passages_below_min_words and safeguards.insufficient_length:
        selective_skipped = True
    else:
        pas_wins, pas_total_tokens = _build_adaptive_passage_windows_lex013(engine, raw_text, window_tokens=256)
        min_search_from = 0
        for pw in pas_wins:
            key = tuple(pw["tokenIds"])
            if enable_window_reuse and key in logit_cache:
                lg = logit_cache[key]
                reused_count += 1
            else:
                lg = _infer_window_logits(engine, pw["tokenIds"])
                logit_cache[key] = lg
                new_count += 1

            p_prob = apply_platt_calibration(lg[0], lg[1])
            tok_len = len(pw["tokenIds"])
            if tok_len < MIN_CONFIDENT_WINDOW_TOKENS:
                p_class = "Uncertain"
            elif p_prob >= THR_AI_LIKE:
                p_class = "AI-like"
            elif p_prob <= THR_HUMAN_LIKE:
                p_class = "Human-like"
            else:
                p_class = "Uncertain"

            decoded = engine.tokenizer.decode(pw["tokenIds"], skip_special_tokens=True)
            s_off, e_off = map_window_to_source_offsets_lex007(
                decoded,
                raw_text,
                min_search_from=min_search_from,
                token_start=pw["tokenStart"],
                token_end=pw["tokenEnd"],
                total_tokens=max(1, pas_total_tokens),
            )
            min_search_from = max(min_search_from, e_off)
            passages.append(
                {
                    "windowIndex": pw["windowIndex"],
                    "tokenStart": pw["tokenStart"],
                    "tokenEnd": pw["tokenEnd"],
                    "tokenCount": tok_len,
                    "startOffset": s_off,
                    "endOffset": e_off,
                    "calibratedAiProb": round(p_prob, 4),
                    "classification": p_class,
                }
            )

    pas_ms = (time.perf_counter() - t_pas) * 1000.0

    # Heterogeneity safeguard: preserve separate doc classification, withhold verdict if mixed
    ai_passages = sum(1 for p in passages if p["classification"] == "AI-like")
    hu_passages = sum(1 for p in passages if p["classification"] == "Human-like")
    heterogeneous = ai_passages > 0 and hu_passages > 0
    if heterogeneous:
        doc_class = "Uncertain"

    spans = resolve_passage_spans_lex007(raw_text, passages)
    total_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "error": None,
        "wordCount": safeguards.word_count,
        "classification": doc_class,
        "calibratedAiProb": round(doc_prob, 4),
        "margin": round(doc_margin, 6),
        "heterogeneous": heterogeneous,
        "coverageRatio": round(coverage_ratio, 4),
        "truncated": skipped_tokens > 0,
        "passages": passages,
        "spans": spans,
        "docWindowsRun": len(doc_wins),
        "passageWindowsTotal": len(passages),
        "passageWindowsReused": reused_count,
        "passageWindowsNew": new_count,
        "selectiveSkipped": selective_skipped,
        "docInferenceMs": round(doc_ms, 2),
        "passageInferenceMs": round(pas_ms, 2),
        "totalMs": round(total_ms, 2),
    }
