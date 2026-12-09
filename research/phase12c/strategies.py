"""Experimental windowing, segmentation, and aggregation strategies reusing frozen model."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from backend.pipeline import (
    MAX_DOCUMENT_WINDOWS,
    MIN_CONFIDENT_WINDOW_TOKENS,
    PLATT_COEF,
    PLATT_INTERCEPT,
    PRIMARY_MODEL_ID,
    PRIMARY_MODEL_REVISION,
    THR_AI_LIKE,
    THR_HUMAN_LIKE,
    RobertaOnnxEngine,
    _find_window_char_range,
    _sigmoid,
    apply_platt_calibration,
    build_token_windows,
    clean_text,
    compute_deduplicated_token_weights,
    validate_and_assess_input,
)


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    segmentation: str  # "fixed" | "sentence" | "paragraph" | "adaptive"
    window_tokens: int
    overlap_tokens: int
    aggregation: str  # "cov_logit_platt" | "median_logit_platt" | "heterogeneity_strict" | "two_tier_evidence"


def _split_segments_with_tokens(
    engine: RobertaOnnxEngine,
    raw_text: str,
    mode: str,
    window_tokens: int,
    overlap_tokens: int,
) -> tuple[list[dict[str, Any]], int]:
    """Produces token windows with preserved special-token budget and full coverage."""
    assert engine.tokenizer is not None
    cleaned = clean_text(raw_text.strip())
    full_ids = list(engine.tokenizer.encode(cleaned, add_special_tokens=False).ids)
    total_tokens = len(full_ids)

    if mode == "fixed":
        wins, _ = build_token_windows(
            full_ids,
            window_content_tokens=window_tokens,
            overlap_tokens=overlap_tokens,
            max_windows=MAX_DOCUMENT_WINDOWS,
        )
        return wins, total_tokens

    # Split raw_text into paragraphs or sentences, clean each piece, tokenize, and pack up to window_tokens
    if mode == "paragraph":
        units = [u.strip() for u in re.split(r"\n\s*\n+", raw_text) if u.strip()]
    elif mode == "sentence":
        units = [u.strip() for u in re.split(r"(?<=[.!?])\s+", cleaned) if u.strip()]
    elif mode == "adaptive":
        paras = [u.strip() for u in re.split(r"\n\s*\n+", raw_text) if u.strip()]
        if len(paras) >= 2:
            units = paras
        else:
            wins, _ = build_token_windows(
                full_ids,
                window_content_tokens=510,
                overlap_tokens=64,
                max_windows=MAX_DOCUMENT_WINDOWS,
            )
            return wins, total_tokens
    else:
        raise ValueError(f"Unknown segmentation mode: {mode}")

    unit_token_lists: list[list[int]] = []
    for u in units:
        cu = clean_text(u)
        if not cu:
            continue
        ids = list(engine.tokenizer.encode(cu, add_special_tokens=False).ids)
        if ids:
            unit_token_lists.append(ids)

    if not unit_token_lists:
        wins, _ = build_token_windows(
            full_ids,
            window_content_tokens=window_tokens,
            overlap_tokens=overlap_tokens,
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
            # Flush current packed buffer first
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
            # Split oversized paragraph/sentence safely with overlap
            sub_wins, _ = build_token_windows(
                ids,
                window_content_tokens=window_tokens,
                overlap_tokens=min(overlap_tokens, max(0, window_tokens - 32)),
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
            continue

        if current_ids and len(current_ids) + len(ids) > window_tokens:
            windows.append(
                {
                    "windowIndex": len(windows),
                    "tokenStart": current_start,
                    "tokenEnd": current_start + len(current_ids),
                    "tokenIds": current_ids,
                }
            )
            current_ids = list(ids)
            current_start = cursor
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

    recomputed_total = max(total_tokens, cursor)
    return windows, recomputed_total


def _weighted_median(values: list[float], weights: list[float]) -> float:
    if not values:
        return 0.0
    pairs = sorted(zip(values, weights), key=lambda x: x[0])
    total_w = sum(w for _, w in pairs)
    if total_w <= 0:
        return pairs[len(pairs) // 2][0]
    cum = 0.0
    for val, w in pairs:
        cum += w
        if cum >= total_w * 0.5:
            return val
    return pairs[-1][0]


def run_experiment_on_text(
    engine: RobertaOnnxEngine,
    raw_text: str,
    cfg: ExperimentConfig,
) -> dict[str, Any]:
    """Runs a Phase 12C experimental configuration without altering frozen production code."""
    assert engine.session is not None and engine.tokenizer is not None
    t0 = time.perf_counter()
    safeguards = validate_and_assess_input(raw_text)
    windows, total_tokens = _split_segments_with_tokens(
        engine,
        raw_text,
        cfg.segmentation,
        cfg.window_tokens,
        cfg.overlap_tokens,
    )
    weights = compute_deduplicated_token_weights(windows)

    passages: list[dict[str, Any]] = []
    margins: list[float] = []
    eff_weights: list[float] = []
    human_logits: list[float] = []
    ai_logits: list[float] = []
    search_from = 0

    has_ai_win = False
    has_human_win = False
    min_prob = 1.0
    max_prob = 0.0
    min_conf_tokens = min(MIN_CONFIDENT_WINDOW_TOKENS, max(16, cfg.window_tokens // 4))

    for idx, win in enumerate(windows):
        win_ids = win["tokenIds"]
        input_ids = np.array([[0, *win_ids, 2]], dtype=np.int64)
        attention_mask = np.ones_like(input_ids, dtype=np.int64)
        outputs = engine.session.run(
            None,
            {"input_ids": input_ids, "attention_mask": attention_mask},
        )
        logits = outputs[0][0]
        lh = float(logits[0])
        la = float(logits[1])

        decoded = engine.tokenizer.decode(win_ids, skip_special_tokens=True)
        tok_count = win["tokenEnd"] - win["tokenStart"]
        uw = weights[idx] if idx < len(weights) else float(tok_count)
        p_ai = apply_platt_calibration(lh, la)
        short_win = len(windows) > 1 and tok_count < min_conf_tokens

        win_class = "Uncertain"
        if not short_win and not safeguards.insufficient_length and not safeguards.unsupported_language:
            if p_ai >= THR_AI_LIKE:
                win_class = "AI-like"
                has_ai_win = True
            elif p_ai <= THR_HUMAN_LIKE:
                win_class = "Human-like"
                has_human_win = True

        if not short_win:
            min_prob = min(min_prob, p_ai)
            max_prob = max(max_prob, p_ai)

        ew = uw * 0.25 if short_win else uw
        margins.append(la - lh)
        eff_weights.append(ew)
        human_logits.append(lh)
        ai_logits.append(la)

        so, eo = _find_window_char_range(
            decoded,
            raw_text,
            search_from,
            win["tokenStart"],
            win["tokenEnd"],
            total_tokens,
        )
        search_from = eo
        passages.append(
            {
                "windowIndex": win["windowIndex"],
                "tokenStart": win["tokenStart"],
                "tokenEnd": win["tokenEnd"],
                "tokenCount": tok_count,
                "uniqueTokenWeight": uw,
                "startOffset": so,
                "endOffset": eo,
                "aiProbability": round(p_ai * 10000) / 10000,
                "classification": win_class,
                "shortWindow": short_win,
            }
        )

    unique_covered = round(sum(weights))
    coverage_ratio = min(1.0, unique_covered / total_tokens) if total_tokens > 0 else 1.0
    significant_unprocessed = (total_tokens - unique_covered) > 0 and coverage_ratio < 0.75

    total_w = sum(eff_weights)
    if cfg.aggregation == "median_logit_platt":
        agg_margin = _weighted_median(margins, eff_weights)
    else:
        agg_margin = (
            sum(m * w for m, w in zip(margins, eff_weights)) / total_w if total_w > 0 else 0.0
        )

    calibrated_ai_prob = _sigmoid(PLATT_COEF * agg_margin + PLATT_INTERCEPT)
    prob_spread = max_prob - min_prob if windows else 0.0

    spread_limit = 0.45 if cfg.aggregation == "heterogeneity_strict" else 0.55
    heterogeneous = len(windows) > 1 and ((has_ai_win and has_human_win) or prob_spread >= spread_limit)

    classification = "Uncertain"
    if (
        not safeguards.insufficient_length
        and not safeguards.unsupported_language
        and not heterogeneous
        and not significant_unprocessed
    ):
        if cfg.aggregation == "two_tier_evidence" and len(windows) > 1:
            ai_tok_share = (
                sum(p["uniqueTokenWeight"] for p in passages if p["classification"] == "AI-like")
                / max(1.0, sum(p["uniqueTokenWeight"] for p in passages))
            )
            if calibrated_ai_prob >= THR_AI_LIKE and ai_tok_share >= 0.5:
                classification = "AI-like"
            elif calibrated_ai_prob <= THR_HUMAN_LIKE:
                classification = "Human-like"
        else:
            if calibrated_ai_prob >= THR_AI_LIKE:
                classification = "AI-like"
            elif calibrated_ai_prob <= THR_HUMAN_LIKE:
                classification = "Human-like"

    reasons: list[str] = []
    if classification == "Uncertain":
        if safeguards.insufficient_length:
            reasons.append("insufficient_length")
        if safeguards.unsupported_language:
            reasons.append("non_latin_script")
        if heterogeneous:
            reasons.append("heterogeneous_windows")
        if significant_unprocessed:
            reasons.append("significant_unprocessed")
        if not reasons:
            reasons.append("uncertain_threshold_band")

    return {
        "modelId": PRIMARY_MODEL_ID,
        "modelRevision": PRIMARY_MODEL_REVISION,
        "wordCount": safeguards.word_count,
        "tokenCount": total_tokens,
        "windowCount": len(windows),
        "calibratedAiProb": round(calibrated_ai_prob, 4),
        "classification": classification,
        "heterogeneous": heterogeneous,
        "abstentionReasons": reasons,
        "passages": passages,
        "processingTimeMs": round((time.perf_counter() - t0) * 1000.0, 2),
        "error": None,
    }
