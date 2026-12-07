"""Improved Phase 12E result explanations for all safeguard, borderline, and error states."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from backend.pipeline import THR_AI_LIKE, THR_HUMAN_LIKE

BORDERLINE_MARGIN = 0.05


@dataclass(frozen=True)
class ExplanationResult:
    state: str
    headline: str
    explanation: str
    scoreDisclaimer: str
    shortTextNote: str | None
    borderlineNote: str | None


def build_result_explanation(
    *,
    classification: str,
    calibrated_prob: float | None,
    word_count: int,
    heterogeneous: bool = False,
    coverage_ratio: float = 1.0,
    unsupported_language: bool = False,
    extraction_degraded: bool = False,
    error_code: str | None = None,
    error_message: str | None = None,
) -> ExplanationResult:
    """Builds user-facing explanations that separate calibrated likelihood from AI percentage."""
    score_disclaimer = (
        "Calibrated likelihood scores (0.00–1.00) reflect model confidence on English prose, "
        "not the percentage of AI-written words in the document."
    )

    if error_code == "INVALID_INPUT":
        return ExplanationResult(
            state="input_validation_failure",
            headline="Input cannot be analyzed",
            explanation=error_message or "Input was empty or contained only formatting markup.",
            scoreDisclaimer=score_disclaimer,
            shortTextNote=None,
            borderlineNote=None,
        )

    if error_code is not None:
        return ExplanationResult(
            state="technical_inference_error",
            headline="Analysis interrupted or failed",
            explanation=(
                error_message
                or "Local ONNX inference encountered a technical error before completing analysis."
            ),
            scoreDisclaimer=score_disclaimer,
            shortTextNote=None,
            borderlineNote=None,
        )

    short_note: str | None = None
    if 50 <= word_count < 300:
        short_note = (
            f"Short-text advisory ({word_count} words): reliability is lower below 300 words; "
            "treat single-document verdicts cautiously."
        )

    if word_count < 50:
        return ExplanationResult(
            state="below_50_words_abstention",
            headline="Uncertain — Too short for calibrated analysis",
            explanation=(
                f"Mandatory abstention: input contains {word_count} words (minimum 50 words required). "
                "No conclusive Human-like or AI-like verdict is issued."
            ),
            scoreDisclaimer=score_disclaimer,
            shortTextNote=None,
            borderlineNote=None,
        )

    if unsupported_language:
        return ExplanationResult(
            state="unsupported_script_abstention",
            headline="Uncertain — Non-Latin or unsupported script",
            explanation=(
                "Mandatory abstention: text is predominantly non-Latin script, outside the "
                "English-calibrated scope of this model."
            ),
            scoreDisclaimer=score_disclaimer,
            shortTextNote=short_note,
            borderlineNote=None,
        )

    if extraction_degraded:
        return ExplanationResult(
            state="degraded_extraction_abstention",
            headline="Uncertain — Extraction quality degraded",
            explanation=(
                "Abstention safeguard: document extraction or OCR confidence was too degraded "
                "for a reliable authorship verdict."
            ),
            scoreDisclaimer=score_disclaimer,
            shortTextNote=short_note,
            borderlineNote=None,
        )

    if coverage_ratio < 0.75:
        pct = round(coverage_ratio * 100, 1)
        return ExplanationResult(
            state="insufficient_coverage_abstention",
            headline="Uncertain — Insufficient analysed coverage",
            explanation=(
                f"Abstention safeguard: only {pct}% of document tokens fell within the maximum "
                "window budget, so a whole-document verdict is withheld."
            ),
            scoreDisclaimer=score_disclaimer,
            shortTextNote=short_note,
            borderlineNote=None,
        )

    if heterogeneous:
        return ExplanationResult(
            state="heterogeneous_passage_evidence",
            headline="Uncertain — Mixed passage signals",
            explanation=(
                "Abstention safeguard: separate passages show both Human-like and AI-like signals. "
                "Inspect passage highlights rather than treating the whole document as uniform."
            ),
            scoreDisclaimer=score_disclaimer,
            shortTextNote=short_note,
            borderlineNote=None,
        )

    p_str = f"{calibrated_prob:.4f}" if calibrated_prob is not None else "—"
    borderline_note: str | None = None
    if calibrated_prob is not None:
        if abs(calibrated_prob - THR_AI_LIKE) <= BORDERLINE_MARGIN:
            borderline_note = (
                f"Borderline score ({p_str}) near the AI-like threshold ({THR_AI_LIKE:.4f}); "
                "interpret cautiously."
            )
        elif abs(calibrated_prob - THR_HUMAN_LIKE) <= BORDERLINE_MARGIN:
            borderline_note = (
                f"Borderline score ({p_str}) near the Human-like threshold ({THR_HUMAN_LIKE:.4f}); "
                "interpret cautiously."
            )

    if classification == "Uncertain":
        return ExplanationResult(
            state="borderline_uncertain",
            headline="Uncertain — Inconclusive score",
            explanation=(
                f"Calibrated AI-like likelihood ({p_str}) lies in the uncertain band "
                f"({THR_HUMAN_LIKE:.4f} < p < {THR_AI_LIKE:.4f}). The text is not classified "
                "conclusively as Human-like or AI-like."
            ),
            scoreDisclaimer=score_disclaimer,
            shortTextNote=short_note,
            borderlineNote=borderline_note,
        )

    if classification == "AI-like":
        return ExplanationResult(
            state="ai_like",
            headline="AI-like signal",
            explanation=(
                f"Calibrated AI-like likelihood ({p_str}) meets or exceeds {THR_AI_LIKE:.4f}."
            ),
            scoreDisclaimer=score_disclaimer,
            shortTextNote=short_note,
            borderlineNote=borderline_note,
        )

    return ExplanationResult(
        state="human_like",
        headline="Human-like signal",
        explanation=(
            f"Calibrated AI-like likelihood ({p_str}) is at or below {THR_HUMAN_LIKE:.4f}."
        ),
        scoreDisclaimer=score_disclaimer,
        shortTextNote=short_note,
        borderlineNote=borderline_note,
    )
