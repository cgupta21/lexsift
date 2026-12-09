"""Experimental LEX-013 preprocessing correction preserving blockquote text."""

from __future__ import annotations

import html
import re

from backend.pipeline import (
    InputSafeguards,
    InputValidationError,
    _is_dialogue_or_short_fragment,
    _is_unsupported_non_latin_script,
)


def clean_markdown_lex013(md_text: str) -> str:
    """Strips Markdown syntax while preserving quoted text inside blockquotes."""
    out = md_text
    out = re.sub(r"```[\s\S]*?```", "", out)
    out = re.sub(r"`[^`]*`", "", out)
    out = re.sub(r"!\[.*?\]\(.*?\)", "", out)
    out = re.sub(r"\[([^\]]+)\]\(.*?\)", r"\1", out)
    out = re.sub(r"(\*\*|__)(.*?)\1", r"\2", out)
    out = re.sub(r"(\*|_)(.*?)\1", r"\2", out)
    out = re.sub(r"#+ ", "", out)
    # LEX-013 fix: strip leading blockquote markers ('> ', '>> ') instead of deleting the line,
    # while leaving comparison expressions like '>50%' or '> 10' readable.
    out = re.sub(r"^(?:\s*>\s?)+", "", out, flags=re.MULTILINE)
    out = re.sub(r"^(\s*[-*+]|\d+\.)\s+", "", out, flags=re.MULTILINE)
    out = re.sub(r"^\s*[-*_]{3,}\s*$/?", "", out, flags=re.MULTILINE)
    out = re.sub(r"\|.*?\|", "", out)
    out = re.sub(r"<.*?>", "", out)
    return html.unescape(out)


def clean_text_lex013(text: str) -> str:
    t = clean_markdown_lex013(text)
    t = t.replace("\n", " ").replace("\t", " ").replace("^M", " ").replace("\r", " ")
    t = t.replace(" ,", ",")
    return re.sub(r" +", " ", t).strip()


def validate_and_assess_input_lex013(raw_text: str) -> InputSafeguards:
    if not raw_text.strip():
        raise InputValidationError("Input text cannot be empty.")
    cleaned = clean_text_lex013(raw_text.trim() if hasattr(raw_text, "trim") else raw_text.strip())
    if not cleaned:
        raise InputValidationError(
            "Input contained only markup or whitespace with no analyzable text."
        )
    word_count = len([w for w in cleaned.split() if w])
    insufficient_length = word_count < 50
    short_text_warning = 50 <= word_count < 300
    unsupported_language = _is_unsupported_non_latin_script(cleaned)
    dialogue_fragment = _is_dialogue_or_short_fragment(raw_text)

    warnings: list[str] = []
    if insufficient_length:
        warnings.append(f"Insufficient text ({word_count} words).")
    elif short_text_warning:
        warnings.append(f"Short text ({word_count} words).")
    if unsupported_language:
        warnings.append("Unsupported or predominantly non-Latin script detected.")
    if dialogue_fragment:
        warnings.append("Dialogue or short-fragment structure detected.")

    return InputSafeguards(
        cleaned_text=cleaned,
        word_count=word_count,
        insufficient_length=insufficient_length,
        short_text_warning=short_text_warning,
        unsupported_language=unsupported_language,
        dialogue_fragment_warning=dialogue_fragment,
        warnings=warnings,
    )
