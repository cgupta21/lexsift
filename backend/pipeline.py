"""Isolated Phase 10C inference pipeline mirroring src/inference/ exactly."""

from __future__ import annotations

import html
import math
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

PRIMARY_MODEL_ID = "fakespot-ai/roberta-base-ai-text-detection-v1"
PRIMARY_MODEL_REVISION = "f9cdb14d1f8b105f597d80fa7b56f20c6ea0e9db"
PRIMARY_MODEL_SHA256 = "b2302357b2e704b66ac5133032169d55b39cf88d068c3244388dab29b22dc051"

WINDOW_CONTENT_TOKENS = 510
WINDOW_OVERLAP_TOKENS = 64
MIN_CONFIDENT_WINDOW_TOKENS = 64
MAX_DOCUMENT_WINDOWS = 120
BOUNDARY_LOOKBACK_TOKENS = 96
MAX_CHARACTERS = 500_000

PLATT_COEF = 0.5552
PLATT_INTERCEPT = -0.8457
THR_AI_LIKE = 0.9769
THR_HUMAN_LIKE = 0.2907
MIN_RECOMMENDED_WORDS = 50

_SPEAKER_LINE_RE = re.compile(r"^(?:#?[A-Za-z0-9_ .-]{1,24}#?:)\s+\S")
_WORD_NUM_RE = re.compile(r"[^\W_]+", re.UNICODE)


class InputValidationError(ValueError):
    """Raised when input text fails validation."""


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def apply_platt_calibration(logit_human: float, logit_ai: float) -> float:
    z = PLATT_COEF * (logit_ai - logit_human) + PLATT_INTERCEPT
    return _sigmoid(z)


def clean_markdown(md_text: str) -> str:
    out = md_text
    out = re.sub(r"```[\s\S]*?```", "", out)
    out = re.sub(r"`[^`]*`", "", out)
    out = re.sub(r"!\[.*?\]\(.*?\)", "", out)
    out = re.sub(r"\[([^\]]+)\]\(.*?\)", r"\1", out)
    out = re.sub(r"(\*\*|__)(.*?)\1", r"\2", out)
    out = re.sub(r"(\*|_)(.*?)\1", r"\2", out)
    out = re.sub(r"#+ ", "", out)
    out = re.sub(r"^>.*$", "", out, flags=re.MULTILINE)
    out = re.sub(r"^(\s*[-*+]|\d+\.)\s+", "", out, flags=re.MULTILINE)
    out = re.sub(r"^\s*[-*_]{3,}\s*$", "", out, flags=re.MULTILINE)
    out = re.sub(r"\|.*?\|", "", out)
    out = re.sub(r"<.*?>", "", out)
    return html.unescape(out)


def clean_text(text: str) -> str:
    t = clean_markdown(text)
    t = t.replace("\n", " ").replace("\t", " ").replace("^M", " ").replace("\r", " ")
    t = t.replace(" ,", ",")
    return re.sub(r" +", " ", t).strip()


def _is_unsupported_non_latin_script(text: str) -> bool:
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return False
    latin = sum(1 for ch in letters if ord(ch) <= 0x024F or (0x1E00 <= ord(ch) <= 0x1EFF))
    return (latin / len(letters)) < 0.85


def _is_dialogue_or_short_fragment(raw_text: str) -> bool:
    lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
    if len(lines) < 3:
        return False
    speaker_lines = sum(1 for line in lines if _SPEAKER_LINE_RE.match(line))
    if speaker_lines / len(lines) >= 0.5:
        return True
    if len(lines) >= 5:
        short_lines = sum(1 for line in lines if len(line.split()) <= 4)
        if short_lines / len(lines) >= 0.7:
            return True
    return False


@dataclass(frozen=True)
class InputSafeguards:
    cleaned_text: str
    word_count: int
    insufficient_length: bool
    short_text_warning: bool
    unsupported_language: bool
    dialogue_fragment_warning: bool
    warnings: list[str]


def validate_and_assess_input(raw_text: str) -> InputSafeguards:
    if not raw_text.strip():
        raise InputValidationError("Input text cannot be empty.")

    cleaned = clean_text(raw_text.strip())
    if not cleaned:
        raise InputValidationError(
            "Input contained only markup or whitespace with no analyzable text."
        )

    word_count = len([w for w in cleaned.split() if w])
    insufficient_length = word_count < 50
    short_text_warning = 50 <= word_count < 150
    unsupported_language = _is_unsupported_non_latin_script(cleaned)
    dialogue_fragment = _is_dialogue_or_short_fragment(raw_text)

    warnings: list[str] = []
    if insufficient_length:
        warnings.append(
            f"Insufficient text ({word_count} words). Minimum 50 words required for a calibrated classification; 150+ words recommended."
        )
    elif short_text_warning:
        warnings.append(
            f"Short text ({word_count} words). Reliability is reduced below 150 words."
        )
    if unsupported_language:
        warnings.append("Unsupported or predominantly non-Latin script detected (English-first scope).")
    if dialogue_fragment:
        warnings.append(
            "Dialogue or short-fragment structure detected; classifier false-positive risk is elevated."
        )

    return InputSafeguards(
        cleaned_text=cleaned,
        word_count=word_count,
        insufficient_length=insufficient_length,
        short_text_warning=short_text_warning,
        unsupported_language=unsupported_language,
        dialogue_fragment_warning=dialogue_fragment,
        warnings=warnings,
    )


def build_token_windows(
    token_ids: list[int],
    window_content_tokens: int = WINDOW_CONTENT_TOKENS,
    overlap_tokens: int = WINDOW_OVERLAP_TOKENS,
    max_windows: int = MAX_DOCUMENT_WINDOWS,
) -> tuple[list[dict[str, Any]], int]:
    n = len(token_ids)
    if n == 0:
        return [], 0
    if n <= window_content_tokens:
        return [{"windowIndex": 0, "tokenStart": 0, "tokenEnd": n, "tokenIds": token_ids[:]}], 0

    safe_overlap = max(0, min(overlap_tokens, window_content_tokens - 32))
    windows: list[dict[str, Any]] = []
    start = 0

    while start < n and len(windows) < max_windows:
        end = min(n, start + window_content_tokens)
        windows.append(
            {
                "windowIndex": len(windows),
                "tokenStart": start,
                "tokenEnd": end,
                "tokenIds": token_ids[start:end],
            }
        )
        if end >= n:
            break
        start = max(start + 1, end - safe_overlap)

    last_end = windows[-1]["tokenEnd"] if windows else 0
    return windows, max(0, n - last_end)


def compute_deduplicated_token_weights(windows: list[dict[str, Any]]) -> list[float]:
    if not windows:
        return []
    max_end = max(w["tokenEnd"] for w in windows)
    if max_end == 0:
        return [0.0 for _ in windows]
    cover = [0] * max_end
    for w in windows:
        for i in range(w["tokenStart"], w["tokenEnd"]):
            cover[i] += 1
    weights: list[float] = []
    for w in windows:
        s = sum(1.0 / (cover[i] or 1) for i in range(w["tokenStart"], w["tokenEnd"]))
        weights.append(round(s * 10000) / 10000)
    return weights


def _find_window_char_range(
    decoded_text: str,
    original_text: str,
    search_from: int,
    token_start: int,
    token_end: int,
    total_tokens: int,
) -> tuple[int, int]:
    snippet = decoded_text.strip()
    words = _WORD_NUM_RE.findall(snippet)
    win_len = len(original_text)
    search_start = max(0, search_from - 300)

    if len(words) >= 2:
        start_anchor = words[: min(5, len(words))]
        start_pattern = r"[\W_]+".join(re.escape(w) for w in start_anchor)
        m_start = re.search(start_pattern, original_text[search_start:], re.UNICODE)
        if m_start:
            start_offset = search_start + m_start.start()
            end_anchor = words[max(0, len(words) - 5) :]
            end_pattern = r"[\W_]+".join(re.escape(w) for w in end_anchor)
            tail_start = min(
                win_len,
                start_offset + max(len(m_start.group(0)), len(snippet) // 2),
            )
            m_end = re.search(end_pattern, original_text[tail_start:], re.UNICODE)
            end_base = tail_start
            if not m_end:
                m_end = re.search(end_pattern, original_text[start_offset:], re.UNICODE)
                end_base = start_offset
            if m_end:
                end_offset = end_base + m_end.end()
                while end_offset < win_len and original_text[end_offset] in ".,!?;:'\")]}":
                    end_offset += 1
                return start_offset, min(win_len, max(start_offset, end_offset))
            return start_offset, min(win_len, start_offset + len(snippet))

    if snippet:
        anchor = snippet[: min(48, len(snippet))]
        idx = original_text.find(anchor, search_start)
        if idx != -1:
            return idx, min(win_len, idx + len(snippet))

    safe_total = max(1, total_tokens)
    return (
        round((token_start / safe_total) * win_len),
        round((token_end / safe_total) * win_len),
    )


class RobertaOnnxEngine:
    """Lightweight CPU ONNX Runtime + tokenizers engine matching browser inference."""

    def __init__(self, bundle_dir: Path | None = None) -> None:
        default_dir = Path(__file__).resolve().parent.parent / "research" / "hf_dist_bundle"
        self.bundle_dir = Path(os.environ.get("LEXSIFT_MODEL_DIR", str(bundle_dir or default_dir)))
        self.session: ort.InferenceSession | None = None
        self.tokenizer: Tokenizer | None = None
        self.init_time_ms: float = 0.0

    def load(self) -> None:
        t0 = time.perf_counter()
        model_path = self.bundle_dir / "model_int8.onnx"
        tok_path = self.bundle_dir / "tokenizer.json"
        if not model_path.is_file() or not tok_path.is_file():
            raise FileNotFoundError("Model or tokenizer artifact not found.")

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.enable_mem_pattern = True
        opts.enable_cpu_mem_arena = True

        self.tokenizer = Tokenizer.from_file(str(tok_path))
        self.tokenizer.no_truncation()
        self.session = ort.InferenceSession(
            str(model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self.init_time_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    @property
    def is_ready(self) -> bool:
        return self.session is not None and self.tokenizer is not None

    def analyse(self, raw_text: str) -> dict[str, Any]:
        if not self.is_ready or self.session is None or self.tokenizer is None:
            raise RuntimeError("Inference engine is not ready.")

        t0 = time.perf_counter()
        safeguards = validate_and_assess_input(raw_text)

        enc = self.tokenizer.encode(safeguards.cleaned_text, add_special_tokens=False)
        token_ids: list[int] = list(enc.ids)
        total_tokens = len(token_ids)
        windows, _ = build_token_windows(token_ids)
        weights = compute_deduplicated_token_weights(windows)

        passages: list[dict[str, Any]] = []
        weighted_margin_sum = 0.0
        weighted_human_sum = 0.0
        weighted_ai_sum = 0.0
        total_weight = 0.0
        search_from = 0

        has_ai_window = False
        has_human_window = False
        min_eligible_prob = 1.0
        max_eligible_prob = 0.0
        uncertain_region_count = 0

        for idx, win in enumerate(windows):
            win_ids = win["tokenIds"]
            input_ids = np.array([[0, *win_ids, 2]], dtype=np.int64)
            attention_mask = np.ones_like(input_ids, dtype=np.int64)
            outputs = self.session.run(
                None,
                {"input_ids": input_ids, "attention_mask": attention_mask},
            )
            logits = outputs[0][0]
            lh = float(logits[0])
            la = float(logits[1])

            decoded_text = self.tokenizer.decode(win_ids, skip_special_tokens=True)
            token_count = win["tokenEnd"] - win["tokenStart"]
            unique_weight = weights[idx] if idx < len(weights) else float(token_count)
            p_ai = apply_platt_calibration(lh, la)
            short_window = len(windows) > 1 and token_count < MIN_CONFIDENT_WINDOW_TOKENS

            win_class = "Uncertain"
            if not short_window and not safeguards.insufficient_length and not safeguards.unsupported_language:
                if p_ai >= THR_AI_LIKE:
                    win_class = "AI-like"
                    has_ai_window = True
                elif p_ai <= THR_HUMAN_LIKE:
                    win_class = "Human-like"
                    has_human_window = True

            if not short_window:
                min_eligible_prob = min(min_eligible_prob, p_ai)
                max_eligible_prob = max(max_eligible_prob, p_ai)

            is_uncertain = win_class == "Uncertain"
            if is_uncertain:
                uncertain_region_count += 1

            effective_weight = unique_weight * 0.25 if short_window else unique_weight
            weighted_margin_sum += (la - lh) * effective_weight
            weighted_human_sum += lh * effective_weight
            weighted_ai_sum += la * effective_weight
            total_weight += effective_weight

            start_offset, end_offset = _find_window_char_range(
                decoded_text,
                raw_text,
                search_from,
                win["tokenStart"],
                win["tokenEnd"],
                total_tokens,
            )
            search_from = end_offset

            passages.append(
                {
                    "windowIndex": win["windowIndex"],
                    "tokenStart": win["tokenStart"],
                    "tokenEnd": win["tokenEnd"],
                    "tokenCount": token_count,
                    "uniqueTokenWeight": unique_weight,
                    "startOffset": start_offset,
                    "endOffset": end_offset,
                    "text": decoded_text,
                    "aiProbability": round(p_ai * 10000) / 10000,
                    "classification": win_class,
                    "uncertain": is_uncertain,
                    "shortWindow": short_window,
                }
            )

        unique_covered_tokens = round(sum(weights))
        unprocessed_tokens = max(0, total_tokens - unique_covered_tokens)
        truncated = unprocessed_tokens > 0
        coverage_ratio = (
            min(1.0, round((unique_covered_tokens / total_tokens) * 10000) / 10000)
            if total_tokens > 0
            else 1.0
        )
        significant_unprocessed = truncated and coverage_ratio < 0.75

        avg_margin = (weighted_margin_sum / total_weight) if total_weight > 0 else 0.0
        avg_human = (weighted_human_sum / total_weight) if total_weight > 0 else 0.0
        avg_ai = (weighted_ai_sum / total_weight) if total_weight > 0 else 0.0
        calibrated_ai_prob = _sigmoid(PLATT_COEF * avg_margin + PLATT_INTERCEPT)

        prob_spread = max_eligible_prob - min_eligible_prob
        heterogeneous = len(windows) > 1 and (
            (has_ai_window and has_human_window) or prob_spread >= 0.55
        )

        warnings = list(safeguards.warnings)
        if truncated:
            warnings.append(
                f"Document exceeded {MAX_DOCUMENT_WINDOWS} analysis windows ({total_tokens} tokens); analysed {unique_covered_tokens} unique tokens ({round(coverage_ratio * 100)}% coverage), leaving {unprocessed_tokens} tokens unprocessed."
            )
        if significant_unprocessed:
            warnings.append(
                "Less than 75% of document tokens were processed within the window limit; confident whole-document classification is withheld."
            )
        if heterogeneous:
            warnings.append(
                "Mixed or heterogeneous passage signals detected across windows; overall document marked Uncertain rather than issuing a uniform label."
            )

        classification = "Uncertain"
        if (
            not safeguards.insufficient_length
            and not safeguards.unsupported_language
            and not heterogeneous
            and not significant_unprocessed
        ):
            if calibrated_ai_prob >= THR_AI_LIKE:
                classification = "AI-like"
            elif calibrated_ai_prob <= THR_HUMAN_LIKE:
                classification = "Human-like"

        abstained = classification == "Uncertain"
        inference_time_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return {
            "classification": classification,
            "aiLikeScore": round(calibrated_ai_prob * 10000) / 10000 if not abstained else None,
            "humanLikeScore": round((1.0 - calibrated_ai_prob) * 10000) / 10000 if not abstained else None,
            "calibratedAiProbability": round(calibrated_ai_prob * 10000) / 10000,
            "aggregatedLogits": [round(avg_human * 10000) / 10000, round(avg_ai * 10000) / 10000],
            "windowCount": len(windows),
            "tokenCoverage": {
                "analyzedTokens": unique_covered_tokens,
                "totalTokens": total_tokens,
                "coverageRatio": coverage_ratio,
                "truncated": truncated,
            },
            "heterogeneous": heterogeneous,
            "uncertainRegionCount": uncertain_region_count,
            "passages": passages,
            "warnings": warnings,
            "wordCount": safeguards.word_count,
            "inferenceTimeMs": inference_time_ms,
            "modelId": PRIMARY_MODEL_ID,
            "modelRevision": PRIMARY_MODEL_REVISION,
            "calibrationMethod": "platt",
        }
