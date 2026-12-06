"""Modular, deterministic RoBERTa detection engine for LEXSIFT Phase 03B."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from html import unescape
from typing import Any

import torch
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

MODEL_ID = "fakespot-ai/roberta-base-ai-text-detection-v1"
MODEL_REVISION = "f9cdb14d1f8b105f597d80fa7b56f20c6ea0e9db"
MAX_MODEL_TOKENS = 512
DEFAULT_MIN_WORDS = 1
DEFAULT_RECOMMENDED_MIN_WORDS = 50


class DetectorValidationError(ValueError):
    """Raised when input text fails token-aware or content validation."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class DetectorRuntimeError(RuntimeError):
    """Raised when model loading, label verification, or inference fails."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def clean_markdown(md_text: str) -> str:
    """Clean markdown syntax matching Fakespot's reference utils.py."""
    md_text = re.sub(r"```.*?```", "", md_text, flags=re.DOTALL)
    md_text = re.sub(r"`[^`]*`", "", md_text)
    md_text = re.sub(r"!\[.*?\]\(.*?\)", "", md_text)
    md_text = re.sub(r"\[([^\]]+)\]\(.*?\)", r"\1", md_text)
    md_text = re.sub(r"(\*\*|__)(.*?)\1", r"\2", md_text)
    md_text = re.sub(r"(\*|_)(.*?)\1", r"\2", md_text)
    md_text = re.sub(r"#+ ", "", md_text)
    md_text = re.sub(r"^>.*$", "", md_text, flags=re.MULTILINE)
    md_text = re.sub(r"^(\s*[-*+]|\d+\.)\s+", "", md_text, flags=re.MULTILINE)
    md_text = re.sub(r"^\s*[-*_]{3,}\s*$", "", md_text, flags=re.MULTILINE)
    md_text = re.sub(r"\|.*?\|", "", md_text)
    md_text = re.sub(r"<.*?>", "", md_text)
    return unescape(md_text)


def clean_text(text: str) -> str:
    """Normalize whitespace and markdown artifacts per Fakespot's model card."""
    t = clean_markdown(text)
    t = t.replace("\n", " ").replace("\t", " ").replace("^M", " ").replace("\r", " ")
    t = t.replace(" ,", ",")
    return re.sub(r" +", " ", t).strip()


@dataclass(frozen=True)
class DetectionPrediction:
    model_id: str
    revision: str
    raw_logits: tuple[float, float]
    prob_human: float
    prob_ai: float
    predicted_label: str
    total_tokens: int
    analyzed_tokens: int
    truncated: bool
    token_coverage: float
    word_count: int
    latency_ms: float


class RobertaDetectionEngine:
    """Deterministic PyTorch inference wrapper for fakespot-ai/roberta-base-ai-text-detection-v1."""

    def __init__(
        self,
        model_id: str = MODEL_ID,
        revision: str = MODEL_REVISION,
        device: str | None = None,
        apply_cleaning: bool = True,
        max_tokens: int = MAX_MODEL_TOKENS,
    ) -> None:
        self.model_id = model_id
        self.revision = revision
        self.apply_cleaning = apply_cleaning
        self.max_tokens = max_tokens
        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )

        try:
            self.config = AutoConfig.from_pretrained(model_id, revision=revision)
            self.tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
            self.model = AutoModelForSequenceClassification.from_pretrained(
                model_id, revision=revision
            )
        except Exception as exc:  # noqa: BLE001
            raise DetectorRuntimeError("MODEL_LOAD_FAILED", f"Failed to load {model_id}: {exc}") from exc

        id2label = getattr(self.config, "id2label", None) or {}
        norm_labels = {int(k): str(v).lower() for k, v in id2label.items()}
        if norm_labels.get(0) != "human" or norm_labels.get(1) != "ai":
            raise DetectorRuntimeError(
                "LABEL_MISMATCH",
                f"Unexpected id2label mapping: {id2label}. Expected 0=Human, 1=AI.",
            )

        self.human_index = 0
        self.ai_index = 1
        self.model.to(self.device)
        self.model.eval()

    def validate_and_prepare(self, text: str, min_words: int = DEFAULT_MIN_WORDS) -> tuple[str, int]:
        if not isinstance(text, str):
            raise DetectorValidationError("INVALID_TYPE", "Input text must be a string.")
        stripped = text.strip()
        if not stripped:
            raise DetectorValidationError("EMPTY_INPUT", "Input text cannot be empty.")

        prepared = clean_text(stripped) if self.apply_cleaning else stripped
        if not prepared:
            raise DetectorValidationError(
                "EMPTY_AFTER_CLEANING",
                "Input contained only markup or whitespace with no analyzable text.",
            )

        words = len(prepared.split())
        if words < min_words:
            raise DetectorValidationError(
                "TOO_SHORT",
                f"Input has {words} words; minimum required is {min_words}.",
            )
        return prepared, words

    def predict(self, text: str, min_words: int = DEFAULT_MIN_WORDS) -> DetectionPrediction:
        prepared, words = self.validate_and_prepare(text, min_words=min_words)

        full_enc: dict[str, Any] = self.tokenizer(
            prepared,
            add_special_tokens=True,
            truncation=False,
            return_attention_mask=False,
        )
        total_tokens = len(full_enc["input_ids"])
        if total_tokens == 0:
            raise DetectorValidationError("EMPTY_TOKENS", "Tokenizer produced zero tokens.")

        truncated = total_tokens > self.max_tokens
        analyzed_tokens = min(total_tokens, self.max_tokens)
        token_coverage = round(analyzed_tokens / total_tokens, 4)

        enc = self.tokenizer(
            prepared,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_tokens,
        ).to(self.device)

        t0 = time.perf_counter()
        with torch.no_grad():
            logits = self.model(**enc).logits.float()
            probs = torch.softmax(logits, dim=-1)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        logit_human = float(logits[0, self.human_index].item())
        logit_ai = float(logits[0, self.ai_index].item())
        prob_human = float(probs[0, self.human_index].item())
        prob_ai = float(probs[0, self.ai_index].item())
        predicted_label = "AI" if prob_ai >= 0.5 else "Human"

        return DetectionPrediction(
            model_id=self.model_id,
            revision=self.revision,
            raw_logits=(logit_human, logit_ai),
            prob_human=prob_human,
            prob_ai=prob_ai,
            predicted_label=predicted_label,
            total_tokens=total_tokens,
            analyzed_tokens=analyzed_tokens,
            truncated=truncated,
            token_coverage=token_coverage,
            word_count=words,
            latency_ms=round(latency_ms, 2),
        )
