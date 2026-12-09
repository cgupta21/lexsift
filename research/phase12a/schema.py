"""Versioned dataset schema, provenance validation, deduplication, and split-isolation checks."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

SCHEMA_VERSION = "1.0.0"

AUTHORSHIP_CATEGORIES = frozenset(
    {
        "human",
        "raw_ai",
        "paraphrased_ai",
        "ai_assisted_human",
        "mixed_authorship",
    }
)

PURE_BINARY_CATEGORIES = frozenset({"human", "raw_ai", "paraphrased_ai"})

WRITING_STYLES = frozenset(
    {
        "academic",
        "conversational",
        "personal",
        "creative",
        "technical",
        "professional",
        "informal",
        "opinion",
        "other",
    }
)

SPLITS = frozenset({"development", "calibration", "validation", "final_holdout"})

COLLECTION_TARGETS: dict[str, int] = {
    "human": 600,
    "raw_ai": 600,
    "paraphrased_ai": 200,
    "ai_assisted_human": 200,
    "mixed_authorship": 200,
}


class SchemaValidationError(ValueError):
    """Raised when a benchmark dataset record violates schema or isolation rules."""


def compute_text_hash(text: str) -> str:
    normalized = " ".join(text.lower().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def compute_length_bucket(word_count: int) -> str:
    if word_count < 100:
        return "short_<100w"
    if word_count < 300:
        return "medium_100_299w"
    if word_count < 800:
        return "long_300_799w"
    return "extended_>=800w"


def ngrams_5(text: str) -> set[tuple[str, ...]]:
    words = text.lower().split()
    if len(words) < 5:
        return {tuple(words)} if words else set()
    return {tuple(words[i : i + 5]) for i in range(len(words) - 4)}


def jaccard_5gram(a: set[tuple[str, ...]], b: set[tuple[str, ...]]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / len(a | b)


@dataclass(frozen=True)
class PassageBoundary:
    start_char: int
    end_char: int
    authorship_label: str  # "human" | "ai" | "ai_assisted"


@dataclass(frozen=True)
class BenchmarkRecord:
    id: str
    text: str
    text_hash: str
    authorship_category: str
    writing_style: str
    word_count: int
    token_count: int | None
    length_bucket: str
    split: str
    is_exploratory: bool
    source: str
    license: str
    author_id: str | None
    source_doc_id: str | None
    prompt_family: str | None
    paraphrase_lineage: str | None
    generator: str | None
    revision: str | None
    prior_exposure: str | None
    passage_boundaries: tuple[PassageBoundary, ...]


def validate_record(raw: dict[str, Any]) -> BenchmarkRecord:
    rec_id = str(raw.get("id") or "").strip()
    if not rec_id:
        raise SchemaValidationError("Record missing non-empty 'id'.")

    text = raw.get("text")
    if not isinstance(text, str) or not text.strip():
        raise SchemaValidationError(f"Record {rec_id} missing non-empty 'text'.")

    category = str(raw.get("authorship_category") or "")
    if category not in AUTHORSHIP_CATEGORIES:
        raise SchemaValidationError(
            f"Record {rec_id} has invalid authorship_category: {category!r}"
        )

    style = str(raw.get("writing_style") or "")
    if style not in WRITING_STYLES:
        raise SchemaValidationError(f"Record {rec_id} has invalid writing_style: {style!r}")

    split = str(raw.get("split") or "development")
    if split not in SPLITS:
        raise SchemaValidationError(f"Record {rec_id} has invalid split: {split!r}")

    is_exploratory = bool(raw.get("is_exploratory", False))
    if split == "final_holdout" and is_exploratory:
        raise SchemaValidationError(
            f"Record {rec_id} is marked exploratory and cannot be placed in final_holdout."
        )

    prov = raw.get("provenance")
    if not isinstance(prov, dict):
        raise SchemaValidationError(f"Record {rec_id} missing 'provenance' object.")

    source = str(prov.get("source") or "").strip()
    license_name = str(prov.get("license") or "").strip()
    if not source or not license_name:
        raise SchemaValidationError(
            f"Record {rec_id} provenance must include non-empty 'source' and 'license'."
        )

    word_count = int(raw.get("word_count") or len(text.split()))
    token_count_raw = raw.get("token_count")
    token_count = int(token_count_raw) if token_count_raw is not None else None
    text_hash = str(raw.get("text_hash") or compute_text_hash(text))

    boundaries_raw = raw.get("passage_boundaries") or []
    boundaries: list[PassageBoundary] = []
    text_len = len(text)
    for b in boundaries_raw:
        s = int(b["start_char"])
        e = int(b["end_char"])
        lbl = str(b["authorship_label"])
        if s < 0 or e > text_len or s >= e:
            raise SchemaValidationError(
                f"Record {rec_id} has out-of-bounds passage boundary [{s}, {e}) for len={text_len}."
            )
        if lbl not in {"human", "ai", "ai_assisted"}:
            raise SchemaValidationError(
                f"Record {rec_id} has invalid passage authorship_label: {lbl!r}"
            )
        boundaries.append(PassageBoundary(start_char=s, end_char=e, authorship_label=lbl))

    # Check non-overlapping sorted boundaries
    sorted_b = sorted(boundaries, key=lambda x: (x.start_char, x.end_char))
    for i in range(1, len(sorted_b)):
        if sorted_b[i].start_char < sorted_b[i - 1].end_char:
            raise SchemaValidationError(f"Record {rec_id} has overlapping passage_boundaries.")

    if category == "mixed_authorship" and not sorted_b:
        raise SchemaValidationError(
            f"Record {rec_id} is mixed_authorship and requires non-empty passage_boundaries."
        )

    return BenchmarkRecord(
        id=rec_id,
        text=text,
        text_hash=text_hash,
        authorship_category=category,
        writing_style=style,
        word_count=word_count,
        token_count=token_count,
        length_bucket=compute_length_bucket(word_count),
        split=split,
        is_exploratory=is_exploratory,
        source=source,
        license=license_name,
        author_id=str(prov["author_id"]) if prov.get("author_id") else None,
        source_doc_id=str(prov["source_doc_id"]) if prov.get("source_doc_id") else None,
        prompt_family=str(prov["prompt_family"]) if prov.get("prompt_family") else None,
        paraphrase_lineage=str(prov["paraphrase_lineage"]) if prov.get("paraphrase_lineage") else None,
        generator=str(prov["generator"]) if prov.get("generator") else None,
        revision=str(prov["revision"]) if prov.get("revision") else None,
        prior_exposure=str(prov["prior_exposure"]) if prov.get("prior_exposure") else None,
        passage_boundaries=tuple(sorted_b),
    )


def detect_near_duplicates(
    records: list[BenchmarkRecord],
    threshold: float = 0.70,
) -> list[dict[str, Any]]:
    """Detects exact text_hash duplicates and 5-gram Jaccard near-duplicates."""
    from collections import defaultdict

    findings: list[dict[str, Any]] = []
    seen_hashes: dict[str, str] = {}
    grams: list[tuple[BenchmarkRecord, set[tuple[str, ...]]]] = []
    inverted: dict[tuple[str, ...], list[int]] = defaultdict(list)

    for idx, r in enumerate(records):
        if r.text_hash in seen_hashes:
            findings.append(
                {
                    "type": "exact_hash",
                    "record_a": seen_hashes[r.text_hash],
                    "record_b": r.id,
                    "similarity": 1.0,
                }
            )
        else:
            seen_hashes[r.text_hash] = r.id
        g = ngrams_5(r.text)
        grams.append((r, g))
        for ng in g:
            inverted[ng].append(idx)

    candidate_pairs: set[tuple[int, int]] = set()
    for postings in inverted.values():
        if len(postings) > 1 and len(postings) <= 50:
            for a_i in range(len(postings)):
                for b_i in range(a_i + 1, len(postings)):
                    candidate_pairs.add((postings[a_i], postings[b_i]))

    for i, j in sorted(candidate_pairs):
        rec_a, g_a = grams[i]
        rec_b, g_b = grams[j]
        if rec_a.text_hash == rec_b.text_hash:
            continue
        sim = jaccard_5gram(g_a, g_b)
        if sim >= threshold:
            findings.append(
                {
                    "type": "near_duplicate_5gram",
                    "record_a": rec_a.id,
                    "record_b": rec_b.id,
                    "similarity": round(sim, 4),
                }
            )
    return findings


def validate_split_isolation(
    records: list[BenchmarkRecord],
    near_dup_threshold: float = 0.70,
) -> list[str]:
    """Verifies zero leakage of hashes, source docs, authors, prompts, lineages, or near-dups across splits."""
    errors: list[str] = []
    fields = ("text_hash", "source_doc_id", "author_id", "prompt_family", "paraphrase_lineage")
    by_field_split: dict[str, dict[str, set[str]]] = {
        f: {s: set() for s in SPLITS} for f in fields
    }

    for r in records:
        for f in fields:
            val = getattr(r, f)
            if val:
                by_field_split[f][r.split].add(val)

    split_list = sorted(SPLITS)
    for f in fields:
        for i in range(len(split_list)):
            for j in range(i + 1, len(split_list)):
                sa, sb = split_list[i], split_list[j]
                overlap = by_field_split[f][sa] & by_field_split[f][sb]
                if overlap:
                    errors.append(
                        f"Cross-split leakage on {f} between {sa} and {sb}: {sorted(overlap)[:5]}"
                    )

    for dup in detect_near_duplicates(records, threshold=near_dup_threshold):
        rec_a = next(r for r in records if r.id == dup["record_a"])
        rec_b = next(r for r in records if r.id == dup["record_b"])
        if rec_a.split != rec_b.split:
            errors.append(
                f"Cross-split {dup['type']} leakage ({dup['similarity']}) between "
                f"{rec_a.id} ({rec_a.split}) and {rec_b.id} ({rec_b.split})."
            )
    return errors


def summarize_dataset_inventory(records: list[BenchmarkRecord]) -> dict[str, Any]:
    """Reports actual available counts vs Phase 12A collection targets."""
    actual_by_cat: dict[str, int] = {k: 0 for k in COLLECTION_TARGETS}
    by_style: dict[str, int] = {}
    by_split: dict[str, int] = {}

    for r in records:
        actual_by_cat[r.authorship_category] = actual_by_cat.get(r.authorship_category, 0) + 1
        by_style[r.writing_style] = by_style.get(r.writing_style, 0) + 1
        by_split[r.split] = by_split.get(r.split, 0) + 1

    comparison = {
        cat: {
            "actual": actual_by_cat.get(cat, 0),
            "target": target,
            "remaining": max(0, target - actual_by_cat.get(cat, 0)),
        }
        for cat, target in COLLECTION_TARGETS.items()
    }
    return {
        "schemaVersion": SCHEMA_VERSION,
        "totalActual": len(records),
        "totalTarget": sum(COLLECTION_TARGETS.values()),
        "byCategory": comparison,
        "byStyle": by_style,
        "bySplit": by_split,
    }
