"""LEX-007 exact source-offset mapping and non-overlapping passage span resolution."""

from __future__ import annotations

import re
from typing import Any

_WORD_CHAR_RE = re.compile(r"[\w]", re.UNICODE)
_WORD_SEQ_RE = re.compile(r"[^\W_]+(?:['’-][^\W_]+)*|[\d]+", re.UNICODE)
_TRAILING_PUNCT_CHARS = set(".,!?;:'\")]}»”’")


def _is_word_char(ch: str) -> bool:
    return bool(ch) and ch != "_" and bool(_WORD_CHAR_RE.match(ch))


def snap_to_word_boundaries(text: str, start: int, end: int) -> tuple[int, int]:
    """Adjusts [start, end) so neither boundary splits inside a Unicode word."""
    n = len(text)
    s = max(0, min(n, start))
    e = max(s, min(n, end))
    if s >= e:
        return s, e

    # Snap start left to beginning of word if inside a word
    while 0 < s < n and _is_word_char(text[s]) and _is_word_char(text[s - 1]):
        s -= 1

    # Snap end right to end of word if inside a word
    while 0 < e < n and _is_word_char(text[e - 1]) and _is_word_char(text[e]):
        e += 1

    # Include immediately adjacent trailing sentence/closing punctuation
    while e < n and text[e] in _TRAILING_PUNCT_CHARS:
        e += 1

    return s, e


def map_window_to_source_offsets_lex007(
    decoded_text: string_type if False else str,
    original_text: str,
    min_search_from: int,
    token_start: int,
    token_end: int,
    total_tokens: int,
) -> tuple[int, int]:
    """Maps a decoded window back to exact word-boundary offsets in original_text.

    Uses monotonic min_search_from to prevent repeated identical paragraphs from
    jumping backwards to earlier occurrences, and snaps all boundaries to whole words.
    """
    n = len(original_text)
    if n == 0:
        return 0, 0

    snippet = decoded_text.strip()
    words = _WORD_SEQ_RE.findall(snippet)
    # Allow a small lookback only within min_search_from's immediate neighborhood when overlapping,
    # never jumping across earlier repeated paragraphs when min_search_from is strictly monotonic.
    search_start = max(0, min(n, min_search_from))

    if len(words) >= 2:
        start_anchor = words[: min(5, len(words))]
        start_pat = r"(?<!\w)" + r"[^\w]+".join(re.escape(w) for w in start_anchor) + r"(?!\w)"
        m_start = re.search(start_pat, original_text[search_start:], flags=re.UNICODE)
        if m_start is None and search_start > 0:
            # Retry with bounded overlap lookback (up to 120 chars) only if not matched forward
            lb = max(0, search_start - 120)
            m_start = re.search(start_pat, original_text[lb:], flags=re.UNICODE)
            if m_start is not None:
                search_start = lb

        if m_start is not None:
            start_offset = search_start + m_start.start()
            end_anchor = words[max(0, len(words) - 5) :]
            end_pat = r"(?<!\w)" + r"[^\w]+".join(re.escape(w) for w in end_anchor) + r"(?!\w)"
            tail_start = (
                min(n, start_offset + len(snippet) // 2)
                if len(words) > 10
                else start_offset
            )
            m_end = re.search(end_pat, original_text[tail_start:], flags=re.UNICODE)
            if m_end is not None:
                end_offset = tail_start + m_end.end()
                return snap_to_word_boundaries(original_text, start_offset, end_offset)

            m_end2 = re.search(end_pat, original_text[start_offset:], flags=re.UNICODE)
            if m_end2 is not None:
                end_offset = start_offset + m_end2.end()
                return snap_to_word_boundaries(original_text, start_offset, end_offset)

            return snap_to_word_boundaries(original_text, start_offset, min(n, start_offset + len(snippet)))

    if snippet:
        anchor = snippet[: min(48, len(snippet))]
        idx = original_text.find(anchor, search_start)
        if idx != -1:
            return snap_to_word_boundaries(original_text, idx, min(n, idx + len(snippet)))

    safe_total = max(1, total_tokens)
    prop_start = round((token_start / safe_total) * n)
    prop_end = round((token_end / safe_total) * n)
    return snap_to_word_boundaries(original_text, max(search_start, prop_start), max(search_start, prop_end))


def is_pure_markdown_or_whitespace(slice_text: str) -> bool:
    """Returns True only if slice contains no analyzable prose (only Markdown markers/whitespace)."""
    stripped = slice_text
    stripped = re.sub(r"```[^\n]*", "", stripped)
    stripped = re.sub(r"~~~[^\n]*", "", stripped)
    stripped = stripped.replace("`", "")
    stripped = re.sub(r"^\s*#{1,6}\s*", "", stripped, flags=re.MULTILINE)
    stripped = re.sub(r"^\s*>+\s*", "", stripped, flags=re.MULTILINE)
    stripped = re.sub(r"^\s*(?:[-*+]|\d+\.)\s+", "", stripped, flags=re.MULTILINE)
    stripped = re.sub(r"^\s*[-*_]{3,}\s*$", "", stripped, flags=re.MULTILINE)
    stripped = re.sub(r"[*_~|\[\]()#>-]", "", stripped)
    return len(stripped.strip()) == 0


def resolve_passage_spans_lex007(
    original_text: str,
    passages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Resolves passages into disjoint, contiguous, non-overlapping character spans.

    - Reconstructs original_text losslessly (concatenation of span texts == original_text).
    - Disagreements across overlapping windows resolve conservatively to 'Uncertain'.
    - Genuine unanalysed prose stays explicitly labeled 'Unanalysed' (never concealed).
    """
    total_len = len(original_text)
    if total_len == 0:
        return []

    boundaries_set = {0, total_len}
    for p in passages:
        s = max(0, min(total_len, int(p["startOffset"])))
        e = max(s, min(total_len, int(p["endOffset"])))
        if e > s:
            boundaries_set.add(s)
            boundaries_set.add(e)

    boundaries = sorted(boundaries_set)
    atomic: list[dict[str, Any]] = []
    for i in range(len(boundaries) - 1):
        start, end = boundaries[i], boundaries[i + 1]
        if end <= start:
            continue
        covering = [p for p in passages if int(p["startOffset"]) < end and int(p["endOffset"]) > start]
        if covering:
            classes = {p["classification"] for p in covering}
            if len(classes) == 1:
                label = covering[0]["classification"]
                disagreed = False
            else:
                label = "Uncertain"
                disagreed = True
            prob = round(sum(float(p["calibratedAiProb"]) for p in covering) / len(covering), 4)
            win_indices = [int(p["windowIndex"]) for p in covering]
        else:
            label = "Unanalysed"
            disagreed = False
            prob = None
            win_indices = []

        atomic.append(
            {
                "startOffset": start,
                "endOffset": end,
                "text": original_text[start:end],
                "label": label,
                "disagreed": disagreed,
                "sourceWindowIndices": win_indices,
                "aiProbability": prob,
            }
        )

    # Merge adjacent spans with identical classification and non-disagreed metadata,
    # keeping Unanalysed formatting-only slivers distinct from genuine unanalysed prose.
    merged: list[dict[str, Any]] = []
    for span in atomic:
        if not merged:
            merged.append(dict(span))
            continue
        prev = merged[-1]
        same_state = (
            prev["label"] == span["label"]
            and prev["disagreed"] == span["disagreed"]
            and prev["sourceWindowIndices"] == span["sourceWindowIndices"]
        )
        if same_state:
            prev["endOffset"] = span["endOffset"]
            prev["text"] = original_text[prev["startOffset"] : span["endOffset"]]
        else:
            merged.append(dict(span))

    for idx, sp in enumerate(merged):
        sp["spanIndex"] = idx
        sp["formattingOnly"] = sp["label"] == "Unanalysed" and is_pure_markdown_or_whitespace(sp["text"])
    return merged
