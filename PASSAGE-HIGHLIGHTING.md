# LEXSIFT — Passage Highlighting Architecture (Phase 08)

## 1. Non-Overlapping Span Resolution (`src/inference/passageHighlighter.ts`)

- `resolvePassageSpans(originalText, passages, pages?, paragraphs?)` partitions `originalText` at all window, page, and paragraph boundaries into disjoint, contiguous `ResolvedPassageSpan` intervals so overlapping `510`-token windows are never double-counted.
- **Disagreement Handling**: When multiple overlapping windows cover the same character interval with different classifications (e.g., `Human-like` vs `AI-like`), the overlap resolves conservatively to **`Uncertain`** (`disagreed: true`) rather than forcing a single label.
- **Unanalysed Content**: Any interval not covered by an analysed window (such as content beyond the `120`-window cap) is explicitly marked **`Unanalysed`**.
- **Granularity Safeguard**: UI notices and span metadata explicitly state that highlights reflect overlapping `510`-token windows, not sentence-level proof of authorship.

## 2. Accessible Highlighting UI (`src/components/PassageViewerDialog.tsx`)

- **Palette & Accessible Labels**:
  - `AI-like`: `#FF2E7E` border/badge + explicit `AI-LIKE` text label.
  - `Human-like`: `#C9A85C` border/badge + explicit `HUMAN-LIKE` text label.
  - `Uncertain`: neutral grey `#B8B8C2` + `UNCERTAIN` (plus `(OVERLAP DISAGREEMENT)` when applicable).
  - `Unanalysed`: muted `#8E8E98` + `UNANALYSED`.
- **Controls**: Classification filters (`All`, `AI-like`, `Human-like`, `Uncertain`, `Unanalysed` with live counts), multi-page selector (`Page 1..N`), keyboard-accessible `← Prev` / `Next →` navigation with focus management, and `pageNumber` / `paragraphIds` / character-offset badges.
- **XSS Safety**: All passage text is rendered via safe React text nodes (no `dangerouslySetInnerHTML`).
