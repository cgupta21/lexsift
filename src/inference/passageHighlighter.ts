import type { PageMapping, ParagraphMapping } from '../types/extraction';
import type { PassageEvidence } from '../types/inference';

export type ResolvedSpanLabel = 'AI-like' | 'Human-like' | 'Uncertain' | 'Unanalysed';

export interface ResolvedPassageSpan {
  readonly spanIndex: number;
  readonly startOffset: number;
  readonly endOffset: number;
  readonly text: string;
  readonly label: ResolvedSpanLabel;
  readonly disagreed: boolean;
  readonly sourceWindowIndices: readonly number[];
  readonly aiProbability: number | null;
  readonly pageNumber?: number;
  readonly paragraphIds?: readonly string[];
}

export interface PassageDistributionSummary {
  readonly aiSpans: number;
  readonly humanSpans: number;
  readonly uncertainSpans: number;
  readonly unanalysedSpans: number;
  readonly analysedChars: number;
  readonly unanalysedChars: number;
  readonly totalChars: number;
}

/**
 * Resolves potentially overlapping token-window PassageEvidence into disjoint, contiguous
 * character spans over originalText without double-counting. Disagreements across overlapping
 * windows resolve conservatively to 'Uncertain'.
 */
export function resolvePassageSpans(
  originalText: string,
  passages: readonly PassageEvidence[],
  pages?: readonly PageMapping[],
  paragraphs?: readonly ParagraphMapping[],
): readonly ResolvedPassageSpan[] {
  const totalLen = originalText.length;
  if (totalLen === 0) {
    return [];
  }

  const boundarySet = new Set<number>([0, totalLen]);
  for (const p of passages) {
    const s = Math.max(0, Math.min(totalLen, p.startOffset));
    const e = Math.max(s, Math.min(totalLen, p.endOffset));
    if (e > s) {
      boundarySet.add(s);
      boundarySet.add(e);
    }
  }
  if (pages) {
    for (const pg of pages) {
      const s = Math.max(0, Math.min(totalLen, pg.startOffset));
      const e = Math.max(s, Math.min(totalLen, pg.endOffset));
      if (e > s) {
        boundarySet.add(s);
        boundarySet.add(e);
      }
    }
  }

  const boundaries = Array.from(boundarySet).sort((a, b) => a - b);
  const atomic: Array<Omit<ResolvedPassageSpan, 'spanIndex'>> = [];

  for (let i = 0; i < boundaries.length - 1; i += 1) {
    const start = boundaries[i];
    const end = boundaries[i + 1];
    if (start === undefined || end === undefined || end <= start) {
      continue;
    }

    const covering = passages.filter((p) => p.startOffset < end && p.endOffset > start);
    const matchedPage = pages?.find((pg) => pg.endOffset > start && pg.startOffset < end);
    const matchedParagraphIds = paragraphs
      ? paragraphs.filter((pr) => pr.endOffset > start && pr.startOffset < end).map((pr) => pr.id)
      : [];

    let label: ResolvedSpanLabel = 'Unanalysed';
    let disagreed = false;
    let aiProbability: number | null = null;
    const sourceWindowIndices = covering.map((c) => c.windowIndex);

    if (covering.length > 0) {
      const classes = new Set(covering.map((c) => c.classification));
      if (classes.size === 1) {
        label = covering[0]?.classification ?? 'Uncertain';
      } else {
        label = 'Uncertain';
        disagreed = true;
      }
      const probSum = covering.reduce((acc, c) => acc + c.aiProbability, 0);
      aiProbability = Math.round((probSum / covering.length) * 10000) / 10000;
    }

    atomic.push({
      startOffset: start,
      endOffset: end,
      text: originalText.slice(start, end),
      label,
      disagreed,
      sourceWindowIndices,
      aiProbability,
      ...(matchedPage ? { pageNumber: matchedPage.pageNumber } : {}),
      ...(matchedParagraphIds.length > 0 ? { paragraphIds: matchedParagraphIds } : {}),
    });
  }

  // Merge consecutive spans that share identical label, disagreement, pageNumber, and windows
  const merged: ResolvedPassageSpan[] = [];
  for (const cur of atomic) {
    const prev = merged[merged.length - 1];
    const sameWindows =
      prev !== undefined &&
      prev.sourceWindowIndices.length === cur.sourceWindowIndices.length &&
      prev.sourceWindowIndices.every((v, idx) => v === cur.sourceWindowIndices[idx]);

    if (
      prev &&
      prev.label === cur.label &&
      prev.disagreed === cur.disagreed &&
      prev.pageNumber === cur.pageNumber &&
      sameWindows
    ) {
      const combinedPara = Array.from(
        new Set([...(prev.paragraphIds ?? []), ...(cur.paragraphIds ?? [])]),
      );
      merged[merged.length - 1] = {
        ...prev,
        endOffset: cur.endOffset,
        text: originalText.slice(prev.startOffset, cur.endOffset),
        ...(combinedPara.length > 0 ? { paragraphIds: combinedPara } : {}),
      };
    } else {
      merged.push({
        ...cur,
        spanIndex: merged.length,
      });
    }
  }

  return merged;
}

export function summarizeSpanDistribution(
  spans: readonly ResolvedPassageSpan[],
): PassageDistributionSummary {
  let aiSpans = 0;
  let humanSpans = 0;
  let uncertainSpans = 0;
  let unanalysedSpans = 0;
  let analysedChars = 0;
  let unanalysedChars = 0;

  for (const s of spans) {
    const len = s.endOffset - s.startOffset;
    if (s.label === 'AI-like') {
      aiSpans += 1;
      analysedChars += len;
    } else if (s.label === 'Human-like') {
      humanSpans += 1;
      analysedChars += len;
    } else if (s.label === 'Uncertain') {
      uncertainSpans += 1;
      analysedChars += len;
    } else {
      unanalysedSpans += 1;
      unanalysedChars += len;
    }
  }

  return {
    aiSpans,
    humanSpans,
    uncertainSpans,
    unanalysedSpans,
    analysedChars,
    unanalysedChars,
    totalChars: analysedChars + unanalysedChars,
  };
}
