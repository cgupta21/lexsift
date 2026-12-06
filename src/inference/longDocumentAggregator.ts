import type { PageMapping, ParagraphMapping } from '../types/extraction';
import type {
  CalibrationConfig,
  ClassificationLabel,
  ExtractionQualityContext,
  PassageEvidence,
} from '../types/inference';
import {
  applyPlattCalibration,
  type InputSafeguardResult,
} from './textPreprocessor';

export const WINDOW_CONTENT_TOKENS = 510;
export const WINDOW_OVERLAP_TOKENS = 64;
export const MIN_CONFIDENT_WINDOW_TOKENS = 64;
export const MAX_DOCUMENT_WINDOWS = 120;
const BOUNDARY_LOOKBACK_TOKENS = 96;

export interface TokenWindowSlice {
  readonly windowIndex: number;
  readonly tokenStart: number;
  readonly tokenEnd: number;
  readonly tokenIds: readonly number[];
}

export interface RawWindowInference {
  readonly windowIndex: number;
  readonly tokenStart: number;
  readonly tokenEnd: number;
  readonly logits: readonly [number, number];
  readonly decodedText: string;
  readonly inferenceTimeMs: number;
}

export interface DocumentAggregationResult {
  readonly classification: ClassificationLabel;
  readonly calibratedAiProbability: number;
  readonly aggregatedLogits: readonly [number, number];
  readonly passages: readonly PassageEvidence[];
  readonly analyzedUniqueTokens: number;
  readonly totalTokens: number;
  readonly truncated: boolean;
  readonly coverageRatio: number;
  readonly heterogeneous: boolean;
  readonly uncertainRegionCount: number;
  readonly extractionQualityDegraded: boolean;
  readonly warnings: readonly string[];
}

/**
 * Splits non-special token IDs into overlapping windows within the 512-token limit (510 content + 2 special tokens),
 * preferring paragraph/sentence boundary token indices within the trailing lookback window when available.
 */
export function buildTokenWindows(
  tokenIds: readonly number[],
  windowContentTokens: number = WINDOW_CONTENT_TOKENS,
  overlapTokens: number = WINDOW_OVERLAP_TOKENS,
  boundaryTokenIndices?: readonly number[],
  maxWindows: number = MAX_DOCUMENT_WINDOWS,
): { readonly windows: readonly TokenWindowSlice[]; readonly skippedTokens: number } {
  const n = tokenIds.length;
  if (n === 0) {
    return { windows: [], skippedTokens: 0 };
  }
  if (n <= windowContentTokens) {
    return {
      windows: [{ windowIndex: 0, tokenStart: 0, tokenEnd: n, tokenIds: tokenIds.slice() }],
      skippedTokens: 0,
    };
  }

  const safeOverlap = Math.max(0, Math.min(overlapTokens, windowContentTokens - 32));
  const windows: TokenWindowSlice[] = [];
  let start = 0;

  while (start < n && windows.length < maxWindows) {
    const nominalEnd = Math.min(n, start + windowContentTokens);
    let end = nominalEnd;

    if (nominalEnd < n && boundaryTokenIndices && boundaryTokenIndices.length > 0) {
      const minPreferred = Math.max(start + safeOverlap + 32, nominalEnd - BOUNDARY_LOOKBACK_TOKENS);
      for (let i = boundaryTokenIndices.length - 1; i >= 0; i -= 1) {
        const b = boundaryTokenIndices[i] ?? 0;
        if (b <= nominalEnd && b >= minPreferred) {
          end = b;
          break;
        }
      }
    }

    windows.push({
      windowIndex: windows.length,
      tokenStart: start,
      tokenEnd: end,
      tokenIds: tokenIds.slice(start, end),
    });

    if (end >= n) {
      break;
    }

    const nextStart = Math.max(start + 1, end - safeOverlap);
    start = nextStart;
  }

  const lastEnd = windows[windows.length - 1]?.tokenEnd ?? 0;
  return {
    windows,
    skippedTokens: Math.max(0, n - lastEnd),
  };
}

/**
 * Assigns each unique token position 1 / coverCount weight so overlapping tokens are never double-counted.
 */
export function computeDeduplicatedTokenWeights(
  windows: readonly Pick<TokenWindowSlice, 'tokenStart' | 'tokenEnd'>[],
): readonly number[] {
  if (windows.length === 0) {
    return [];
  }
  let maxEnd = 0;
  for (const w of windows) {
    if (w.tokenEnd > maxEnd) {
      maxEnd = w.tokenEnd;
    }
  }
  if (maxEnd === 0) {
    return windows.map(() => 0);
  }

  const cover = new Uint16Array(maxEnd);
  for (const w of windows) {
    for (let i = w.tokenStart; i < w.tokenEnd; i += 1) {
      cover[i] = (cover[i] ?? 0) + 1;
    }
  }

  return windows.map((w) => {
    let sum = 0;
    for (let i = w.tokenStart; i < w.tokenEnd; i += 1) {
      const c = cover[i] ?? 1;
      sum += 1 / c;
    }
    return Math.round(sum * 10000) / 10000;
  });
}

function sigmoid(z: number): number {
  if (z >= 0) {
    return 1 / (1 + Math.exp(-z));
  }
  const ez = Math.exp(z);
  return ez / (1 + ez);
}

function escapeRegExp(value: string): string {
  return value.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

function findWindowCharRange(
  decodedText: string,
  originalText: string,
  searchFrom: number,
  tokenStart: number,
  tokenEnd: number,
  totalTokens: number,
): { startOffset: number; endOffset: number } {
  const snippet = decodedText.trim();
  const words = snippet.match(/[\p{L}\p{N}]+/gu) ?? [];
  const winLen = originalText.length;
  const searchStart = Math.max(0, searchFrom - 300);

  if (words.length >= 2) {
    const startAnchorWords = words.slice(0, Math.min(5, words.length));
    const startPattern = startAnchorWords.map(escapeRegExp).join('[^\\p{L}\\p{N}]+');
    const startRegex = new RegExp(startPattern, 'u');
    const startMatch = startRegex.exec(originalText.slice(searchStart));

    if (startMatch) {
      const startOffset = searchStart + startMatch.index;
      const endAnchorWords = words.slice(Math.max(0, words.length - 5));
      const endPattern = endAnchorWords.map(escapeRegExp).join('[^\\p{L}\\p{N}]+');
      const endRegex = new RegExp(endPattern, 'gu');
      const tailSearchStart = Math.min(
        winLen,
        startOffset + Math.max(startMatch[0].length, Math.floor(snippet.length * 0.5)),
      );
      endRegex.lastIndex = tailSearchStart;
      let endMatch = endRegex.exec(originalText);
      if (!endMatch) {
        endRegex.lastIndex = startOffset;
        endMatch = endRegex.exec(originalText);
      }
      if (endMatch) {
        let endOffset = endMatch.index + endMatch[0].length;
        // Include trailing sentence punctuation if immediately adjacent
        while (endOffset < winLen && /[.,!?;:'")\]}]/.test(originalText[endOffset] ?? '')) {
          endOffset += 1;
        }
        return { startOffset, endOffset: Math.min(winLen, Math.max(startOffset, endOffset)) };
      }
      return {
        startOffset,
        endOffset: Math.min(winLen, startOffset + snippet.length),
      };
    }
  }

  if (snippet.length > 0) {
    const anchor = snippet.slice(0, Math.min(48, snippet.length));
    const idx = originalText.indexOf(anchor, searchStart);
    if (idx !== -1) {
      return {
        startOffset: idx,
        endOffset: Math.min(winLen, idx + snippet.length),
      };
    }
  }

  const safeTotal = Math.max(1, totalTokens);
  return {
    startOffset: Math.round((tokenStart / safeTotal) * winLen),
    endOffset: Math.round((tokenEnd / safeTotal) * winLen),
  };
}

function resolvePageAndParagraphs(
  startOffset: number,
  endOffset: number,
  paragraphs?: readonly ParagraphMapping[],
  pages?: readonly PageMapping[],
): { pageNumber?: number; paragraphIds?: readonly string[] } {
  const matchedParagraphs = paragraphs
    ? paragraphs
        .filter((p) => p.endOffset > startOffset && p.startOffset < endOffset)
        .map((p) => p.id)
    : [];
  const matchedPage = pages?.find((pg) => pg.endOffset > startOffset && pg.startOffset < endOffset);
  return {
    ...(matchedPage ? { pageNumber: matchedPage.pageNumber } : {}),
    ...(matchedParagraphs.length > 0 ? { paragraphIds: matchedParagraphs } : {}),
  };
}

export function aggregateDocumentWindows(options: {
  rawWindows: readonly RawWindowInference[];
  totalTokens: number;
  cleanedText: string;
  originalText?: string;
  calibration: CalibrationConfig;
  safeguards: InputSafeguardResult;
  extractionContext?: ExtractionQualityContext;
}): DocumentAggregationResult {
  const { rawWindows, totalTokens, cleanedText, calibration, safeguards, extractionContext } =
    options;
  const targetText = options.originalText ?? cleanedText;

  if (rawWindows.length === 0) {
    return {
      classification: 'Uncertain',
      calibratedAiProbability: 0.5,
      aggregatedLogits: [0, 0],
      passages: [],
      analyzedUniqueTokens: 0,
      totalTokens,
      truncated: totalTokens > 0,
      coverageRatio: 0,
      heterogeneous: false,
      uncertainRegionCount: 0,
      extractionQualityDegraded: Boolean(extractionContext?.lowQualityAbstain),
      warnings: [...safeguards.warnings, 'No analyzable token windows produced.'],
    };
  }

  const weights = computeDeduplicatedTokenWeights(rawWindows);
  const passages: PassageEvidence[] = [];
  let weightedMarginSum = 0;
  let weightedHumanLogitSum = 0;
  let weightedAiLogitSum = 0;
  let totalWeight = 0;
  let searchFrom = 0;

  let hasAiWindow = false;
  let hasHumanWindow = false;
  let minEligibleProb = 1;
  let maxEligibleProb = 0;
  let uncertainRegionCount = 0;

  for (let i = 0; i < rawWindows.length; i += 1) {
    const rw = rawWindows[i];
    if (!rw) {
      continue;
    }
    const tokenCount = rw.tokenEnd - rw.tokenStart;
    const uniqueWeight = weights[i] ?? tokenCount;
    const [lh, la] = rw.logits;
    const pAi = applyPlattCalibration(lh, la, calibration);
    const shortWindow = rawWindows.length > 1 && tokenCount < MIN_CONFIDENT_WINDOW_TOKENS;

    let winClass: ClassificationLabel = 'Uncertain';
    if (!shortWindow && !safeguards.insufficientLength && !safeguards.unsupportedLanguage) {
      if (pAi >= calibration.thrAiLike) {
        winClass = 'AI-like';
        hasAiWindow = true;
      } else if (pAi <= calibration.thrHumanLike) {
        winClass = 'Human-like';
        hasHumanWindow = true;
      }
    }

    if (!shortWindow) {
      if (pAi < minEligibleProb) {
        minEligibleProb = pAi;
      }
      if (pAi > maxEligibleProb) {
        maxEligibleProb = pAi;
      }
    }

    const isUncertain = winClass === 'Uncertain';
    if (isUncertain) {
      uncertainRegionCount += 1;
    }

    // Downweight short trailing windows so they cannot dominate document score
    const effectiveWeight = shortWindow ? uniqueWeight * 0.25 : uniqueWeight;
    weightedMarginSum += (la - lh) * effectiveWeight;
    weightedHumanLogitSum += lh * effectiveWeight;
    weightedAiLogitSum += la * effectiveWeight;
    totalWeight += effectiveWeight;

    const { startOffset, endOffset } = findWindowCharRange(
      rw.decodedText,
      targetText,
      searchFrom,
      rw.tokenStart,
      rw.tokenEnd,
      totalTokens,
    );
    searchFrom = endOffset;

    const mappings = resolvePageAndParagraphs(
      startOffset,
      endOffset,
      extractionContext?.paragraphs,
      extractionContext?.pages,
    );

    passages.push({
      windowIndex: rw.windowIndex,
      tokenStart: rw.tokenStart,
      tokenEnd: rw.tokenEnd,
      tokenCount,
      uniqueTokenWeight: uniqueWeight,
      startOffset,
      endOffset,
      text: rw.decodedText,
      aiProbability: Math.round(pAi * 10000) / 10000,
      classification: winClass,
      uncertain: isUncertain,
      shortWindow,
      ...mappings,
    });
  }

  const uniqueCoveredTokens = Math.round(weights.reduce((a, b) => a + b, 0));
  const unprocessedTokens = Math.max(0, totalTokens - uniqueCoveredTokens);
  const truncated = unprocessedTokens > 0;
  const coverageRatio =
    totalTokens > 0 ? Math.min(1, Math.round((uniqueCoveredTokens / totalTokens) * 10000) / 10000) : 1;
  const significantUnprocessedContent = truncated && coverageRatio < 0.75;

  const avgMargin = totalWeight > 0 ? weightedMarginSum / totalWeight : 0;
  const avgHumanLogit = totalWeight > 0 ? weightedHumanLogitSum / totalWeight : 0;
  const avgAiLogit = totalWeight > 0 ? weightedAiLogitSum / totalWeight : 0;

  const coef = calibration.plattCoef ?? 1;
  const intercept = calibration.plattIntercept ?? 0;
  const calibratedAiProb =
    calibration.method === 'platt'
      ? sigmoid(coef * avgMargin + intercept)
      : (passages[0]?.aiProbability ?? 0.5);

  const probSpread = maxEligibleProb - minEligibleProb;
  const heterogeneous =
    rawWindows.length > 1 && ((hasAiWindow && hasHumanWindow) || probSpread >= 0.55);

  const lowOcrQuality = Boolean(extractionContext?.lowQualityAbstain);
  const lowCoverage =
    extractionContext?.extractionCoverage !== null &&
    extractionContext?.extractionCoverage !== undefined &&
    extractionContext.extractionCoverage < 0.75;
  const hasSkippedScannedPages = Boolean(
    extractionContext?.unsupportedContent.includes('scanned-pages-require-ocr'),
  );
  const extractionQualityDegraded = lowOcrQuality || lowCoverage || hasSkippedScannedPages;

  const warnings = [...safeguards.warnings];
  if (truncated) {
    warnings.push(
      `Document exceeded ${String(MAX_DOCUMENT_WINDOWS)} analysis windows (${String(totalTokens)} tokens); analysed ${String(uniqueCoveredTokens)} unique tokens (${String(Math.round(coverageRatio * 100))}% coverage), leaving ${String(unprocessedTokens)} tokens unprocessed.`,
    );
  }
  if (significantUnprocessedContent) {
    warnings.push(
      'Less than 75% of document tokens were processed within the window limit; confident whole-document classification is withheld.',
    );
  }
  if (heterogeneous) {
    warnings.push(
      'Mixed or heterogeneous passage signals detected across windows; overall document marked Uncertain rather than issuing a uniform label.',
    );
  }
  if (extractionQualityDegraded) {
    warnings.push(
      'Extraction coverage or OCR confidence is degraded; confident whole-document classification is withheld.',
    );
  }

  let classification: ClassificationLabel = 'Uncertain';
  if (
    !safeguards.insufficientLength &&
    !safeguards.unsupportedLanguage &&
    !heterogeneous &&
    !extractionQualityDegraded &&
    !significantUnprocessedContent
  ) {
    if (calibratedAiProb >= calibration.thrAiLike) {
      classification = 'AI-like';
    } else if (calibratedAiProb <= calibration.thrHumanLike) {
      classification = 'Human-like';
    }
  }

  return {
    classification,
    calibratedAiProbability: calibratedAiProb,
    aggregatedLogits: [
      Math.round(avgHumanLogit * 10000) / 10000,
      Math.round(avgAiLogit * 10000) / 10000,
    ],
    passages,
    analyzedUniqueTokens: uniqueCoveredTokens,
    totalTokens,
    truncated,
    coverageRatio,
    heterogeneous,
    uncertainRegionCount,
    extractionQualityDegraded,
    warnings,
  };
}
