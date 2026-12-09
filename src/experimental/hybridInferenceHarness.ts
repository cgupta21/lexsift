/**
 * Isolated Phase 12F.1 Experimental Hybrid Inference Harness.
 * NOT wired into the live v1.0.0-beta.5 default engine.
 * Combines:
 * - LEX-013 blockquote-preserving preprocessing
 * - LEX-007 word-boundary-snapped, monotonic source-offset mapping
 * - Fixed 510/64 document classification + adaptive 256-token paragraph-aware passage evidence
 * - Shared session/tokenizer window reuse + existing production calibration at full stored precision
 * - 7-state improved explanations
 */
import {
  buildTokenWindows,
  computeDeduplicatedTokenWeights,
  MAX_DOCUMENT_WINDOWS,
  MIN_CONFIDENT_WINDOW_TOKENS,
  WINDOW_CONTENT_TOKENS,
  WINDOW_OVERLAP_TOKENS,
} from '../inference/longDocumentAggregator';
import { PRIMARY_CALIBRATION_CONFIG } from '../inference/modelManifest';
import { applyPlattCalibration } from '../inference/textPreprocessor';
import type { ClassificationLabel, PassageEvidence } from '../types/inference';

export interface HybridTokenizerLike {
  encode(text: string): number[];
  decode(tokenIds: readonly number[]): string;
}

export type WindowLogitsRunner = (tokenIds: readonly number[]) => Promise<readonly [number, number]>;

export interface HybridSpan {
  readonly spanIndex: number;
  readonly startOffset: number;
  readonly endOffset: number;
  readonly text: string;
  readonly label: ClassificationLabel | 'Unanalysed';
  readonly disagreed: boolean;
  readonly sourceWindowIndices: readonly number[];
  readonly aiProbability: number | null;
  readonly formattingOnly: boolean;
}

export interface HybridExplanation {
  readonly state: string;
  readonly headline: string;
  readonly explanation: string;
  readonly scoreDisclaimer: string;
  readonly shortTextNote: string | null;
  readonly borderlineNote: string | null;
}

export interface HybridInferenceResult {
  readonly error: string | null;
  readonly wordCount: number;
  readonly classification: ClassificationLabel;
  readonly calibratedAiProbability: number | null;
  readonly heterogeneous: boolean;
  readonly coverageRatio: number;
  readonly truncated: boolean;
  readonly passages: readonly PassageEvidence[];
  readonly spans: readonly HybridSpan[];
  readonly docWindowsRun: number;
  readonly passageWindowsTotal: number;
  readonly passageWindowsReused: number;
  readonly passageWindowsNew: number;
  readonly selectiveSkipped: boolean;
  readonly explanation: HybridExplanation;
}

const WORD_CHAR_RE = /^[\p{L}\p{N}]$/u;
const WORD_SEQ_RE = /[\p{L}\p{N}]+(?:['’-][\p{L}\p{N}]+)*/gu;
const TRAILING_PUNCT = new Set(['.', ',', '!', '?', ';', ':', "'", '"', ')', ']', '}', '»', '”', '’']);

function decodeHtmlEntities(input: string): string {
  const named: Record<string, string> = {
    '&amp;': '&',
    '&lt;': '<',
    '&gt;': '>',
    '&quot;': '"',
    '&#39;': "'",
    '&apos;': "'",
    '&nbsp;': '\u00a0',
  };
  return input
    .replace(/&(amp|lt|gt|quot|apos|nbsp|#39);/g, (m) => named[m] ?? m)
    .replace(/&#(\d+);/g, (_, dec: string) => String.fromCodePoint(Number.parseInt(dec, 10)))
    .replace(/&#x([0-9a-fA-F]+);/g, (_, hex: string) => String.fromCodePoint(Number.parseInt(hex, 16)));
}

export function cleanMarkdownLex013(mdText: string): string {
  let out = mdText;
  out = out.replace(/```[\s\S]*?```/g, '');
  out = out.replace(/`[^`]*`/g, '');
  out = out.replace(/!\[.*?\]\(.*?\)/g, '');
  out = out.replace(/\[([^\]]+)\]\(.*?\)/g, '$1');
  out = out.replace(/(\*\*|__)(.*?)\1/g, '$2');
  out = out.replace(/(\*|_)(.*?)\1/g, '$2');
  out = out.replace(/#+ /g, '');
  out = out.replace(/^(?:\s*>\s?)+/gm, '');
  out = out.replace(/^(\s*[-*+]|\d+\.)\s+/gm, '');
  out = out.replace(/^\s*[-*_]{3,}\s*$/gm, '');
  out = out.replace(/\|.*?\|/g, '');
  out = out.replace(/<.*?>/g, '');
  return decodeHtmlEntities(out);
}

export function cleanTextLex013(text: string): string {
  let t = cleanMarkdownLex013(text);
  t = t.replaceAll('\n', ' ').replaceAll('\t', ' ').replaceAll('^M', ' ').replaceAll('\r', ' ');
  t = t.replaceAll(' ,', ',');
  return t.replace(/ +/g, ' ').trim();
}

export function snapToWordBoundaries(text: string, start: number, end: number): [number, number] {
  const n = text.length;
  let s = Math.max(0, Math.min(n, start));
  let e = Math.max(s, Math.min(n, end));
  if (s >= e) return [s, e];

  while (s > 0 && s < n && WORD_CHAR_RE.test(text[s] ?? '') && WORD_CHAR_RE.test(text[s - 1] ?? '')) {
    s -= 1;
  }
  while (e > 0 && e < n && WORD_CHAR_RE.test(text[e - 1] ?? '') && WORD_CHAR_RE.test(text[e] ?? '')) {
    e += 1;
  }
  while (e < n && TRAILING_PUNCT.has(text[e] ?? '')) {
    e += 1;
  }
  return [s, e];
}

function escapeRegExp(v: string): string {
  return v.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

export function mapWindowToSourceOffsetsLex007(
  decodedText: string,
  originalText: string,
  minSearchFrom: number,
  tokenStart: number,
  tokenEnd: number,
  totalTokens: number,
): [number, number] {
  const n = originalText.length;
  if (n === 0) return [0, 0];

  const snippet = decodedText.trim();
  const words = snippet.match(WORD_SEQ_RE) ?? [];
  let searchStart = Math.max(0, Math.min(n, minSearchFrom));

  if (words.length >= 2) {
    const startAnchor = words.slice(0, Math.min(5, words.length));
    const startPat = `(?<![\\p{L}\\p{N}])${startAnchor.map(escapeRegExp).join('[^\\p{L}\\p{N}]+')}(?![\\p{L}\\p{N}])`;
    const startRe = new RegExp(startPat, 'u');
    let mStart = startRe.exec(originalText.slice(searchStart));
    if (!mStart && searchStart > 0) {
      const lb = Math.max(0, searchStart - 120);
      mStart = startRe.exec(originalText.slice(lb));
      if (mStart) searchStart = lb;
    }

    if (mStart) {
      const startOffset = searchStart + mStart.index;
      const endAnchor = words.slice(Math.max(0, words.length - 5));
      const endPat = `(?<![\\p{L}\\p{N}])${endAnchor.map(escapeRegExp).join('[^\\p{L}\\p{N}]+')}(?![\\p{L}\\p{N}])`;
      const endRe = new RegExp(endPat, 'gu');
      const tailStart =
        words.length > 10 ? Math.min(n, startOffset + Math.floor(snippet.length / 2)) : startOffset;
      endRe.lastIndex = tailStart;
      let mEnd = endRe.exec(originalText);
      if (!mEnd) {
        endRe.lastIndex = startOffset;
        mEnd = endRe.exec(originalText);
      }
      if (mEnd) {
        return snapToWordBoundaries(originalText, startOffset, mEnd.index + mEnd[0].length);
      }
      return snapToWordBoundaries(originalText, startOffset, Math.min(n, startOffset + snippet.length));
    }
  }

  if (snippet.length > 0) {
    const anchor = snippet.slice(0, Math.min(48, snippet.length));
    const idx = originalText.indexOf(anchor, searchStart);
    if (idx !== -1) {
      return snapToWordBoundaries(originalText, idx, Math.min(n, idx + snippet.length));
    }
  }

  const safeTotal = Math.max(1, totalTokens);
  const pStart = Math.round((tokenStart / safeTotal) * n);
  const pEnd = Math.round((tokenEnd / safeTotal) * n);
  return snapToWordBoundaries(originalText, Math.max(searchStart, pStart), Math.max(searchStart, pEnd));
}

function isPureMarkdownOrWhitespace(slice: string): boolean {
  const stripped = slice
    .replace(/```[^\n]*/g, '')
    .replace(/~~~[^\n]*/g, '')
    .replace(/`/g, '')
    .replace(/^\s*#{1,6}\s*/gm, '')
    .replace(/^\s*>+\s*/gm, '')
    .replace(/^\s*(?:[-*+]|\d+\.)\s+/gm, '')
    .replace(/^\s*[-*_]{3,}\s*$/gm, '')
    .replace(/[*_~|[\]()#>-]/g, '')
    .trim();
  return stripped.length === 0;
}

export function resolvePassageSpansLex007(
  originalText: string,
  passages: readonly PassageEvidence[],
): readonly HybridSpan[] {
  const n = originalText.length;
  if (n === 0) return [];

  const boundsSet = new Set<number>([0, n]);
  for (const p of passages) {
    const s = Math.max(0, Math.min(n, p.startOffset));
    const e = Math.max(s, Math.min(n, p.endOffset));
    if (e > s) {
      boundsSet.add(s);
      boundsSet.add(e);
    }
  }
  const bounds = Array.from(boundsSet).sort((a, b) => a - b);
  const atomic: Array<Omit<HybridSpan, 'spanIndex' | 'formattingOnly'>> = [];

  for (let i = 0; i < bounds.length - 1; i += 1) {
    const start = bounds[i]!;
    const end = bounds[i + 1]!;
    if (end <= start) continue;
    const covering = passages.filter((p) => p.startOffset < end && p.endOffset > start);
    if (covering.length > 0) {
      const classes = new Set(covering.map((c) => c.classification));
      const label = classes.size === 1 ? covering[0]!.classification : 'Uncertain';
      const disagreed = classes.size > 1;
      const aiProbability =
        Math.round((covering.reduce((acc, c) => acc + c.aiProbability, 0) / covering.length) * 10000) /
        10000;
      atomic.push({
        startOffset: start,
        endOffset: end,
        text: originalText.slice(start, end),
        label,
        disagreed,
        sourceWindowIndices: covering.map((c) => c.windowIndex),
        aiProbability,
      });
    } else {
      atomic.push({
        startOffset: start,
        endOffset: end,
        text: originalText.slice(start, end),
        label: 'Unanalysed',
        disagreed: false,
        sourceWindowIndices: [],
        aiProbability: null,
      });
    }
  }

  const merged: Array<Omit<HybridSpan, 'spanIndex' | 'formattingOnly'>> = [];
  for (const sp of atomic) {
    const prev = merged[merged.length - 1];
    if (
      prev &&
      prev.label === sp.label &&
      prev.disagreed === sp.disagreed &&
      prev.sourceWindowIndices.length === sp.sourceWindowIndices.length &&
      prev.sourceWindowIndices.every((v, idx) => v === sp.sourceWindowIndices[idx])
    ) {
      merged[merged.length - 1] = {
        ...prev,
        endOffset: sp.endOffset,
        text: originalText.slice(prev.startOffset, sp.endOffset),
      };
    } else {
      merged.push(sp);
    }
  }

  return merged.map((sp, idx) => ({
    ...sp,
    spanIndex: idx,
    formattingOnly: sp.label === 'Unanalysed' && isPureMarkdownOrWhitespace(sp.text),
  }));
}

export function buildAdaptivePassageWindowsLex013(
  tokenizer: HybridTokenizerLike,
  rawText: string,
  windowTokens = 256,
) {
  const cleaned = cleanTextLex013(rawText.trim());
  const fullIds = tokenizer.encode(cleaned);
  const paras = rawText
    .split(/\n\s*\n+/)
    .map((u) => u.trim())
    .filter(Boolean);

  if (paras.length < 2) {
    return {
      windows: buildTokenWindows(fullIds, WINDOW_CONTENT_TOKENS, WINDOW_OVERLAP_TOKENS, undefined, MAX_DOCUMENT_WINDOWS).windows,
      totalTokens: fullIds.length,
    };
  }

  const unitTokenLists = paras
    .map((p) => cleanTextLex013(p))
    .filter(Boolean)
    .map((cp) => tokenizer.encode(cp))
    .filter((ids) => ids.length > 0);

  if (unitTokenLists.length === 0) {
    return {
      windows: buildTokenWindows(fullIds, windowTokens, 0, undefined, MAX_DOCUMENT_WINDOWS).windows,
      totalTokens: fullIds.length,
    };
  }

  const windows: Array<{ windowIndex: number; tokenStart: number; tokenEnd: number; tokenIds: number[] }> = [];
  let cursor = 0;
  let currentIds: number[] = [];
  let currentStart = 0;

  for (const ids of unitTokenLists) {
    if (windows.length >= MAX_DOCUMENT_WINDOWS) break;
    if (ids.length > windowTokens) {
      if (currentIds.length > 0) {
        windows.push({ windowIndex: windows.length, tokenStart: currentStart, tokenEnd: currentStart + currentIds.length, tokenIds: currentIds });
        currentIds = [];
      }
      const sub = buildTokenWindows(ids, windowTokens, 0, undefined, MAX_DOCUMENT_WINDOWS - windows.length).windows;
      for (const sw of sub) {
        windows.push({
          windowIndex: windows.length,
          tokenStart: cursor + sw.tokenStart,
          tokenEnd: cursor + sw.tokenEnd,
          tokenIds: [...sw.tokenIds],
        });
      }
      cursor += ids.length;
      currentStart = cursor;
    } else if (currentIds.length + ids.length > windowTokens && currentIds.length > 0) {
      windows.push({ windowIndex: windows.length, tokenStart: currentStart, tokenEnd: currentStart + currentIds.length, tokenIds: currentIds });
      currentStart = cursor;
      currentIds = [...ids];
      cursor += ids.length;
    } else {
      if (currentIds.length === 0) currentStart = cursor;
      currentIds.push(...ids);
      cursor += ids.length;
    }
  }

  if (currentIds.length > 0 && windows.length < MAX_DOCUMENT_WINDOWS) {
    windows.push({ windowIndex: windows.length, tokenStart: currentStart, tokenEnd: currentStart + currentIds.length, tokenIds: currentIds });
  }

  return { windows, totalTokens: Math.max(fullIds.length, cursor) };
}

export function describeHybridGuidance(opts: {
  classification: ClassificationLabel;
  calibratedAiProbability: number | null;
  wordCount: number;
  heterogeneous?: boolean;
  coverageRatio?: number;
  unsupportedLanguage?: boolean;
  extractionDegraded?: boolean;
  errorCode?: string | null;
  errorMessage?: string | null;
  calibration?: typeof PRIMARY_CALIBRATION_CONFIG;
}): HybridExplanation {
  const scoreDisclaimer =
    'Calibrated likelihood scores (0.00–1.00) reflect model confidence on English prose, not the percentage of AI-written words in the document.';
  const { thrAiLike, thrHumanLike, minRecommendedWords } = opts.calibration ?? PRIMARY_CALIBRATION_CONFIG;

  if (opts.errorCode === 'INVALID_INPUT') {
    return {
      state: 'input_validation_failure',
      headline: 'Input cannot be analyzed',
      explanation: opts.errorMessage ?? 'Input was empty or contained only formatting markup.',
      scoreDisclaimer,
      shortTextNote: null,
      borderlineNote: null,
    };
  }
  if (opts.errorCode) {
    return {
      state: 'technical_inference_error',
      headline: 'Analysis interrupted or failed',
      explanation: opts.errorMessage ?? 'Local ONNX inference encountered a technical error.',
      scoreDisclaimer,
      shortTextNote: null,
      borderlineNote: null,
    };
  }

  const shortTextNote =
    opts.wordCount >= minRecommendedWords && opts.wordCount < 300
      ? `Short-text advisory (${String(opts.wordCount)} words): reliability is lower below 300 words; interpret cautiously.`
      : null;

  if (opts.wordCount < minRecommendedWords) {
    return {
      state: 'below_50_words_abstention',
      headline: 'Uncertain — Too short for calibrated analysis',
      explanation: `Mandatory abstention: input contains ${String(opts.wordCount)} words (minimum 50 required). No conclusive Human-like or AI-like verdict is issued.`,
      scoreDisclaimer,
      shortTextNote: null,
      borderlineNote: null,
    };
  }
  if ((opts.coverageRatio ?? 1) < 0.75) {
    return {
      state: 'insufficient_coverage_abstention',
      headline: 'Uncertain — Insufficient analysed coverage',
      explanation: 'Abstention safeguard: fewer than 75% of document tokens fit within the 120-window analysis limit.',
      scoreDisclaimer,
      shortTextNote,
      borderlineNote: null,
    };
  }
  if (opts.heterogeneous) {
    return {
      state: 'heterogeneous_passage_evidence',
      headline: 'Uncertain — Mixed passage signals',
      explanation: 'Abstention safeguard: separate passages show both Human-like and AI-like signals.',
      scoreDisclaimer,
      shortTextNote,
      borderlineNote: null,
    };
  }

  const p = opts.calibratedAiProbability;
  const pStr = p !== null ? p.toFixed(4) : '—';
  let borderlineNote: string | null = null;
  if (p !== null) {
    if (Math.abs(p - thrAiLike) <= 0.05) {
      borderlineNote = `Borderline score (${pStr}) near the AI-like threshold (${thrAiLike.toFixed(4)}).`;
    } else if (Math.abs(p - thrHumanLike) <= 0.05) {
      borderlineNote = `Borderline score (${pStr}) near the Human-like threshold (${thrHumanLike.toFixed(4)}).`;
    }
  }

  if (opts.classification === 'Uncertain') {
    return {
      state: 'borderline_uncertain',
      headline: 'Uncertain — Inconclusive score',
      explanation: `Calibrated AI-like likelihood (${pStr}) lies in the uncertain band (${thrHumanLike.toFixed(4)} < p < ${thrAiLike.toFixed(4)}).`,
      scoreDisclaimer,
      shortTextNote,
      borderlineNote,
    };
  }
  if (opts.classification === 'AI-like') {
    return {
      state: 'ai_like',
      headline: 'AI-like signal',
      explanation: `Calibrated AI-like likelihood (${pStr}) meets or exceeds ${thrAiLike.toFixed(4)}.`,
      scoreDisclaimer,
      shortTextNote,
      borderlineNote,
    };
  }
  return {
    state: 'human_like',
    headline: 'Human-like signal',
    explanation: `Calibrated AI-like likelihood (${pStr}) is at or below ${thrHumanLike.toFixed(4)}.`,
    scoreDisclaimer,
    shortTextNote,
    borderlineNote,
  };
}

export async function runHybridDocumentInference(options: {
  rawText: string;
  tokenizer: HybridTokenizerLike;
  runWindow: WindowLogitsRunner;
  signal?: AbortSignal;
  calibration?: typeof PRIMARY_CALIBRATION_CONFIG;
  passageCalibration?: typeof PRIMARY_CALIBRATION_CONFIG;
}): Promise<HybridInferenceResult> {
  const { rawText, tokenizer, runWindow, signal } = options;
  const calCfg = options.calibration ?? PRIMARY_CALIBRATION_CONFIG;
  const pasCalCfg = options.passageCalibration ?? calCfg;
  if (!rawText.trim()) {
    return {
      error: 'Input text cannot be empty.',
      wordCount: 0,
      classification: 'Uncertain',
      calibratedAiProbability: null,
      heterogeneous: false,
      coverageRatio: 0,
      truncated: false,
      passages: [],
      spans: [],
      docWindowsRun: 0,
      passageWindowsTotal: 0,
      passageWindowsReused: 0,
      passageWindowsNew: 0,
      selectiveSkipped: true,
      explanation: describeHybridGuidance({
        classification: 'Uncertain',
        calibratedAiProbability: null,
        wordCount: 0,
        errorCode: 'INVALID_INPUT',
        errorMessage: 'Input text cannot be empty.',
      }),
    };
  }

  const cleaned = cleanTextLex013(rawText.trim());
  const wordCount = cleaned ? cleaned.split(/\s+/u).filter(Boolean).length : 0;
  if (!cleaned) {
    return {
      error: 'Input contained only markup or whitespace with no analyzable text.',
      wordCount: 0,
      classification: 'Uncertain',
      calibratedAiProbability: null,
      heterogeneous: false,
      coverageRatio: 0,
      truncated: false,
      passages: [],
      spans: [],
      docWindowsRun: 0,
      passageWindowsTotal: 0,
      passageWindowsReused: 0,
      passageWindowsNew: 0,
      selectiveSkipped: true,
      explanation: describeHybridGuidance({
        classification: 'Uncertain',
        calibratedAiProbability: null,
        wordCount: 0,
        errorCode: 'INVALID_INPUT',
        errorMessage: 'Input contained only markup or whitespace with no analyzable text.',
      }),
    };
  }

  const fullIds = tokenizer.encode(cleaned);
  const { windows: docWins, skippedTokens } = buildTokenWindows(
    fullIds,
    WINDOW_CONTENT_TOKENS,
    WINDOW_OVERLAP_TOKENS,
    undefined,
    MAX_DOCUMENT_WINDOWS,
  );
  const logitCache = new Map<string, readonly [number, number]>();
  const docLogits: Array<readonly [number, number]> = [];

  for (const w of docWins) {
    if (signal?.aborted) throw new DOMException('Analysis cancelled', 'AbortError');
    const key = w.tokenIds.join(',');
    let lg = logitCache.get(key);
    if (!lg) {
      lg = await runWindow(w.tokenIds);
      logitCache.set(key, lg);
    }
    docLogits.push(lg);
  }

  const weights = computeDeduplicatedTokenWeights(docWins);
  const wSum = weights.reduce((a, b) => a + b, 0) || 1;
  let aggH = 0;
  let aggA = 0;
  for (let i = 0; i < docLogits.length; i += 1) {
    aggH += (docLogits[i]![0] * (weights[i] ?? 0)) / wSum;
    aggA += (docLogits[i]![1] * (weights[i] ?? 0)) / wSum;
  }

  const docProb = applyPlattCalibration(aggH, aggA, calCfg);
  const coveredTokens = new Set<number>();
  for (const w of docWins) {
    for (let t = w.tokenStart; t < w.tokenEnd; t += 1) coveredTokens.add(t);
  }
  const coverageRatio = fullIds.length > 0 ? coveredTokens.size / fullIds.length : 0;

  let docClass: ClassificationLabel =
    docProb >= calCfg.thrAiLike
      ? 'AI-like'
      : docProb <= calCfg.thrHumanLike
        ? 'Human-like'
        : 'Uncertain';

  if (wordCount < calCfg.minRecommendedWords || coverageRatio < 0.75) {
    docClass = 'Uncertain';
  }

  let passageWindowsReused = 0;
  let passageWindowsNew = 0;
  let selectiveSkipped = false;
  const passages: PassageEvidence[] = [];

  if (wordCount < calCfg.minRecommendedWords) {
    selectiveSkipped = true;
  } else {
    const { windows: pasWins, totalTokens: pasTotal } = buildAdaptivePassageWindowsLex013(tokenizer, rawText, 256);
    let minSearchFrom = 0;
    for (const pw of pasWins) {
      if (signal?.aborted) throw new DOMException('Analysis cancelled', 'AbortError');
      const key = pw.tokenIds.join(',');
      let lg = logitCache.get(key);
      if (lg) {
        passageWindowsReused += 1;
      } else {
        lg = await runWindow(pw.tokenIds);
        logitCache.set(key, lg);
        passageWindowsNew += 1;
      }
      const pProb = applyPlattCalibration(lg[0], lg[1], calCfg);
      const pClass: ClassificationLabel =
        pw.tokenIds.length < MIN_CONFIDENT_WINDOW_TOKENS
          ? 'Uncertain'
          : pProb >= pasCalCfg.thrAiLike
            ? 'AI-like'
            : pProb <= pasCalCfg.thrHumanLike
              ? 'Human-like'
              : 'Uncertain';
      const [sOff, eOff] = mapWindowToSourceOffsetsLex007(
        tokenizer.decode(pw.tokenIds),
        rawText,
        minSearchFrom,
        pw.tokenStart,
        pw.tokenEnd,
        Math.max(1, pasTotal),
      );
      minSearchFrom = Math.max(minSearchFrom, eOff);
      passages.push({
        windowIndex: pw.windowIndex,
        tokenStart: pw.tokenStart,
        tokenEnd: pw.tokenEnd,
        tokenCount: pw.tokenIds.length,
        uniqueTokenWeight: pw.tokenIds.length,
        startOffset: sOff,
        endOffset: eOff,
        text: rawText.slice(sOff, eOff),
        aiProbability: Math.round(pProb * 10000) / 10000,
        classification: pClass,
        uncertain: pClass === 'Uncertain',
        shortWindow: pw.tokenIds.length < MIN_CONFIDENT_WINDOW_TOKENS,
      });
    }
  }

  const aiCount = passages.filter((p) => p.classification === 'AI-like').length;
  const huCount = passages.filter((p) => p.classification === 'Human-like').length;
  const heterogeneous = aiCount > 0 && huCount > 0;
  if (heterogeneous) docClass = 'Uncertain';

  const spans = resolvePassageSpansLex007(rawText, passages);
  return {
    error: null,
    wordCount,
    classification: docClass,
    calibratedAiProbability: Math.round(docProb * 10000) / 10000,
    heterogeneous,
    coverageRatio: Math.round(coverageRatio * 10000) / 10000,
    truncated: skippedTokens > 0,
    passages,
    spans,
    docWindowsRun: docWins.length,
    passageWindowsTotal: passages.length,
    passageWindowsReused,
    passageWindowsNew,
    selectiveSkipped,
    explanation: describeHybridGuidance({
      classification: docClass,
      calibratedAiProbability: docProb,
      wordCount,
      heterogeneous,
      coverageRatio,
      calibration: calCfg,
    }),
  };
}
