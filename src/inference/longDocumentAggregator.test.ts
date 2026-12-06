import { describe, expect, it } from 'vitest';
import {
  aggregateDocumentWindows,
  buildTokenWindows,
  computeDeduplicatedTokenWeights,
  MAX_DOCUMENT_WINDOWS,
} from './longDocumentAggregator';
import { PRIMARY_CALIBRATION_CONFIG } from './modelManifest';
import { validateAndAssessInput } from './textPreprocessor';

describe('longDocumentAggregator', () => {
  it('segments tokens into overlapping windows preferring boundaries without skipping tokens', () => {
    const ids = Array.from({ length: 1100 }, (_, i) => i + 10);
    const boundaries = [490, 930];
    const { windows, skippedTokens } = buildTokenWindows(ids, 510, 64, boundaries);

    expect(skippedTokens).toBe(0);
    expect(windows.length).toBe(3);
    expect(windows[0]?.tokenStart).toBe(0);
    expect(windows[0]?.tokenEnd).toBe(490);
    expect(windows[1]?.tokenStart).toBe(426);
    expect(windows[1]?.tokenEnd).toBe(930);
    expect(windows[2]?.tokenStart).toBe(866);
    expect(windows[2]?.tokenEnd).toBe(1100);
  });

  it('caps huge inputs at MAX_DOCUMENT_WINDOWS and reports skipped tokens', () => {
    const ids = Array.from({ length: 65_000 }, (_, i) => i + 1);
    const { windows, skippedTokens } = buildTokenWindows(ids, 510, 64);

    expect(windows.length).toBe(MAX_DOCUMENT_WINDOWS);
    expect(skippedTokens).toBeGreaterThan(0);
  });

  it('computes deduplicated weights summing to exact unique token coverage', () => {
    const ids = Array.from({ length: 1000 }, (_, i) => i + 1);
    const { windows } = buildTokenWindows(ids, 510, 64);
    const weights = computeDeduplicatedTokenWeights(windows);
    const totalWeight = Math.round(weights.reduce((a, b) => a + b, 0));

    expect(totalWeight).toBe(1000);
  });

  it('aggregates uniform multi-window AI scores and handles short trailing windows', () => {
    const text = 'AI generated academic prose. '.repeat(180);
    const safeguards = validateAndAssessInput(text);
    const res = aggregateDocumentWindows({
      rawWindows: [
        { windowIndex: 0, tokenStart: 0, tokenEnd: 510, logits: [-5.5, 5.8], decodedText: text.slice(0, 1000), inferenceTimeMs: 40 },
        { windowIndex: 1, tokenStart: 446, tokenEnd: 956, logits: [-5.2, 5.5], decodedText: text.slice(900, 1900), inferenceTimeMs: 40 },
        { windowIndex: 2, tokenStart: 892, tokenEnd: 912, logits: [3.0, -3.0], decodedText: text.slice(1800), inferenceTimeMs: 10 },
      ],
      totalTokens: 912,
      cleanedText: safeguards.cleanedText,
      calibration: PRIMARY_CALIBRATION_CONFIG,
      safeguards,
    });

    expect(res.classification).toBe('AI-like');
    expect(res.passages[2]?.shortWindow).toBe(true);
    expect(res.passages[2]?.classification).toBe('Uncertain');
    expect(res.coverageRatio).toBe(1);
    expect(res.truncated).toBe(false);
  });

  it('detects heterogeneous mixed human/AI documents and marks overall Uncertain', () => {
    const text = 'Mixed human and AI passage content for testing. '.repeat(80);
    const safeguards = validateAndAssessInput(text);
    const res = aggregateDocumentWindows({
      rawWindows: [
        { windowIndex: 0, tokenStart: 0, tokenEnd: 510, logits: [5.5, -5.5], decodedText: text.slice(0, 1200), inferenceTimeMs: 35 },
        { windowIndex: 1, tokenStart: 446, tokenEnd: 900, logits: [-5.5, 5.8], decodedText: text.slice(1100), inferenceTimeMs: 35 },
      ],
      totalTokens: 900,
      cleanedText: safeguards.cleanedText,
      calibration: PRIMARY_CALIBRATION_CONFIG,
      safeguards,
    });

    expect(res.heterogeneous).toBe(true);
    expect(res.classification).toBe('Uncertain');
    expect(res.passages[0]?.classification).toBe('Human-like');
    expect(res.passages[1]?.classification).toBe('AI-like');
  });

  it('withholds confident whole-document classification when extraction coverage is degraded', () => {
    const text = 'Extracted text from partial PDF document. '.repeat(60);
    const safeguards = validateAndAssessInput(text);
    const res = aggregateDocumentWindows({
      rawWindows: [
        { windowIndex: 0, tokenStart: 0, tokenEnd: 400, logits: [-5.5, 5.8], decodedText: text, inferenceTimeMs: 30 },
      ],
      totalTokens: 400,
      cleanedText: safeguards.cleanedText,
      calibration: PRIMARY_CALIBRATION_CONFIG,
      safeguards,
      extractionContext: {
        extractionCoverage: 0.5,
        warnings: ['Page 2 could not be extracted.'],
        unsupportedContent: ['scanned-pages-require-ocr'],
      },
    });

    expect(res.extractionQualityDegraded).toBe(true);
    expect(res.classification).toBe('Uncertain');
  });

  it('maps passage offsets accurately to original extracted text across markdown and paragraph breaks', () => {
    const originalText =
      '# Title\n\n**First paragraph** with [a link](https://example.com) and enough words to pass validation cleanly.\n\nSecond paragraph continues the discussion with ordinary prose and ends right here.';
    const safeguards = validateAndAssessInput(originalText.repeat(3));
    const fullOriginal = originalText.repeat(3);
    const res = aggregateDocumentWindows({
      rawWindows: [
        {
          windowIndex: 0,
          tokenStart: 0,
          tokenEnd: 120,
          logits: [5.0, -5.0],
          decodedText:
            'Title First paragraph with a link and enough words to pass validation cleanly. Second paragraph continues the discussion with ordinary prose and ends right here.',
          inferenceTimeMs: 25,
        },
      ],
      totalTokens: 120,
      cleanedText: safeguards.cleanedText,
      originalText: fullOriginal,
      calibration: PRIMARY_CALIBRATION_CONFIG,
      safeguards,
      extractionContext: {
        extractionCoverage: 1,
        warnings: [],
        unsupportedContent: [],
        paragraphs: [
          { id: 'p-1', kind: 'heading', pageNumber: 1, startOffset: 0, endOffset: 7, text: '# Title' },
          { id: 'p-2', kind: 'paragraph', pageNumber: 1, startOffset: 9, endOffset: 112, text: 'First paragraph...' },
        ],
        pages: [{ pageNumber: 1, startOffset: 0, endOffset: fullOriginal.length, charCount: fullOriginal.length, wordCount: 90, isScannedOrEmpty: false }],
      },
    });

    const p = res.passages[0];
    expect(p).toBeDefined();
    if (p) {
      const sliced = fullOriginal.slice(p.startOffset, p.endOffset);
      expect(sliced).toContain('Title');
      expect(sliced).toContain('**First paragraph**');
      expect(sliced).toContain('ends right here.');
      expect(p.pageNumber).toBe(1);
      expect(p.paragraphIds).toEqual(['p-1', 'p-2']);
    }
  });

  it('withholds confident classification and warns on unprocessed tokens when coverage < 75% at 120-window limit', () => {
    const text = 'AI generated academic prose. '.repeat(200);
    const safeguards = validateAndAssessInput(text);
    const res = aggregateDocumentWindows({
      rawWindows: [
        {
          windowIndex: 0,
          tokenStart: 0,
          tokenEnd: 510,
          logits: [-5.5, 5.8],
          decodedText: text.slice(0, 1200),
          inferenceTimeMs: 30,
        },
      ],
      totalTokens: 1000,
      cleanedText: safeguards.cleanedText,
      originalText: text,
      calibration: PRIMARY_CALIBRATION_CONFIG,
      safeguards,
    });

    expect(res.truncated).toBe(true);
    expect(res.coverageRatio).toBe(0.51);
    expect(res.classification).toBe('Uncertain');
    expect(res.warnings.some((w) => w.includes('490 tokens unprocessed'))).toBe(true);
    expect(res.warnings.some((w) => w.includes('Less than 75%'))).toBe(true);
  });

  it('maps repeated text, Unicode, and multi-page offsets sequentially without jumping backward', () => {
    const page1 = 'Café naïve résumé analysis on page one. '.repeat(8);
    const page2 = 'Second page repeated sentence for offset tracking. '.repeat(8);
    const fullOriginal = `${page1}\n\n${page2}`;
    const safeguards = validateAndAssessInput(fullOriginal);
    const res = aggregateDocumentWindows({
      rawWindows: [
        {
          windowIndex: 0,
          tokenStart: 0,
          tokenEnd: 80,
          logits: [4.5, -4.5],
          decodedText: page1.trim(),
          inferenceTimeMs: 20,
        },
        {
          windowIndex: 1,
          tokenStart: 60,
          tokenEnd: 160,
          logits: [4.2, -4.2],
          decodedText: page2.trim(),
          inferenceTimeMs: 20,
        },
      ],
      totalTokens: 160,
      cleanedText: safeguards.cleanedText,
      originalText: fullOriginal,
      calibration: PRIMARY_CALIBRATION_CONFIG,
      safeguards,
      extractionContext: {
        extractionCoverage: 1,
        warnings: [],
        unsupportedContent: [],
        pages: [
          { pageNumber: 1, startOffset: 0, endOffset: page1.length, charCount: page1.length, wordCount: 56, isScannedOrEmpty: false },
          { pageNumber: 2, startOffset: page1.length + 2, endOffset: fullOriginal.length, charCount: page2.length, wordCount: 56, isScannedOrEmpty: false },
        ],
      },
    });

    const p0 = res.passages[0];
    const p1 = res.passages[1];
    expect(p0).toBeDefined();
    expect(p1).toBeDefined();
    if (p0 && p1) {
      expect(p0.startOffset).toBe(0);
      expect(p0.pageNumber).toBe(1);
      expect(p1.startOffset).toBeGreaterThanOrEqual(page1.length);
      expect(p1.pageNumber).toBe(2);
      expect(fullOriginal.slice(p1.startOffset, p1.endOffset)).toContain('Second page repeated sentence');
    }
  });
});
