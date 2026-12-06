import { describe, expect, it } from 'vitest';
import { resolvePassageSpans, summarizeSpanDistribution } from './passageHighlighter';
import type { PassageEvidence } from '../types/inference';

describe('passageHighlighter', () => {
  it('resolves overlapping windows, forces disagreement to Uncertain, and marks unanalysed tail', () => {
    const text = 'AAAAABBBBBCCCCCDDDDD';
    const passages: PassageEvidence[] = [
      {
        windowIndex: 0,
        tokenStart: 0,
        tokenEnd: 10,
        tokenCount: 10,
        uniqueTokenWeight: 7.5,
        startOffset: 0,
        endOffset: 10,
        text: 'AAAAABBBBB',
        aiProbability: 0.1,
        classification: 'Human-like',
        uncertain: false,
        shortWindow: false,
      },
      {
        windowIndex: 1,
        tokenStart: 5,
        tokenEnd: 15,
        tokenCount: 10,
        uniqueTokenWeight: 7.5,
        startOffset: 5,
        endOffset: 15,
        text: 'BBBBBCCCCC',
        aiProbability: 0.99,
        classification: 'AI-like',
        uncertain: false,
        shortWindow: false,
      },
    ];

    const spans = resolvePassageSpans(text, passages);
    expect(spans.length).toBe(4);
    expect(spans[0]?.label).toBe('Human-like');
    expect(spans[0]?.text).toBe('AAAAA');
    expect(spans[1]?.label).toBe('Uncertain');
    expect(spans[1]?.disagreed).toBe(true);
    expect(spans[1]?.text).toBe('BBBBB');
    expect(spans[2]?.label).toBe('AI-like');
    expect(spans[2]?.text).toBe('CCCCC');
    expect(spans[3]?.label).toBe('Unanalysed');
    expect(spans[3]?.text).toBe('DDDDD');

    const dist = summarizeSpanDistribution(spans);
    expect(dist.totalChars).toBe(20);
    expect(dist.analysedChars).toBe(15);
    expect(dist.unanalysedChars).toBe(5);
    expect(dist.aiSpans).toBe(1);
    expect(dist.humanSpans).toBe(1);
    expect(dist.uncertainSpans).toBe(1);
    expect(dist.unanalysedSpans).toBe(1);
  });

  it('preserves multi-page and paragraph identifiers on resolved spans', () => {
    const text = 'Page one text.\n\nPage two text.';
    const passages: PassageEvidence[] = [
      {
        windowIndex: 0,
        tokenStart: 0,
        tokenEnd: 12,
        tokenCount: 12,
        uniqueTokenWeight: 12,
        startOffset: 0,
        endOffset: text.length,
        text,
        aiProbability: 0.98,
        classification: 'AI-like',
        uncertain: false,
        shortWindow: false,
      },
    ];
    const pages = [
      { pageNumber: 1, startOffset: 0, endOffset: 14, charCount: 14, wordCount: 3, isScannedOrEmpty: false },
      { pageNumber: 2, startOffset: 16, endOffset: text.length, charCount: 14, wordCount: 3, isScannedOrEmpty: false },
    ];
    const paragraphs = [
      { id: 'p-1', kind: 'paragraph' as const, pageNumber: 1, startOffset: 0, endOffset: 14, text: 'Page one text.' },
      { id: 'p-2', kind: 'paragraph' as const, pageNumber: 2, startOffset: 16, endOffset: text.length, text: 'Page two text.' },
    ];

    const spans = resolvePassageSpans(text, passages, pages, paragraphs);
    expect(spans.some((s) => s.pageNumber === 1 && s.paragraphIds?.includes('p-1'))).toBe(true);
    expect(spans.some((s) => s.pageNumber === 2 && s.paragraphIds?.includes('p-2'))).toBe(true);
  });

  it('absorbs pure Markdown formatting markers without concealing genuinely unanalysed prose', () => {
    const mdText = '# Heading\n\n**Bold** and *italic* prose.\n\n- List item\n\n```\n```\n\nUnanalysed tail prose';
    const proseStart = mdText.indexOf('Heading');
    const proseEnd = mdText.indexOf('List item') + 'List item'.length;
    const passages: PassageEvidence[] = [
      {
        windowIndex: 0,
        tokenStart: 0,
        tokenEnd: 20,
        tokenCount: 20,
        uniqueTokenWeight: 20,
        startOffset: proseStart,
        endOffset: proseEnd,
        text: mdText.slice(proseStart, proseEnd),
        aiProbability: 0.15,
        classification: 'Human-like',
        uncertain: false,
        shortWindow: false,
      },
    ];

    const spans = resolvePassageSpans(mdText, passages);
    expect(spans[0]?.label).toBe('Human-like');
    expect(spans[0]?.startOffset).toBe(0);
    // Pure markdown formatting between proseEnd and 'Unanalysed tail prose' is absorbed or does not create a fake Unanalysed formatting-only span
    const unanalysed = spans.filter((s) => s.label === 'Unanalysed');
    expect(unanalysed.length).toBe(1);
    expect(unanalysed[0]?.text).toContain('Unanalysed tail prose');
  });
});
