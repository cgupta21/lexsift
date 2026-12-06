import { describe, expect, it } from 'vitest';
import type { ExtendedDetectionReport } from '../inference/browserInferenceEngine';
import { resolvePassageSpans } from '../inference/passageHighlighter';
import {
  buildExportReportPayload,
  escapeCsvCell,
  exportReportCsv,
  exportReportJson,
  exportReportPdfBytes,
  exportReportTxt,
  sanitizeReportFilename,
} from './reportExporter';

const mockReport: ExtendedDetectionReport = {
  humanLikeScore: 0.015,
  aiLikeScore: 0.985,
  uncertainScore: 0.03,
  passages: [
    {
      windowIndex: 0,
      tokenStart: 0,
      tokenEnd: 120,
      tokenCount: 120,
      uniqueTokenWeight: 120,
      startOffset: 0,
      endOffset: 40,
      text: '=cmd|calc!A0 malicious formula text',
      aiProbability: 0.985,
      classification: 'AI-like',
      uncertain: false,
      shortWindow: false,
    },
  ],
  modelId: 'roberta',
  calibrated: true,
  generatedAtIso: '2026-12-06T12:00:00.000Z',
  classification: 'AI-like',
  modelRevision: 'f9cdb14d1f8b105f597d80fa7b56f20c6ea0e9db',
  calibrationMethod: 'platt',
  windowCount: 1,
  heterogeneous: false,
  extractionQualityDegraded: false,
  tokenCoverage: {
    totalTokens: 120,
    analyzedTokens: 120,
    maxModelTokens: 512,
    truncated: false,
    coverageRatio: 1,
  },
  warnings: ['Test extraction warning'],
  inferenceTimeMs: 145.2,
  activeProvider: 'wasm',
};

describe('reportExporter', () => {
  it('excludes original document text by default and includes it only when opted in', () => {
    const rawText = '=cmd|calc!A0 malicious formula text';
    const spans = resolvePassageSpans(rawText, mockReport.passages);

    const payloadDefault = buildExportReportPayload({
      report: mockReport,
      spans,
      metadata: { source: 'paste', wordCount: 5, characterCount: rawText.length },
      includeOriginalText: false,
      originalText: rawText,
    });
    expect(payloadDefault.document.originalTextIncluded).toBe(false);
    expect(payloadDefault.document.originalText).toBeUndefined();
    expect(payloadDefault.passages[0]?.text).toBeUndefined();
    expect(exportReportJson(payloadDefault)).not.toContain('malicious formula');

    const payloadOptIn = buildExportReportPayload({
      report: mockReport,
      spans,
      metadata: { source: 'paste', wordCount: 5, characterCount: rawText.length },
      includeOriginalText: true,
      originalText: rawText,
    });
    expect(payloadOptIn.document.originalTextIncluded).toBe(true);
    expect(payloadOptIn.passages[0]?.text).toBe(rawText);

    const csv = exportReportCsv(payloadOptIn);
    expect(csv).toContain("'=cmd|calc!A0 malicious formula text");
    expect(escapeCsvCell('+1+1')).toBe("'+1+1");
    expect(escapeCsvCell('-cmd')).toBe("'-cmd");
    expect(escapeCsvCell('@SUM(A1)')).toBe("'@SUM(A1)");
  });

  it('sanitizes filenames and generates valid TXT and PDF bytes', async () => {
    expect(sanitizeReportFilename('../../evil<script>.docx', 'pdf')).toBe('evil-script-report.pdf');
    expect(sanitizeReportFilename('...', 'csv')).toBe('lexsift-analysis-report.csv');

    const rawText = 'Café naïve sample text for PDF and TXT report generation.';
    const basePassage = mockReport.passages[0];
    if (!basePassage) {
      throw new Error('Expected mock passage');
    }
    const spans = resolvePassageSpans(rawText, [
      { ...basePassage, endOffset: rawText.length, text: rawText },
    ]);
    const payload = buildExportReportPayload({
      report: mockReport,
      spans,
      metadata: { source: 'file', fileName: 'sample.pdf', format: 'pdf', wordCount: 10, characterCount: rawText.length },
      includeOriginalText: false,
      originalText: rawText,
    });

    const txt = exportReportTxt(payload);
    expect(txt).toContain('LEXSIFT — LOCAL ANALYSIS REPORT');
    expect(txt).toContain('f9cdb14d1f8b105f597d80fa7b56f20c6ea0e9db');
    expect(txt).toContain('not proof of authorship');

    const pdfBytes = exportReportPdfBytes(payload);
    const pdfStr = new TextDecoder().decode(pdfBytes);
    expect(pdfStr.startsWith('%PDF-1.4\n')).toBe(true);
    expect(pdfStr).toContain('/BaseFont /Helvetica');
    expect(pdfStr.trimEnd().endsWith('%%EOF')).toBe(true);

    // Independent parser check using pdfjs-dist
    const pdfjsLib = await import('pdfjs-dist/legacy/build/pdf.mjs');
    const loadingTask = pdfjsLib.getDocument({ data: pdfBytes.slice(), verbosity: 0 });
    const pdfDoc = await loadingTask.promise;
    expect(pdfDoc.numPages).toBeGreaterThanOrEqual(1);
    const page1 = await pdfDoc.getPage(1);
    const content = await page1.getTextContent();
    const extracted = content.items
      .map((it) => ('str' in it ? it.str : ''))
      .join(' ');
    expect(extracted).toContain('LEXSIFT');
    expect(extracted).toContain('f9cdb14d1f8b105f597d80fa7b56f20c6ea0e9db');
    expect(extracted).not.toContain('Caf');
    await loadingTask.destroy();
  });
});
