import type { ExtendedDetectionReport } from '../inference/browserInferenceEngine';
import { PRIMARY_MODEL_ID } from '../inference/modelManifest';
import {
  summarizeSpanDistribution,
  type ResolvedPassageSpan,
} from '../inference/passageHighlighter';

export type ReportExportFormat = 'pdf' | 'json' | 'csv' | 'txt';

export interface ReportMetadataInput {
  readonly source: 'paste' | 'file';
  readonly fileName?: string;
  readonly format?: string;
  readonly wordCount: number;
  readonly characterCount: number;
  readonly extractionWarnings?: readonly string[];
  readonly unsupportedContent?: readonly string[];
  readonly ocrMeanConfidence?: number | null;
}

export interface ExportReportPayload {
  readonly schemaVersion: '1.0';
  readonly generatedAtIso: string;
  readonly disclaimer: string;
  readonly document: {
    readonly source: 'paste' | 'file';
    readonly fileName: string;
    readonly format: string;
    readonly wordCount: number;
    readonly characterCount: number;
    readonly originalTextIncluded: boolean;
    readonly originalText?: string;
  };
  readonly model: {
    readonly modelId: string;
    readonly revision: string;
    readonly calibrationMethod: string;
    readonly activeProvider: string;
    readonly inferenceTimeMs: number;
    readonly calibrationLimitations: string;
  };
  readonly assessment: {
    readonly classification: string;
    readonly humanLikeScore: number | null;
    readonly aiLikeScore: number | null;
    readonly uncertainScore: number | null;
    readonly heterogeneous: boolean;
    readonly extractionQualityDegraded: boolean;
    readonly windowCount: number;
    readonly analyzedTokens: number;
    readonly totalTokens: number;
    readonly unanalysedTokens: number;
    readonly coverageRatio: number;
    readonly passageDistribution: {
      readonly aiSpans: number;
      readonly humanSpans: number;
      readonly uncertainSpans: number;
      readonly unanalysedSpans: number;
    };
  };
  readonly warnings: readonly string[];
  readonly unsupportedContent: readonly string[];
  readonly ocrMeanConfidence: number | null;
  readonly passages: ReadonlyArray<{
    readonly spanIndex: number;
    readonly label: string;
    readonly disagreed: boolean;
    readonly aiProbability: number | null;
    readonly startOffset: number;
    readonly endOffset: number;
    readonly pageNumber?: number;
    readonly paragraphIds?: readonly string[];
    readonly sourceWindowIndices: readonly number[];
    readonly text?: string;
  }>;
}

export function sanitizeReportFilename(rawName: string | undefined, ext: ReportExportFormat): string {
  const leaf = (rawName ?? 'lexsift-analysis').split(/[\\/]/).pop() ?? 'lexsift-analysis';
  const base = leaf
    .replace(/\.[^.]+$/, '')
    .replace(/[^A-Za-z0-9._-]+/g, '-')
    .replace(/^[.-]+|[.-]+$/g, '')
    .slice(0, 64);
  const safeBase = base.length > 0 ? base : 'lexsift-analysis';
  return `${safeBase}-report.${ext}`;
}

export function escapeCsvCell(value: string | number | boolean | null | undefined): string {
  const str = value === null || value === undefined ? '' : String(value);
  const neutralized = /^[=+\-@\t\r]/.test(str) ? `'${str}` : str;
  if (/[",\r\n]/.test(neutralized)) {
    return `"${neutralized.replace(/"/g, '""')}"`;
  }
  return neutralized;
}

export function buildExportReportPayload(options: {
  report: ExtendedDetectionReport;
  spans: readonly ResolvedPassageSpan[];
  metadata: ReportMetadataInput;
  includeOriginalText: boolean;
  originalText?: string;
}): ExportReportPayload {
  const { report, spans, metadata, includeOriginalText, originalText } = options;
  const dist = summarizeSpanDistribution(spans);
  const totalTokens = report.tokenCoverage?.totalTokens ?? 0;
  const analyzedTokens = report.tokenCoverage?.analyzedTokens ?? 0;
  const unanalysedTokens = Math.max(0, totalTokens - analyzedTokens);
  const allWarnings = Array.from(
    new Set([...(metadata.extractionWarnings ?? []), ...report.warnings]),
  );

  return {
    schemaVersion: '1.0',
    generatedAtIso: report.generatedAtIso,
    disclaimer:
      'LEXSIFT estimates statistical and linguistic patterns using a local model. Detection estimates are not proof of authorship, plagiarism, or misconduct.',
    document: {
      source: metadata.source,
      fileName: metadata.fileName ?? 'pasted-text',
      format: metadata.format ?? (metadata.source === 'paste' ? 'text' : 'unknown'),
      wordCount: metadata.wordCount,
      characterCount: metadata.characterCount,
      originalTextIncluded: includeOriginalText,
      ...(includeOriginalText && originalText !== undefined ? { originalText } : {}),
    },
    model: {
      modelId: PRIMARY_MODEL_ID,
      revision: report.modelRevision ?? 'unknown',
      calibrationMethod: report.calibrationMethod ?? 'platt',
      activeProvider: report.activeProvider,
      inferenceTimeMs: report.inferenceTimeMs,
      calibrationLimitations:
        'Calibrated probabilities apply to 510-token windows; short (<150w), edited, dialogue, or OCR-degraded texts have elevated uncertainty.',
    },
    assessment: {
      classification: report.classification ?? 'Uncertain',
      humanLikeScore: report.humanLikeScore,
      aiLikeScore: report.aiLikeScore,
      uncertainScore: report.uncertainScore,
      heterogeneous: Boolean(report.heterogeneous),
      extractionQualityDegraded: Boolean(report.extractionQualityDegraded),
      windowCount: report.windowCount ?? report.passages.length,
      analyzedTokens,
      totalTokens,
      unanalysedTokens,
      coverageRatio: report.tokenCoverage?.coverageRatio ?? 1,
      passageDistribution: {
        aiSpans: dist.aiSpans,
        humanSpans: dist.humanSpans,
        uncertainSpans: dist.uncertainSpans,
        unanalysedSpans: dist.unanalysedSpans,
      },
    },
    warnings: allWarnings,
    unsupportedContent: metadata.unsupportedContent ?? [],
    ocrMeanConfidence: metadata.ocrMeanConfidence ?? null,
    passages: spans.map((s) => ({
      spanIndex: s.spanIndex,
      label: s.label,
      disagreed: s.disagreed,
      aiProbability: s.aiProbability,
      startOffset: s.startOffset,
      endOffset: s.endOffset,
      ...(s.pageNumber !== undefined ? { pageNumber: s.pageNumber } : {}),
      ...(s.paragraphIds ? { paragraphIds: s.paragraphIds } : {}),
      sourceWindowIndices: s.sourceWindowIndices,
      ...(includeOriginalText ? { text: s.text } : {}),
    })),
  };
}

export function exportReportJson(payload: ExportReportPayload): string {
  return `${JSON.stringify(payload, null, 2)}\n`;
}

export function exportReportCsv(payload: ExportReportPayload): string {
  const headers = [
    'span_index',
    'label',
    'overlap_disagreement',
    'ai_probability',
    'start_offset',
    'end_offset',
    'page_number',
    'paragraph_ids',
    'source_windows',
    'classification_overall',
    'model_revision',
    'generated_at_iso',
    ...(payload.document.originalTextIncluded ? ['passage_text'] : []),
  ];

  const rows = [headers.map(escapeCsvCell).join(',')];
  for (const p of payload.passages) {
    const cells: Array<string | number | boolean | null | undefined> = [
      p.spanIndex,
      p.label,
      p.disagreed,
      p.aiProbability,
      p.startOffset,
      p.endOffset,
      p.pageNumber ?? '',
      p.paragraphIds?.join(';') ?? '',
      p.sourceWindowIndices.join(';'),
      payload.assessment.classification,
      payload.model.revision,
      payload.generatedAtIso,
      ...(payload.document.originalTextIncluded ? [p.text ?? ''] : []),
    ];
    rows.push(cells.map(escapeCsvCell).join(','));
  }
  return `${rows.join('\r\n')}\r\n`;
}

export function exportReportTxt(payload: ExportReportPayload): string {
  const lines: string[] = [
    'LEXSIFT — LOCAL ANALYSIS REPORT',
    '================================',
    `Generated: ${payload.generatedAtIso}`,
    `Document: ${payload.document.fileName} (${payload.document.format}, ${String(payload.document.wordCount)} words, ${String(payload.document.characterCount)} chars)`,
    `Original Text Included: ${payload.document.originalTextIncluded ? 'Yes' : 'No (excluded by default)'}`,
    '',
    'ASSESSMENT',
    `  Overall Classification: ${payload.assessment.classification}${payload.assessment.heterogeneous ? ' (Mixed signals)' : ''}`,
    `  Human-like Score: ${payload.assessment.humanLikeScore !== null ? payload.assessment.humanLikeScore.toFixed(3) : 'N/A'}`,
    `  AI-like Score: ${payload.assessment.aiLikeScore !== null ? payload.assessment.aiLikeScore.toFixed(3) : 'N/A'}`,
    `  Analysed Tokens: ${String(payload.assessment.analyzedTokens)} / ${String(payload.assessment.totalTokens)} (${String(Math.round(payload.assessment.coverageRatio * 100))}% coverage, ${String(payload.assessment.unanalysedTokens)} unanalysed)`,
    `  Processed Windows: ${String(payload.assessment.windowCount)} (${String(payload.model.inferenceTimeMs)} ms via ${payload.model.activeProvider.toUpperCase()})`,
    `  Passage Spans: AI-like=${String(payload.assessment.passageDistribution.aiSpans)}, Human-like=${String(payload.assessment.passageDistribution.humanSpans)}, Uncertain=${String(payload.assessment.passageDistribution.uncertainSpans)}, Unanalysed=${String(payload.assessment.passageDistribution.unanalysedSpans)}`,
    '',
    'MODEL & LIMITATIONS',
    `  Model: ${payload.model.modelId}`,
    `  Revision: ${payload.model.revision}`,
    `  Calibration: ${payload.model.calibrationMethod}`,
    `  Disclaimer: ${payload.disclaimer}`,
    `  Calibration Note: ${payload.model.calibrationLimitations}`,
  ];

  if (payload.warnings.length > 0) {
    lines.push('', 'WARNINGS');
    for (const w of payload.warnings) {
      lines.push(`  - ${w}`);
    }
  }

  lines.push('', 'PASSAGE EVIDENCE');
  for (const p of payload.passages) {
    const probText = p.aiProbability !== null ? `p(AI-like)=${p.aiProbability.toFixed(3)}` : 'unanalysed';
    const pgText = p.pageNumber !== undefined ? `, page ${String(p.pageNumber)}` : '';
    lines.push(
      `  [${String(p.spanIndex)}] ${p.label}${p.disagreed ? ' (overlap disagreement)' : ''} | ${probText} | chars ${String(p.startOffset)}-${String(p.endOffset)}${pgText}`,
    );
    if (payload.document.originalTextIncluded && p.text !== undefined) {
      lines.push(`      ${p.text.replace(/\s+/g, ' ').trim()}`);
    }
  }

  return `${lines.join('\n')}\n`;
}

function toAsciiPdfSafe(input: string): string {
  return input
    .replace(/[^\x20-\x7e]/g, (ch) => {
      const code = ch.codePointAt(0);
      return code !== undefined ? `?` : '';
    })
    .replace(/\\/g, '\\\\')
    .replace(/\(/g, '\\(')
    .replace(/\)/g, '\\)');
}

function wrapLines(text: string, maxCols: number): string[] {
  const out: string[] = [];
  for (const rawLine of text.split(/\r?\n/)) {
    if (rawLine.length <= maxCols) {
      out.push(rawLine);
      continue;
    }
    let remaining = rawLine;
    while (remaining.length > maxCols) {
      let splitAt = remaining.lastIndexOf(' ', maxCols);
      if (splitAt <= 0) {
        splitAt = maxCols;
      }
      out.push(remaining.slice(0, splitAt));
      remaining = remaining.slice(splitAt).trimStart();
    }
    if (remaining.length > 0) {
      out.push(remaining);
    }
  }
  return out;
}

/**
 * Generates a valid multi-page PDF 1.4 document purely client-side without external libraries.
 */
export function exportReportPdfBytes(payload: ExportReportPayload): Uint8Array {
  const text = exportReportTxt(payload);
  const lines = wrapLines(text, 88);
  const linesPerPage = 52;
  const pageChunks: string[][] = [];
  for (let i = 0; i < lines.length; i += linesPerPage) {
    pageChunks.push(lines.slice(i, i + linesPerPage));
  }
  if (pageChunks.length === 0) {
    pageChunks.push(['LEXSIFT Analysis Report']);
  }

  const encoder = new TextEncoder();
  const objects: string[] = [];

  // Obj 1: Catalog, Obj 2: Pages, Obj 3: Helvetica Font
  const pageObjIds: number[] = [];
  let nextObjId = 4;
  const pageContentsAndPages: Array<{ pageId: number; contentId: number; stream: string }> = [];

  for (const chunk of pageChunks) {
    const contentId = nextObjId++;
    const pageId = nextObjId++;
    pageObjIds.push(pageId);
    const cmds = ['BT', '/F1 9 Tf', '48 756 Td', '13 TL'];
    for (let idx = 0; idx < chunk.length; idx += 1) {
      const safe = toAsciiPdfSafe(chunk[idx] ?? '');
      cmds.push(idx === 0 ? `(${safe}) Tj` : `T* (${safe}) Tj`);
    }
    cmds.push('ET');
    pageContentsAndPages.push({ pageId, contentId, stream: cmds.join('\n') });
  }

  objects.push('1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n');
  objects.push(
    `2 0 obj\n<< /Type /Pages /Kids [${pageObjIds.map((id) => `${String(id)} 0 R`).join(' ')}] /Count ${String(pageObjIds.length)} >>\nendobj\n`,
  );
  objects.push('3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n');

  for (const p of pageContentsAndPages) {
    const streamBytes = encoder.encode(p.stream).length;
    objects.push(
      `${String(p.contentId)} 0 obj\n<< /Length ${String(streamBytes)} >>\nstream\n${p.stream}\nendstream\nendobj\n`,
    );
    objects.push(
      `${String(p.pageId)} 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> >> /Contents ${String(p.contentId)} 0 R >>\nendobj\n`,
    );
  }

  let pdf = '%PDF-1.4\n';
  const offsets: number[] = [0];
  for (const obj of objects) {
    offsets.push(encoder.encode(pdf).length);
    pdf += obj;
  }
  const xrefOffset = encoder.encode(pdf).length;
  pdf += `xref\n0 ${String(offsets.length)}\n0000000000 65535 f \n`;
  for (let i = 1; i < offsets.length; i += 1) {
    pdf += `${String(offsets[i] ?? 0).padStart(10, '0')} 00000 n \n`;
  }
  pdf += `trailer\n<< /Size ${String(offsets.length)} /Root 1 0 R >>\nstartxref\n${String(xrefOffset)}\n%%EOF\n`;
  return encoder.encode(pdf);
}

export function buildClipboardSummary(payload: ExportReportPayload): string {
  return [
    `LEXSIFT Analysis (${payload.document.fileName})`,
    `Assessment: ${payload.assessment.classification}${payload.assessment.heterogeneous ? ' (Mixed signals)' : ''}`,
    `Scores (calibrated likelihood, not % AI-written): Human-like=${payload.assessment.humanLikeScore !== null ? payload.assessment.humanLikeScore.toFixed(4) : '—'}, AI-like=${payload.assessment.aiLikeScore !== null ? payload.assessment.aiLikeScore.toFixed(4) : '—'}`,
    `Thresholds: Human-like <= 0.2907 | Uncertain 0.2908–0.9768 | AI-like >= 0.9769`,
    `Coverage: ${String(payload.assessment.analyzedTokens)}/${String(payload.assessment.totalTokens)} tokens (${String(Math.round(payload.assessment.coverageRatio * 100))}%), ${String(payload.assessment.windowCount)} window(s)`,
    `Model: ${payload.model.modelId} (${payload.model.revision.slice(0, 8)}, ${payload.model.calibrationMethod})`,
    `Note: ${payload.disclaimer}`,
  ].join('\n');
}

export function downloadExportReport(
  payload: ExportReportPayload,
  format: ReportExportFormat,
): string {
  const fileName = sanitizeReportFilename(payload.document.fileName, format);
  let blob: Blob;
  if (format === 'json') {
    blob = new Blob([exportReportJson(payload)], { type: 'application/json;charset=utf-8' });
  } else if (format === 'csv') {
    blob = new Blob([exportReportCsv(payload)], { type: 'text/csv;charset=utf-8' });
  } else if (format === 'txt') {
    blob = new Blob([exportReportTxt(payload)], { type: 'text/plain;charset=utf-8' });
  } else {
    const bytes = exportReportPdfBytes(payload);
    const copy = new Uint8Array(bytes.byteLength);
    copy.set(bytes);
    blob = new Blob([copy.buffer], { type: 'application/pdf' });
  }

  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = fileName;
  link.style.display = 'none';
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  setTimeout(() => {
    URL.revokeObjectURL(url);
  }, 1000);
  return fileName;
}
