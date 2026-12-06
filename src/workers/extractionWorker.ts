import mammoth from 'mammoth';
import * as pdfjsLib from 'pdfjs-dist';
import pdfWorkerUrl from 'pdfjs-dist/build/pdf.worker.mjs?url';
import { createWorker, type Worker as TesseractWorker } from 'tesseract.js';
import { parseMammothHtml } from '../extraction/docxHtmlParser';
import {
  detectImageSignature,
  normalizeGrayscaleContrast,
  preprocessImageBlobForOcr,
} from '../extraction/imagePreprocessor';
import { extractRtfText } from '../extraction/rtfExtractor';
import { inspectDocxZipArchive, validatePdfSignature } from '../extraction/zipSecurity';
import type {
  ExtractionFormat,
  ExtractionProgressEvent,
  ExtractionStatus,
  OcrLowConfidenceRegion,
  OcrQualityReport,
  PageMapping,
  ParagraphMapping,
} from '../types/extraction';

pdfjsLib.GlobalWorkerOptions.workerSrc = pdfWorkerUrl;

const MAX_OCR_PAGES = 20;
const OCR_QUALITY_THRESHOLD = 60;

export type ExtractionWorkerRequest =
  | {
      type: 'extract';
      requestId: number;
      format: 'pdf' | 'docx' | 'rtf' | 'png' | 'jpeg' | 'webp';
      fileName: string;
      buffer: ArrayBuffer;
      ocrEnabled: boolean;
      preProcessed?: boolean;
      preRenderedPages?: ReadonlyArray<{ readonly pageNumber: number; readonly buffer: ArrayBuffer }>;
    }
  | {
      type: 'cancel';
      requestId: number;
    }
  | {
      type: 'dispose_ocr';
      requestId: number;
    };

export type ExtractionWorkerResponse =
  | {
      type: 'progress';
      requestId: number;
      progress: ExtractionProgressEvent;
    }
  | {
      type: 'needs_main_render';
      requestId: number;
      pageNumbers: readonly number[];
    }
  | {
      type: 'result';
      requestId: number;
      status: ExtractionStatus;
      format: ExtractionFormat;
      text: string;
      pageCount: number | null;
      pages: readonly PageMapping[];
      paragraphs: readonly ParagraphMapping[];
      warnings: readonly string[];
      unsupportedContent: readonly string[];
      extractionCoverage: number | null;
      ocrQuality?: OcrQualityReport | null;
      errorMessage?: string;
    };

const cancelledIds = new Set<number>();
let sharedOcrWorker: TesseractWorker | null = null;

function isCancelled(requestId: number): boolean {
  return cancelledIds.has(requestId);
}

function post(msg: ExtractionWorkerResponse): void {
  self.postMessage(msg);
}

async function getOrCreateOcrWorker(
  requestId: number,
  pageInfo?: { current: number; total: number },
): Promise<TesseractWorker> {
  if (sharedOcrWorker) {
    return sharedOcrWorker;
  }
  const origin = self.location.origin;
  sharedOcrWorker = await createWorker('eng', 1, {
    workerPath: new URL('/ocr-runtime/worker.min.js', origin).href,
    corePath: new URL('/ocr-runtime/', origin).href,
    langPath: new URL('/ocr-lang/', origin).href,
    workerBlobURL: false,
    cacheMethod: 'none',
    logger: (m: { status?: string; progress?: number }) => {
      if (m.status === 'recognizing text' && typeof m.progress === 'number') {
        post({
          type: 'progress',
          requestId,
          progress: {
            stage: 'ocr',
            ...(pageInfo ? { currentPage: pageInfo.current, totalPages: pageInfo.total } : {}),
            ratio: m.progress,
            message: pageInfo
              ? `Running OCR on page ${String(pageInfo.current)} of ${String(pageInfo.total)}: ${String(Math.round(m.progress * 100))}%`
              : `Running OCR: ${String(Math.round(m.progress * 100))}%`,
          },
        });
      }
    },
  });
  return sharedOcrWorker;
}

interface TesseractWordLike {
  text?: string;
  confidence?: number;
  bbox?: { x0: number; y0: number; x1: number; y1: number };
}

interface TesseractDataLike {
  text?: string;
  confidence?: number;
  words?: TesseractWordLike[];
  lines?: TesseractWordLike[];
}

function collectOcrMetrics(
  data: TesseractDataLike,
  pageNumber?: number,
): {
  text: string;
  confidence: number;
  lowRegions: OcrLowConfidenceRegion[];
} {
  const text = (data.text ?? '').replace(/\r\n/g, '\n').trim();
  const confidence = Math.round((data.confidence ?? 0) * 10) / 10;
  const lowRegions: OcrLowConfidenceRegion[] = [];

  for (const w of data.words ?? []) {
    const wText = (w.text ?? '').trim();
    const wConf = w.confidence ?? 100;
    if (wText.length > 0 && wConf < OCR_QUALITY_THRESHOLD && lowRegions.length < 25) {
      lowRegions.push({
        text: wText,
        confidence: Math.round(wConf * 10) / 10,
        ...(pageNumber !== undefined ? { pageNumber } : {}),
        ...(w.bbox ? { bbox: w.bbox } : {}),
      });
    }
  }

  return { text, confidence, lowRegions };
}

interface PdfTextItemLike {
  str?: string;
  hasEOL?: boolean;
  transform?: number[];
}

function reconstructPageParagraphs(
  items: readonly PdfTextItemLike[],
  pageNumber: number,
  baseOffset: number,
  startParagraphIndex: number,
): { pageText: string; paragraphs: ParagraphMapping[] } {
  const lines: string[] = [];
  let currentLine = '';
  let lastY: number | null = null;

  for (const item of items) {
    const str = item.str ?? '';
    const y =
      Array.isArray(item.transform) && item.transform.length >= 6
        ? (item.transform[5] ?? null)
        : null;
    if (lastY !== null && y !== null && Math.abs(y - lastY) > 4 && currentLine.trim()) {
      lines.push(currentLine.trim());
      currentLine = '';
    }
    currentLine += str;
    if (item.hasEOL) {
      if (currentLine.trim()) {
        lines.push(currentLine.trim());
      }
      currentLine = '';
    }
    if (y !== null) {
      lastY = y;
    }
  }
  if (currentLine.trim()) {
    lines.push(currentLine.trim());
  }

  const paragraphs: ParagraphMapping[] = [];
  let offset = baseOffset;
  const pageChunks: string[] = [];

  for (const line of lines) {
    if (pageChunks.length > 0) {
      offset += 2;
    }
    const startOffset = offset;
    const endOffset = startOffset + line.length;
    paragraphs.push({
      id: `p-${String(startParagraphIndex + paragraphs.length + 1)}`,
      kind: 'paragraph',
      pageNumber,
      startOffset,
      endOffset,
      text: line,
    });
    pageChunks.push(line);
    offset = endOffset;
  }

  return { pageText: pageChunks.join('\n\n'), paragraphs };
}

async function renderPdfPageToPng(page: pdfjsLib.PDFPageProxy): Promise<Blob> {
  const viewport = page.getViewport({ scale: 2.0 });
  const canvas = new OffscreenCanvas(
    Math.max(1, Math.round(viewport.width)),
    Math.max(1, Math.round(viewport.height)),
  );
  const ctx = canvas.getContext('2d');
  if (!ctx) {
    throw new Error('Could not create OffscreenCanvas 2D context for PDF rendering.');
  }
  ctx.fillStyle = '#ffffff';
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  await page.render({
    canvas: canvas as unknown as HTMLCanvasElement,
    canvasContext: ctx as unknown as CanvasRenderingContext2D,
    viewport,
  }).promise;

  const imgData = ctx.getImageData(0, 0, canvas.width, canvas.height);
  normalizeGrayscaleContrast(imgData.data);
  ctx.putImageData(imgData, 0, 0);

  return canvas.convertToBlob({ type: 'image/png' });
}

async function extractPdf(
  requestId: number,
  buffer: ArrayBuffer,
  ocrEnabled: boolean,
  preRenderedPages?: ReadonlyArray<{ readonly pageNumber: number; readonly buffer: ArrayBuffer }>,
): Promise<void> {
  const bytes = new Uint8Array(buffer);
  post({
    type: 'progress',
    requestId,
    progress: { stage: 'validating', ratio: 0, message: 'Validating PDF signature…' },
  });

  if (!validatePdfSignature(bytes)) {
    post({
      type: 'result',
      requestId,
      status: 'error',
      format: 'pdf',
      text: '',
      pageCount: null,
      pages: [],
      paragraphs: [],
      warnings: [],
      unsupportedContent: [],
      extractionCoverage: null,
      errorMessage: 'File signature does not match a valid PDF (%PDF-).',
    });
    return;
  }

  let loadingTask: pdfjsLib.PDFDocumentLoadingTask | null = null;
  let pdfDoc: pdfjsLib.PDFDocumentProxy | null = null;

  try {
    loadingTask = pdfjsLib.getDocument({
      data: bytes,
      disableFontFace: true,
      useSystemFonts: false,
      disableAutoFetch: true,
      disableStream: true,
      verbosity: 0,
    });

    pdfDoc = await loadingTask.promise;
    const numPages = pdfDoc.numPages;
    const pages: PageMapping[] = [];
    const allParagraphs: ParagraphMapping[] = [];
    const textChunks: string[] = [];
    const scannedPages: number[] = [];
    const ocrPages: number[] = [];
    const ocrConfidences: number[] = [];
    const allLowRegions: OcrLowConfidenceRegion[] = [];
    let offset = 0;

    for (let pageNum = 1; pageNum <= numPages; pageNum += 1) {
      if (isCancelled(requestId)) {
        post({
          type: 'result',
          requestId,
          status: 'cancelled',
          format: 'pdf',
          text: '',
          pageCount: numPages,
          pages: [],
          paragraphs: [],
          warnings: ['Extraction cancelled by user.'],
          unsupportedContent: [],
          extractionCoverage: null,
        });
        return;
      }

      post({
        type: 'progress',
        requestId,
        progress: {
          stage: 'extracting',
          currentPage: pageNum,
          totalPages: numPages,
          ratio: pageNum / numPages,
          message: `Extracting PDF page ${String(pageNum)} of ${String(numPages)}…`,
        },
      });

      const page = await pdfDoc.getPage(pageNum);
      const content = await page.getTextContent();
      const items = content.items as PdfTextItemLike[];

      if (textChunks.length > 0) {
        offset += 2;
      }

      let { pageText, paragraphs } = reconstructPageParagraphs(
        items,
        pageNum,
        offset,
        allParagraphs.length,
      );

      let isScannedOrEmpty = pageText.trim().length === 0;
      let ocrApplied = false;
      let pageOcrConfidence: number | undefined;

      // Only run OCR on pages that have no direct text
      if (isScannedOrEmpty && ocrEnabled && ocrPages.length < MAX_OCR_PAGES) {
        const preRendered = preRenderedPages?.find((p) => p.pageNumber === pageNum);
        if (!preRendered && typeof OffscreenCanvas === 'undefined') {
          const remainingPages: number[] = [pageNum];
          for (let nextNum = pageNum + 1; nextNum <= numPages && remainingPages.length < MAX_OCR_PAGES; nextNum++) {
            const nextPage = await pdfDoc.getPage(nextNum);
            const nextContent = await nextPage.getTextContent();
            const hasText = (nextContent.items as PdfTextItemLike[]).some((it) => (it.str ?? '').trim().length > 0);
            nextPage.cleanup();
            if (!hasText) {
              remainingPages.push(nextNum);
            }
          }
          page.cleanup();
          await loadingTask.destroy();
          post({
            type: 'needs_main_render',
            requestId,
            pageNumbers: remainingPages,
          });
          return;
        }
        post({
          type: 'progress',
          requestId,
          progress: {
            stage: 'ocr',
            currentPage: pageNum,
            totalPages: numPages,
            ratio: pageNum / numPages,
            message: `Rendering scanned page ${String(pageNum)} for OCR…`,
          },
        });
        const pngBlob = preRendered
          ? new Blob([preRendered.buffer], { type: 'image/png' })
          : await renderPdfPageToPng(page);
        const ocrWorker = await getOrCreateOcrWorker(requestId, {
          current: pageNum,
          total: numPages,
        });
        const ocrResult = await ocrWorker.recognize(pngBlob);
        const metrics = collectOcrMetrics(ocrResult.data, pageNum);
        ocrApplied = true;
        pageOcrConfidence = metrics.confidence;
        ocrPages.push(pageNum);
        ocrConfidences.push(metrics.confidence);
        allLowRegions.push(...metrics.lowRegions);

        if (metrics.text.length > 0) {
          isScannedOrEmpty = false;
          const ocrLines = metrics.text
            .split(/\n{2,}/)
            .map((l) => l.replace(/\s+/g, ' ').trim())
            .filter(Boolean);
          const rebuilt = reconstructPageParagraphs(
            ocrLines.map((str) => ({ str, hasEOL: true })),
            pageNum,
            offset,
            allParagraphs.length,
          );
          pageText = rebuilt.pageText;
          paragraphs = rebuilt.paragraphs;
        }
      } else if (isScannedOrEmpty) {
        scannedPages.push(pageNum);
      }

      const startOffset = offset;
      const endOffset = startOffset + pageText.length;
      const wordCount = pageText.trim() ? pageText.trim().split(/\s+/u).length : 0;

      pages.push({
        pageNumber: pageNum,
        startOffset,
        endOffset,
        charCount: pageText.length,
        wordCount,
        isScannedOrEmpty,
        ...(ocrApplied && pageOcrConfidence !== undefined
          ? { ocrApplied: true, ocrConfidence: pageOcrConfidence }
          : {}),
      });

      if (pageText.length > 0) {
        textChunks.push(pageText);
        allParagraphs.push(...paragraphs);
        offset = endOffset;
      }

      page.cleanup();
    }

    const fullText = textChunks.join('\n\n');
    const warnings: string[] = [];
    const unsupportedContent: string[] = [];

    if (scannedPages.length > 0) {
      unsupportedContent.push('scanned-pages-require-ocr');
      warnings.push(
        ocrEnabled
          ? `Page(s) ${scannedPages.join(', ')} could not be OCR-processed (empty or exceeded ${String(MAX_OCR_PAGES)}-page OCR limit).`
          : `Scanned or image-only content detected on page(s) ${scannedPages.join(', ')}. Install English OCR in Engine manager to extract text.`,
      );
    }

    let ocrQuality: OcrQualityReport | null = null;
    if (ocrPages.length > 0) {
      const meanConf =
        Math.round(
          (ocrConfidences.reduce((a, b) => a + b, 0) / ocrConfidences.length) * 10,
        ) / 10;
      const lowQualityAbstain = meanConf < OCR_QUALITY_THRESHOLD;
      ocrQuality = {
        meanConfidence: meanConf,
        lowConfidenceCount: allLowRegions.length,
        lowConfidenceRegions: allLowRegions,
        ocrPages,
        lowQualityAbstain,
        ...(lowQualityAbstain
          ? {
              abstainReason: `Mean OCR recognition confidence (${String(meanConf)}%) is below the ${String(OCR_QUALITY_THRESHOLD)}% reliability threshold; abstaining from AI classification.`,
            }
          : {}),
      };
      if (lowQualityAbstain && ocrQuality.abstainReason) {
        warnings.push(ocrQuality.abstainReason);
      }
    }

    const recoveredPages = numPages - scannedPages.length;
    const coverage = numPages > 0 ? Math.round((recoveredPages / numPages) * 1000) / 1000 : 0;

    if (!fullText.trim()) {
      post({
        type: 'result',
        requestId,
        status: 'empty',
        format: 'pdf',
        text: '',
        pageCount: numPages,
        pages,
        paragraphs: [],
        warnings: [
          'PDF contains no extractable text (empty or scanned document).',
          ...warnings,
        ],
        unsupportedContent,
        extractionCoverage: coverage,
        ocrQuality,
      });
      return;
    }

    post({
      type: 'result',
      requestId,
      status: 'ready',
      format: 'pdf',
      text: fullText,
      pageCount: numPages,
      pages,
      paragraphs: allParagraphs,
      warnings,
      unsupportedContent,
      extractionCoverage: coverage,
      ocrQuality,
    });
  } catch (err) {
    const errName = err instanceof Error ? err.name : '';
    const errMsg = err instanceof Error ? err.message : 'Failed to parse PDF document.';
    const isEncrypted =
      errName === 'PasswordException' || errMsg.toLowerCase().includes('password');

    post({
      type: 'result',
      requestId,
      status: isEncrypted ? 'encrypted' : 'error',
      format: 'pdf',
      text: '',
      pageCount: null,
      pages: [],
      paragraphs: [],
      warnings: [],
      unsupportedContent: isEncrypted ? ['encrypted-pdf'] : [],
      extractionCoverage: null,
      errorMessage: isEncrypted
        ? 'PDF is password-protected or encrypted and cannot be extracted.'
        : `Could not extract PDF: ${errMsg}`,
    });
  } finally {
    if (pdfDoc) {
      await pdfDoc.cleanup();
    }
    if (loadingTask) {
      await loadingTask.destroy();
    }
  }
}

async function extractDocx(requestId: number, buffer: ArrayBuffer): Promise<void> {
  post({
    type: 'progress',
    requestId,
    progress: { stage: 'validating', ratio: 0.2, message: 'Inspecting DOCX archive limits…' },
  });

  try {
    inspectDocxZipArchive(buffer);
  } catch (err) {
    post({
      type: 'result',
      requestId,
      status: 'error',
      format: 'docx',
      text: '',
      pageCount: null,
      pages: [],
      paragraphs: [],
      warnings: [],
      unsupportedContent: [],
      extractionCoverage: null,
      errorMessage: err instanceof Error ? err.message : 'Invalid DOCX archive.',
    });
    return;
  }

  if (isCancelled(requestId)) {
    return;
  }

  post({
    type: 'progress',
    requestId,
    progress: { stage: 'extracting', ratio: 0.6, message: 'Extracting DOCX structure…' },
  });

  try {
    const res = await mammoth.convertToHtml({ arrayBuffer: buffer });

    if (isCancelled(requestId)) {
      return;
    }

    const parsed = parseMammothHtml(res.value);
    const warnings: string[] = [];
    const unsupportedContent: string[] = [];

    if (res.value.includes('<img')) {
      unsupportedContent.push('embedded-images');
      warnings.push('Embedded images in DOCX were skipped.');
    }
    for (const msg of res.messages) {
      if (msg.type === 'warning') {
        warnings.push(msg.message);
      }
    }

    if (!parsed.text.trim()) {
      post({
        type: 'result',
        requestId,
        status: 'empty',
        format: 'docx',
        text: '',
        pageCount: null,
        pages: [],
        paragraphs: [],
        warnings: ['DOCX document contains no extractable text.'],
        unsupportedContent,
        extractionCoverage: 0,
      });
      return;
    }

    post({
      type: 'result',
      requestId,
      status: 'ready',
      format: 'docx',
      text: parsed.text,
      pageCount: null,
      pages: [],
      paragraphs: parsed.paragraphs,
      warnings,
      unsupportedContent,
      extractionCoverage: 1,
    });
  } catch (err) {
    post({
      type: 'result',
      requestId,
      status: 'error',
      format: 'docx',
      text: '',
      pageCount: null,
      pages: [],
      paragraphs: [],
      warnings: [],
      unsupportedContent: [],
      extractionCoverage: null,
      errorMessage: err instanceof Error ? err.message : 'Could not extract DOCX document.',
    });
  }
}

function extractRtf(requestId: number, buffer: ArrayBuffer): void {
  post({
    type: 'progress',
    requestId,
    progress: { stage: 'extracting', ratio: 0.5, message: 'Extracting RTF document locally…' },
  });

  try {
    const rawText = new TextDecoder('latin1').decode(buffer);
    const parsed = extractRtfText(rawText);

    if (!parsed.text.trim()) {
      post({
        type: 'result',
        requestId,
        status: 'empty',
        format: 'rtf',
        text: '',
        pageCount: null,
        pages: [],
        paragraphs: [],
        warnings: ['RTF document contains no extractable text.'],
        unsupportedContent: parsed.unsupportedContent,
        extractionCoverage: 0,
      });
      return;
    }

    post({
      type: 'result',
      requestId,
      status: 'ready',
      format: 'rtf',
      text: parsed.text,
      pageCount: null,
      pages: [],
      paragraphs: parsed.paragraphs,
      warnings: parsed.warnings,
      unsupportedContent: parsed.unsupportedContent,
      extractionCoverage: 1,
    });
  } catch (err) {
    post({
      type: 'result',
      requestId,
      status: 'error',
      format: 'rtf',
      text: '',
      pageCount: null,
      pages: [],
      paragraphs: [],
      warnings: [],
      unsupportedContent: [],
      extractionCoverage: null,
      errorMessage: err instanceof Error ? err.message : 'Could not extract RTF document.',
    });
  }
}

async function extractImageOcr(
  requestId: number,
  expectedFormat: 'png' | 'jpeg' | 'webp',
  buffer: ArrayBuffer,
  ocrEnabled: boolean,
  preProcessed?: boolean,
): Promise<void> {
  const bytes = new Uint8Array(buffer);
  const detected = detectImageSignature(bytes);
  if (!detected) {
    post({
      type: 'result',
      requestId,
      status: 'error',
      format: expectedFormat,
      text: '',
      pageCount: null,
      pages: [],
      paragraphs: [],
      warnings: [],
      unsupportedContent: [],
      extractionCoverage: null,
      errorMessage: 'File signature does not match a valid PNG, JPEG, or WebP image.',
    });
    return;
  }

  if (!ocrEnabled) {
    post({
      type: 'result',
      requestId,
      status: 'error',
      format: detected,
      text: '',
      pageCount: null,
      pages: [],
      paragraphs: [],
      warnings: [],
      unsupportedContent: ['ocr-consent-required'],
      extractionCoverage: 0,
      errorMessage:
        'English OCR data (10.42 MiB) is not installed. Install OCR in Engine manager to extract text from images.',
    });
    return;
  }

  post({
    type: 'progress',
    requestId,
    progress: { stage: 'validating', ratio: 0.1, message: 'Preprocessing image for OCR…' },
  });

  try {
    const mime =
      detected === 'png' ? 'image/png' : detected === 'jpeg' ? 'image/jpeg' : 'image/webp';
    const pngBlob = preProcessed
      ? new Blob([bytes], { type: 'image/png' })
      : (await preprocessImageBlobForOcr(new Blob([bytes], { type: mime }))).pngBlob;

    if (isCancelled(requestId)) {
      return;
    }

    const ocrWorker = await getOrCreateOcrWorker(requestId);
    const ocrResult = await ocrWorker.recognize(pngBlob);

    if (isCancelled(requestId)) {
      return;
    }

    const metrics = collectOcrMetrics(ocrResult.data, 1);
    const lowQualityAbstain =
      metrics.confidence < OCR_QUALITY_THRESHOLD || metrics.text.trim().length === 0;
    const warnings: string[] = [];

    if (lowQualityAbstain && metrics.text.trim().length > 0) {
      warnings.push(
        `OCR recognition confidence (${String(metrics.confidence)}%) is below ${String(OCR_QUALITY_THRESHOLD)}%; abstaining from AI classification.`,
      );
    }

    const ocrQuality: OcrQualityReport = {
      meanConfidence: metrics.confidence,
      lowConfidenceCount: metrics.lowRegions.length,
      lowConfidenceRegions: metrics.lowRegions,
      ocrPages: [1],
      lowQualityAbstain,
      ...(lowQualityAbstain
        ? {
            abstainReason: `OCR recognition confidence (${String(metrics.confidence)}%) is insufficient for reliable AI classification.`,
          }
        : {}),
    };

    if (!metrics.text.trim()) {
      post({
        type: 'result',
        requestId,
        status: 'empty',
        format: detected,
        text: '',
        pageCount: 1,
        pages: [],
        paragraphs: [],
        warnings: ['No readable text recognized in image.'],
        unsupportedContent: [],
        extractionCoverage: 0,
        ocrQuality,
      });
      return;
    }

    const lines = metrics.text
      .split(/\n{2,}/)
      .map((l) => l.replace(/\s+/g, ' ').trim())
      .filter(Boolean);
    const paragraphs: ParagraphMapping[] = [];
    let offset = 0;
    for (const line of lines) {
      if (paragraphs.length > 0) {
        offset += 2;
      }
      const startOffset = offset;
      const endOffset = startOffset + line.length;
      paragraphs.push({
        id: `p-${String(paragraphs.length + 1)}`,
        kind: 'paragraph',
        pageNumber: 1,
        startOffset,
        endOffset,
        text: line,
      });
      offset = endOffset;
    }

    post({
      type: 'result',
      requestId,
      status: 'ready',
      format: detected,
      text: lines.join('\n\n'),
      pageCount: 1,
      pages: [
        {
          pageNumber: 1,
          startOffset: 0,
          endOffset: lines.join('\n\n').length,
          charCount: lines.join('\n\n').length,
          wordCount: lines.join('\n\n').split(/\s+/u).length,
          isScannedOrEmpty: false,
          ocrApplied: true,
          ocrConfidence: metrics.confidence,
        },
      ],
      paragraphs,
      warnings,
      unsupportedContent: [],
      extractionCoverage: 1,
      ocrQuality,
    });
  } catch (err) {
    post({
      type: 'result',
      requestId,
      status: 'error',
      format: detected,
      text: '',
      pageCount: null,
      pages: [],
      paragraphs: [],
      warnings: [],
      unsupportedContent: [],
      extractionCoverage: null,
      errorMessage:
        err instanceof Error
          ? err.message
          : typeof err === 'string'
            ? err
            : 'OCR processing failed.',
    });
  }
}

self.onmessage = (event: MessageEvent<ExtractionWorkerRequest>) => {
  const req = event.data;
  if (req.type === 'cancel') {
    cancelledIds.add(req.requestId);
    return;
  }
  if (req.type === 'dispose_ocr') {
    void (async () => {
      if (sharedOcrWorker) {
        await sharedOcrWorker.terminate();
        sharedOcrWorker = null;
      }
    })();
    return;
  }
  if (req.format === 'pdf') {
    void extractPdf(req.requestId, req.buffer, req.ocrEnabled, req.preRenderedPages);
    return;
  }
  if (req.format === 'docx') {
    void extractDocx(req.requestId, req.buffer);
    return;
  }
  if (req.format === 'rtf') {
    extractRtf(req.requestId, req.buffer);
    return;
  }
  void extractImageOcr(req.requestId, req.format, req.buffer, req.ocrEnabled, req.preProcessed);
};
