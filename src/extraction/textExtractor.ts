import {
  detectImageSignature,
  normalizeGrayscaleContrast,
  preprocessImageBlobForOcr,
} from './imagePreprocessor';
import type {
  DocumentExtractor,
  ExtractionFormat,
  ExtractionOptions,
  ExtractionResult,
  ParagraphMapping,
} from '../types/extraction';
import type { TextMetrics } from '../types/workspace';
import type {
  ExtractionWorkerRequest,
  ExtractionWorkerResponse,
} from '../workers/extractionWorker';

export const MAX_FILE_SIZE_BYTES = 5 * 1024 * 1024;
export const MAX_RICH_DOC_FILE_SIZE_BYTES = 20 * 1024 * 1024;
export const MAX_CHARACTERS = 500_000;
export const PREVIEW_CHARACTERS = 3000;

export const ACCEPTED_FILE_EXTENSIONS = '.txt,.md,.pdf,.docx,.rtf,.png,.jpg,.jpeg,.webp';

const LOCAL_TEXT_EXTENSIONS = new Set(['txt', 'md']);
const WORKER_DOC_EXTENSIONS = new Set(['pdf', 'docx', 'rtf', 'png', 'jpg', 'jpeg', 'webp']);

export function countTextMetrics(value: string): TextMetrics {
  const trimmed = value.trim();
  const words = trimmed ? trimmed.split(/\s+/u).length : 0;
  return {
    words,
    characters: value.length,
  };
}

export function formatTextMetrics(metrics: TextMetrics): string {
  return `${metrics.words.toLocaleString()} words · ${metrics.characters.toLocaleString()} characters`;
}

export function getFileExtension(fileName: string): string {
  const parts = fileName.split('.');
  return parts.length > 1 ? (parts.pop() ?? '').toLowerCase() : '';
}

function readFileAsText(file: File): Promise<string> {
  if (typeof file.text === 'function') {
    return file.text();
  }
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => {
      resolve(typeof reader.result === 'string' ? reader.result : '');
    };
    reader.onerror = () => {
      reject(new Error('Could not read file'));
    };
    reader.readAsText(file);
  });
}

function readFileAsArrayBuffer(file: File): Promise<ArrayBuffer> {
  if (typeof file.arrayBuffer === 'function') {
    return file.arrayBuffer();
  }
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => {
      if (reader.result instanceof ArrayBuffer) {
        resolve(reader.result);
      } else {
        reject(new Error('Could not read binary file'));
      }
    };
    reader.onerror = () => {
      reject(new Error('Could not read binary file'));
    };
    reader.readAsArrayBuffer(file);
  });
}

export function buildPlainParagraphs(text: string): readonly ParagraphMapping[] {
  const paragraphs: ParagraphMapping[] = [];
  const regex = /[^\r\n]+(?:\r?\n[^\r\n]+)*/g;
  let match = regex.exec(text);
  while (match !== null) {
    const block = match[0].trim();
    if (block.length > 0) {
      paragraphs.push({
        id: `p-${String(paragraphs.length + 1)}`,
        kind: 'paragraph',
        startOffset: match.index,
        endOffset: match.index + match[0].length,
        text: block,
      });
    }
    match = regex.exec(text);
  }
  return paragraphs;
}

export const plainTextExtractor: DocumentExtractor = {
  id: 'local-plain-text',
  supportedExtensions: ['txt', 'md'],
  extract(file: File): Promise<string> {
    return readFileAsText(file);
  },
};

const EXTRACTORS: readonly DocumentExtractor[] = [plainTextExtractor];

export function findExtractorForExtension(extension: string): DocumentExtractor | undefined {
  return EXTRACTORS.find((extractor) => extractor.supportedExtensions.includes(extension));
}

export async function extractLocalDocument(file: File): Promise<ExtractionResult> {
  const extension = getFileExtension(file.name);
  const baseInfo = `${file.name} · ${(file.size / 1024).toFixed(1)} KB`;

  if (file.size > MAX_FILE_SIZE_BYTES) {
    return {
      status: 'too-large',
      format: LOCAL_TEXT_EXTENSIONS.has(extension) ? (extension as ExtractionFormat) : 'unsupported',
      fileName: file.name,
      fileSizeBytes: file.size,
      extension,
      text: '',
      previewText: '',
      infoMessage: `${baseInfo} — File exceeds the 5 MiB local extraction limit.`,
    };
  }

  const extractor = findExtractorForExtension(extension);
  if (!extractor || !LOCAL_TEXT_EXTENSIONS.has(extension)) {
    return {
      status: 'unsupported',
      format: 'unsupported',
      fileName: file.name,
      fileSizeBytes: file.size,
      extension,
      text: '',
      previewText: '',
      infoMessage: `${baseInfo} — Extraction is not implemented for this format yet.`,
    };
  }

  try {
    const value = await extractor.extract(file);
    if (value.length > MAX_CHARACTERS) {
      return {
        status: 'text-limit-exceeded',
        format: extension as ExtractionFormat,
        fileName: file.name,
        fileSizeBytes: file.size,
        extension,
        text: '',
        previewText: '',
        infoMessage: `${baseInfo} — Text exceeds the 500,000-character limit.`,
      };
    }

    const metrics = countTextMetrics(value);
    const paragraphs = buildPlainParagraphs(value);

    return {
      status: 'ready',
      format: extension as ExtractionFormat,
      fileName: file.name,
      fileSizeBytes: file.size,
      extension,
      text: value,
      previewText: value.slice(0, PREVIEW_CHARACTERS),
      infoMessage: `${baseInfo} — Loaded locally. Inference unavailable.`,
      pageCount: null,
      pages: [],
      paragraphs,
      wordCount: metrics.words,
      characterCount: metrics.characters,
      warnings: [],
      unsupportedContent: [],
      extractionCoverage: 1,
    };
  } catch {
    return {
      status: 'error',
      format: extension as ExtractionFormat,
      fileName: file.name,
      fileSizeBytes: file.size,
      extension,
      text: '',
      previewText: '',
      infoMessage: `${baseInfo} — Could not read file.`,
    };
  }
}

let sharedExtractionWorker: Worker | null = null;
let nextExtractionRequestId = 1;

function getExtractionWorker(): Worker {
  if (!sharedExtractionWorker) {
    sharedExtractionWorker = new Worker(
      new URL('../workers/extractionWorker.ts', import.meta.url),
      { type: 'module' },
    );
  }
  return sharedExtractionWorker;
}

export function disposeExtractionWorker(): void {
  if (sharedExtractionWorker) {
    sharedExtractionWorker.terminate();
    sharedExtractionWorker = null;
  }
}

export async function extractDocumentWithWorker(
  file: File,
  options?: ExtractionOptions,
): Promise<ExtractionResult> {
  const extension = getFileExtension(file.name);
  if (!WORKER_DOC_EXTENSIONS.has(extension)) {
    return extractLocalDocument(file);
  }

  const rawExt = extension === 'jpg' ? 'jpeg' : extension;
  const format = rawExt as 'pdf' | 'docx' | 'rtf' | 'png' | 'jpeg' | 'webp';
  const baseInfo = `${file.name} · ${(file.size / 1024).toFixed(1)} KB`;

  if (file.size > MAX_RICH_DOC_FILE_SIZE_BYTES) {
    return {
      status: 'too-large',
      format,
      fileName: file.name,
      fileSizeBytes: file.size,
      extension,
      text: '',
      previewText: '',
      infoMessage: `${baseInfo} — File exceeds the 20 MiB ${format.toUpperCase()} extraction limit.`,
    };
  }

  if (options?.signal?.aborted) {
    return {
      status: 'cancelled',
      format,
      fileName: file.name,
      fileSizeBytes: file.size,
      extension,
      text: '',
      previewText: '',
      infoMessage: `${baseInfo} — Extraction cancelled.`,
    };
  }

  let buffer = await readFileAsArrayBuffer(file);
  if (options?.signal?.aborted) {
    return {
      status: 'cancelled',
      format,
      fileName: file.name,
      fileSizeBytes: file.size,
      extension,
      text: '',
      previewText: '',
      infoMessage: `${baseInfo} — Extraction cancelled.`,
    };
  }

  // Preprocess single image on main thread when OCR is enabled so browsers without worker OffscreenCanvas (e.g. WebKit) work cleanly
  let preProcessed = false;
  if ((format === 'png' || format === 'jpeg' || format === 'webp') && (options?.ocrEnabled ?? false)) {
    if (detectImageSignature(new Uint8Array(buffer))) {
      try {
        const { pngBlob } = await preprocessImageBlobForOcr(file);
        buffer = await pngBlob.arrayBuffer();
        preProcessed = true;
      } catch (err) {
        return {
          status: 'error',
          format,
          fileName: file.name,
          fileSizeBytes: file.size,
          extension,
          text: '',
          previewText: '',
          infoMessage: `${baseInfo} — ${err instanceof Error ? err.message : 'Could not preprocess image for OCR.'}`,
        };
      }
    }
  }

  const originalPdfBytes = format === 'pdf' ? buffer.slice(0) : null;
  const worker = getExtractionWorker();
  const requestId = nextExtractionRequestId++;

  return new Promise<ExtractionResult>((resolve) => {
    const cleanup = () => {
      worker.removeEventListener('message', onMessage);
      worker.removeEventListener('error', onError);
      options?.signal?.removeEventListener('abort', onAbort);
    };

    const onAbort = () => {
      const cancelMsg: ExtractionWorkerRequest = { type: 'cancel', requestId };
      worker.postMessage(cancelMsg);
      cleanup();
      resolve({
        status: 'cancelled',
        format,
        fileName: file.name,
        fileSizeBytes: file.size,
        extension,
        text: '',
        previewText: '',
        infoMessage: `${baseInfo} — Extraction cancelled.`,
      });
    };

    const onError = (err: ErrorEvent) => {
      cleanup();
      resolve({
        status: 'error',
        format,
        fileName: file.name,
        fileSizeBytes: file.size,
        extension,
        text: '',
        previewText: '',
        infoMessage: `${baseInfo} — Worker error: ${err.message || 'Could not extract document.'}`,
      });
    };

    const onMessage = (event: MessageEvent<ExtractionWorkerResponse>) => {
      const msg = event.data;
      if (msg.requestId !== requestId) {
        return;
      }
      if (msg.type === 'progress') {
        options?.onProgress?.(msg.progress);
        return;
      }
      if (msg.type === 'needs_main_render' && originalPdfBytes) {
        void (async () => {
          try {
            const pdfjsLib = await import('pdfjs-dist');
            const pdfWorkerUrl = (await import('pdfjs-dist/build/pdf.worker.mjs?url')).default;
            pdfjsLib.GlobalWorkerOptions.workerSrc = pdfWorkerUrl;
            const loadingTask = pdfjsLib.getDocument({
              data: new Uint8Array(originalPdfBytes.slice(0)),
              disableFontFace: true,
              useSystemFonts: false,
              disableAutoFetch: true,
              disableStream: true,
              verbosity: 0,
            });
            const pdfDoc = await loadingTask.promise;
            const preRenderedPages: Array<{ pageNumber: number; buffer: ArrayBuffer }> = [];
            const transferables: ArrayBuffer[] = [];
            for (const pageNum of msg.pageNumbers) {
              const page = await pdfDoc.getPage(pageNum);
              const viewport = page.getViewport({ scale: 2.0 });
              const canvas = document.createElement('canvas');
              canvas.width = Math.max(1, Math.round(viewport.width));
              canvas.height = Math.max(1, Math.round(viewport.height));
              const ctx = canvas.getContext('2d');
              if (!ctx) {
                throw new Error('Could not create canvas 2D context for PDF rendering.');
              }
              ctx.fillStyle = '#ffffff';
              ctx.fillRect(0, 0, canvas.width, canvas.height);
              await page.render({ canvas, canvasContext: ctx, viewport }).promise;
              const imgData = ctx.getImageData(0, 0, canvas.width, canvas.height);
              normalizeGrayscaleContrast(imgData.data);
              ctx.putImageData(imgData, 0, 0);
              const blob = await new Promise<Blob>((res, rej) => {
                canvas.toBlob(
                  (b) => {
                    if (b) {
                      res(b);
                    } else {
                      rej(new Error('Canvas toBlob failed.'));
                    }
                  },
                  'image/png',
                );
              });
              const pageBuf = await blob.arrayBuffer();
              preRenderedPages.push({ pageNumber: pageNum, buffer: pageBuf });
              transferables.push(pageBuf);
              page.cleanup();
            }
            await loadingTask.destroy();
            const pdfCopy = originalPdfBytes.slice(0);
            transferables.push(pdfCopy);
            worker.postMessage(
              {
                type: 'extract',
                requestId,
                format: 'pdf',
                fileName: file.name,
                buffer: pdfCopy,
                ocrEnabled: true,
                preRenderedPages,
              } satisfies ExtractionWorkerRequest,
              transferables,
            );
          } catch (err) {
            cleanup();
            resolve({
              status: 'error',
              format,
              fileName: file.name,
              fileSizeBytes: file.size,
              extension,
              text: '',
              previewText: '',
              infoMessage: `${baseInfo} — ${err instanceof Error ? err.message : 'PDF OCR rendering failed.'}`,
            });
          }
        })();
        return;
      }
      if (msg.type !== 'result') {
        return;
      }

      cleanup();
      const metrics = countTextMetrics(msg.text);
      const isSuccess = msg.status === 'ready';
      const detailParts: string[] = [];
      if (msg.pageCount !== null) {
        detailParts.push(`${String(msg.pageCount)} page${msg.pageCount === 1 ? '' : 's'}`);
      }
      if (msg.paragraphs.length > 0) {
        detailParts.push(`${String(msg.paragraphs.length)} paragraphs`);
      }
      if (msg.extractionCoverage !== null && msg.extractionCoverage < 1) {
        detailParts.push(`${String(Math.round(msg.extractionCoverage * 100))}% page coverage`);
      }
      if (msg.ocrQuality) {
        detailParts.push(`OCR ${String(msg.ocrQuality.meanConfidence)}% confidence`);
      }

      const suffix =
        msg.errorMessage ??
        (isSuccess
          ? `Extracted locally${detailParts.length > 0 ? ` (${detailParts.join(', ')})` : ''}.`
          : msg.warnings[0] ?? 'No extractable text found.');

      resolve({
        status: msg.status,
        format: msg.format,
        fileName: file.name,
        fileSizeBytes: file.size,
        extension,
        text: msg.text,
        previewText: msg.text.slice(0, PREVIEW_CHARACTERS),
        infoMessage: `${baseInfo} — ${suffix}`,
        pageCount: msg.pageCount,
        pages: msg.pages,
        paragraphs: msg.paragraphs,
        wordCount: metrics.words,
        characterCount: metrics.characters,
        warnings: msg.warnings,
        unsupportedContent: msg.unsupportedContent,
        extractionCoverage: msg.extractionCoverage,
        ocrQuality: msg.ocrQuality ?? null,
      });
    };

    worker.addEventListener('message', onMessage);
    worker.addEventListener('error', onError);
    options?.signal?.addEventListener('abort', onAbort, { once: true });

    const req: ExtractionWorkerRequest = {
      type: 'extract',
      requestId,
      format,
      fileName: file.name,
      buffer,
      ocrEnabled: options?.ocrEnabled ?? false,
      preProcessed,
    };
    worker.postMessage(req, [buffer]);
  });
}
