import type { DocumentExtractor, ExtractionResult } from '../types/extraction';
import type { TextMetrics } from '../types/workspace';

export const MAX_FILE_SIZE_BYTES = 5 * 1024 * 1024;
export const MAX_CHARACTERS = 500_000;
export const PREVIEW_CHARACTERS = 3000;

export const ACCEPTED_FILE_EXTENSIONS = '.txt,.md,.pdf,.docx,.rtf,.png,.jpg,.jpeg';

const LOCAL_TEXT_EXTENSIONS = new Set(['txt', 'md']);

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
      fileName: file.name,
      fileSizeBytes: file.size,
      extension,
      text: '',
      previewText: '',
      infoMessage: `${baseInfo} — File exceeds the 5 MiB prototype limit.`,
    };
  }

  const extractor = findExtractorForExtension(extension);
  if (!extractor || !LOCAL_TEXT_EXTENSIONS.has(extension)) {
    return {
      status: 'unsupported',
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
        fileName: file.name,
        fileSizeBytes: file.size,
        extension,
        text: '',
        previewText: '',
        infoMessage: `${baseInfo} — Text exceeds the 500,000-character limit.`,
      };
    }

    return {
      status: 'ready',
      fileName: file.name,
      fileSizeBytes: file.size,
      extension,
      text: value,
      previewText: value.slice(0, PREVIEW_CHARACTERS),
      infoMessage: `${baseInfo} — Loaded locally. Inference unavailable.`,
    };
  } catch {
    return {
      status: 'error',
      fileName: file.name,
      fileSizeBytes: file.size,
      extension,
      text: '',
      previewText: '',
      infoMessage: `${baseInfo} — Could not read file.`,
    };
  }
}
