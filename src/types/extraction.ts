export type SupportedLocalExtension = 'txt' | 'md' | 'pdf' | 'docx' | 'rtf' | 'png' | 'jpg' | 'jpeg' | 'webp';

export type PlannedExtension = string;

export type DocumentExtension = SupportedLocalExtension | (string & {});

export type ExtractionFormat =
  | 'txt'
  | 'md'
  | 'pdf'
  | 'docx'
  | 'rtf'
  | 'png'
  | 'jpeg'
  | 'webp'
  | 'unsupported';

export type ExtractionStatus =
  | 'idle'
  | 'reading'
  | 'ready'
  | 'unsupported'
  | 'too-large'
  | 'text-limit-exceeded'
  | 'encrypted'
  | 'empty'
  | 'cancelled'
  | 'error';

export type ParagraphKind = 'heading' | 'paragraph' | 'list-item' | 'table-row';

export interface OcrBoundingBox {
  readonly x0: number;
  readonly y0: number;
  readonly x1: number;
  readonly y1: number;
}

export interface OcrLowConfidenceRegion {
  readonly text: string;
  readonly confidence: number;
  readonly pageNumber?: number;
  readonly bbox?: OcrBoundingBox;
}

export interface OcrQualityReport {
  readonly meanConfidence: number;
  readonly lowConfidenceCount: number;
  readonly lowConfidenceRegions: readonly OcrLowConfidenceRegion[];
  readonly ocrPages: readonly number[];
  readonly lowQualityAbstain: boolean;
  readonly abstainReason?: string;
}

export interface PageMapping {
  readonly pageNumber: number;
  readonly startOffset: number;
  readonly endOffset: number;
  readonly charCount: number;
  readonly wordCount: number;
  readonly isScannedOrEmpty: boolean;
  readonly ocrApplied?: boolean;
  readonly ocrConfidence?: number;
}

export interface ParagraphMapping {
  readonly id: string;
  readonly kind: ParagraphKind;
  readonly pageNumber?: number;
  readonly startOffset: number;
  readonly endOffset: number;
  readonly text: string;
  readonly bbox?: OcrBoundingBox;
}

export interface ExtractionProgressEvent {
  readonly stage: 'validating' | 'extracting' | 'ocr';
  readonly currentPage?: number;
  readonly totalPages?: number;
  readonly ratio: number | null;
  readonly message: string;
}

export interface ExtractionResult {
  status: ExtractionStatus;
  format?: ExtractionFormat;
  fileName: string;
  fileSizeBytes: number;
  extension: string;
  text: string;
  previewText: string;
  infoMessage: string;
  pageCount?: number | null;
  pages?: readonly PageMapping[];
  paragraphs?: readonly ParagraphMapping[];
  wordCount?: number;
  characterCount?: number;
  warnings?: readonly string[];
  unsupportedContent?: readonly string[];
  extractionCoverage?: number | null;
  ocrQuality?: OcrQualityReport | null;
}

export interface ExtractionOptions {
  readonly signal?: AbortSignal;
  readonly onProgress?: (progress: ExtractionProgressEvent) => void;
  readonly ocrEnabled?: boolean;
}

export interface DocumentExtractor {
  readonly id: string;
  readonly supportedExtensions: readonly string[];
  extract(file: File, options?: ExtractionOptions): Promise<string>;
}
