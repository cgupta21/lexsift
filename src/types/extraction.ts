export type SupportedLocalExtension = 'txt' | 'md';

export type PlannedExtension = 'pdf' | 'docx' | 'rtf' | 'png' | 'jpg' | 'jpeg';

export type DocumentExtension = SupportedLocalExtension | PlannedExtension | (string & {});

export type ExtractionStatus =
  | 'idle'
  | 'reading'
  | 'ready'
  | 'unsupported'
  | 'too-large'
  | 'text-limit-exceeded'
  | 'error';

export interface ExtractionResult {
  status: ExtractionStatus;
  fileName: string;
  fileSizeBytes: number;
  extension: string;
  text: string;
  previewText: string;
  infoMessage: string;
}

export interface DocumentExtractor {
  readonly id: string;
  readonly supportedExtensions: readonly string[];
  extract(file: File): Promise<string>;
}
