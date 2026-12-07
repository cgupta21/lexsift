import type { PageMapping, ParagraphMapping } from './extraction';

export type CandidateModelId = 'roberta' | 'modernbert' | 'calibration';

export type ModelStatus = 'NOT INSTALLED' | 'PLANNED' | 'READY' | 'ERROR';

export type BrowserExecutionProvider = 'webgpu' | 'wasm';

export type ClassificationLabel = 'AI-like' | 'Human-like' | 'Uncertain';

export type CalibrationMethod = 'uncalibrated' | 'temperature' | 'platt' | 'isotonic';

export type InferenceErrorCode =
  | 'NOT_CONNECTED'
  | 'INVALID_INPUT'
  | 'INPUT_TOO_SHORT'
  | 'MODEL_LOAD_FAILED'
  | 'INTEGRITY_MISMATCH'
  | 'RUNTIME_UNSUPPORTED'
  | 'ABORTED'
  | 'INFERENCE_FAILED';

export class InferenceError extends Error {
  readonly code: InferenceErrorCode;

  constructor(code: InferenceErrorCode, message: string, options?: ErrorOptions) {
    super(message, options);
    this.name = 'InferenceError';
    this.code = code;
  }
}

export interface ModelDescriptor {
  id: CandidateModelId;
  name: string;
  description: string;
  status: ModelStatus;
}

export interface RuntimeCapabilities {
  webGpuExposed: boolean;
  wasmExposed: boolean;
  summary: string;
}

export interface ModelIntegritySpec {
  readonly modelId: string;
  readonly revision: string;
  readonly artifactName: string;
  readonly sha256: string;
  readonly expectedBytes: number;
}

export interface DownloadProgressEvent {
  readonly file: string;
  readonly loadedBytes: number;
  readonly totalBytes: number | null;
  readonly ratio: number | null;
  readonly bytesPerSecond?: number | null;
  readonly estimatedRemainingSeconds?: number | null;
}

export type DownloadProgressCallback = (event: DownloadProgressEvent) => void;

export interface ModelLoadOptions {
  readonly executionProvider: BrowserExecutionProvider;
  readonly signal?: AbortSignal;
  readonly onProgress?: DownloadProgressCallback;
  readonly verifyIntegrity?: boolean;
}

export interface CalibrationConfig {
  readonly method: CalibrationMethod;
  readonly temperature?: number;
  readonly plattCoef?: number;
  readonly plattIntercept?: number;
  readonly thrAiLike: number;
  readonly thrHumanLike: number;
  readonly minRecommendedWords: number;
}

export interface TokenCoverageInfo {
  readonly totalTokens: number;
  readonly analyzedTokens: number;
  readonly maxModelTokens: number;
  readonly truncated: boolean;
  readonly coverageRatio: number;
}

export interface RawModelOutput {
  readonly logits: readonly [number, number];
  readonly probabilities: readonly [number, number];
  readonly calibratedAiProbability: number;
}

export interface ModelLoader {
  load(spec: ModelIntegritySpec, options: ModelLoadOptions): Promise<void>;
  verifyIntegrity(bytes: ArrayBuffer, expectedSha256: string): Promise<boolean>;
  dispose(): Promise<void>;
}

export interface InferenceProgressEvent {
  readonly processedWindows: number;
  readonly totalWindows: number;
  readonly totalTokens: number;
  readonly ratio: number;
  readonly message: string;
}

export interface ExtractionQualityContext {
  readonly extractionCoverage: number | null;
  readonly warnings: readonly string[];
  readonly unsupportedContent: readonly string[];
  readonly ocrMeanConfidence?: number | null;
  readonly lowQualityAbstain?: boolean;
  readonly paragraphs?: readonly ParagraphMapping[];
  readonly pages?: readonly PageMapping[];
}

export interface InferenceRequest {
  text: string;
  source: 'paste' | 'file';
  fileName?: string;
  signal?: AbortSignal;
  onProgress?: (event: InferenceProgressEvent) => void;
  extractionContext?: ExtractionQualityContext;
}

export interface PassageEvidence {
  windowIndex: number;
  tokenStart: number;
  tokenEnd: number;
  tokenCount: number;
  uniqueTokenWeight: number;
  startOffset: number;
  endOffset: number;
  text: string;
  aiProbability: number;
  classification: ClassificationLabel;
  uncertain: boolean;
  shortWindow: boolean;
  pageNumber?: number;
  paragraphIds?: readonly string[];
}

export interface DetectionReport {
  humanLikeScore: number | null;
  aiLikeScore: number | null;
  uncertainScore: number | null;
  passages: readonly PassageEvidence[];
  modelId: CandidateModelId;
  calibrated: boolean;
  generatedAtIso: string;
  classification?: ClassificationLabel;
  tokenCoverage?: TokenCoverageInfo;
  rawOutput?: RawModelOutput;
  modelRevision?: string;
  calibrationMethod?: CalibrationMethod;
  windowCount?: number;
  heterogeneous?: boolean;
  aggregationMethod?: string;
  uncertainRegionCount?: number;
  extractionQualityDegraded?: boolean;
}

export interface InferenceEngine {
  readonly id: string;
  readonly isConnected: boolean;
  getCapabilities(): RuntimeCapabilities;
  analyse(request: InferenceRequest): Promise<DetectionReport>;
}
