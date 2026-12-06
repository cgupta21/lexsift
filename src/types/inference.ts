export type CandidateModelId = 'roberta' | 'modernbert' | 'calibration';

export type ModelStatus = 'NOT INSTALLED' | 'PLANNED' | 'READY' | 'ERROR';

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

export interface InferenceRequest {
  text: string;
  source: 'paste' | 'file';
  fileName?: string;
}

export interface PassageEvidence {
  startOffset: number;
  endOffset: number;
  text: string;
  aiProbability: number;
  uncertain: boolean;
}

export interface DetectionReport {
  humanLikeScore: number | null;
  aiLikeScore: number | null;
  uncertainScore: number | null;
  passages: readonly PassageEvidence[];
  modelId: CandidateModelId;
  calibrated: boolean;
  generatedAtIso: string;
}

export interface InferenceEngine {
  readonly id: string;
  readonly isConnected: boolean;
  getCapabilities(): RuntimeCapabilities;
  analyse(request: InferenceRequest): Promise<DetectionReport>;
}
