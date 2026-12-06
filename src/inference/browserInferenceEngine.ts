import {
  InferenceError,
  type BrowserExecutionProvider,
  type CalibrationConfig,
  type DetectionReport,
  type InferenceEngine,
  type InferenceRequest,
  type ModelIntegritySpec,
  type ModelLoadOptions,
  type RuntimeCapabilities,
} from '../types/inference';
import type { WorkerRequest, WorkerResponse } from '../workers/inferenceWorker';
import { aggregateDocumentWindows } from './longDocumentAggregator';
import {
  LOCAL_MODEL_BASE_URL,
  PRIMARY_CALIBRATION_CONFIG,
  PRIMARY_MODEL_MAX_TOKENS,
  PRIMARY_MODEL_REVISION,
  PRIMARY_MODEL_SPEC,
} from './modelManifest';
import { detectRuntimeCapabilities } from './runtimeCapabilities';
import {
  softmaxPair,
  validateAndAssessInput,
} from './textPreprocessor';

export interface ModelLoadResult {
  readonly activeProvider: BrowserExecutionProvider;
  readonly initTimeMs: number;
  readonly fromCache: boolean;
  readonly recoveredFromCorruptCache: boolean;
  readonly fallbackReason?: string;
}

export interface ExtendedDetectionReport extends DetectionReport {
  readonly warnings: readonly string[];
  readonly inferenceTimeMs: number;
  readonly activeProvider: BrowserExecutionProvider;
}

export class BrowserInferenceEngine implements InferenceEngine {
  readonly id = 'fakespot-roberta-int8-browser';
  private worker: Worker | null = null;
  private nextRequestId = 1;
  private loaded = false;
  private activeProvider: BrowserExecutionProvider = 'wasm';
  private readonly spec: ModelIntegritySpec;
  private readonly calibration: CalibrationConfig;
  private readonly baseUrl: string;

  constructor(
    spec: ModelIntegritySpec = PRIMARY_MODEL_SPEC,
    calibration: CalibrationConfig = PRIMARY_CALIBRATION_CONFIG,
    baseUrl: string = LOCAL_MODEL_BASE_URL,
  ) {
    this.spec = spec;
    this.calibration = calibration;
    this.baseUrl = baseUrl;
  }

  get isConnected(): boolean {
    return this.loaded;
  }

  get currentProvider(): BrowserExecutionProvider {
    return this.activeProvider;
  }

  getCapabilities(): RuntimeCapabilities {
    return detectRuntimeCapabilities();
  }

  private ensureWorker(): Worker {
    if (!this.worker) {
      this.worker = new Worker(new URL('../workers/inferenceWorker.ts', import.meta.url), {
        type: 'module',
      });
    }
    return this.worker;
  }

  loadModel(options: ModelLoadOptions): Promise<ModelLoadResult> {
    if (options.signal?.aborted) {
      return Promise.reject(new InferenceError('ABORTED', 'Model load aborted before start.'));
    }

    const worker = this.ensureWorker();
    const requestId = this.nextRequestId++;

    return new Promise<ModelLoadResult>((resolve, reject) => {
      const cleanup = () => {
        worker.removeEventListener('message', onMessage);
        worker.removeEventListener('error', onWorkerError);
        worker.removeEventListener('messageerror', onWorkerError);
        options.signal?.removeEventListener('abort', onAbort);
      };

      const onWorkerError = () => {
        cleanup();
        reject(
          new InferenceError(
            'MODEL_LOAD_FAILED',
            'Inference worker encountered an unexpected error while loading the model.',
          ),
        );
      };

      const onAbort = () => {
        const cancelMsg: WorkerRequest = { type: 'cancel', requestId };
        worker.postMessage(cancelMsg);
        cleanup();
        reject(new InferenceError('ABORTED', 'Model download cancelled by user.'));
      };

      const onMessage = (event: MessageEvent<WorkerResponse>) => {
        const msg = event.data;
        if (msg.requestId !== requestId) {
          return;
        }
        if (msg.type === 'progress') {
          options.onProgress?.(msg.progress);
          return;
        }
        if (msg.type === 'loaded') {
          this.loaded = true;
          this.activeProvider = msg.activeProvider;
          cleanup();
          resolve({
            activeProvider: msg.activeProvider,
            initTimeMs: msg.initTimeMs,
            fromCache: msg.fromCache,
            recoveredFromCorruptCache: msg.recoveredFromCorruptCache,
            ...(msg.fallbackReason ? { fallbackReason: msg.fallbackReason } : {}),
          });
          return;
        }
        if (msg.type === 'error') {
          cleanup();
          reject(new InferenceError(msg.code, msg.message));
        }
      };

      worker.addEventListener('message', onMessage);
      worker.addEventListener('error', onWorkerError);
      worker.addEventListener('messageerror', onWorkerError);
      options.signal?.addEventListener('abort', onAbort, { once: true });

      const loadMsg: WorkerRequest = {
        type: 'load',
        requestId,
        spec: this.spec,
        baseUrl: this.baseUrl,
        executionProvider: options.executionProvider,
        verifyIntegrity: options.verifyIntegrity ?? true,
      };
      worker.postMessage(loadMsg);
    });
  }

  async analyse(request: InferenceRequest): Promise<ExtendedDetectionReport> {
    if (!this.loaded || !this.worker) {
      throw new InferenceError(
        'NOT_CONNECTED',
        'Detection model is not loaded. Load it from Engine manager first.',
      );
    }
    if (request.signal?.aborted) {
      throw new InferenceError('ABORTED', 'Analysis cancelled.');
    }

    const safeguards = validateAndAssessInput(request.text);
    const worker = this.worker;
    const requestId = this.nextRequestId++;

    const raw = await new Promise<Extract<WorkerResponse, { type: 'result' }>>((resolve, reject) => {
      const timeoutHandle = setTimeout(() => {
        const cancelMsg: WorkerRequest = { type: 'cancel', requestId };
        worker.postMessage(cancelMsg);
        cleanup();
        reject(new InferenceError('INFERENCE_FAILED', 'Document analysis timed out.'));
      }, 120_000);

      const cleanup = () => {
        clearTimeout(timeoutHandle);
        worker.removeEventListener('message', onMessage);
        worker.removeEventListener('error', onWorkerError);
        worker.removeEventListener('messageerror', onWorkerError);
        request.signal?.removeEventListener('abort', onAbort);
      };

      const onWorkerError = () => {
        cleanup();
        reject(
          new InferenceError(
            'INFERENCE_FAILED',
            'Inference worker encountered an unexpected error during analysis.',
          ),
        );
      };

      const onAbort = () => {
        const cancelMsg: WorkerRequest = { type: 'cancel', requestId };
        worker.postMessage(cancelMsg);
        cleanup();
        reject(new InferenceError('ABORTED', 'Analysis cancelled.'));
      };

      const onMessage = (event: MessageEvent<WorkerResponse>) => {
        const msg = event.data;
        if (msg.requestId !== requestId) {
          return;
        }
        if (msg.type === 'infer_progress') {
          request.onProgress?.(msg.progress);
          return;
        }
        if (msg.type === 'result') {
          cleanup();
          resolve(msg);
          return;
        }
        if (msg.type === 'error') {
          cleanup();
          reject(new InferenceError(msg.code, msg.message));
        }
      };

      worker.addEventListener('message', onMessage);
      worker.addEventListener('error', onWorkerError);
      worker.addEventListener('messageerror', onWorkerError);
      request.signal?.addEventListener('abort', onAbort, { once: true });

      const inferMsg: WorkerRequest = {
        type: 'infer',
        requestId,
        cleanedText: safeguards.cleanedText,
        maxTokens: PRIMARY_MODEL_MAX_TOKENS,
      };
      worker.postMessage(inferMsg);
    });

    const agg = aggregateDocumentWindows({
      rawWindows: raw.rawWindows,
      totalTokens: raw.totalTokens,
      cleanedText: safeguards.cleanedText,
      originalText: request.text,
      calibration: this.calibration,
      safeguards,
      ...(request.extractionContext ? { extractionContext: request.extractionContext } : {}),
    });

    const [logitHuman, logitAi] = agg.aggregatedLogits;
    const probs = softmaxPair(logitHuman, logitAi);
    const calibratedAiProb = agg.calibratedAiProbability;
    const uncertainScore =
      agg.classification === 'Uncertain'
        ? 1
        : Math.round((1 - Math.abs(calibratedAiProb - 0.5) * 2) * 1000) / 1000;

    return {
      humanLikeScore: Math.round((1 - calibratedAiProb) * 10000) / 10000,
      aiLikeScore: Math.round(calibratedAiProb * 10000) / 10000,
      uncertainScore,
      passages: agg.passages,
      modelId: 'roberta',
      calibrated: true,
      generatedAtIso: new Date().toISOString(),
      classification: agg.classification,
      modelRevision: PRIMARY_MODEL_REVISION,
      calibrationMethod: this.calibration.method,
      windowCount: agg.passages.length,
      heterogeneous: agg.heterogeneous,
      aggregationMethod: 'cov_logit_platt',
      uncertainRegionCount: agg.uncertainRegionCount,
      extractionQualityDegraded: agg.extractionQualityDegraded,
      tokenCoverage: {
        totalTokens: agg.totalTokens,
        analyzedTokens: agg.analyzedUniqueTokens,
        maxModelTokens: PRIMARY_MODEL_MAX_TOKENS,
        truncated: agg.truncated,
        coverageRatio: agg.coverageRatio,
      },
      rawOutput: {
        logits: [logitHuman, logitAi],
        probabilities: probs,
        calibratedAiProbability: calibratedAiProb,
      },
      warnings: agg.warnings,
      inferenceTimeMs: raw.inferenceTimeMs,
      activeProvider: this.activeProvider,
    };
  }

  async dispose(): Promise<void> {
    if (!this.worker) {
      return;
    }
    const worker = this.worker;
    const requestId = this.nextRequestId++;
    await new Promise<void>((resolve) => {
      const onMessage = (event: MessageEvent<WorkerResponse>) => {
        if (event.data.requestId === requestId && event.data.type === 'disposed') {
          worker.removeEventListener('message', onMessage);
          resolve();
        }
      };
      worker.addEventListener('message', onMessage);
      const disposeMsg: WorkerRequest = { type: 'dispose', requestId };
      worker.postMessage(disposeMsg);
      setTimeout(() => {
        worker.removeEventListener('message', onMessage);
        resolve();
      }, 500);
    });
    worker.terminate();
    this.worker = null;
    this.loaded = false;
  }
}
