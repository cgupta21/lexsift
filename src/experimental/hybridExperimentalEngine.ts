/**
 * Isolated Phase 13E.1 Experimental Hybrid Browser Engine.
 * Uses hybridExperimentalWorker.ts + production Cache Storage + SHA-256 verification.
 * NOT wired into the live v1.0.0-beta.5 default engine.
 */
import {
  InferenceError,
  type BrowserExecutionProvider,
  type CalibrationConfig,
  type InferenceProgressEvent,
  type ModelIntegritySpec,
  type ModelLoadOptions,
} from '../types/inference';
import type { ModelLoadResult } from '../inference/browserInferenceEngine';
import type {
  ExperimentalWorkerRequest,
  ExperimentalWorkerResponse,
} from './hybridExperimentalWorker';
import type { HybridInferenceResult } from './hybridInferenceHarness';

export const T2_SEED2_EXPERIMENTAL_SPEC: ModelIntegritySpec = {
  modelId: 'lexsift-t2-seed2-int8-experimental',
  revision: 'phase13d-t2_seed2',
  artifactName: 'model_int8.onnx',
  sha256: '89d65df4c6707ebead24da3f92e994af25b77fcdf3ad2153a192d7d261d0bb6c',
  expectedBytes: 125487506,
};

export const T2_SEED2_EXPERIMENTAL_CALIBRATION: CalibrationConfig = {
  method: 'platt',
  plattCoef: 0.558691,
  plattIntercept: -0.941237,
  thrHumanLike: 0.5,
  thrAiLike: 0.97,
  minRecommendedWords: 50,
};

export const T2_SEED2_PASSAGE_CALIBRATION: CalibrationConfig = {
  method: 'platt',
  plattCoef: 0.558691,
  plattIntercept: -0.941237,
  thrHumanLike: 0.5,
  thrAiLike: 0.95,
  minRecommendedWords: 50,
};

export interface ExperimentalWorkerInferenceOutput {
  readonly hybridResult: HybridInferenceResult;
  readonly inferenceTimeMs: number;
  readonly activeProvider: BrowserExecutionProvider;
}

export class HybridExperimentalEngine {
  readonly id = 'lexsift-t2-seed2-int8-hybrid-experimental';
  private worker: Worker | null = null;
  private nextRequestId = 1;
  private loaded = false;
  private activeProvider: BrowserExecutionProvider = 'wasm';
  private readonly spec: ModelIntegritySpec;
  private readonly calibration: CalibrationConfig;
  private readonly passageCalibration: CalibrationConfig;
  private readonly baseUrl: string;

  constructor(
    spec: ModelIntegritySpec = T2_SEED2_EXPERIMENTAL_SPEC,
    calibration: CalibrationConfig = T2_SEED2_EXPERIMENTAL_CALIBRATION,
    baseUrl = '/local-models',
    passageCalibration: CalibrationConfig = T2_SEED2_PASSAGE_CALIBRATION,
  ) {
    this.spec = spec;
    this.calibration = calibration;
    this.passageCalibration = passageCalibration;
    this.baseUrl = baseUrl;
  }

  get isConnected(): boolean {
    return this.loaded;
  }

  private ensureWorker(): Worker {
    if (!this.worker) {
      this.worker = new Worker(new URL('./hybridExperimentalWorker.ts', import.meta.url), {
        type: 'module',
      });
    }
    return this.worker;
  }

  loadModel(options: ModelLoadOptions = { executionProvider: 'wasm', verifyIntegrity: true }): Promise<ModelLoadResult> {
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
        reject(new InferenceError('MODEL_LOAD_FAILED', 'Experimental worker error during load.'));
      };

      const onAbort = () => {
        const cancelMsg: ExperimentalWorkerRequest = { type: 'cancel', requestId };
        worker.postMessage(cancelMsg);
        cleanup();
        reject(new InferenceError('ABORTED', 'Model download cancelled by user.'));
      };

      const onMessage = (event: MessageEvent<ExperimentalWorkerResponse>) => {
        const msg = event.data;
        if (msg.requestId !== requestId) return;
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

      const loadMsg: ExperimentalWorkerRequest = {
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

  analyse(
    rawText: string,
    options?: {
      signal?: AbortSignal;
      onProgress?: (progress: InferenceProgressEvent) => void;
    },
  ): Promise<ExperimentalWorkerInferenceOutput> {
    if (!this.loaded || !this.worker) {
      return Promise.reject(new InferenceError('NOT_CONNECTED', 'Experimental model is not loaded.'));
    }
    if (options?.signal?.aborted) {
      return Promise.reject(new InferenceError('ABORTED', 'Analysis cancelled.'));
    }

    const worker = this.worker;
    const requestId = this.nextRequestId++;

    return new Promise<ExperimentalWorkerInferenceOutput>((resolve, reject) => {
      const timeoutHandle = setTimeout(() => {
        worker.postMessage({ type: 'cancel', requestId } satisfies ExperimentalWorkerRequest);
        cleanup();
        reject(new InferenceError('INFERENCE_FAILED', 'Experimental analysis timed out.'));
      }, 120_000);

      const cleanup = () => {
        clearTimeout(timeoutHandle);
        worker.removeEventListener('message', onMessage);
        worker.removeEventListener('error', onWorkerError);
        worker.removeEventListener('messageerror', onWorkerError);
        options?.signal?.removeEventListener('abort', onAbort);
      };

      const onWorkerError = () => {
        cleanup();
        reject(new InferenceError('INFERENCE_FAILED', 'Experimental worker error during inference.'));
      };

      const onAbort = () => {
        worker.postMessage({ type: 'cancel', requestId } satisfies ExperimentalWorkerRequest);
        cleanup();
        reject(new InferenceError('ABORTED', 'Analysis cancelled.'));
      };

      const onMessage = (event: MessageEvent<ExperimentalWorkerResponse>) => {
        const msg = event.data;
        if (msg.requestId !== requestId) return;
        if (msg.type === 'infer_progress') {
          options?.onProgress?.(msg.progress);
          return;
        }
        if (msg.type === 'result') {
          cleanup();
          resolve({
            hybridResult: msg.hybridResult,
            inferenceTimeMs: msg.inferenceTimeMs,
            activeProvider: this.activeProvider,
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
      options?.signal?.addEventListener('abort', onAbort, { once: true });

      const inferMsg: ExperimentalWorkerRequest = {
        type: 'infer',
        requestId,
        rawText,
        calibration: this.calibration,
        passageCalibration: this.passageCalibration,
      };
      worker.postMessage(inferMsg);
    });
  }

  async dispose(): Promise<void> {
    if (!this.worker) return;
    const worker = this.worker;
    const requestId = this.nextRequestId++;
    await new Promise<void>((resolve) => {
      const onMessage = (event: MessageEvent<ExperimentalWorkerResponse>) => {
        if (event.data.requestId === requestId && event.data.type === 'disposed') {
          worker.removeEventListener('message', onMessage);
          resolve();
        }
      };
      worker.addEventListener('message', onMessage);
      worker.postMessage({ type: 'dispose', requestId } satisfies ExperimentalWorkerRequest);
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
