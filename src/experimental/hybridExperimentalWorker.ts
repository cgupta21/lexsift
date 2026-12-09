/**
 * Isolated Phase 13E.1 Experimental Hybrid Application Worker.
 * NOT wired into the live v1.0.0-beta.5 default engine.
 *
 * Preserves:
 * - Production Cache Storage architecture (lexsift-model-cache-v1) & SHA-256 integrity verification
 * - Cancellation & AbortController / tensor disposal / session.release() resource limits
 * - LEX-013 Markdown preprocessing, hybrid 510/64 doc + adaptive-256 passage inference
 * - LEX-007 word-aligned source mapping, short-text / heterogeneity / coverage safeguards
 */
import { RobertaTokenizer, type PreTrainedTokenizer } from '@huggingface/transformers';
import * as ort from 'onnxruntime-web/wasm';
import { loadOrFetchVerifiedModel } from '../inference/modelCache';
import {
  InferenceError,
  type BrowserExecutionProvider,
  type CalibrationConfig,
  type DownloadProgressEvent,
  type InferenceErrorCode,
  type InferenceProgressEvent,
  type ModelIntegritySpec,
} from '../types/inference';
import {
  runHybridDocumentInference,
  type HybridInferenceResult,
  type HybridTokenizerLike,
  type WindowLogitsRunner,
} from './hybridInferenceHarness';

export type ExperimentalWorkerRequest =
  | {
      type: 'load';
      requestId: number;
      spec: ModelIntegritySpec;
      baseUrl: string;
      executionProvider: BrowserExecutionProvider;
      verifyIntegrity: boolean;
    }
  | {
      type: 'infer';
      requestId: number;
      rawText: string;
      calibration: CalibrationConfig;
      passageCalibration?: CalibrationConfig;
    }
  | {
      type: 'cancel';
      requestId: number;
    }
  | {
      type: 'dispose';
      requestId: number;
    };

export type ExperimentalWorkerResponse =
  | {
      type: 'progress';
      requestId: number;
      progress: DownloadProgressEvent;
    }
  | {
      type: 'infer_progress';
      requestId: number;
      progress: InferenceProgressEvent;
    }
  | {
      type: 'loaded';
      requestId: number;
      activeProvider: BrowserExecutionProvider;
      initTimeMs: number;
      fromCache: boolean;
      recoveredFromCorruptCache: boolean;
      fallbackReason?: string;
    }
  | {
      type: 'result';
      requestId: number;
      hybridResult: HybridInferenceResult;
      inferenceTimeMs: number;
    }
  | {
      type: 'disposed';
      requestId: number;
    }
  | {
      type: 'error';
      requestId: number;
      code: InferenceErrorCode;
      message: string;
    };

let session: ort.InferenceSession | null = null;
let tokenizer: PreTrainedTokenizer | null = null;
let loadedModelKey: string | null = null;
let activeLoadController: AbortController | null = null;
const cancelledIds = new Set<number>();

function isCancelled(requestId: number): boolean {
  return cancelledIds.has(requestId);
}

function post(msg: ExperimentalWorkerResponse): void {
  self.postMessage(msg);
}

async function handleLoad(req: Extract<ExperimentalWorkerRequest, { type: 'load' }>): Promise<void> {
  const { requestId, spec, baseUrl, executionProvider, verifyIntegrity } = req;
  const modelKey = `${spec.modelId}@${spec.revision}:${executionProvider}`;

  if (session && tokenizer && loadedModelKey === modelKey) {
    post({
      type: 'loaded',
      requestId,
      activeProvider: executionProvider,
      initTimeMs: 0,
      fromCache: true,
      recoveredFromCorruptCache: false,
    });
    return;
  }

  const t0 = performance.now();
  activeLoadController?.abort();
  activeLoadController = new AbortController();

  try {
    ort.env.wasm.wasmPaths = '/ort-wasm/';
    ort.env.wasm.numThreads = 1;

    const loadedModel = await loadOrFetchVerifiedModel({
      spec,
      baseUrl,
      origin: self.location.origin,
      verifyIntegrity,
      signal: activeLoadController.signal,
      onProgress: (progress) => {
        post({ type: 'progress', requestId, progress });
      },
    });

    if (isCancelled(requestId)) {
      return;
    }

    if (!tokenizer) {
      tokenizer = new RobertaTokenizer(loadedModel.tokenizerJson, loadedModel.tokenizerConfig);
    }

    if (isCancelled(requestId)) {
      return;
    }

    if (session) {
      await session.release();
      session = null;
    }

    let activeProvider: BrowserExecutionProvider = executionProvider;
    let fallbackReason: string | undefined;
    if (executionProvider === 'webgpu') {
      activeProvider = 'wasm';
      fallbackReason =
        'WebGPU JSEP runtime excluded to satisfy Cloudflare Pages 25 MiB asset limit; using WASM.';
    }

    session = await ort.InferenceSession.create(new Uint8Array(loadedModel.buffer), {
      executionProviders: ['wasm'],
    });

    loadedModelKey = `${spec.modelId}@${spec.revision}:${activeProvider}`;
    post({
      type: 'loaded',
      requestId,
      activeProvider,
      initTimeMs: Math.round(performance.now() - t0),
      fromCache: loadedModel.fromCache,
      recoveredFromCorruptCache: loadedModel.recoveredFromCorruptCache,
      ...(fallbackReason ? { fallbackReason } : {}),
    });
  } catch (err) {
    if (err instanceof DOMException && err.name === 'AbortError') {
      post({ type: 'error', requestId, code: 'ABORTED', message: 'Model load aborted.' });
      return;
    }
    if (err instanceof InferenceError) {
      post({ type: 'error', requestId, code: err.code, message: err.message });
      return;
    }
    post({
      type: 'error',
      requestId,
      code: 'MODEL_LOAD_FAILED',
      message: err instanceof Error ? err.message : 'Failed to load ONNX model in worker.',
    });
  } finally {
    activeLoadController = null;
  }
}

async function handleInfer(req: Extract<ExperimentalWorkerRequest, { type: 'infer' }>): Promise<void> {
  const { requestId, rawText, calibration, passageCalibration } = req;
  if (!session || !tokenizer) {
    post({
      type: 'error',
      requestId,
      code: 'NOT_CONNECTED',
      message: 'Model session is not loaded.',
    });
    return;
  }

  const activeSession = session;
  const activeTokenizer = tokenizer;

  try {
    const t0 = performance.now();
    const bosId = activeTokenizer.bos_token_id;
    const eosId = activeTokenizer.eos_token_id;

    const hybridTokenizer: HybridTokenizerLike = {
      encode(text: string): number[] {
        return activeTokenizer.encode(text, { add_special_tokens: false }) as number[];
      },
      decode(tokenIds: readonly number[]): string {
        return activeTokenizer.decode([...tokenIds], { skip_special_tokens: true });
      },
    };

    let processedWindows = 0;
    const runner: WindowLogitsRunner = async (tokenIds: readonly number[]) => {
      if (isCancelled(requestId)) {
        throw new InferenceError('ABORTED', 'Inference cancelled.');
      }
      const fullIds = [bosId, ...tokenIds, eosId];
      const inputIdsTensor = new ort.Tensor(
        'int64',
        BigInt64Array.from(fullIds.map((id) => BigInt(id))),
        [1, fullIds.length],
      );
      const attentionMaskTensor = new ort.Tensor(
        'int64',
        BigInt64Array.from(fullIds.map(() => 1n)),
        [1, fullIds.length],
      );
      let outputs: ort.InferenceSession.OnnxValueMapType | null = null;
      try {
        outputs = await activeSession.run({
          input_ids: inputIdsTensor,
          attention_mask: attentionMaskTensor,
        });
        const logitsTensor = outputs['logits'] ?? Object.values(outputs)[0];
        if (!logitsTensor) {
          throw new Error('ONNX session returned no output tensor.');
        }
        const data = logitsTensor.data as Float32Array;
        const result: readonly [number, number] = [Number(data[0] ?? 0), Number(data[1] ?? 0)];
        logitsTensor.dispose();
        processedWindows += 1;
        post({
          type: 'infer_progress',
          requestId,
          progress: {
            processedWindows,
            totalWindows: processedWindows,
            totalTokens: fullIds.length,
            ratio: 0.5,
            message: `Analysed hybrid window ${String(processedWindows)}…`,
          },
        });
        return result;
      } finally {
        inputIdsTensor.dispose();
        attentionMaskTensor.dispose();
      }
    };

    const hybridResult = await runHybridDocumentInference({
      rawText,
      tokenizer: hybridTokenizer,
      runWindow: runner,
      calibration,
      ...(passageCalibration ? { passageCalibration } : {}),
    });

    if (isCancelled(requestId)) {
      return;
    }

    post({
      type: 'result',
      requestId,
      hybridResult,
      inferenceTimeMs: Math.round((performance.now() - t0) * 100) / 100,
    });
  } catch (err) {
    if (err instanceof InferenceError && err.code === 'ABORTED') {
      post({ type: 'error', requestId, code: 'ABORTED', message: err.message });
      return;
    }
    post({
      type: 'error',
      requestId,
      code: 'INFERENCE_FAILED',
      message: err instanceof Error ? err.message : 'Hybrid inference failed inside worker.',
    });
  }
}

self.onmessage = (event: MessageEvent<ExperimentalWorkerRequest>) => {
  const req = event.data;
  if (req.type === 'cancel') {
    cancelledIds.add(req.requestId);
    activeLoadController?.abort();
    return;
  }
  if (req.type === 'dispose') {
    activeLoadController?.abort();
    void (async () => {
      if (session) {
        await session.release();
        session = null;
      }
      tokenizer = null;
      loadedModelKey = null;
      post({ type: 'disposed', requestId: req.requestId });
    })();
    return;
  }
  if (req.type === 'load') {
    void handleLoad(req);
    return;
  }
  void handleInfer(req);
};
