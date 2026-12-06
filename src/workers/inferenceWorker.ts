import { RobertaTokenizer, type PreTrainedTokenizer } from '@huggingface/transformers';
import * as ort from 'onnxruntime-web/wasm';
import {
  buildTokenWindows,
  MAX_DOCUMENT_WINDOWS,
  WINDOW_CONTENT_TOKENS,
  WINDOW_OVERLAP_TOKENS,
  type RawWindowInference,
} from '../inference/longDocumentAggregator';
import { loadOrFetchVerifiedModel } from '../inference/modelCache';
import {
  InferenceError,
  type BrowserExecutionProvider,
  type DownloadProgressEvent,
  type InferenceErrorCode,
  type InferenceProgressEvent,
  type ModelIntegritySpec,
} from '../types/inference';

export type WorkerRequest =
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
      cleanedText: string;
      maxTokens: number;
    }
  | {
      type: 'cancel';
      requestId: number;
    }
  | {
      type: 'dispose';
      requestId: number;
    };

export type WorkerResponse =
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
      totalTokens: number;
      rawWindows: readonly RawWindowInference[];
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

function post(msg: WorkerResponse): void {
  self.postMessage(msg);
}

async function handleLoad(req: Extract<WorkerRequest, { type: 'load' }>): Promise<void> {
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

async function handleInfer(req: Extract<WorkerRequest, { type: 'infer' }>): Promise<void> {
  const { requestId, cleanedText } = req;
  if (!session || !tokenizer) {
    post({
      type: 'error',
      requestId,
      code: 'NOT_CONNECTED',
      message: 'Model session is not loaded.',
    });
    return;
  }

  try {
    const t0 = performance.now();
    const contentIds = tokenizer.encode(cleanedText, { add_special_tokens: false });
    const totalTokens = contentIds.length;

    // Identify sentence-ending token positions for cleaner window splits
    const boundaryIndices: number[] = [];
    for (let i = 0; i < contentIds.length; i += 1) {
      const tokenId = contentIds[i];
      if (tokenId === undefined) {
        continue;
      }
      const piece = tokenizer.decode([tokenId], { skip_special_tokens: true });
      if (/[.!?]\s*$/.test(piece)) {
        boundaryIndices.push(i + 1);
      }
    }

    const { windows } = buildTokenWindows(
      contentIds,
      WINDOW_CONTENT_TOKENS,
      WINDOW_OVERLAP_TOKENS,
      boundaryIndices,
      MAX_DOCUMENT_WINDOWS,
    );

    const bosId = tokenizer.bos_token_id;
    const eosId = tokenizer.eos_token_id;
    const rawWindows: RawWindowInference[] = [];

    for (let i = 0; i < windows.length; i += 1) {
      if (isCancelled(requestId)) {
        return;
      }
      const win = windows[i];
      if (!win) {
        continue;
      }
      const wt0 = performance.now();
      const fullIds = [bosId, ...win.tokenIds, eosId];
      const attentionMask = new Array<number>(fullIds.length).fill(1);

      const inputIdsTensor = new ort.Tensor(
        'int64',
        BigInt64Array.from(fullIds.map((id) => BigInt(id))),
        [1, fullIds.length],
      );
      const attentionMaskTensor = new ort.Tensor(
        'int64',
        BigInt64Array.from(attentionMask.map((v) => BigInt(v))),
        [1, attentionMask.length],
      );

      const outputs = await session.run({
        input_ids: inputIdsTensor,
        attention_mask: attentionMaskTensor,
      });

      inputIdsTensor.dispose();
      attentionMaskTensor.dispose();

      if (isCancelled(requestId)) {
        return;
      }

      const logitsTensor = outputs['logits'] ?? Object.values(outputs)[0];
      if (!logitsTensor) {
        throw new Error('ONNX session returned no output tensor.');
      }
      const data = logitsTensor.data as Float32Array;
      const logitHuman = data[0] ?? 0;
      const logitAi = data[1] ?? 0;
      logitsTensor.dispose();

      const decodedText = tokenizer.decode(win.tokenIds as number[], {
        skip_special_tokens: true,
      });

      rawWindows.push({
        windowIndex: win.windowIndex,
        tokenStart: win.tokenStart,
        tokenEnd: win.tokenEnd,
        logits: [logitHuman, logitAi],
        decodedText,
        inferenceTimeMs: Math.round((performance.now() - wt0) * 100) / 100,
      });

      post({
        type: 'infer_progress',
        requestId,
        progress: {
          processedWindows: i + 1,
          totalWindows: windows.length,
          totalTokens,
          ratio: windows.length > 0 ? (i + 1) / windows.length : 1,
          message: `Analysing window ${String(i + 1)} of ${String(windows.length)}…`,
        },
      });
    }

    if (isCancelled(requestId)) {
      return;
    }

    post({
      type: 'result',
      requestId,
      totalTokens,
      rawWindows,
      inferenceTimeMs: Math.round((performance.now() - t0) * 100) / 100,
    });
  } catch (err) {
    post({
      type: 'error',
      requestId,
      code: 'INFERENCE_FAILED',
      message: err instanceof Error ? err.message : 'Inference failed inside worker.',
    });
  }
}

self.onmessage = (event: MessageEvent<WorkerRequest>) => {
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
