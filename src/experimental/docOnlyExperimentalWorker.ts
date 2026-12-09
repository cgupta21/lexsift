/**
 * Isolated Phase 13E.6A Document-Only Experimental Application Worker.
 * NOT wired into live v1.0.0-beta.5 production.
 *
 * Implements Option B:
 * - T2_seed2 ONNX INT8 + full-precision Platt calibration (0.558691, -0.941237)
 * - 510/64 document windows ONLY (no passage localization, no heterogeneity override)
 * - thrHumanLike = 0.6022, thrAiLike = 0.9700, scripted-dialogue thrAiLike = 0.9950
 * - Preserves LEX-013 preprocessing, Cache Storage (lexsift-model-cache-v1), SHA-256 verification,
 *   short-text (<50w), coverage (>=0.75), cancellation, and resource disposal safeguards.
 */
import { RobertaTokenizer, type PreTrainedTokenizer } from '@huggingface/transformers';
import * as ort from 'onnxruntime-web/wasm';
import {
  buildTokenWindows,
  computeDeduplicatedTokenWeights,
  MAX_DOCUMENT_WINDOWS,
  WINDOW_CONTENT_TOKENS,
  WINDOW_OVERLAP_TOKENS,
} from '../inference/longDocumentAggregator';
import { loadOrFetchVerifiedModel } from '../inference/modelCache';
import { applyPlattCalibration } from '../inference/textPreprocessor';
import {
  InferenceError,
  type BrowserExecutionProvider,
  type CalibrationConfig,
  type ClassificationLabel,
  type DownloadProgressEvent,
  type InferenceErrorCode,
  type InferenceProgressEvent,
  type ModelIntegritySpec,
} from '../types/inference';
import { cleanTextLex013 } from './hybridInferenceHarness';

export interface DocOnlyCalibrationConfig extends CalibrationConfig {
  readonly scriptedDialogueThrAiLike: number;
}

export interface DocOnlyInferenceResult {
  readonly error: string | null;
  readonly wordCount: number;
  readonly classification: ClassificationLabel;
  readonly calibratedAiProbability: number | null;
  readonly scriptedDialogueDetected: boolean;
  readonly effectiveThrAiLike: number;
  readonly coverageRatio: number;
  readonly truncated: boolean;
  readonly docWindowsRun: number;
  readonly totalTokens: number;
}

export type DocOnlyWorkerRequest =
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
      calibration: DocOnlyCalibrationConfig;
    }
  | {
      type: 'cancel';
      requestId: number;
    }
  | {
      type: 'dispose';
      requestId: number;
    };

export type DocOnlyWorkerResponse =
  | { type: 'progress'; requestId: number; progress: DownloadProgressEvent }
  | { type: 'infer_progress'; requestId: number; progress: InferenceProgressEvent }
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
      docResult: DocOnlyInferenceResult;
      inferenceTimeMs: number;
    }
  | { type: 'disposed'; requestId: number }
  | { type: 'error'; requestId: number; code: InferenceErrorCode; message: string };

const SPEAKER_TURN_RE =
  /(?:^|[\r\n]|\s)([A-Z][A-Za-z0-9_.-]{0,18}(?:\s+[A-Z0-9][A-Za-z0-9_.-]{0,10})?):\s+\S/g;

export function hasScriptedDialogueFormat(rawText: string): boolean {
  const counts = new Map<string, number>();
  let totalMatches = 0;
  let match: RegExpExecArray | null;
  SPEAKER_TURN_RE.lastIndex = 0;
  while ((match = SPEAKER_TURN_RE.exec(rawText)) !== null) {
    const label = (match[1] ?? '').trim().toLowerCase();
    if (!label || label === 'http' || label === 'https' || label === 'note' || label === 'example') {
      continue;
    }
    totalMatches += 1;
    counts.set(label, (counts.get(label) ?? 0) + 1);
  }
  if (totalMatches < 3) return false;
  let repeatedLabels = 0;
  for (const cnt of counts.values()) {
    if (cnt >= 2) repeatedLabels += 1;
  }
  return repeatedLabels >= 1 || counts.size >= 2;
}

export function classifyDocOnlyFromLogits(options: {
  rawText: string;
  wordCount: number;
  totalTokens: number;
  analyzedUniqueTokens: number;
  aggLogits: readonly [number, number];
  docWindowsRun: number;
  skippedTokens: number;
  calibration: DocOnlyCalibrationConfig;
}): DocOnlyInferenceResult {
  const {
    rawText,
    wordCount,
    totalTokens,
    analyzedUniqueTokens,
    aggLogits,
    docWindowsRun,
    skippedTokens,
    calibration,
  } = options;
  const coverageRatio = totalTokens > 0 ? analyzedUniqueTokens / totalTokens : 0;
  const scriptedDialogueDetected = hasScriptedDialogueFormat(rawText);
  const effectiveThrAiLike = scriptedDialogueDetected
    ? calibration.scriptedDialogueThrAiLike
    : calibration.thrAiLike;
  const prob = applyPlattCalibration(aggLogits[0], aggLogits[1], calibration);
  const insufficient = wordCount < calibration.minRecommendedWords;
  const lowCoverage = coverageRatio < 0.75;

  let classification: ClassificationLabel = 'Uncertain';
  if (!insufficient && !lowCoverage) {
    if (prob >= effectiveThrAiLike) classification = 'AI-like';
    else if (prob <= calibration.thrHumanLike) classification = 'Human-like';
  }

  return {
    error: null,
    wordCount,
    classification,
    calibratedAiProbability: Math.round(prob * 10000) / 10000,
    scriptedDialogueDetected,
    effectiveThrAiLike,
    coverageRatio: Math.round(coverageRatio * 10000) / 10000,
    truncated: skippedTokens > 0,
    docWindowsRun,
    totalTokens,
  };
}

let session: ort.InferenceSession | null = null;
let tokenizer: PreTrainedTokenizer | null = null;
let loadedModelKey: string | null = null;
let activeLoadController: AbortController | null = null;
const cancelledIds = new Set<number>();

function post(msg: DocOnlyWorkerResponse): void {
  if (typeof self !== 'undefined' && typeof self.postMessage === 'function') {
    self.postMessage(msg);
  }
}

async function handleLoad(req: Extract<DocOnlyWorkerRequest, { type: 'load' }>): Promise<void> {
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
      onProgress: (progress) => post({ type: 'progress', requestId, progress }),
    });

    if (cancelledIds.has(requestId)) return;
    if (!tokenizer) {
      tokenizer = new RobertaTokenizer(loadedModel.tokenizerJson, loadedModel.tokenizerConfig);
    }
    if (cancelledIds.has(requestId)) return;
    if (session) {
      await session.release();
      session = null;
    }

    const activeProvider: BrowserExecutionProvider = 'wasm';
    const fallbackReason =
      executionProvider === 'webgpu'
        ? 'WebGPU JSEP runtime excluded to satisfy Cloudflare Pages 25 MiB asset limit; using WASM.'
        : undefined;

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
      message: err instanceof Error ? err.message : 'Failed to load ONNX model in doc-only worker.',
    });
  } finally {
    activeLoadController = null;
  }
}

async function handleInfer(req: Extract<DocOnlyWorkerRequest, { type: 'infer' }>): Promise<void> {
  const { requestId, rawText, calibration } = req;
  if (!session || !tokenizer) {
    post({ type: 'error', requestId, code: 'NOT_CONNECTED', message: 'Model session is not loaded.' });
    return;
  }
  const activeSession = session;
  const activeTokenizer = tokenizer;

  try {
    const t0 = performance.now();
    const cleaned = cleanTextLex013(rawText.trim());
    const wordCount = cleaned ? cleaned.split(/\s+/u).filter(Boolean).length : 0;
    if (!cleaned) {
      post({
        type: 'result',
        requestId,
        docResult: {
          error: 'Input text cannot be empty.',
          wordCount: 0,
          classification: 'Uncertain',
          calibratedAiProbability: null,
          scriptedDialogueDetected: false,
          effectiveThrAiLike: calibration.thrAiLike,
          coverageRatio: 0,
          truncated: false,
          docWindowsRun: 0,
          totalTokens: 0,
        },
        inferenceTimeMs: Math.round((performance.now() - t0) * 100) / 100,
      });
      return;
    }

    const contentIds = activeTokenizer.encode(cleaned, { add_special_tokens: false }) as number[];
    const totalTokens = contentIds.length;
    const { windows, skippedTokens } = buildTokenWindows(
      contentIds,
      WINDOW_CONTENT_TOKENS,
      WINDOW_OVERLAP_TOKENS,
      [],
      MAX_DOCUMENT_WINDOWS,
    );
    const effectiveWindows =
      windows.length > 0
        ? windows
        : [{ windowIndex: 0, tokenStart: 0, tokenEnd: totalTokens, tokenIds: contentIds.slice(0, WINDOW_CONTENT_TOKENS) }];

    const bosId = activeTokenizer.bos_token_id;
    const eosId = activeTokenizer.eos_token_id;
    const logitsList: (readonly [number, number])[] = [];

    for (let i = 0; i < effectiveWindows.length; i += 1) {
      if (cancelledIds.has(requestId)) {
        post({ type: 'error', requestId, code: 'ABORTED', message: 'Inference cancelled.' });
        return;
      }
      const win = effectiveWindows[i]!;
      const fullIds = [bosId, ...win.tokenIds, eosId];
      const inputIdsTensor = new ort.Tensor('int64', BigInt64Array.from(fullIds.map((v) => BigInt(v))), [1, fullIds.length]);
      const attentionMaskTensor = new ort.Tensor('int64', BigInt64Array.from(fullIds.map(() => 1n)), [1, fullIds.length]);
      try {
        const outputs = await activeSession.run({ input_ids: inputIdsTensor, attention_mask: attentionMaskTensor });
        const logitsTensor = outputs['logits'] ?? Object.values(outputs)[0];
        if (!logitsTensor) throw new Error('ONNX session returned no output tensor.');
        const data = logitsTensor.data as Float32Array;
        logitsList.push([Number(data[0] ?? 0), Number(data[1] ?? 0)]);
        logitsTensor.dispose();
      } finally {
        inputIdsTensor.dispose();
        attentionMaskTensor.dispose();
      }

      post({
        type: 'infer_progress',
        requestId,
        progress: {
          processedWindows: i + 1,
          totalWindows: effectiveWindows.length,
          totalTokens,
          ratio: (i + 1) / effectiveWindows.length,
          message: `Analysing document window ${String(i + 1)} of ${String(effectiveWindows.length)}…`,
        },
      });
    }

    const weights = computeDeduplicatedTokenWeights(effectiveWindows);
    const weightSum = weights.reduce((a, b) => a + b, 0) || 1;
    let aggH = 0;
    let aggA = 0;
    for (let i = 0; i < logitsList.length; i += 1) {
      const w = weights[i] ?? 0;
      aggH += (logitsList[i]?.[0] ?? 0) * w;
      aggA += (logitsList[i]?.[1] ?? 0) * w;
    }
    aggH /= weightSum;
    aggA /= weightSum;

    const coveredSet = new Set<number>();
    for (const w of effectiveWindows) {
      for (let t = w.tokenStart; t < w.tokenEnd; t += 1) coveredSet.add(t);
    }

    const docResult = classifyDocOnlyFromLogits({
      rawText,
      wordCount,
      totalTokens,
      analyzedUniqueTokens: coveredSet.size,
      aggLogits: [aggH, aggA],
      docWindowsRun: effectiveWindows.length,
      skippedTokens,
      calibration,
    });

    post({
      type: 'result',
      requestId,
      docResult,
      inferenceTimeMs: Math.round((performance.now() - t0) * 100) / 100,
    });
  } catch (err) {
    post({
      type: 'error',
      requestId,
      code: 'INFERENCE_FAILED',
      message: err instanceof Error ? err.message : 'Document-only inference failed inside worker.',
    });
  }
}

if (typeof document === 'undefined' && typeof self !== 'undefined') {
  self.onmessage = (event: MessageEvent<DocOnlyWorkerRequest>) => {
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
}
