import * as ort from 'onnxruntime-web';
import { PreTrainedTokenizer } from '@huggingface/transformers';
import {
  aggregateDocumentWindows,
  buildTokenWindows,
  MAX_DOCUMENT_WINDOWS,
  WINDOW_CONTENT_TOKENS,
  WINDOW_OVERLAP_TOKENS,
  type RawWindowInference,
} from '../inference/longDocumentAggregator';
import { PRIMARY_CALIBRATION_CONFIG } from '../inference/modelManifest';
import { validateAndAssessInput } from '../inference/textPreprocessor';
import { InferenceError } from '../types/inference';
import {
  runHybridDocumentInference,
  type HybridTokenizerLike,
} from './hybridInferenceHarness';

ort.env.wasm.wasmPaths = '/ort-wasm/';
ort.env.wasm.numThreads = 1;

let sessionPromise: Promise<ort.InferenceSession> | null = null;
let tokenizerPromise: Promise<HybridTokenizerLike> | null = null;

async function getTokenizer(): Promise<HybridTokenizerLike> {
  if (!tokenizerPromise) {
    tokenizerPromise = (async () => {
      const [tokRes, cfgRes] = await Promise.all([
        fetch('/local-models/tokenizer.json'),
        fetch('/local-models/tokenizer_config.json'),
      ]);
      const tokJson = await tokRes.json();
      const cfgJson = await cfgRes.json();
      const tok = new PreTrainedTokenizer(tokJson, cfgJson);
      return {
        encode(text: string): number[] {
          return tok.encode(text, { add_special_tokens: false }) as number[];
        },
        decode(ids: readonly number[]): string {
          return tok.decode([...ids], { skip_special_tokens: true });
        },
      };
    })();
  }
  return tokenizerPromise;
}

async function getSession(): Promise<ort.InferenceSession> {
  if (!sessionPromise) {
    sessionPromise = (async () => {
      const resp = await fetch('/local-models/model_int8.onnx');
      const buf = await resp.arrayBuffer();
      return ort.InferenceSession.create(new Uint8Array(buf), {
        executionProviders: ['wasm'],
      });
    })();
  }
  return sessionPromise;
}

async function runWindowLogits(
  session: ort.InferenceSession,
  tokenIds: readonly number[],
): Promise<readonly [number, number]> {
  const full = [0, ...tokenIds, 2];
  const inputIds = new ort.Tensor('int64', BigInt64Array.from(full.map((v) => BigInt(v))), [1, full.length]);
  const attn = new ort.Tensor('int64', BigInt64Array.from(full.map(() => 1n)), [1, full.length]);
  const out = await session.run({ input_ids: inputIds, attention_mask: attn });
  const data = out['logits']?.data as Float32Array;
  return [Number(data[0] ?? 0), Number(data[1] ?? 0)];
}

async function evalProdBeta5(rawText: string) {
  const t0 = performance.now();
  const [tokenizer, session] = await Promise.all([getTokenizer(), getSession()]);
  try {
    const safeguards = validateAndAssessInput(rawText);
    const ids = tokenizer.encode(safeguards.cleanedText);
    const { windows } = buildTokenWindows(
      ids,
      WINDOW_CONTENT_TOKENS,
      WINDOW_OVERLAP_TOKENS,
      undefined,
      MAX_DOCUMENT_WINDOWS,
    );
    const rawWindows: RawWindowInference[] = [];
    for (const w of windows) {
      const wt0 = performance.now();
      const logits = await runWindowLogits(session, w.tokenIds);
      rawWindows.push({
        windowIndex: w.windowIndex,
        tokenStart: w.tokenStart,
        tokenEnd: w.tokenEnd,
        logits,
        decodedText: tokenizer.decode(w.tokenIds),
        inferenceTimeMs: performance.now() - wt0,
      });
    }
    const agg = aggregateDocumentWindows({
      rawWindows,
      totalTokens: ids.length,
      cleanedText: safeguards.cleanedText,
      originalText: rawText,
      calibration: PRIMARY_CALIBRATION_CONFIG,
      safeguards,
    });
    return {
      error: null,
      wordCount: safeguards.wordCount,
      classification: agg.classification,
      calibratedAiProbability: Math.round(agg.calibratedAiProbability * 10000) / 10000,
      heterogeneous: agg.heterogeneous,
      coverageRatio: Math.round(agg.coverageRatio * 10000) / 10000,
      truncated: agg.truncated,
      docWindowsRun: windows.length,
      passages: agg.passages.map((p) => ({
        startOffset: p.startOffset,
        endOffset: p.endOffset,
        classification: p.classification,
        aiProbability: p.aiProbability,
      })),
      inferMs: Math.round((performance.now() - t0) * 100) / 100,
    };
  } catch (err) {
    const msg = err instanceof InferenceError || err instanceof Error ? err.message : String(err);
    return {
      error: msg,
      wordCount: 0,
      classification: 'Uncertain',
      calibratedAiProbability: null,
      heterogeneous: false,
      coverageRatio: 0,
      truncated: false,
      docWindowsRun: 0,
      passages: [],
      inferMs: Math.round((performance.now() - t0) * 100) / 100,
    };
  }
}

async function evalHybrid(rawText: string) {
  const t0 = performance.now();
  const [tokenizer, session] = await Promise.all([getTokenizer(), getSession()]);
  const res = await runHybridDocumentInference({
    rawText,
    tokenizer,
    runWindow: (ids) => runWindowLogits(session, ids),
  });
  const mem = (performance as unknown as { memory?: { usedJSHeapSize: number } }).memory;
  return {
    error: res.error,
    wordCount: res.wordCount,
    classification: res.classification,
    calibratedAiProbability: res.calibratedAiProbability,
    heterogeneous: res.heterogeneous,
    coverageRatio: res.coverageRatio,
    truncated: res.truncated,
    docWindowsRun: res.docWindowsRun,
    passageWindowsTotal: res.passageWindowsTotal,
    passageWindowsReused: res.passageWindowsReused,
    passageWindowsNew: res.passageWindowsNew,
    selectiveSkipped: res.selectiveSkipped,
    passages: res.passages.map((p) => ({
      startOffset: p.startOffset,
      endOffset: p.endOffset,
      classification: p.classification,
      aiProbability: p.aiProbability,
    })),
    losslessOk: res.spans.length === 0 || res.spans.map((s) => s.text).join('') === rawText,
    inferMs: Math.round((performance.now() - t0) * 100) / 100,
    heapMb: mem ? Math.round((mem.usedJSHeapSize / (1024 * 1024)) * 100) / 100 : null,
  };
}

const api = {
  async init() {
    const t0 = performance.now();
    await Promise.all([getTokenizer(), getSession()]);
    return { loadMs: Math.round((performance.now() - t0) * 100) / 100 };
  },
  async evaluatePair(rawText: string) {
    const prod = await evalProdBeta5(rawText);
    const hybrid = await evalHybrid(rawText);
    return { prod, hybrid };
  },
};

(window as unknown as { __LEXSIFT_PAIRED_EVAL__: typeof api }).__LEXSIFT_PAIRED_EVAL__ = api;
