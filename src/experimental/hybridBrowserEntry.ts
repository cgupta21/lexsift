import * as ort from 'onnxruntime-web';
import { PreTrainedTokenizer } from '@huggingface/transformers';
import {
  buildTokenWindows,
  computeDeduplicatedTokenWeights,
  MAX_DOCUMENT_WINDOWS,
  WINDOW_CONTENT_TOKENS,
  WINDOW_OVERLAP_TOKENS,
} from '../inference/longDocumentAggregator';
import { PRIMARY_CALIBRATION_CONFIG } from '../inference/modelManifest';
import { applyPlattCalibration } from '../inference/textPreprocessor';
import {
  cleanTextLex013,
  runHybridDocumentInference,
  type HybridTokenizerLike,
} from './hybridInferenceHarness';

const IDB_NAME = 'lexsift-hybrid-exp-idb';
const STORE_NAME = 'artifacts';

function openExpDb(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(IDB_NAME, 1);
    req.onupgradeneeded = () => {
      if (!req.result.objectStoreNames.contains(STORE_NAME)) {
        req.result.createObjectStore(STORE_NAME);
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

async function idbGet(key: string): Promise<ArrayBuffer | undefined> {
  const db = await openExpDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_NAME, 'readonly');
    const req = tx.objectStore(STORE_NAME).get(key);
    req.onsuccess = () => resolve(req.result as ArrayBuffer | undefined);
    req.onerror = () => reject(req.error);
  });
}

async function idbPut(key: string, val: ArrayBuffer): Promise<void> {
  const db = await openExpDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_NAME, 'readwrite');
    tx.objectStore(STORE_NAME).put(val, key);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
}

ort.env.wasm.wasmPaths = '/ort-wasm/';
ort.env.wasm.numThreads = 1;

let sessionPromise: Promise<ort.InferenceSession> | null = null;
let tokenizerPromise: Promise<HybridTokenizerLike> | null = null;

async function fetchWithCache(url: string): Promise<ArrayBuffer> {
  if (typeof indexedDB !== 'undefined') {
    const cached = await idbGet(url);
    if (cached) return cached;
    const resp = await fetch(url);
    if (!resp.ok) throw new Error(`HTTP ${String(resp.status)} for ${url}`);
    const buf = await resp.arrayBuffer();
    await idbPut(url, buf);
    return buf;
  }
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`HTTP ${String(resp.status)} for ${url}`);
  return resp.arrayBuffer();
}

async function getTokenizer(): Promise<HybridTokenizerLike> {
  if (!tokenizerPromise) {
    tokenizerPromise = (async () => {
      const [tokBuf, cfgBuf] = await Promise.all([
        fetchWithCache('/local-models/tokenizer.json'),
        fetchWithCache('/local-models/tokenizer_config.json'),
      ]);
      const tokJson = JSON.parse(new TextDecoder().decode(tokBuf));
      const cfgJson = JSON.parse(new TextDecoder().decode(cfgBuf));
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
      const modelBuf = await fetchWithCache('/local-models/model_int8.onnx');
      return ort.InferenceSession.create(new Uint8Array(modelBuf), {
        executionProviders: ['wasm'],
      });
    })();
  }
  return sessionPromise;
}

async function runWindowLogits(session: ort.InferenceSession, tokenIds: readonly number[]): Promise<readonly [number, number]> {
  const full = [0, ...tokenIds, 2];
  const inputIds = new ort.Tensor('int64', BigInt64Array.from(full.map((v) => BigInt(v))), [1, full.length]);
  const attn = new ort.Tensor('int64', BigInt64Array.from(full.map(() => 1n)), [1, full.length]);
  const out = await session.run({ input_ids: inputIds, attention_mask: attn });
  const data = out['logits']?.data as Float32Array;
  return [Number(data[0] ?? 0), Number(data[1] ?? 0)];
}

const api = {
  async loadModel() {
    const t0 = performance.now();
    await Promise.all([getTokenizer(), getSession()]);
    return { loadMs: Math.round((performance.now() - t0) * 100) / 100 };
  },
  async resetInMemory() {
    sessionPromise = null;
    tokenizerPromise = null;
  },
  async runFixed510(rawText: string) {
    const t0 = performance.now();
    const [tokenizer, session] = await Promise.all([getTokenizer(), getSession()]);
    const cleaned = cleanTextLex013(rawText.trim());
    const ids = tokenizer.encode(cleaned);
    const { windows } = buildTokenWindows(ids, WINDOW_CONTENT_TOKENS, WINDOW_OVERLAP_TOKENS, undefined, MAX_DOCUMENT_WINDOWS);
    const logitsList: Array<readonly [number, number]> = [];
    for (const w of windows) {
      logitsList.push(await runWindowLogits(session, w.tokenIds));
    }
    const weights = computeDeduplicatedTokenWeights(windows);
    const wSum = weights.reduce((a, b) => a + b, 0) || 1;
    let aggH = 0;
    let aggA = 0;
    for (let i = 0; i < logitsList.length; i += 1) {
      aggH += (logitsList[i]![0] * (weights[i] ?? 0)) / wSum;
      aggA += (logitsList[i]![1] * (weights[i] ?? 0)) / wSum;
    }
    const prob = applyPlattCalibration(aggH, aggA, PRIMARY_CALIBRATION_CONFIG);
    const wordCount = cleaned ? cleaned.split(/\s+/u).filter(Boolean).length : 0;
    const classification =
      wordCount < PRIMARY_CALIBRATION_CONFIG.minRecommendedWords
        ? 'Uncertain'
        : prob >= PRIMARY_CALIBRATION_CONFIG.thrAiLike
          ? 'AI-like'
          : prob <= PRIMARY_CALIBRATION_CONFIG.thrHumanLike
            ? 'Human-like'
            : 'Uncertain';
    return {
      tokenCount: ids.length,
      docWindowsRun: windows.length,
      rawLogits: [aggH, aggA],
      calibratedAiProbability: Math.round(prob * 10000) / 10000,
      classification,
      inferMs: Math.round((performance.now() - t0) * 100) / 100,
    };
  },
  async runHybrid(rawText: string, calibration?: typeof PRIMARY_CALIBRATION_CONFIG) {
    const t0 = performance.now();
    const [tokenizer, session] = await Promise.all([getTokenizer(), getSession()]);
    const cleaned = cleanTextLex013(rawText.trim());
    const tokenIds = tokenizer.encode(cleaned);
    let firstWindowLogits: readonly [number, number] | null = null;
    const res = await runHybridDocumentInference({
      rawText,
      tokenizer,
      ...(calibration ? { calibration } : {}),
      runWindow: async (ids) => {
        const lg = await runWindowLogits(session, ids);
        if (!firstWindowLogits) firstWindowLogits = lg;
        return lg;
      },
    });
    const mem = (performance as unknown as { memory?: { usedJSHeapSize: number } }).memory;
    return {
      ...res,
      tokenCount: tokenIds.length,
      firstWindowLogits,
      inferMs: Math.round((performance.now() - t0) * 100) / 100,
      heapMb: mem ? Math.round((mem.usedJSHeapSize / (1024 * 1024)) * 100) / 100 : null,
    };
  },
  async testCancel(rawText: string) {
    const [tokenizer, session] = await Promise.all([getTokenizer(), getSession()]);
    const ac = new AbortController();
    const t0 = performance.now();
    let cancelled = false;
    try {
      await runHybridDocumentInference({
        rawText,
        tokenizer,
        signal: ac.signal,
        runWindow: async (ids) => {
          const lg = await runWindowLogits(session, ids);
          ac.abort();
          return lg;
        },
      });
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') {
        cancelled = true;
      } else {
        throw err;
      }
    }
    return { cancelled, cancelMs: Math.round((performance.now() - t0) * 100) / 100 };
  },
};

(window as unknown as { __LEXSIFT_HYBRID__: typeof api }).__LEXSIFT_HYBRID__ = api;
document.querySelector('#status')!.textContent = 'READY';
document.querySelector('#load-btn')?.addEventListener('click', async () => {
  const info = await api.loadModel();
  document.querySelector('#status')!.textContent = `LOADED (${String(info.loadMs)} ms)`;
});
document.querySelector('#run-hybrid-btn')?.addEventListener('click', async () => {
  const txt = (document.querySelector('#input-text') as HTMLTextAreaElement).value;
  const res = await api.runHybrid(txt);
  document.querySelector('#output-json')!.textContent = JSON.stringify(res, null, 2);
});
