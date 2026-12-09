import { getModelCacheStatus, MODEL_CACHE_NAME } from '../inference/modelCache';
import {
  DocOnlyExperimentalEngine,
  T2_SEED2_DOC_ONLY_CALIBRATION,
  T2_SEED2_DOC_ONLY_SPEC,
} from './docOnlyExperimentalEngine';

let engine = new DocOnlyExperimentalEngine();

const api = {
  spec: T2_SEED2_DOC_ONLY_SPEC,
  calibration: T2_SEED2_DOC_ONLY_CALIBRATION,
  async loadModel() {
    const t0 = performance.now();
    const res = await engine.loadModel({ executionProvider: 'wasm', verifyIntegrity: true });
    const cacheStatus = await getModelCacheStatus(
      T2_SEED2_DOC_ONLY_SPEC,
      '/local-models',
      window.location.origin,
    );
    return {
      ...res,
      loadMs: Math.round((performance.now() - t0) * 100) / 100,
      cacheName: MODEL_CACHE_NAME,
      cacheStatus,
    };
  },
  async runDocOnly(rawText: string) {
    const t0 = performance.now();
    const out = await engine.analyse(rawText);
    return {
      ...out.docResult,
      workerInferenceTimeMs: out.inferenceTimeMs,
      totalMs: Math.round((performance.now() - t0) * 100) / 100,
    };
  },
  async testIntegrityMismatch() {
    const badEngine = new DocOnlyExperimentalEngine({
      ...T2_SEED2_DOC_ONLY_SPEC,
      modelId: 'lexsift-doc-only-bad-hash',
      sha256: '0'.repeat(64),
    });
    try {
      await badEngine.loadModel({ executionProvider: 'wasm', verifyIntegrity: true });
      await badEngine.dispose();
      return { rejected: false };
    } catch (err) {
      await badEngine.dispose();
      return { rejected: true, errorCode: (err as { code?: string }).code ?? 'UNKNOWN' };
    }
  },
  async dispose() {
    await engine.dispose();
    engine = new DocOnlyExperimentalEngine();
  },
};

declare global {
  interface Window {
    __LEXSIFT_DOC_ONLY__: typeof api;
  }
}

window.__LEXSIFT_DOC_ONLY__ = api;
const statusEl = document.getElementById('status');
if (statusEl) statusEl.textContent = 'READY';
