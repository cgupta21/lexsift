import { getModelCacheStatus, MODEL_CACHE_NAME } from '../inference/modelCache';
import {
  HybridExperimentalEngine,
  T2_SEED2_EXPERIMENTAL_CALIBRATION,
  T2_SEED2_EXPERIMENTAL_SPEC,
} from './hybridExperimentalEngine';

let engine = new HybridExperimentalEngine();

const api = {
  spec: T2_SEED2_EXPERIMENTAL_SPEC,
  calibration: T2_SEED2_EXPERIMENTAL_CALIBRATION,
  async loadModel() {
    const t0 = performance.now();
    const res = await engine.loadModel({ executionProvider: 'wasm', verifyIntegrity: true });
    const cacheStatus = await getModelCacheStatus(
      T2_SEED2_EXPERIMENTAL_SPEC,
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
  async runHybrid(rawText: string) {
    const t0 = performance.now();
    const out = await engine.analyse(rawText);
    const perfWithMem = performance as unknown as {
      memory?: { usedJSHeapSize: number; totalJSHeapSize: number };
    };
    const heapMb = perfWithMem.memory
      ? Math.round((perfWithMem.memory.usedJSHeapSize / (1024 * 1024)) * 100) / 100
      : null;
    return {
      ...out.hybridResult,
      workerInferenceTimeMs: out.inferenceTimeMs,
      totalMs: Math.round((performance.now() - t0) * 100) / 100,
      activeProvider: out.activeProvider,
      heapMb,
    };
  },
  async testCancel(rawText: string) {
    const ctrl = new AbortController();
    const t0 = performance.now();
    const promise = engine.analyse(rawText, { signal: ctrl.signal });
    setTimeout(() => ctrl.abort(), 50);
    try {
      await promise;
      return { cancelled: false, elapsedMs: Math.round((performance.now() - t0) * 100) / 100 };
    } catch (err) {
      return {
        cancelled: true,
        errorCode: (err as { code?: string }).code ?? 'UNKNOWN',
        elapsedMs: Math.round((performance.now() - t0) * 100) / 100,
      };
    }
  },
  async testIntegrityMismatch() {
    const badSpec = {
      ...T2_SEED2_EXPERIMENTAL_SPEC,
      modelId: 'lexsift-t2-seed2-bad-hash-test',
      sha256: '0'.repeat(64),
    };
    const badEngine = new HybridExperimentalEngine(badSpec);
    try {
      await badEngine.loadModel({ executionProvider: 'wasm', verifyIntegrity: true });
      await badEngine.dispose();
      return { rejected: false };
    } catch (err) {
      await badEngine.dispose();
      return {
        rejected: true,
        errorCode: (err as { code?: string }).code ?? 'UNKNOWN',
      };
    }
  },
  async dispose() {
    await engine.dispose();
    engine = new HybridExperimentalEngine();
  },
};

declare global {
  interface Window {
    __LEXSIFT_EXP_WORKER__: typeof api;
  }
}

window.__LEXSIFT_EXP_WORKER__ = api;
const statusEl = document.getElementById('status');
if (statusEl) statusEl.textContent = 'READY';
