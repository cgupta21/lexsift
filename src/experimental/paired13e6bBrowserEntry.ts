import { BrowserInferenceEngine } from '../inference/browserInferenceEngine';
import { PRIMARY_CALIBRATION_CONFIG, PRIMARY_MODEL_SPEC } from '../inference/modelManifest';
import {
  DocOnlyExperimentalEngine,
  T2_SEED2_DOC_ONLY_CALIBRATION,
  T2_SEED2_DOC_ONLY_SPEC,
} from './docOnlyExperimentalEngine';

const baselineEngine = new BrowserInferenceEngine(
  PRIMARY_MODEL_SPEC,
  PRIMARY_CALIBRATION_CONFIG,
  '/local-models/prod',
);

const candidateEngine = new DocOnlyExperimentalEngine(
  T2_SEED2_DOC_ONLY_SPEC,
  T2_SEED2_DOC_ONLY_CALIBRATION,
  '/local-models/cand',
);

function readHeapMb(): number | null {
  const perfWithMem = performance as unknown as {
    memory?: { usedJSHeapSize: number };
  };
  return perfWithMem.memory
    ? Math.round((perfWithMem.memory.usedJSHeapSize / (1024 * 1024)) * 100) / 100
    : null;
}

const api = {
  async loadBoth() {
    const t0 = performance.now();
    const baselineLoad = await baselineEngine.loadModel({ executionProvider: 'wasm', verifyIntegrity: true });
    const t1 = performance.now();
    const candidateLoad = await candidateEngine.loadModel({ executionProvider: 'wasm', verifyIntegrity: true });
    const t2 = performance.now();
    return {
      baselineLoad: { ...baselineLoad, totalLoadMs: Math.round((t1 - t0) * 100) / 100 },
      candidateLoad: { ...candidateLoad, totalLoadMs: Math.round((t2 - t1) * 100) / 100 },
      heapMb: readHeapMb(),
    };
  },

  async evalPaired(rawText: string) {
    let baseline: Record<string, unknown>;
    const bt0 = performance.now();
    try {
      const bRes = await baselineEngine.analyse({ text: rawText, source: 'paste' });
      baseline = {
        ok: true,
        classification: bRes.classification,
        calibratedAiProbability: bRes.rawOutput?.calibratedAiProbability ?? null,
        inferMs: Math.round((performance.now() - bt0) * 100) / 100,
      };
    } catch (err) {
      baseline = {
        ok: false,
        errorCode: (err as { code?: string }).code ?? 'ERROR',
        errorMessage: err instanceof Error ? err.message : String(err),
        inferMs: Math.round((performance.now() - bt0) * 100) / 100,
      };
    }

    let candidate: Record<string, unknown>;
    const ct0 = performance.now();
    try {
      const cOut = await candidateEngine.analyse(rawText);
      const d = cOut.docResult;
      candidate = {
        ok: d.error === null,
        error: d.error,
        classification: d.classification,
        calibratedAiProbability: d.calibratedAiProbability,
        scriptedDialogueDetected: d.scriptedDialogueDetected,
        effectiveThrAiLike: d.effectiveThrAiLike,
        wordCount: d.wordCount,
        coverageRatio: d.coverageRatio,
        truncated: d.truncated,
        docWindowsRun: d.docWindowsRun,
        inferMs: Math.round((performance.now() - ct0) * 100) / 100,
        workerInferenceTimeMs: cOut.inferenceTimeMs,
      };
    } catch (err) {
      candidate = {
        ok: false,
        errorCode: (err as { code?: string }).code ?? 'ERROR',
        errorMessage: err instanceof Error ? err.message : String(err),
        inferMs: Math.round((performance.now() - ct0) * 100) / 100,
      };
    }

    return { baseline, candidate, heapMb: readHeapMb() };
  },

  async disposeBoth() {
    await Promise.all([baselineEngine.dispose(), candidateEngine.dispose()]);
  },
};

declare global {
  interface Window {
    __LEXSIFT_PAIRED_13E6B__: typeof api;
  }
}

window.__LEXSIFT_PAIRED_13E6B__ = api;
const statusEl = document.getElementById('status');
if (statusEl) statusEl.textContent = 'READY';
