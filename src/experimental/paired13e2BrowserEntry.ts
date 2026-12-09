import { BrowserInferenceEngine } from '../inference/browserInferenceEngine';
import { PRIMARY_CALIBRATION_CONFIG, PRIMARY_MODEL_SPEC } from '../inference/modelManifest';
import {
  HybridExperimentalEngine,
  T2_SEED2_EXPERIMENTAL_CALIBRATION,
  T2_SEED2_EXPERIMENTAL_SPEC,
} from './hybridExperimentalEngine';

const baselineEngine = new BrowserInferenceEngine(
  PRIMARY_MODEL_SPEC,
  PRIMARY_CALIBRATION_CONFIG,
  '/local-models/prod',
);

const candidateEngine = new HybridExperimentalEngine(
  T2_SEED2_EXPERIMENTAL_SPEC,
  T2_SEED2_EXPERIMENTAL_CALIBRATION,
  '/local-models/cand',
);

function readHeapMb(): number | null {
  const perfWithMem = performance as unknown as {
    memory?: { usedJSHeapSize: number; totalJSHeapSize: number };
  };
  return perfWithMem.memory
    ? Math.round((perfWithMem.memory.usedJSHeapSize / (1024 * 1024)) * 100) / 100
    : null;
}

const api = {
  async loadBoth() {
    const t0 = performance.now();
    const baselineLoad = await baselineEngine.loadModel({
      executionProvider: 'wasm',
      verifyIntegrity: true,
    });
    const t1 = performance.now();
    const candidateLoad = await candidateEngine.loadModel({
      executionProvider: 'wasm',
      verifyIntegrity: true,
    });
    const t2 = performance.now();
    return {
      baselineLoad: { ...baselineLoad, totalLoadMs: Math.round((t1 - t0) * 100) / 100 },
      candidateLoad: { ...candidateLoad, totalLoadMs: Math.round((t2 - t1) * 100) / 100 },
      heapMb: readHeapMb(),
    };
  },

  async evalPaired(rawText: string) {
    // Run Baseline (v1.0.0-beta.5)
    let baseline: Record<string, unknown>;
    const bt0 = performance.now();
    try {
      const bRes = await baselineEngine.analyse({ text: rawText, source: 'paste' });
      baseline = {
        ok: true,
        classification: bRes.classification,
        calibratedAiProbability: bRes.rawOutput?.calibratedAiProbability ?? null,
        heterogeneous: bRes.heterogeneous,
        coverageRatio: bRes.tokenCoverage?.coverageRatio ?? 0,
        truncated: bRes.tokenCoverage?.truncated ?? false,
        windowCount: bRes.windowCount,
        passages: bRes.passages.map((p) => ({
          startOffset: p.startOffset,
          endOffset: p.endOffset,
          classification: p.classification,
          aiProbability: p.aiProbability,
        })),
        inferMs: Math.round((performance.now() - bt0) * 100) / 100,
        workerInferenceTimeMs: bRes.inferenceTimeMs,
      };
    } catch (err) {
      baseline = {
        ok: false,
        errorCode: (err as { code?: string }).code ?? 'ERROR',
        errorMessage: err instanceof Error ? err.message : String(err),
        inferMs: Math.round((performance.now() - bt0) * 100) / 100,
      };
    }

    // Run Candidate (T2_seed2 ONNX INT8 hybrid worker)
    let candidate: Record<string, unknown>;
    const ct0 = performance.now();
    try {
      const cOut = await candidateEngine.analyse(rawText);
      const cRes = cOut.hybridResult;
      const losslessOk =
        cRes.spans.length === 0 || cRes.spans.map((s) => s.text).join('') === rawText;
      candidate = {
        ok: cRes.error === null,
        error: cRes.error,
        classification: cRes.classification,
        calibratedAiProbability: cRes.calibratedAiProbability,
        wordCount: cRes.wordCount,
        heterogeneous: cRes.heterogeneous,
        coverageRatio: cRes.coverageRatio,
        truncated: cRes.truncated,
        docWindowsRun: cRes.docWindowsRun,
        passageWindowsTotal: cRes.passageWindowsTotal,
        passageWindowsReused: cRes.passageWindowsReused,
        passageWindowsNew: cRes.passageWindowsNew,
        selectiveSkipped: cRes.selectiveSkipped,
        losslessOk,
        passages: cRes.passages.map((p) => ({
          startOffset: p.startOffset,
          endOffset: p.endOffset,
          classification: p.classification,
          aiProbability: p.aiProbability,
        })),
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

    return {
      baseline,
      candidate,
      heapMb: readHeapMb(),
    };
  },

  async disposeBoth() {
    await Promise.all([baselineEngine.dispose(), candidateEngine.dispose()]);
  },
};

declare global {
  interface Window {
    __LEXSIFT_PAIRED_13E2__: typeof api;
  }
}

window.__LEXSIFT_PAIRED_13E2__ = api;
const statusEl = document.getElementById('status');
if (statusEl) statusEl.textContent = 'READY';
