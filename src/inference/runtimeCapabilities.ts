import type {
  DetectionReport,
  InferenceEngine,
  ModelDescriptor,
  RuntimeCapabilities,
} from '../types/inference';

interface NavigatorWithGpu extends Navigator {
  readonly gpu?: unknown;
}

export function detectRuntimeCapabilities(): RuntimeCapabilities {
  const nav = typeof navigator !== 'undefined' ? (navigator as NavigatorWithGpu) : undefined;
  const webGpuExposed = Boolean(nav?.gpu);
  const wasmExposed = typeof WebAssembly === 'object';

  return {
    webGpuExposed,
    wasmExposed,
    summary: `${webGpuExposed ? 'WebGPU API exposed' : 'WebGPU API not exposed'} · ${
      wasmExposed ? 'WASM exposed' : 'WASM unavailable'
    }`,
  };
}

export const CANDIDATE_MODELS: readonly ModelDescriptor[] = [
  {
    id: 'roberta',
    name: 'RoBERTa',
    description: 'Primary classifier candidate',
    status: 'NOT INSTALLED',
  },
  {
    id: 'modernbert',
    name: 'ModernBERT',
    description: 'Secondary classifier candidate',
    status: 'NOT INSTALLED',
  },
  {
    id: 'calibration',
    name: 'Calibration & aggregation',
    description: 'Dependent on measured model performance',
    status: 'PLANNED',
  },
];

export class UnconnectedInferenceEngine implements InferenceEngine {
  readonly id = 'unconnected-placeholder';
  readonly isConnected = false;

  getCapabilities(): RuntimeCapabilities {
    return detectRuntimeCapabilities();
  }

  analyse(): Promise<DetectionReport> {
    return Promise.reject(
      new Error('Detection engine not connected. No analysis scores can be generated.'),
    );
  }
}
