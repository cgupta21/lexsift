import type { CalibrationConfig, ModelIntegritySpec } from '../types/inference';

export const EXPERIMENTAL_INFERENCE_ENABLED =
  import.meta.env.VITE_ENABLE_EXPERIMENTAL_INFERENCE !== 'false';

export const PRIMARY_MODEL_ID = 'fakespot-ai/roberta-base-ai-text-detection-v1';
export const PRIMARY_MODEL_REVISION = 'f9cdb14d1f8b105f597d80fa7b56f20c6ea0e9db';
export const PRIMARY_MODEL_LICENSE = 'Apache-2.0';
export const PRIMARY_MODEL_MAX_TOKENS = 512;
export const ORT_RUNTIME_VERSION =
  typeof __ORT_RUNTIME_VERSION__ !== 'undefined' ? __ORT_RUNTIME_VERSION__ : '1.31.1';

export const REMOTE_HF_REPO = 'cgupta21/lexsift-roberta-onnx-int8';
export const REMOTE_HF_COMMIT_SHA = '7462f5bce6b317b8468c304069d5f302bad15b60';
export const REMOTE_MODEL_BASE_URL = `https://huggingface.co/${REMOTE_HF_REPO}/resolve/${REMOTE_HF_COMMIT_SHA}`;

export const LOCAL_MODEL_BASE_URL =
  import.meta.env.VITE_MODEL_BASE_URL ?? REMOTE_MODEL_BASE_URL;

export const TOKENIZER_ARTIFACTS = [
  'config.json',
  'tokenizer.json',
  'tokenizer_config.json',
] as const;

export const PRIMARY_MODEL_SPEC: ModelIntegritySpec = {
  modelId: PRIMARY_MODEL_ID,
  revision: PRIMARY_MODEL_REVISION,
  artifactName: 'model_int8.onnx',
  sha256: 'b2302357b2e704b66ac5133032169d55b39cf88d068c3244388dab29b22dc051',
  expectedBytes: 125487506,
};

export const PRIMARY_CALIBRATION_CONFIG: CalibrationConfig = {
  method: 'platt',
  plattCoef: 0.5552,
  plattIntercept: -0.8457,
  thrAiLike: 0.9769,
  thrHumanLike: 0.2907,
  minRecommendedWords: 50,
};

const APPROVED_REMOTE_HOSTS = new Set([
  'huggingface.co',
  'cdn-lfs.huggingface.co',
  'cdn-lfs-us-1.huggingface.co',
  'us.aws.cdn.hf.co',
  'cas-bridge.xethub.hf.co',
  'cdn.jsdelivr.net',
]);

export function isApprovedModelUrl(url: string, origin: string): boolean {
  if (url.startsWith('/local-models/') || url.startsWith('/ort-wasm/')) {
    return true;
  }
  try {
    const parsed = new URL(url, origin);
    if (parsed.origin === origin) {
      return (
        parsed.pathname.startsWith('/local-models/') || parsed.pathname.startsWith('/ort-wasm/')
      );
    }
    return parsed.protocol === 'https:' && APPROVED_REMOTE_HOSTS.has(parsed.hostname);
  } catch {
    return false;
  }
}
