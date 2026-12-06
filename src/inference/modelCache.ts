import {
  InferenceError,
  type DownloadProgressCallback,
  type ModelIntegritySpec,
} from '../types/inference';
import { isApprovedModelUrl, TOKENIZER_ARTIFACTS } from './modelManifest';

export const MODEL_CACHE_NAME = 'lexsift-model-cache-v1';

export interface ModelCacheStatus {
  readonly storageAvailable: boolean;
  readonly installed: boolean;
  readonly cachedBytes: number;
  readonly cachedAtIso: string | null;
  readonly quotaBytes: number | null;
  readonly usageBytes: number | null;
  readonly versionKey: string;
}

interface CacheMetaRecord {
  readonly modelId: string;
  readonly revision: string;
  readonly sha256: string;
  readonly cachedBytes: number;
  readonly cachedAtIso: string;
  readonly cachedUrls: readonly string[];
}

const inFlightDownloads = new Map<string, Promise<ArrayBuffer>>();

export function isCacheStorageAvailable(): boolean {
  return typeof caches !== 'undefined';
}

export function getModelVersionKey(spec: ModelIntegritySpec): string {
  return `${spec.modelId}@${spec.revision}`;
}

function getMetaUrl(spec: ModelIntegritySpec): string {
  return `https://lexsift.local-cache/v1/${encodeURIComponent(spec.modelId)}/${encodeURIComponent(
    spec.revision,
  )}/_meta.json`;
}

export function resolveArtifactUrl(baseUrl: string, fileName: string, origin: string): string {
  const cleanBase = baseUrl.replace(/\/+$/, '');
  const rawUrl = `${cleanBase}/${fileName}`;
  if (!isApprovedModelUrl(rawUrl, origin)) {
    throw new InferenceError(
      'MODEL_LOAD_FAILED',
      `Blocked unapproved model resource URL: ${rawUrl}`,
    );
  }
  return new URL(rawUrl, origin).href;
}

export async function sha256Hex(buffer: ArrayBuffer): Promise<string> {
  const digest = await crypto.subtle.digest('SHA-256', buffer);
  const bytes = new Uint8Array(digest);
  let hex = '';
  for (let i = 0; i < bytes.length; i += 1) {
    hex += (bytes[i] ?? 0).toString(16).padStart(2, '0');
  }
  return hex;
}

export async function getStorageEstimate(): Promise<{
  usageBytes: number | null;
  quotaBytes: number | null;
}> {
  if (typeof navigator === 'undefined') {
    return { usageBytes: null, quotaBytes: null };
  }
  try {
    const est = await navigator.storage.estimate();
    return {
      usageBytes: typeof est.usage === 'number' ? est.usage : null,
      quotaBytes: typeof est.quota === 'number' ? est.quota : null,
    };
  } catch {
    return { usageBytes: null, quotaBytes: null };
  }
}

export async function getModelCacheStatus(
  spec: ModelIntegritySpec,
  baseUrl: string,
  origin: string,
): Promise<ModelCacheStatus> {
  const versionKey = getModelVersionKey(spec);
  const storageAvailable = isCacheStorageAvailable();
  const est = await getStorageEstimate();

  if (!storageAvailable) {
    return {
      storageAvailable: false,
      installed: false,
      cachedBytes: 0,
      cachedAtIso: null,
      ...est,
      versionKey,
    };
  }

  try {
    const cache = await caches.open(MODEL_CACHE_NAME);
    const metaResp = await cache.match(getMetaUrl(spec));
    const modelUrl = resolveArtifactUrl(baseUrl, spec.artifactName, origin);
    const modelResp = await cache.match(modelUrl);

    if (!metaResp || !modelResp) {
      return {
        storageAvailable: true,
        installed: false,
        cachedBytes: 0,
        cachedAtIso: null,
        ...est,
        versionKey,
      };
    }

    const meta = (await metaResp.json()) as CacheMetaRecord;
    const validMeta =
      meta.modelId === spec.modelId &&
      meta.revision === spec.revision &&
      meta.sha256 === spec.sha256.toLowerCase();

    if (!validMeta) {
      return {
        storageAvailable: true,
        installed: false,
        cachedBytes: 0,
        cachedAtIso: null,
        ...est,
        versionKey,
      };
    }

    return {
      storageAvailable: true,
      installed: true,
      cachedBytes: meta.cachedBytes,
      cachedAtIso: meta.cachedAtIso,
      ...est,
      versionKey,
    };
  } catch {
    return {
      storageAvailable: false,
      installed: false,
      cachedBytes: 0,
      cachedAtIso: null,
      ...est,
      versionKey,
    };
  }
}

export async function removeCachedModel(
  spec: ModelIntegritySpec,
  baseUrl: string,
  origin: string,
): Promise<void> {
  if (!isCacheStorageAvailable()) {
    return;
  }
  const cache = await caches.open(MODEL_CACHE_NAME);
  const metaResp = await cache.match(getMetaUrl(spec));
  if (metaResp) {
    try {
      const meta = (await metaResp.json()) as CacheMetaRecord;
      for (const u of meta.cachedUrls) {
        await cache.delete(u);
      }
    } catch {
      // Ignore malformed metadata and clean known keys below
    }
    await cache.delete(getMetaUrl(spec));
  }

  const allFiles = [spec.artifactName, ...TOKENIZER_ARTIFACTS];
  for (const fname of allFiles) {
    try {
      const url = resolveArtifactUrl(baseUrl, fname, origin);
      await cache.delete(url);
    } catch {
      // Ignore invalid URL during cleanup
    }
  }
}

async function fetchBufferWithProgress(
  url: string,
  fileName: string,
  expectedBytes: number,
  signal: AbortSignal,
  onProgress?: DownloadProgressCallback,
): Promise<ArrayBuffer> {
  const existing = inFlightDownloads.get(url);
  if (existing) {
    return existing;
  }

  const promise = (async () => {
    const response = await fetch(url, { signal });
    if (!response.ok) {
      throw new InferenceError(
        'MODEL_LOAD_FAILED',
        `HTTP ${String(response.status)} fetching ${url}`,
      );
    }

    const headerLen = response.headers.get('content-length');
    const totalBytes = headerLen ? Number.parseInt(headerLen, 10) : expectedBytes || null;

    if (!response.body) {
      const buf = await response.arrayBuffer();
      onProgress?.({ file: fileName, loadedBytes: buf.byteLength, totalBytes, ratio: 1 });
      return buf;
    }

    const reader = response.body.getReader();
    const chunks: Uint8Array[] = [];
    let loadedBytes = 0;

    for (;;) {
      const { done, value } = await reader.read();
      if (done) {
        break;
      }
      chunks.push(value);
      loadedBytes += value.byteLength;
      onProgress?.({
        file: fileName,
        loadedBytes,
        totalBytes,
        ratio: totalBytes ? Math.min(1, loadedBytes / totalBytes) : null,
      });
    }

    const combined = new Uint8Array(loadedBytes);
    let offset = 0;
    for (const chunk of chunks) {
      combined.set(chunk, offset);
      offset += chunk.byteLength;
    }
    return combined.buffer;
  })();

  inFlightDownloads.set(url, promise);
  try {
    return await promise;
  } finally {
    inFlightDownloads.delete(url);
  }
}

export interface LoadOrFetchModelResult {
  readonly buffer: ArrayBuffer;
  readonly tokenizerJson: Record<string, unknown>;
  readonly tokenizerConfig: Record<string, unknown>;
  readonly fromCache: boolean;
  readonly recoveredFromCorruptCache: boolean;
}

async function readTokenizerJsonPair(
  baseUrl: string,
  origin: string,
  signal: AbortSignal,
): Promise<{ tokenizerJson: Record<string, unknown>; tokenizerConfig: Record<string, unknown> }> {
  const tokUrl = resolveArtifactUrl(baseUrl, 'tokenizer.json', origin);
  const cfgUrl = resolveArtifactUrl(baseUrl, 'tokenizer_config.json', origin);

  if (isCacheStorageAvailable()) {
    try {
      const cache = await caches.open(MODEL_CACHE_NAME);
      const [cTok, cCfg] = await Promise.all([cache.match(tokUrl), cache.match(cfgUrl)]);
      if (cTok && cCfg) {
        return {
          tokenizerJson: (await cTok.json()) as Record<string, unknown>,
          tokenizerConfig: (await cCfg.json()) as Record<string, unknown>,
        };
      }
    } catch {
      // Fall through to fetch
    }
  }

  const [rTok, rCfg] = await Promise.all([fetch(tokUrl, { signal }), fetch(cfgUrl, { signal })]);
  if (!rTok.ok || !rCfg.ok) {
    throw new InferenceError('MODEL_LOAD_FAILED', 'Failed to fetch tokenizer configuration.');
  }
  return {
    tokenizerJson: (await rTok.json()) as Record<string, unknown>,
    tokenizerConfig: (await rCfg.json()) as Record<string, unknown>,
  };
}

const ORT_WASM_RUNTIME_FILES: ReadonlyArray<readonly [string, string]> = [
  ['/ort-wasm/ort-wasm-simd-threaded.mjs', 'application/javascript; charset=utf-8'],
  ['/ort-wasm/ort-wasm-simd-threaded.wasm', 'application/wasm'],
];

function isValidOrtRuntimePayload(
  rtPath: string,
  contentType: string | null,
  buf: ArrayBuffer,
): boolean {
  if ((contentType ?? '').toLowerCase().includes('text/html') || buf.byteLength < 16) {
    return false;
  }
  const bytes = new Uint8Array(buf, 0, Math.min(64, buf.byteLength));
  if (rtPath.endsWith('.wasm')) {
    return bytes[0] === 0x00 && bytes[1] === 0x61 && bytes[2] === 0x73 && bytes[3] === 0x6d;
  }
  if (rtPath.endsWith('.mjs')) {
    const head = new TextDecoder().decode(bytes).trimStart();
    return !head.startsWith('<');
  }
  return true;
}

async function ensureCachedOrtWasmRuntime(
  cache: Cache,
  origin: string,
  signal: AbortSignal,
): Promise<{ cachedUrls: string[]; addedBytes: number }> {
  const cachedUrls: string[] = [];
  let addedBytes = 0;

  for (const [rtPath, contentType] of ORT_WASM_RUNTIME_FILES) {
    const rtUrl = new URL(rtPath, origin).href;
    const existing = await cache.match(rtUrl);
    if (existing) {
      const existingBuf = await existing.arrayBuffer();
      if (isValidOrtRuntimePayload(rtPath, existing.headers.get('content-type'), existingBuf)) {
        cachedUrls.push(rtUrl);
        continue;
      }
      // Purge poisoned SPA/HTML fallback entry before re-fetching
      await cache.delete(rtUrl);
    }

    const rtResp = await fetch(rtUrl, { signal, cache: 'no-store' });
    if (!rtResp.ok) {
      throw new InferenceError(
        'MODEL_LOAD_FAILED',
        `Failed to fetch ONNX WASM runtime asset (${rtPath}): HTTP ${String(rtResp.status)}.`,
      );
    }
    const rtBuf = await rtResp.arrayBuffer();
    if (!isValidOrtRuntimePayload(rtPath, rtResp.headers.get('content-type'), rtBuf)) {
      throw new InferenceError(
        'MODEL_LOAD_FAILED',
        `Invalid ONNX WASM runtime asset returned for ${rtPath}.`,
      );
    }
    addedBytes += rtBuf.byteLength;
    cachedUrls.push(rtUrl);
    await cache.put(
      rtUrl,
      new Response(rtBuf, {
        headers: { 'Content-Type': contentType },
      }),
    );
  }

  return { cachedUrls, addedBytes };
}

export async function loadOrFetchVerifiedModel(options: {
  spec: ModelIntegritySpec;
  baseUrl: string;
  origin: string;
  verifyIntegrity: boolean;
  signal: AbortSignal;
  onProgress?: DownloadProgressCallback;
}): Promise<LoadOrFetchModelResult> {
  const { spec, baseUrl, origin, verifyIntegrity, signal, onProgress } = options;
  const modelUrl = resolveArtifactUrl(baseUrl, spec.artifactName, origin);
  const storageAvailable = isCacheStorageAvailable();
  let recoveredFromCorruptCache = false;

  if (storageAvailable) {
    try {
      const cache = await caches.open(MODEL_CACHE_NAME);
      const cachedResp = await cache.match(modelUrl);
      if (cachedResp) {
        const cachedBuf = await cachedResp.arrayBuffer();
        const sizeOk = cachedBuf.byteLength === spec.expectedBytes;
        const shaOk = !verifyIntegrity || (await sha256Hex(cachedBuf)) === spec.sha256.toLowerCase();
        if (sizeOk && shaOk) {
          try {
            await ensureCachedOrtWasmRuntime(cache, origin, signal);
          } catch (err) {
            if (err instanceof InferenceError && err.code === 'MODEL_LOAD_FAILED') {
              throw err;
            }
          }
          const { tokenizerJson, tokenizerConfig } = await readTokenizerJsonPair(
            baseUrl,
            origin,
            signal,
          );
          onProgress?.({
            file: spec.artifactName,
            loadedBytes: cachedBuf.byteLength,
            totalBytes: spec.expectedBytes,
            ratio: 1,
          });
          return {
            buffer: cachedBuf,
            tokenizerJson,
            tokenizerConfig,
            fromCache: true,
            recoveredFromCorruptCache: false,
          };
        }
        // Corrupt or incomplete cache entry: purge and re-download
        await removeCachedModel(spec, baseUrl, origin);
        recoveredFromCorruptCache = true;
      }
    } catch {
      // Fall through to network fetch if Cache Storage read fails
    }
  }

  // Check storage quota before downloading large model
  const est = await getStorageEstimate();
  if (
    est.quotaBytes !== null &&
    est.usageBytes !== null &&
    est.quotaBytes - est.usageBytes < spec.expectedBytes + 5 * 1024 * 1024
  ) {
    throw new InferenceError(
      'MODEL_LOAD_FAILED',
      'Insufficient browser storage quota for the 119.67 MB model.',
    );
  }

  const modelBuffer = await fetchBufferWithProgress(
    modelUrl,
    spec.artifactName,
    spec.expectedBytes,
    signal,
    onProgress,
  );

  if (verifyIntegrity) {
    const actualSha = await sha256Hex(modelBuffer);
    if (actualSha !== spec.sha256.toLowerCase()) {
      throw new InferenceError(
        'INTEGRITY_MISMATCH',
        `SHA-256 mismatch for ${spec.artifactName}: expected ${spec.sha256}, got ${actualSha}.`,
      );
    }
  }

  // Persist model + tokenizer/config artifacts in Cache Storage
  if (storageAvailable) {
    try {
      const cache = await caches.open(MODEL_CACHE_NAME);
      const cachedUrls: string[] = [modelUrl];
      await cache.put(
        modelUrl,
        new Response(modelBuffer.slice(0), {
          headers: { 'Content-Type': 'application/octet-stream' },
        }),
      );

      let totalCachedBytes = modelBuffer.byteLength;
      for (const fname of TOKENIZER_ARTIFACTS) {
        const tokUrl = resolveArtifactUrl(baseUrl, fname, origin);
        const tokResp = await fetch(tokUrl, { signal });
        if (tokResp.ok) {
          const tokBuf = await tokResp.arrayBuffer();
          totalCachedBytes += tokBuf.byteLength;
          cachedUrls.push(tokUrl);
          await cache.put(
            tokUrl,
            new Response(tokBuf, {
              headers: { 'Content-Type': 'application/json; charset=utf-8' },
            }),
          );
        }
      }

      const runtimeResult = await ensureCachedOrtWasmRuntime(cache, origin, signal);
      totalCachedBytes += runtimeResult.addedBytes;
      cachedUrls.push(...runtimeResult.cachedUrls);

      const meta: CacheMetaRecord = {
        modelId: spec.modelId,
        revision: spec.revision,
        sha256: spec.sha256.toLowerCase(),
        cachedBytes: totalCachedBytes,
        cachedAtIso: new Date().toISOString(),
        cachedUrls,
      };
      await cache.put(
        getMetaUrl(spec),
        new Response(JSON.stringify(meta), {
          headers: { 'Content-Type': 'application/json; charset=utf-8' },
        }),
      );
    } catch {
      // Graceful fallback: continue in-memory even if Cache Storage write hits quota/private mode
    }
  }

  const { tokenizerJson, tokenizerConfig } = await readTokenizerJsonPair(baseUrl, origin, signal);

  return {
    buffer: modelBuffer,
    tokenizerJson,
    tokenizerConfig,
    fromCache: false,
    recoveredFromCorruptCache,
  };
}
