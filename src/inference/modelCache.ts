import {
  InferenceError,
  type DownloadProgressCallback,
  type ModelIntegritySpec,
} from '../types/inference';
import { isApprovedModelUrl, ORT_RUNTIME_VERSION, TOKENIZER_ARTIFACTS } from './modelManifest';

export const MODEL_CACHE_NAME = 'lexsift-model-cache-v1';
export const DEFAULT_DOWNLOAD_INACTIVITY_TIMEOUT_MS = 60_000;
const ORT_RUNTIME_META_URL = 'https://lexsift.local-cache/v1/_ort_runtime_version.json';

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

export async function fetchBufferWithProgress(
  url: string,
  fileName: string,
  expectedBytes: number,
  signal: AbortSignal,
  onProgress?: DownloadProgressCallback,
  inactivityTimeoutMs: number = DEFAULT_DOWNLOAD_INACTIVITY_TIMEOUT_MS,
): Promise<ArrayBuffer> {
  const existing = inFlightDownloads.get(url);
  if (existing) {
    return existing;
  }

  const promise = (async () => {
    const timeoutController = new AbortController();
    const timeoutState = { timedOut: false, aborted: false };
    let timerId: ReturnType<typeof setTimeout> | null = null;
    let reader: ReadableStreamDefaultReader<Uint8Array> | undefined;

    const clearTimer = () => {
      if (timerId !== null) {
        clearTimeout(timerId);
        timerId = null;
      }
    };

    const cancelActiveReader = () => {
      const r = reader;
      if (r) {
        void r.cancel().catch(() => undefined);
      }
    };

    const resetTimer = () => {
      clearTimer();
      timerId = setTimeout(() => {
        timeoutState.timedOut = true;
        timeoutController.abort();
        cancelActiveReader();
      }, inactivityTimeoutMs);
    };

    const onParentAbort = () => {
      timeoutState.aborted = true;
      clearTimer();
      timeoutController.abort();
      cancelActiveReader();
    };

    if (signal.aborted) {
      throw new DOMException('Aborted', 'AbortError');
    }
    signal.addEventListener('abort', onParentAbort, { once: true });

    try {
      resetTimer();
      const response = await fetch(url, { signal: timeoutController.signal });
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
        clearTimer();
        onProgress?.({
          file: fileName,
          loadedBytes: buf.byteLength,
          totalBytes,
          ratio: 1,
          bytesPerSecond: null,
          estimatedRemainingSeconds: 0,
        });
        return buf;
      }

      reader = response.body.getReader();
      const chunks: Uint8Array[] = [];
      let loadedBytes = 0;
      const samples: Array<{ t: number; b: number }> = [{ t: performance.now(), b: 0 }];

      for (;;) {
        resetTimer();
        const { done, value } = await reader.read();
        if (done) {
          clearTimer();
          break;
        }
        if (value.byteLength === 0) {
          continue;
        }
        chunks.push(value);
        loadedBytes += value.byteLength;

        const now = performance.now();
        samples.push({ t: now, b: loadedBytes });
        while (samples.length > 2 && now - (samples[0]?.t ?? now) > 6000) {
          samples.shift();
        }

        const oldest = samples[0];
        const elapsedSec = oldest ? (now - oldest.t) / 1000 : 0;
        const deltaBytes = oldest ? loadedBytes - oldest.b : 0;
        let bytesPerSecond: number | null = null;
        let estimatedRemainingSeconds: number | null = null;

        if (elapsedSec >= 1.5 && loadedBytes >= 262_144 && deltaBytes > 0) {
          bytesPerSecond = deltaBytes / elapsedSec;
          if (totalBytes !== null && totalBytes > loadedBytes && bytesPerSecond > 0) {
            estimatedRemainingSeconds = Math.ceil((totalBytes - loadedBytes) / bytesPerSecond);
          }
        }

        onProgress?.({
          file: fileName,
          loadedBytes,
          totalBytes,
          ratio: totalBytes ? Math.min(1, loadedBytes / totalBytes) : null,
          bytesPerSecond,
          estimatedRemainingSeconds,
        });
      }

      if (timeoutState.timedOut) {
        throw new InferenceError(
          'MODEL_LOAD_FAILED',
          `Model download stalled (no data received for ${String(Math.round(inactivityTimeoutMs / 1000))}s). Check your connection and retry.`,
        );
      }
      if (timeoutState.aborted) {
        throw new DOMException('Aborted', 'AbortError');
      }

      const combined = new Uint8Array(loadedBytes);
      let offset = 0;
      for (const chunk of chunks) {
        combined.set(chunk, offset);
        offset += chunk.byteLength;
      }
      return combined.buffer;
    } catch (err) {
      if (timeoutState.timedOut) {
        throw new InferenceError(
          'MODEL_LOAD_FAILED',
          `Model download stalled (no data received for ${String(Math.round(inactivityTimeoutMs / 1000))}s). Check your connection and retry.`,
        );
      }
      if (err instanceof DOMException && err.name === 'AbortError') {
        throw err;
      }
      throw err;
    } finally {
      clearTimer();
      signal.removeEventListener('abort', onParentAbort);
      if (reader) {
        try {
          reader.releaseLock();
        } catch {
          // Reader may already be closed/cancelled
        }
      }
    }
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
  expectedOrtVersion: string = ORT_RUNTIME_VERSION,
): Promise<{ cachedUrls: string[]; addedBytes: number }> {
  const cachedUrls: string[] = [];
  let addedBytes = 0;

  let versionMatches = false;
  try {
    const verResp = await cache.match(ORT_RUNTIME_META_URL);
    if (verResp) {
      const parsed = (await verResp.json()) as { ortVersion?: string };
      versionMatches = parsed.ortVersion === expectedOrtVersion;
    }
  } catch {
    versionMatches = false;
  }

  for (const [rtPath, contentType] of ORT_WASM_RUNTIME_FILES) {
    const rtUrl = new URL(rtPath, origin).href;
    const existing = await cache.match(rtUrl);
    if (existing) {
      const existingBuf = await existing.arrayBuffer();
      if (
        versionMatches &&
        isValidOrtRuntimePayload(rtPath, existing.headers.get('content-type'), existingBuf)
      ) {
        cachedUrls.push(rtUrl);
        continue;
      }
      // Purge poisoned or version-mismatched runtime entry before re-fetching
      await cache.delete(rtUrl);
    }

    let rtResp: Response;
    try {
      rtResp = await fetch(rtUrl, { signal, cache: 'no-store' });
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') {
        throw err;
      }
      throw new InferenceError(
        'MODEL_LOAD_FAILED',
        `Unable to refresh ONNX WASM runtime (${rtPath}) while offline. Connect to update runtime assets; your cached AI model remains preserved.`,
      );
    }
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

  await cache.put(
    ORT_RUNTIME_META_URL,
    new Response(JSON.stringify({ ortVersion: expectedOrtVersion }), {
      headers: { 'Content-Type': 'application/json; charset=utf-8' },
    }),
  );

  return { cachedUrls, addedBytes };
}

export async function loadOrFetchVerifiedModel(options: {
  spec: ModelIntegritySpec;
  baseUrl: string;
  origin: string;
  verifyIntegrity: boolean;
  signal: AbortSignal;
  onProgress?: DownloadProgressCallback;
  inactivityTimeoutMs?: number;
  ortRuntimeVersion?: string;
}): Promise<LoadOrFetchModelResult> {
  const {
    spec,
    baseUrl,
    origin,
    verifyIntegrity,
    signal,
    onProgress,
    inactivityTimeoutMs = DEFAULT_DOWNLOAD_INACTIVITY_TIMEOUT_MS,
    ortRuntimeVersion = ORT_RUNTIME_VERSION,
  } = options;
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
          await ensureCachedOrtWasmRuntime(cache, origin, signal, ortRuntimeVersion);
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
    } catch (err) {
      if (err instanceof InferenceError) {
        throw err;
      }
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
    inactivityTimeoutMs,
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

      const runtimeResult = await ensureCachedOrtWasmRuntime(
        cache,
        origin,
        signal,
        ortRuntimeVersion,
      );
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
