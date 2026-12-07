import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  fetchBufferWithProgress,
  getModelCacheStatus,
  loadOrFetchVerifiedModel,
  removeCachedModel,
  resolveArtifactUrl,
  sha256Hex,
} from './modelCache';
import { isApprovedModelUrl } from './modelManifest';
import { InferenceError, type ModelIntegritySpec } from '../types/inference';

describe('modelCache & security allowlist', () => {
  const origin = 'https://lexsift.pages.dev';

  it('allows only approved local paths and HTTPS Hugging Face / jsDelivr origins', () => {
    expect(isApprovedModelUrl('/local-models/fakespot-roberta-int8/model_int8.onnx', origin)).toBe(
      true,
    );
    expect(
      isApprovedModelUrl(
        'https://huggingface.co/cgupta21/lexsift-roberta-onnx-int8/resolve/main/model_int8.onnx',
        origin,
      ),
    ).toBe(true);
    expect(isApprovedModelUrl('http://huggingface.co/insecure.onnx', origin)).toBe(false);
    expect(isApprovedModelUrl('https://evil.example.com/model.onnx', origin)).toBe(false);
    expect(() =>
      resolveArtifactUrl('https://evil.example.com', 'model_int8.onnx', origin),
    ).toThrowError(InferenceError);
  });

  describe('Cache Storage lifecycle', () => {
    let store: Map<string, Response>;
    let spec: ModelIntegritySpec;
    let payload: Uint8Array;

    beforeEach(async () => {
      store = new Map<string, Response>();
      payload = new TextEncoder().encode('fake-onnx-binary-payload');
      const digest = await sha256Hex(new Uint8Array(payload).buffer);
      spec = {
        modelId: 'fakespot-ai/roberta-base-ai-text-detection-v1',
        revision: 'rev123',
        artifactName: 'model_int8.onnx',
        sha256: digest,
        expectedBytes: payload.byteLength,
      };

      const fakeCache = {
        match: vi.fn((req: string) => Promise.resolve(store.get(req)?.clone())),
        put: vi.fn((req: string, resp: Response) => {
          store.set(req, resp.clone());
          return Promise.resolve();
        }),
        delete: vi.fn((req: string) => Promise.resolve(store.delete(req))),
      };

      vi.stubGlobal('caches', {
        open: vi.fn(() => Promise.resolve(fakeCache)),
      });

      vi.stubGlobal(
        'fetch',
        vi.fn((url: string) => {
          if (url.endsWith('model_int8.onnx')) {
            return Promise.resolve(new Response(payload.slice(0)));
          }
          if (url.endsWith('.mjs')) {
            return Promise.resolve(
              new Response('export default function ortWasm() { return {}; }', {
                headers: { 'Content-Type': 'application/javascript; charset=utf-8' },
              }),
            );
          }
          if (url.endsWith('.wasm')) {
            const wasmBytes = new Uint8Array(32);
            wasmBytes.set([0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00]);
            return Promise.resolve(
              new Response(wasmBytes, {
                headers: { 'Content-Type': 'application/wasm' },
              }),
            );
          }
          return Promise.resolve(new Response('{}'));
        }),
      );

      Object.defineProperty(navigator, 'storage', {
        configurable: true,
        value: {
          estimate: vi.fn(() => Promise.resolve({ usage: 1000, quota: 1_000_000_000 })),
        },
      });
    });

    afterEach(() => {
      vi.restoreAllMocks();
      vi.unstubAllGlobals();
    });

    it('downloads, verifies SHA-256, caches, hits cache, recovers corrupt cache, and removes', async () => {
      const controller = new AbortController();

      // 1. Fresh download
      const first = await loadOrFetchVerifiedModel({
        spec,
        baseUrl: '/local-models/fakespot-roberta-int8',
        origin,
        verifyIntegrity: true,
        signal: controller.signal,
      });
      expect(first.fromCache).toBe(false);
      expect(first.recoveredFromCorruptCache).toBe(false);

      const statusAfterInstall = await getModelCacheStatus(
        spec,
        '/local-models/fakespot-roberta-int8',
        origin,
      );
      expect(statusAfterInstall.installed).toBe(true);
      expect(statusAfterInstall.cachedBytes).toBeGreaterThan(payload.byteLength);

      // 2. Warm cache hit
      const second = await loadOrFetchVerifiedModel({
        spec,
        baseUrl: '/local-models/fakespot-roberta-int8',
        origin,
        verifyIntegrity: true,
        signal: controller.signal,
      });
      expect(second.fromCache).toBe(true);

      // 2b. Poisoned HTML /ort-wasm/ entry is healed without re-downloading model_int8.onnx
      store.set(
        `${origin}/ort-wasm/ort-wasm-simd-threaded.mjs`,
        new Response('<!doctype html><html><body>SPA fallback</body></html>', {
          headers: { 'Content-Type': 'text/html; charset=utf-8' },
        }),
      );
      const healed = await loadOrFetchVerifiedModel({
        spec,
        baseUrl: '/local-models/fakespot-roberta-int8',
        origin,
        verifyIntegrity: true,
        signal: controller.signal,
      });
      expect(healed.fromCache).toBe(true);
      expect(healed.recoveredFromCorruptCache).toBe(false);
      const healedMjs = await store.get(`${origin}/ort-wasm/ort-wasm-simd-threaded.mjs`)?.clone().text();
      expect(healedMjs).toContain('ortWasm');

      // 2c. Runtime version upgrade refreshes /ort-wasm/ without re-downloading model_int8.onnx
      const fetchMock = globalThis.fetch as ReturnType<typeof vi.fn>;
      fetchMock.mockClear();
      const upgraded = await loadOrFetchVerifiedModel({
        spec,
        baseUrl: '/local-models/fakespot-roberta-int8',
        origin,
        verifyIntegrity: true,
        signal: controller.signal,
        ortRuntimeVersion: '9.99.0',
      });
      expect(upgraded.fromCache).toBe(true);
      const fetchedUrls = fetchMock.mock.calls.map((c) => String(c[0]));
      expect(fetchedUrls.some((u) => u.endsWith('model_int8.onnx'))).toBe(false);
      expect(fetchedUrls.some((u) => u.endsWith('.wasm'))).toBe(true);
      expect(second.recoveredFromCorruptCache).toBe(false);

      // 3. Corrupt cached model -> purge & recover
      const modelUrl = resolveArtifactUrl(
        '/local-models/fakespot-roberta-int8',
        spec.artifactName,
        origin,
      );
      store.set(modelUrl, new Response(new TextEncoder().encode('corrupted-bytes-mismatch!')));

      const third = await loadOrFetchVerifiedModel({
        spec,
        baseUrl: '/local-models/fakespot-roberta-int8',
        origin,
        verifyIntegrity: true,
        signal: controller.signal,
      });
      expect(third.fromCache).toBe(false);
      expect(third.recoveredFromCorruptCache).toBe(true);

      // 4. Remove model
      await removeCachedModel(spec, '/local-models/fakespot-roberta-int8', origin);
      const statusAfterRemove = await getModelCacheStatus(
        spec,
        '/local-models/fakespot-roberta-int8',
        origin,
      );
      expect(statusAfterRemove.installed).toBe(false);
    });

    it('rejects download when storage quota is insufficient', async () => {
      Object.defineProperty(navigator, 'storage', {
        configurable: true,
        value: {
          estimate: vi.fn(() => Promise.resolve({ usage: 999, quota: 1000 })),
        },
      });

      await expect(
        loadOrFetchVerifiedModel({
          spec,
          baseUrl: '/local-models/fakespot-roberta-int8',
          origin,
          verifyIntegrity: true,
          signal: new AbortController().signal,
        }),
      ).rejects.toThrowError(/Insufficient browser storage quota/);
    });

    it('falls back gracefully when Cache Storage is unavailable', async () => {
      vi.unstubAllGlobals();
      vi.stubGlobal(
        'fetch',
        vi.fn(() => Promise.resolve(new Response(payload.slice(0)))),
      );
      const status = await getModelCacheStatus(
        spec,
        '/local-models/fakespot-roberta-int8',
        origin,
      );
      expect(status.storageAvailable).toBe(false);
      expect(status.installed).toBe(false);
    });

    it('aborts stalled streams on inactivity timeout while allowing slow progressing streams', async () => {
      // Stalled stream -> rejects
      const stalledStream = new ReadableStream<Uint8Array>({
        start(ctrl) {
          ctrl.enqueue(new Uint8Array([1, 2, 3]));
          // Never enqueues again or closes
        },
      });
      vi.stubGlobal(
        'fetch',
        vi.fn(() => Promise.resolve(new Response(stalledStream))),
      );

      await expect(
        fetchBufferWithProgress(
          `${origin}/local-models/stalled.onnx`,
          'stalled.onnx',
          100,
          new AbortController().signal,
          undefined,
          40,
        ),
      ).rejects.toThrowError(/stalled/i);

      // Slow-but-progressing stream (chunks every 20ms, timeout 80ms) -> succeeds
      const slowStream = new ReadableStream<Uint8Array>({
        async start(ctrl) {
          for (let i = 0; i < 5; i += 1) {
            await new Promise((r) => setTimeout(r, 20));
            ctrl.enqueue(new Uint8Array([i]));
          }
          ctrl.close();
        },
      });
      vi.stubGlobal(
        'fetch',
        vi.fn(() => Promise.resolve(new Response(slowStream))),
      );

      const buf = await fetchBufferWithProgress(
        `${origin}/local-models/slow.onnx`,
        'slow.onnx',
        5,
        new AbortController().signal,
        undefined,
        80,
      );
      expect(buf.byteLength).toBe(5);
    });
  });
});
