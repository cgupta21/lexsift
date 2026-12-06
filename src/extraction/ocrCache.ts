export const OCR_CACHE_NAME = 'lexsift-ocr-cache-v1';
export const OCR_LANG_CODE = 'eng';
export const OCR_LANG_URL = 'https://tessdata.projectnaptha.com/4.0.0/eng.traineddata.gz';
export const OCR_LANG_EXPECTED_BYTES = 10_923_060;

const OCR_RUNTIME_FILES: ReadonlyArray<readonly [string, string]> = [
  ['/ocr-runtime/worker.min.js', 'application/javascript; charset=utf-8'],
  ['/ocr-runtime/tesseract-core-relaxedsimd-lstm.wasm.js', 'application/javascript; charset=utf-8'],
  ['/ocr-runtime/tesseract-core-relaxedsimd-lstm.wasm', 'application/wasm'],
  ['/ocr-runtime/tesseract-core-simd-lstm.wasm.js', 'application/javascript; charset=utf-8'],
  ['/ocr-runtime/tesseract-core-simd-lstm.wasm', 'application/wasm'],
  ['/ocr-runtime/tesseract-core-lstm.wasm.js', 'application/javascript; charset=utf-8'],
  ['/ocr-runtime/tesseract-core-lstm.wasm', 'application/wasm'],
];

export interface OcrCacheStatus {
  readonly storageAvailable: boolean;
  readonly installed: boolean;
  readonly cachedBytes: number;
  readonly langCode: string;
}

export interface OcrInstallProgress {
  readonly loadedBytes: number;
  readonly totalBytes: number;
  readonly ratio: number;
}

export function isApprovedOcrUrl(url: string, origin: string): boolean {
  if (url.startsWith('/ocr-runtime/') || url.startsWith('/ocr-lang/')) {
    return true;
  }
  try {
    const parsed = new URL(url, origin);
    if (parsed.origin === origin) {
      return (
        parsed.pathname.startsWith('/ocr-runtime/') || parsed.pathname.startsWith('/ocr-lang/')
      );
    }
    return (
      parsed.protocol === 'https:' &&
      parsed.hostname === 'tessdata.projectnaptha.com' &&
      parsed.pathname === '/4.0.0/eng.traineddata.gz'
    );
  } catch {
    return false;
  }
}

function getLocalLangCacheUrl(origin: string): string {
  return new URL('/ocr-lang/eng.traineddata.gz', origin).href;
}

export async function getOcrCacheStatus(origin: string): Promise<OcrCacheStatus> {
  if (typeof caches === 'undefined') {
    return {
      storageAvailable: false,
      installed: false,
      cachedBytes: 0,
      langCode: OCR_LANG_CODE,
    };
  }
  try {
    const cache = await caches.open(OCR_CACHE_NAME);
    const langResp = await cache.match(getLocalLangCacheUrl(origin));
    if (!langResp) {
      return {
        storageAvailable: true,
        installed: false,
        cachedBytes: 0,
        langCode: OCR_LANG_CODE,
      };
    }
    const buf = await langResp.arrayBuffer();
    const valid =
      buf.byteLength === OCR_LANG_EXPECTED_BYTES &&
      new Uint8Array(buf)[0] === 0x1f &&
      new Uint8Array(buf)[1] === 0x8b;
    return {
      storageAvailable: true,
      installed: valid,
      cachedBytes: valid ? buf.byteLength : 0,
      langCode: OCR_LANG_CODE,
    };
  } catch {
    return {
      storageAvailable: false,
      installed: false,
      cachedBytes: 0,
      langCode: OCR_LANG_CODE,
    };
  }
}

export async function installOcrLanguageData(options: {
  origin: string;
  signal: AbortSignal;
  onProgress?: (progress: OcrInstallProgress) => void;
}): Promise<void> {
  const { origin, signal, onProgress } = options;
  if (!isApprovedOcrUrl(OCR_LANG_URL, origin)) {
    throw new Error('Blocked unapproved OCR language URL.');
  }

  const response = await fetch(OCR_LANG_URL, { signal });
  if (!response.ok) {
    throw new Error(`HTTP ${String(response.status)} downloading English OCR data.`);
  }

  let buffer: ArrayBuffer;
  if (!response.body) {
    buffer = await response.arrayBuffer();
    onProgress?.({
      loadedBytes: buffer.byteLength,
      totalBytes: OCR_LANG_EXPECTED_BYTES,
      ratio: 1,
    });
  } else {
    const reader = response.body.getReader();
    const chunks: Uint8Array[] = [];
    let loaded = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) {
        break;
      }
      chunks.push(value);
      loaded += value.byteLength;
      onProgress?.({
        loadedBytes: loaded,
        totalBytes: OCR_LANG_EXPECTED_BYTES,
        ratio: Math.min(1, loaded / OCR_LANG_EXPECTED_BYTES),
      });
    }
    const combined = new Uint8Array(loaded);
    let offset = 0;
    for (const chunk of chunks) {
      combined.set(chunk, offset);
      offset += chunk.byteLength;
    }
    buffer = combined.buffer;
  }

  const head = new Uint8Array(buffer);
  if (buffer.byteLength !== OCR_LANG_EXPECTED_BYTES || head[0] !== 0x1f || head[1] !== 0x8b) {
    throw new Error(
      `OCR language integrity check failed (expected ${String(OCR_LANG_EXPECTED_BYTES)} gzip bytes, got ${String(buffer.byteLength)}).`,
    );
  }

  if (typeof caches !== 'undefined') {
    const cache = await caches.open(OCR_CACHE_NAME);
    await cache.put(
      getLocalLangCacheUrl(origin),
      new Response(buffer, {
        headers: { 'Content-Type': 'application/gzip' },
      }),
    );

    for (const [rtPath, contentType] of OCR_RUNTIME_FILES) {
      const rtUrl = new URL(rtPath, origin).href;
      const rtResp = await fetch(rtUrl, { signal });
      if (rtResp.ok) {
        const rtBuf = await rtResp.arrayBuffer();
        await cache.put(rtUrl, new Response(rtBuf, { headers: { 'Content-Type': contentType } }));
      }
    }
  }
}

export async function removeOcrLanguageData(): Promise<void> {
  if (typeof caches === 'undefined') {
    return;
  }
  await caches.delete(OCR_CACHE_NAME);
}
