const SHELL_CACHE_NAME = 'lexsift-shell-v1';
const MODEL_CACHE_NAME = 'lexsift-model-cache-v1';
const OCR_CACHE_NAME = 'lexsift-ocr-cache-v1';

const APP_SHELL_URLS = [
  '/',
  '/index.html',
  '/manifest.webmanifest',
  '/model-manifest.json',
  '/assets/logo-mark.svg',
  '/assets/favicon.svg',
  '/assets/favicon.ico',
  '/assets/apple-touch-icon.png',
];

async function precacheShell() {
  const cache = await caches.open(SHELL_CACHE_NAME);
  await cache.addAll(APP_SHELL_URLS);
  try {
    const htmlResp = await cache.match('/index.html');
    if (htmlResp) {
      const html = await htmlResp.text();
      const assetUrls = new Set();
      const regex = /["'](\/assets\/[^"']+)["']/g;
      let match = regex.exec(html);
      while (match !== null) {
        if (match[1]) {
          assetUrls.add(match[1]);
        }
        match = regex.exec(html);
      }
      if (assetUrls.size > 0) {
        await cache.addAll(Array.from(assetUrls));
      }
      // Also precache extraction worker & PDF worker chunks referenced by JS bundles (never ORT WASM)
      const extraAssetUrls = new Set();
      const indexAsset = Array.from(assetUrls).find((u) => /\/assets\/index-[^/]+\.js$/.test(u));
      if (indexAsset) {
        const idxResp = await cache.match(indexAsset);
        if (idxResp) {
          const idxJs = await idxResp.text();
          const workerRe = /["'](?:\.\/|\/)?(?:assets\/)?((?:extractionWorker|pdf|pdf\.worker)-[A-Za-z0-9_-]+\.(?:js|mjs))["']/g;
          let m = workerRe.exec(idxJs);
          while (m !== null) {
            if (m[1]) {
              extraAssetUrls.add(`/assets/${m[1]}`);
            }
            m = workerRe.exec(idxJs);
          }
        }
      }
      if (extraAssetUrls.size > 0) {
        await cache.addAll(Array.from(extraAssetUrls));
        const extWorkerAsset = Array.from(extraAssetUrls).find((u) =>
          /\/assets\/extractionWorker-[^/]+\.js$/.test(u),
        );
        if (extWorkerAsset) {
          const extResp = await cache.match(extWorkerAsset);
          if (extResp) {
            const extJs = await extResp.text();
            const pdfWRe = /["'](?:\.\/|\/)?(?:assets\/)?(pdf\.worker-[A-Za-z0-9_-]+\.(?:js|mjs))["']/g;
            let pm = pdfWRe.exec(extJs);
            const pdfWorkerUrls = new Set();
            while (pm !== null) {
              if (pm[1]) {
                pdfWorkerUrls.add(`/assets/${pm[1]}`);
              }
              pm = pdfWRe.exec(extJs);
            }
            if (pdfWorkerUrls.size > 0) {
              await cache.addAll(Array.from(pdfWorkerUrls));
            }
          }
        }
      }
    }
  } catch {
    // Ignore non-fatal precache parse errors
  }
}

self.addEventListener('install', (event) => {
  event.waitUntil(precacheShell().then(() => self.skipWaiting()));
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches
      .keys()
      .then((keys) =>
        Promise.all(
          keys
            .filter(
              (key) => key.startsWith('lexsift-shell-') && key !== SHELL_CACHE_NAME,
            )
            .map((key) => caches.delete(key)),
        ),
      )
      .then(() => self.clients.claim()),
  );
});

self.addEventListener('fetch', (event) => {
  const { request } = event;
  if (request.method !== 'GET') {
    return;
  }

  const url = new URL(request.url);
  if (url.origin !== self.location.origin) {
    return;
  }

  if (url.pathname.startsWith('/ocr-lang/') || url.pathname.startsWith('/ocr-runtime/')) {
    event.respondWith(
      caches.open(OCR_CACHE_NAME).then((cache) =>
        cache.match(request.url, { ignoreSearch: true }).then((cached) => {
          if (cached) {
            return cached;
          }
          return fetch(request);
        }),
      ),
    );
    return;
  }

  // Never auto-cache 119.67 MB model weights or 14.16 MB WASM runtime on initial page load;
  // serve /local-models/ and /ort-wasm/ from MODEL_CACHE_NAME only if explicitly installed.
  if (url.pathname.startsWith('/local-models/') || url.pathname.startsWith('/ort-wasm/')) {
    event.respondWith(
      caches.open(MODEL_CACHE_NAME).then((cache) =>
        cache.match(request.url, { ignoreSearch: true }).then((cached) => {
          if (cached) {
            return cached;
          }
          return fetch(request);
        }),
      ),
    );
    return;
  }

  // App-shell & bundled WASM/JS/CSS: network-first with shell cache fallback
  event.respondWith(
    fetch(request)
      .then((networkResp) => {
        if (
          networkResp.ok &&
          (url.pathname.startsWith('/assets/') ||
            url.pathname === '/' ||
            url.pathname === '/index.html' ||
            url.pathname.startsWith('/ort-wasm/'))
        ) {
          const clone = networkResp.clone();
          void caches.open(SHELL_CACHE_NAME).then((cache) => cache.put(request, clone));
        }
        return networkResp;
      })
      .catch(async () => {
        const shellCache = await caches.open(SHELL_CACHE_NAME);
        const cached = await shellCache.match(request.url, { ignoreSearch: true });
        if (cached) {
          return cached;
        }
        if (request.mode === 'navigate') {
          const fallback = await shellCache.match('/index.html');
          if (fallback) {
            return fallback;
          }
        }
        return new Response('Offline', { status: 503, statusText: 'Offline' });
      }),
  );
});
