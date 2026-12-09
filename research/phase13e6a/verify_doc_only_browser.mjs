/**
 * Phase 13E.6A Cross-Browser Smoke Test for Document-Only T2_seed2 Worker.
 * Verifies Chromium, Firefox, and WebKit WASM inference, Cache Storage reuse,
 * SHA-256 integrity mismatch rejection, and warm inference latency.
 */
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { build as viteBuild } from 'vite';
import { chromium, firefox, webkit } from '@playwright/test';

const ROOT = process.cwd();
const DIST_DOC = path.join(ROOT, 'dist-13e6a-doc-only');
const EXPORT_DIR = path.join(ROOT, 'research', 'onnx_exports', 'phase13d_t2_seed2');
const ORT_WASM_DIR = path.join(ROOT, 'node_modules', 'onnxruntime-web', 'dist');
const FIXTURES_PATH = path.join(ROOT, 'research', 'fixtures', 'browser_parity_fixtures.json');
const OUT_PATH = path.join(ROOT, 'research', 'results', 'phase13e6a', 'doc_only_browser_verification.json');

const fixtures = JSON.parse(fs.readFileSync(FIXTURES_PATH, 'utf-8'));
const targetIds = ['short_human_lt50', 'markdown_cleaning', 'unicode_smart_quotes', 'long_ai_style_ge150', 'truncated_gt512_tokens'];
const selected = targetIds.map((id) => fixtures.find((f) => f.id === id)).filter(Boolean);

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.wasm': 'application/wasm',
  '.onnx': 'application/octet-stream',
};

function startServer() {
  let modelHits = 0;
  const server = http.createServer((req, res) => {
    const reqPath = (req.url ?? '/').split('?')[0] ?? '/';
    let filePath;
    if (reqPath.startsWith('/local-models/')) {
      const rel = path.basename(reqPath);
      if (rel === 'model_int8.onnx' && req.method !== 'HEAD') modelHits += 1;
      filePath = path.join(EXPORT_DIR, rel);
    } else if (reqPath.startsWith('/ort-wasm/')) {
      filePath = path.join(ORT_WASM_DIR, path.basename(reqPath));
    } else {
      const rel = reqPath === '/' ? 'experimental-doc-only.html' : reqPath.replace(/^\/+/, '');
      filePath = path.join(DIST_DOC, rel);
    }
    if (!fs.existsSync(filePath) || fs.statSync(filePath).isDirectory()) {
      res.writeHead(404);
      return res.end('Not found');
    }
    const stat = fs.statSync(filePath);
    const ext = path.extname(filePath).toLowerCase();
    res.writeHead(200, {
      'Content-Type': MIME[ext] ?? 'application/octet-stream',
      'Content-Length': String(stat.size),
      'Cache-Control': 'no-store',
    });
    if (req.method === 'HEAD') return res.end();
    fs.createReadStream(filePath).pipe(res);
  });
  return new Promise((resolve) => {
    server.listen(0, '127.0.0.1', () => {
      const addr = server.address();
      resolve({
        baseUrl: `http://127.0.0.1:${addr.port}/experimental-doc-only.html`,
        getModelHits: () => modelHits,
        resetHits: () => { modelHits = 0; },
        close: () => new Promise((r) => server.close(() => r())),
      });
    });
  });
}

async function runBrowser(name, browserType, server) {
  server.resetHits();
  const browser = await browserType.launch({ headless: true });
  const context = await browser.newContext({ viewport: { width: 1280, height: 800 } });
  const page = await context.newPage();
  const errors = [];
  page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()); });
  page.on('pageerror', (e) => errors.push(String(e)));

  await page.goto(server.baseUrl, { waitUntil: 'load' });
  await page.waitForFunction(() => Boolean(window.__LEXSIFT_DOC_ONLY__), { timeout: 30000 });

  const coldLoad = await page.evaluate(() => window.__LEXSIFT_DOC_ONLY__.loadModel());
  const hitsAfterCold = server.getModelHits();

  const runs = [];
  for (const fx of selected) {
    const res = await page.evaluate((t) => window.__LEXSIFT_DOC_ONLY__.runDocOnly(t), fx.text);
    runs.push({
      id: fx.id,
      classification: res.classification,
      calibratedAiProbability: res.calibratedAiProbability,
      docWindowsRun: res.docWindowsRun,
      totalMs: res.totalMs,
      hasPassagesKey: 'passages' in res,
    });
  }

  await page.evaluate(() => window.__LEXSIFT_DOC_ONLY__.dispose());
  await page.route('**/local-models/**', (route) => route.abort());
  const offlineLoad = await page.evaluate(() => window.__LEXSIFT_DOC_ONLY__.loadModel());
  const hitsAfterOffline = server.getModelHits();
  await page.unroute('**/local-models/**');

  const integrityCheck = await page.evaluate(() => window.__LEXSIFT_DOC_ONLY__.testIntegrityMismatch());
  await page.evaluate(() => window.__LEXSIFT_DOC_ONLY__.dispose());
  await browser.close();

  const warmMs = runs.map((r) => r.totalMs);
  return {
    browser: name,
    coldLoadMs: coldLoad.loadMs,
    offlineLoadMs: offlineLoad.loadMs,
    cacheReusedOffline: Boolean(offlineLoad.fromCache) && hitsAfterCold === 1 && hitsAfterOffline === 1,
    integrityRejected: integrityCheck.rejected,
    meanWarmMs: Math.round((warmMs.reduce((a, b) => a + b, 0) / warmMs.length) * 100) / 100,
    noPassageExposure: runs.every((r) => !r.hasPassagesKey),
    consoleErrorCount: errors.length,
    runs,
  };
}

async function main() {
  fs.mkdirSync(path.dirname(OUT_PATH), { recursive: true });
  await viteBuild({
    root: ROOT,
    logLevel: 'silent',
    build: {
      outDir: DIST_DOC,
      emptyOutDir: true,
      rollupOptions: { input: path.join(ROOT, 'experimental-doc-only.html') },
    },
  });
  const server = await startServer();
  try {
    const results = {};
    for (const [name, btype] of [['chromium', chromium], ['firefox', firefox], ['webkit', webkit]]) {
      results[name] = await runBrowser(name, btype, server);
    }
    fs.writeFileSync(OUT_PATH, JSON.stringify(results, null, 2));
    console.log(JSON.stringify(results, null, 2));
  } finally {
    await server.close();
  }
}

main().catch((err) => { console.error(err); process.exit(1); });
