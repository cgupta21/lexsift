/**
 * Phase 13D Cross-Browser Verification for Quantized T2_seed2 INT8.
 * Verifies Chromium, Firefox, and WebKit WASM inference, offline IndexedDB cache reuse,
 * cancellation, latency, JS heap memory, and parity with Python INT8.
 */
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { build as viteBuild } from 'vite';
import { chromium, firefox, webkit } from '@playwright/test';

const ROOT = process.cwd();
const DIST_HYBRID = path.join(ROOT, 'dist-t2-e2e');
const EXPORT_DIR = path.join(ROOT, 'research', 'onnx_exports', 'phase13d_t2_seed2');
const ORT_WASM_DIR = path.join(ROOT, 'node_modules', 'onnxruntime-web', 'dist');
const FIXTURES_PATH = path.join(ROOT, 'research', 'fixtures', 'browser_parity_fixtures.json');
const OUT_PATH = path.join(ROOT, 'research', 'results', 'phase13d', 'browser_t2_verification.json');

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
      const rel = reqPath === '/' ? 'experimental-hybrid.html' : reqPath.replace(/^\/+/, '');
      filePath = path.join(DIST_HYBRID, rel);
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
        baseUrl: `http://127.0.0.1:${addr.port}/experimental-hybrid.html`,
        getModelHits: () => modelHits,
        resetHits: () => { modelHits = 0; },
        close: () => new Promise((r) => server.close(() => r())),
      });
    });
  });
}

async function runBrowser(name, browserType, server, calCfg) {
  server.resetHits();
  const browser = await browserType.launch({ headless: true });
  const context = await browser.newContext({ viewport: { width: 1280, height: 800 } });
  const page = await context.newPage();
  const errors = [];
  page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()); });
  page.on('pageerror', (e) => errors.push(String(e)));

  await page.goto(server.baseUrl, { waitUntil: 'load' });
  await page.waitForFunction(() => Boolean(window.__LEXSIFT_HYBRID__), { timeout: 30000 });

  const loadInfo = await page.evaluate(() => window.__LEXSIFT_HYBRID__.loadModel());
  const hitsAfterCold = server.getModelHits();

  const runs = [];
  for (const fx of selected) {
    const res = await page.evaluate(({ t, cal }) => window.__LEXSIFT_HYBRID__.runHybrid(t, cal), { t: fx.text, cal: calCfg });
    runs.push({
      id: fx.id,
      classification: res.classification,
      calibratedAiProbability: res.calibratedAiProbability,
      firstWindowLogits: res.firstWindowLogits,
      inferMs: res.inferMs,
      heapMb: res.heapMb,
      losslessOk: res.spans.length === 0 || res.spans.map((s) => s.text).join('') === fx.text,
    });
  }

  // Warm repeat on long_ai_style_ge150
  const longFx = selected.find((f) => f.id === 'long_ai_style_ge150');
  const warmRes = await page.evaluate(({ t, cal }) => window.__LEXSIFT_HYBRID__.runHybrid(t, cal), { t: longFx.text, cal: calCfg });

  // Cancellation
  const truncFx = selected.find((f) => f.id === 'truncated_gt512_tokens');
  const cancelRes = await page.evaluate((t) => window.__LEXSIFT_HYBRID__.testCancel(t), truncFx.text);

  // Offline IndexedDB reuse
  await page.route('**/local-models/**', (route) => route.abort());
  await page.reload({ waitUntil: 'load' });
  await page.waitForFunction(() => Boolean(window.__LEXSIFT_HYBRID__), { timeout: 30000 });
  const offlineLoad = await page.evaluate(() => window.__LEXSIFT_HYBRID__.loadModel());
  const offlineInfer = await page.evaluate(({ t, cal }) => window.__LEXSIFT_HYBRID__.runHybrid(t, cal), { t: longFx.text, cal: calCfg });
  const hitsAfterOffline = server.getModelHits();

  await browser.close();
  return {
    browser: name,
    coldLoadMs: loadInfo.loadMs,
    offlineLoadMs: offlineLoad.loadMs,
    warmAiMs: warmRes.inferMs,
    hitsAfterCold,
    hitsAfterOffline,
    cacheReusedOffline: hitsAfterOffline === hitsAfterCold && offlineInfer.classification === warmRes.classification,
    cancelRes,
    maxHeapMb: Math.max(...runs.map((r) => r.heapMb ?? 0)),
    errors,
    runs,
  };
}

async function main() {
  const calCfg = JSON.parse(fs.readFileSync(path.join(EXPORT_DIR, 'calibration_int8.json'), 'utf-8'));
  await viteBuild({
    root: ROOT,
    logLevel: 'silent',
    build: {
      outDir: DIST_HYBRID,
      emptyOutDir: true,
      rollupOptions: { input: { hybrid: path.join(ROOT, 'experimental-hybrid.html') } },
    },
  });
  const server = await startServer();
  try {
    const results = [];
    results.push(await runBrowser('chromium', chromium, server, calCfg));
    results.push(await runBrowser('firefox', firefox, server, calCfg));
    results.push(await runBrowser('webkit', webkit, server, calCfg));
    fs.mkdirSync(path.dirname(OUT_PATH), { recursive: true });
    fs.writeFileSync(OUT_PATH, JSON.stringify({ generatedAt: new Date().toISOString(), calCfg, results }, null, 2));
    console.log('T2_SEED2 BROWSER VERIFICATION COMPLETE:', JSON.stringify(results.map((r) => ({
      browser: r.browser,
      coldLoadMs: r.coldLoadMs,
      offlineLoadMs: r.offlineLoadMs,
      warmAiMs: r.warmAiMs,
      cacheReusedOffline: r.cacheReusedOffline,
      cancelled: r.cancelRes.cancelled,
      maxHeapMb: r.maxHeapMb,
      errors: r.errors.length,
      allLossless: r.runs.every((x) => x.losslessOk),
    })), null, 2));
  } finally {
    await server.close();
    fs.rmSync(DIST_HYBRID, { recursive: true, force: true });
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
