/**
 * Phase 12F.1B Actual Cross-Browser Hybrid Execution & Parity Verification
 * Executes the complete experimental hybrid inference pipeline inside Chromium,
 * Firefox, and WebKit using Vite programmatic build + same-origin model/WASM server.
 */
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { build as viteBuild } from 'vite';
import { chromium, firefox, webkit } from '@playwright/test';

const ROOT = process.cwd();
const DIST_HYBRID = path.join(ROOT, 'dist-hybrid-e2e');
const BUNDLE_DIR = path.join(ROOT, 'research', 'hf_dist_bundle');
const ORT_WASM_DIR = path.join(ROOT, 'node_modules', 'onnxruntime-web', 'dist');
const REF_PATH = path.join(ROOT, 'research', 'results', 'phase12f1', 'hybrid_py_reference.json');
const OUT_PATH = path.join(ROOT, 'research', 'results', 'phase12f1b', 'browser_hybrid_verification.json');

const refs = JSON.parse(fs.readFileSync(REF_PATH, 'utf-8'));

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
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
      filePath = path.join(BUNDLE_DIR, rel);
    } else if (reqPath.startsWith('/ort-wasm/')) {
      const rel = path.basename(reqPath);
      filePath = path.join(ORT_WASM_DIR, rel);
    } else {
      const safeRel = reqPath === '/' ? 'experimental-hybrid.html' : reqPath.replace(/^\/+/, '');
      filePath = path.join(DIST_HYBRID, safeRel);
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

function stats(arr) {
  const s = [...arr].sort((a, b) => a - b);
  const n = s.length;
  return {
    n,
    meanMs: Math.round((s.reduce((a, b) => a + b, 0) / Math.max(1, n)) * 100) / 100,
    p50Ms: s[Math.floor(n / 2)] ?? 0,
    p95Ms: s[Math.min(n - 1, Math.floor(n * 0.95))] ?? 0,
  };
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
  await page.waitForFunction(() => Boolean(window.__LEXSIFT_HYBRID__), { timeout: 30000 });

  const loadInfo = await page.evaluate(() => window.__LEXSIFT_HYBRID__.loadModel());
  const hitsAfterCold = server.getModelHits();

  const parity = [];
  const fixedTimes = [];
  const hybridTimes = [];

  for (const ref of refs) {
    const fixed = await page.evaluate((t) => window.__LEXSIFT_HYBRID__.runFixed510(t), ref.text);
    const hybrid = await page.evaluate((t) => window.__LEXSIFT_HYBRID__.runHybrid(t), ref.text);
    fixedTimes.push(fixed.inferMs);
    hybridTimes.push(hybrid.inferMs);

    const scoreDiff =
      hybrid.calibratedAiProbability !== null
        ? Math.round(Math.abs(hybrid.calibratedAiProbability - ref.calibratedAiProb) * 10000) / 10000
        : null;
    const offsetsMatch =
      hybrid.passages.length === ref.passages.length &&
      hybrid.passages.every((p, i) => p.startOffset === ref.passages[i].startOffset && p.endOffset === ref.passages[i].endOffset);

    parity.push({
      id: ref.id,
      pyClass: ref.classification,
      jsClass: hybrid.classification,
      pyProb: ref.calibratedAiProb,
      jsProb: hybrid.calibratedAiProbability,
      scoreDiff,
      docWindowsMatch: hybrid.docWindowsRun === ref.docWindowsRun,
      reusedMatch: hybrid.passageWindowsReused === ref.passageWindowsReused,
      offsetsMatch,
      losslessOk: hybrid.spans.map((s) => s.text).join('') === ref.text,
      fixedMs: fixed.inferMs,
      hybridMs: hybrid.inferMs,
      heapMb: hybrid.heapMb,
    });
  }

  // Cancellation test
  const truncRef = refs.find((r) => r.id === 'truncated_gt512_tokens');
  const cancelRes = await page.evaluate((t) => window.__LEXSIFT_HYBRID__.testCancel(t), truncRef.text);

  // Offline cache reuse verification (block all /local-models/* network requests)
  await page.route('**/local-models/**', (route) => route.abort());
  await page.reload({ waitUntil: 'load' });
  await page.waitForFunction(() => Boolean(window.__LEXSIFT_HYBRID__), { timeout: 30000 });
  const offlineLoad = await page.evaluate(() => window.__LEXSIFT_HYBRID__.loadModel());
  const longRef = refs.find((r) => r.id === 'long_ai_style_ge150');
  const offlineInfer = await page.evaluate((t) => window.__LEXSIFT_HYBRID__.runHybrid(t), longRef.text);
  const hitsAfterOffline = server.getModelHits();

  await browser.close();
  return {
    browser: name,
    coldLoadMs: loadInfo.loadMs,
    offlineLoadMs: offlineLoad.loadMs,
    hitsAfterCold,
    hitsAfterOffline,
    cacheReusedOffline: hitsAfterOffline === hitsAfterCold && offlineInfer.classification === 'AI-like',
    cancelRes,
    fixedLatency: stats(fixedTimes),
    hybridLatency: stats(hybridTimes),
    maxHeapMb: Math.max(...parity.map((p) => p.heapMb ?? 0)),
    errors,
    parity,
  };
}

async function main() {
  await viteBuild({
    root: ROOT,
    logLevel: 'silent',
    build: {
      outDir: DIST_HYBRID,
      emptyOutDir: true,
      rollupOptions: {
        input: { hybrid: path.join(ROOT, 'experimental-hybrid.html') },
      },
    },
  });

  const server = await startServer();
  try {
    const results = [];
    results.push(await runBrowser('chromium', chromium, server));
    results.push(await runBrowser('firefox', firefox, server));
    results.push(await runBrowser('webkit', webkit, server));

    fs.mkdirSync(path.dirname(OUT_PATH), { recursive: true });
    fs.writeFileSync(OUT_PATH, JSON.stringify({ generatedAt: new Date().toISOString(), results }, null, 2));
    console.log('BROWSER HYBRID VERIFICATION COMPLETE:', JSON.stringify(results.map((r) => ({
      browser: r.browser,
      coldLoadMs: r.coldLoadMs,
      offlineLoadMs: r.offlineLoadMs,
      cacheReusedOffline: r.cacheReusedOffline,
      cancelled: r.cancelRes.cancelled,
      fixedMeanMs: r.fixedLatency.meanMs,
      hybridMeanMs: r.hybridLatency.meanMs,
      maxHeapMb: r.maxHeapMb,
      errors: r.errors.length,
      allOffsetsMatch: r.parity.every((p) => p.offsetsMatch && p.losslessOk),
      maxScoreDiff: Math.max(...r.parity.map((p) => p.scoreDiff ?? 0)),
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
