/**
 * Phase 12F.1 Cross-Browser Same-Origin ONNX Parity & Performance Verification
 * Uses e2e/webkit_same_origin_closure.spec.ts's exact same-origin dist server pattern
 * (zero 119.67 MiB network downloads, zero self-signed cert rejections).
 */
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { chromium, firefox, webkit } from '@playwright/test';

const ROOT = process.cwd();
const BUNDLE_DIR = path.join(ROOT, 'research', 'hf_dist_bundle');
const DIST_LOCAL = path.join(ROOT, 'dist-local-e2e');
const FIXTURES_PATH = path.join(ROOT, 'research', 'fixtures', 'browser_parity_fixtures.json');
const OUT_PATH = path.join(ROOT, 'research', 'results', 'phase12f1', 'cross_browser_parity.json');

const fixtures = JSON.parse(fs.readFileSync(FIXTURES_PATH, 'utf-8'));
const targetIds = [
  'short_human_lt50',
  'markdown_cleaning',
  'unicode_smart_quotes',
  'long_ai_style_ge150',
  'truncated_gt512_tokens',
];
const selectedFixtures = targetIds.map((id) => fixtures.find((f) => f.id === id)).filter(Boolean);

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.webmanifest': 'application/manifest+json; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.ico': 'image/x-icon',
  '.wasm': 'application/wasm',
  '.onnx': 'application/octet-stream',
};

function startServer() {
  let modelHits = 0;
  const server = http.createServer((req, res) => {
    const reqPath = (req.url ?? '/').split('?')[0] ?? '/';
    let filePath;
    if (reqPath.startsWith('/local-models/')) {
      const rel = reqPath.slice('/local-models/'.length).replace(/[^A-Za-z0-9._-]/g, '');
      if (rel === 'model_int8.onnx' && req.method !== 'HEAD') modelHits += 1;
      filePath = path.join(BUNDLE_DIR, rel);
    } else {
      const safeRel = reqPath === '/' ? 'index.html' : reqPath.replace(/^\/+/, '');
      filePath = path.join(DIST_LOCAL, safeRel);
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
        baseUrl: `http://127.0.0.1:${addr.port}`,
        getModelHits: () => modelHits,
        resetHits: () => { modelHits = 0; },
        close: () => new Promise((r) => server.close(() => r())),
      });
    });
  });
}

async function runBrowser(name, browserType, baseUrl, server, viewport, isMobile = false) {
  server.resetHits();
  const browser = await browserType.launch({ headless: true });
  const context = await browser.newContext({ viewport, isMobile, hasTouch: isMobile });
  const page = await context.newPage();
  const consoleErrors = [];
  const pageErrors = [];
  page.on('console', (m) => { if (m.type() === 'error') consoleErrors.push(m.text()); });
  page.on('pageerror', (e) => pageErrors.push(String(e)));

  await page.goto(baseUrl, { waitUntil: 'load' });
  await page.getByRole('button', { name: 'Engine manager' }).click();

  const tLoad0 = Date.now();
  await page.locator('#load-model-btn').click();
  await page.locator('#load-ready-info').waitFor({ state: 'visible', timeout: 120000 });
  const coldLoadMs = Date.now() - tLoad0;
  const hitsAfterColdLoad = server.getModelHits();

  const overflowPx = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);

  await page.getByRole('button', { name: 'Detector' }).click();
  const parityResults = [];
  for (const fx of selectedFixtures) {
    await page.locator('#content').fill(fx.text);
    const t0 = Date.now();
    await page.locator('#analyse').click();
    await page.waitForFunction(
      () => {
        const el = document.querySelector('#result-tag');
        const btn = document.querySelector('#analyse');
        return el && el.textContent && el.textContent.trim() !== 'READY' && btn && !btn.hasAttribute('disabled');
      },
      { timeout: 90000 },
    );
    const inferMs = Date.now() - t0;

    const classification = (await page.locator('#result-tag').innerText()).trim();
    const scoreText = (await page.locator('#stat-ai').innerText().catch(() => '')).trim();
    const rawNum = Number.parseFloat(scoreText.replace(/[^0-9.]/g, ''));
    const parsedScore = Number.isFinite(rawNum) ? (scoreText.includes('%') ? rawNum / 100 : rawNum) : NaN;
    const pythonScore = fx.calibrated_prob_ai ?? null;
    const scoreDiff =
      Number.isFinite(parsedScore) && pythonScore !== null
        ? Math.round(Math.abs(parsedScore - pythonScore) * 10000) / 10000
        : null;

    parityResults.push({
      id: fx.id,
      expectedClass: fx.classification,
      browserClass: classification,
      classMatch: classification.toUpperCase() === String(fx.classification).toUpperCase(),
      pythonScore,
      browserScore: Number.isFinite(parsedScore) ? parsedScore : null,
      scoreDiff,
      inferMs,
    });
  }

  // Warm inference check (repeat long_ai_style_ge150)
  const aiFx = selectedFixtures.find((f) => f.id === 'long_ai_style_ge150');
  await page.locator('#content').fill(aiFx.text);
  const tWarm0 = Date.now();
  await page.locator('#analyse').click();
  await page.waitForFunction(
    () => {
      const el = document.querySelector('#result-tag');
      const btn = document.querySelector('#analyse');
      return el && el.textContent && el.textContent.trim() !== 'READY' && btn && !btn.hasAttribute('disabled');
    },
    { timeout: 60000 },
  );
  const warmAiMs = Date.now() - tWarm0;

  // Verify Cache Storage reuse on reload (zero additional modelHits)
  await page.reload({ waitUntil: 'load' });
  await page.getByRole('button', { name: 'Engine manager' }).click();
  const tReload0 = Date.now();
  await page.locator('#load-model-btn').click();
  await page.locator('#load-ready-info').waitFor({ state: 'visible', timeout: 60000 });
  const warmCacheLoadMs = Date.now() - tReload0;
  const hitsAfterReload = server.getModelHits();

  const heapMb = await page.evaluate(() => {
    const m = performance?.memory;
    return m ? Math.round((m.usedJSHeapSize / (1024 * 1024)) * 100) / 100 : null;
  });

  await browser.close();
  return {
    target: name,
    viewport,
    isMobileEmulated: isMobile,
    coldLoadMs,
    warmCacheLoadMs,
    warmAiMs,
    hitsAfterColdLoad,
    hitsAfterReload,
    cacheReused: hitsAfterReload === hitsAfterColdLoad,
    overflowPx,
    heapMb,
    consoleErrors,
    pageErrors,
    parityResults,
  };
}

async function main() {
  execFileSync(
    process.execPath,
    [path.join(ROOT, 'node_modules/vite/bin/vite.js'), 'build', '--outDir', 'dist-local-e2e'],
    {
      stdio: 'pipe',
      env: { ...process.env, VITE_ENABLE_EXPERIMENTAL_INFERENCE: 'true', VITE_MODEL_BASE_URL: '/local-models' },
    },
  );

  const server = await startServer();
  try {
    const results = [];
    results.push(await runBrowser('chromium_desktop', chromium, server.baseUrl, server, { width: 1280, height: 800 }, false));
    results.push(await runBrowser('chromium_mobile_emulated', chromium, server.baseUrl, server, { width: 390, height: 844 }, true));
    results.push(await runBrowser('firefox_desktop', firefox, server.baseUrl, server, { width: 1280, height: 800 }, false));
    results.push(await runBrowser('webkit_desktop', webkit, server.baseUrl, server, { width: 1280, height: 800 }, false));

    fs.mkdirSync(path.dirname(OUT_PATH), { recursive: true });
    fs.writeFileSync(OUT_PATH, JSON.stringify({ generatedAt: new Date().toISOString(), results }, null, 2));
    console.log('CROSS-BROWSER PARITY COMPLETE:', JSON.stringify(results.map((r) => ({
      target: r.target,
      coldLoadMs: r.coldLoadMs,
      warmCacheLoadMs: r.warmCacheLoadMs,
      warmAiMs: r.warmAiMs,
      cacheReused: r.cacheReused,
      overflowPx: r.overflowPx,
      heapMb: r.heapMb,
      errors: r.consoleErrors.length + r.pageErrors.length,
      allClassMatch: r.parityResults.every((p) => p.classMatch),
      maxScoreDiff: Math.max(...r.parityResults.map((p) => p.scoreDiff ?? 0)),
    })), null, 2));
  } finally {
    await server.close();
    fs.rmSync(DIST_LOCAL, { recursive: true, force: true });
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
