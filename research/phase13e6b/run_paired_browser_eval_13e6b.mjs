/**
 * Phase 13E.6B Authoritative Paired Chromium WASM Document-Only Validation.
 * Evaluates v1.0.0-beta.5 (baseline) vs frozen T2_seed2 document-only candidate
 * on all frozen Phase 13E.6B records (+ 100 original human texts + 20 dialogue stress controls).
 */
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { build as viteBuild } from 'vite';
import { chromium } from '@playwright/test';

const ROOT = process.cwd();
const DIST_PAIRED = path.join(ROOT, 'dist-13e6b-paired');
const PROD_MODEL_DIR = path.join(ROOT, 'research', 'hf_dist_bundle');
const CAND_MODEL_DIR = path.join(ROOT, 'research', 'onnx_exports', 'phase13d_t2_seed2');
const ORT_WASM_DIR = path.join(ROOT, 'node_modules', 'onnxruntime-web', 'dist');
const P13E6B_DIR = path.join(ROOT, 'research', 'datasets', 'phase13e6b_holdout');
const OUT_DIR = path.join(ROOT, 'research', 'results', 'phase13e6b');
const CKPT_DIR = path.join(OUT_DIR, 'checkpoints');
const CKPT_JSONL = path.join(CKPT_DIR, 'paired_browser_eval.jsonl');
const ORIG_CKPT_JSONL = path.join(CKPT_DIR, 'ai_assisted_originals_eval.jsonl');
const STRESS_CKPT_JSONL = path.join(CKPT_DIR, 'dialogue_stress_eval.jsonl');
const LOAD_META_JSON = path.join(OUT_DIR, 'browser_load_meta.json');

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.wasm': 'application/wasm',
  '.onnx': 'application/octet-stream',
};

function loadJsonl(filePath) {
  if (!fs.existsSync(filePath)) return [];
  return fs
    .readFileSync(filePath, 'utf-8')
    .split(/\r?\n/)
    .filter((l) => l.trim().length > 0)
    .map((l) => JSON.parse(l));
}

function startServer() {
  const server = http.createServer((req, res) => {
    const reqPath = (req.url ?? '/').split('?')[0] ?? '/';
    let filePath;
    if (reqPath.startsWith('/local-models/prod/')) {
      filePath = path.join(PROD_MODEL_DIR, path.basename(reqPath));
    } else if (reqPath.startsWith('/local-models/cand/')) {
      filePath = path.join(CAND_MODEL_DIR, path.basename(reqPath));
    } else if (reqPath.startsWith('/ort-wasm/')) {
      filePath = path.join(ORT_WASM_DIR, path.basename(reqPath));
    } else {
      const rel = reqPath === '/' ? 'experimental-paired-13e6b.html' : reqPath.replace(/^\/+/, '');
      filePath = path.join(DIST_PAIRED, rel);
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
        baseUrl: `http://127.0.0.1:${addr.port}/experimental-paired-13e6b.html`,
        close: () => new Promise((r) => server.close(() => r())),
      });
    });
  });
}

async function main() {
  fs.mkdirSync(CKPT_DIR, { recursive: true });
  await viteBuild({
    root: ROOT,
    logLevel: 'silent',
    build: {
      outDir: DIST_PAIRED,
      emptyOutDir: true,
      rollupOptions: { input: path.join(ROOT, 'experimental-paired-13e6b.html') },
    },
  });

  const human = loadJsonl(path.join(P13E6B_DIR, 'phase13e6b_human.jsonl'));
  const ai = loadJsonl(path.join(P13E6B_DIR, 'phase13e6b_ai.jsonl'));
  const assist = loadJsonl(path.join(P13E6B_DIR, 'phase13e6b_ai_assisted.jsonl'));
  const stress = loadJsonl(path.join(P13E6B_DIR, 'phase13e6b_dialogue_stress.jsonl'));
  const allRecords = [...human, ...ai, ...assist];

  const doneMain = new Set(loadJsonl(CKPT_JSONL).map((r) => r.id));
  const doneOrig = new Set(loadJsonl(ORIG_CKPT_JSONL).map((r) => r.id));
  const doneStress = new Set(loadJsonl(STRESS_CKPT_JSONL).map((r) => r.id));
  console.log(`13E6B Holdout loaded: main=${allRecords.length}, done=${doneMain.size}, stress=${stress.length}`);

  const server = await startServer();
  const browser = await chromium.launch({ headless: true });
  const context = await browser.newContext({ viewport: { width: 1280, height: 800 } });
  const page = await context.newPage();
  const consoleErrors = [];
  page.on('console', (m) => { if (m.type() === 'error') consoleErrors.push(m.text()); });
  page.on('pageerror', (e) => consoleErrors.push(String(e)));

  try {
    await page.goto(server.baseUrl, { waitUntil: 'load' });
    await page.waitForFunction(() => Boolean(window.__LEXSIFT_PAIRED_13E6B__), { timeout: 30000 });

    const loadMeta = await page.evaluate(() => window.__LEXSIFT_PAIRED_13E6B__.loadBoth());
    fs.writeFileSync(LOAD_META_JSON, JSON.stringify({ ...loadMeta, consoleErrorCount: consoleErrors.length }, null, 2));
    console.log('13E6B Cold load complete:', JSON.stringify(loadMeta));

    const tStart = Date.now();
    let processedThisRun = 0;

    for (const rec of allRecords) {
      if (doneMain.has(rec.id)) continue;
      const res = await page.evaluate((txt) => window.__LEXSIFT_PAIRED_13E6B__.evalPaired(txt), rec.text);
      const outRow = {
        id: rec.id,
        authorship_category: rec.authorship_category,
        label: rec.label ?? null,
        writing_style: rec.writing_style ?? null,
        safety_subgroup: rec.safety_subgroup ?? null,
        word_count: rec.word_count ?? null,
        edit_level: rec.edit_level ?? null,
        provenance: rec.provenance ?? {},
        baseline: res.baseline,
        candidate: res.candidate,
        heapMb: res.heapMb,
      };
      fs.appendFileSync(CKPT_JSONL, JSON.stringify(outRow) + '\n', 'utf-8');
      doneMain.add(rec.id);
      processedThisRun += 1;

      if (doneMain.size % 100 === 0 || doneMain.size === allRecords.length) {
        const elapsedSec = (Date.now() - tStart) / 1000;
        const rate = processedThisRun / Math.max(1, elapsedSec);
        const rem = (allRecords.length - doneMain.size) / Math.max(0.01, rate);
        console.log(`[13E6B-MAIN] ${doneMain.size}/${allRecords.length} (${rec.authorship_category}) | ${rate.toFixed(2)} rec/s | ETA ${(rem / 60).toFixed(1)} min | errors=${consoleErrors.length}`);
      }
    }

    for (const rec of assist) {
      if (doneOrig.has(rec.id) || !rec.original_human_text) continue;
      const res = await page.evaluate((txt) => window.__LEXSIFT_PAIRED_13E6B__.evalPaired(txt), rec.original_human_text);
      fs.appendFileSync(ORIG_CKPT_JSONL, JSON.stringify({ id: rec.id, edit_level: rec.edit_level, baseline: res.baseline, candidate: res.candidate }) + '\n', 'utf-8');
      doneOrig.add(rec.id);
    }

    for (const rec of stress) {
      if (doneStress.has(rec.id)) continue;
      const res = await page.evaluate((txt) => window.__LEXSIFT_PAIRED_13E6B__.evalPaired(txt), rec.text);
      fs.appendFileSync(STRESS_CKPT_JSONL, JSON.stringify({ id: rec.id, stress_variant: rec.stress_variant, baseline: res.baseline, candidate: res.candidate }) + '\n', 'utf-8');
      doneStress.add(rec.id);
    }

    await page.evaluate(() => window.__LEXSIFT_PAIRED_13E6B__.disposeBoth());
    console.log(`13E6B PAIRED EVAL COMPLETE: main=${doneMain.size}/${allRecords.length}, orig=${doneOrig.size}/${assist.length}, stress=${doneStress.size}/${stress.length}, errors=${consoleErrors.length}`);
  } finally {
    await browser.close();
    await server.close();
  }
}

main().catch((err) => { console.error(err); process.exit(1); });
