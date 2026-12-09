/**
 * Phase 12F.2 Authoritative Browser WASM Paired Holdout Evaluator.
 * Evaluates frozen beta.5 vs frozen hybrid_510_adap256_lex013 inside headless Chromium
 * ONNX Runtime Web WASM on all frozen independent holdout records, checkpointed per sample.
 */
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { build as viteBuild } from 'vite';
import { chromium } from '@playwright/test';

const ROOT = process.cwd();
const DIST_EVAL = path.join(ROOT, 'dist-paired-eval');
const BUNDLE_DIR = path.join(ROOT, 'research', 'hf_dist_bundle');
const ORT_WASM_DIR = path.join(ROOT, 'node_modules', 'onnxruntime-web', 'dist');
const HOLDOUT_DIR = path.join(ROOT, 'research', 'datasets', 'phase12f_holdout');
const HUMAN_JSONL = path.join(HOLDOUT_DIR, 'independent_human_holdout.jsonl');
const AI_JSONL = path.join(HOLDOUT_DIR, 'independent_ai_holdout.jsonl');
const CKPT_DIR = path.join(ROOT, 'research', 'results', 'phase12f2', 'checkpoints');
const CKPT_JSONL = path.join(CKPT_DIR, 'paired_wasm_eval.jsonl');

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.wasm': 'application/wasm',
  '.onnx': 'application/octet-stream',
};

function startServer() {
  const server = http.createServer((req, res) => {
    const reqPath = (req.url ?? '/').split('?')[0] ?? '/';
    let filePath;
    if (reqPath.startsWith('/local-models/')) {
      filePath = path.join(BUNDLE_DIR, path.basename(reqPath));
    } else if (reqPath.startsWith('/ort-wasm/')) {
      filePath = path.join(ORT_WASM_DIR, path.basename(reqPath));
    } else {
      const rel = reqPath === '/' ? 'experimental-paired.html' : reqPath.replace(/^\/+/, '');
      filePath = path.join(DIST_EVAL, rel);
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
    });
    fs.createReadStream(filePath).pipe(res);
  });
  return new Promise((resolve) => {
    server.listen(0, '127.0.0.1', () => {
      const addr = server.address();
      resolve({
        baseUrl: `http://127.0.0.1:${addr.port}/experimental-paired.html`,
        close: () => new Promise((r) => server.close(() => r())),
      });
    });
  });
}

function loadJsonl(p) {
  return fs
    .readFileSync(p, 'utf-8')
    .split(/\r?\n/)
    .filter((l) => l.trim())
    .map((l) => JSON.parse(l));
}

async function main() {
  fs.mkdirSync(CKPT_DIR, { recursive: true });
  const records = [...loadJsonl(HUMAN_JSONL), ...loadJsonl(AI_JSONL)];

  const done = new Set();
  if (fs.existsSync(CKPT_JSONL)) {
    for (const row of loadJsonl(CKPT_JSONL)) {
      done.add(row.id);
    }
  }
  console.log(`PAIRED WASM EVAL: total=${records.length}, alreadyDone=${done.size}`, { depth: null });

  if (done.size === records.length) {
    console.log('ALL RECORDS ALREADY CHECKPOINTED.');
    return;
  }

  await viteBuild({
    root: ROOT,
    logLevel: 'silent',
    build: {
      outDir: DIST_EVAL,
      emptyOutDir: true,
      rollupOptions: {
        input: { paired: path.join(ROOT, 'experimental-paired.html') },
      },
    },
  });

  const server = await startServer();
  const browser = await chromium.launch({ headless: true });
  const page = await browser.newPage();

  try {
    await page.goto(server.baseUrl, { waitUntil: 'load' });
    await page.waitForFunction(() => Boolean(window.__LEXSIFT_PAIRED_EVAL__), { timeout: 30000 });
    const initInfo = await page.evaluate(() => window.__LEXSIFT_PAIRED_EVAL__.init());
    console.log('WASM SESSION INITIALIZED:', initInfo);

    const fh = fs.openSync(CKPT_JSONL, 'a');
    let processed = done.size;
    for (const rec of records) {
      if (done.has(rec.id)) continue;
      const pair = await page.evaluate((txt) => window.__LEXSIFT_PAIRED_EVAL__.evaluatePair(txt), rec.text);
      const outRow = {
        id: rec.id,
        authorship_category: rec.authorship_category,
        writing_style: rec.writing_style,
        word_count: rec.word_count,
        provenance: rec.provenance,
        passage_boundaries: rec.passage_boundaries ?? null,
        prod: pair.prod,
        hybrid: pair.hybrid,
      };
      fs.writeSync(fh, JSON.stringify(outRow) + '\n');
      processed += 1;
      if (processed % 100 === 0 || processed === records.length) {
        console.log(`[PROGRESS] ${processed}/${records.length} evaluated in Chromium WASM`);
      }
    }
    fs.closeSync(fh);
    console.log('PAIRED WASM EVALUATION COMPLETE.');
  } finally {
    await browser.close();
    await server.close();
    fs.rmSync(DIST_EVAL, { recursive: true, force: true });
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
