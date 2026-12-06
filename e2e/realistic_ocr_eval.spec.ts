import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { expect, test } from '@playwright/test';
import {
  startSameOriginDistServer,
  type SameOriginDistServer,
} from './helpers/sameOriginDistServer';

const bundleDir = path.resolve(process.cwd(), 'research/hf_dist_bundle');
const distLocalDir = path.resolve(process.cwd(), 'dist-local-ocr-e2e');

const REALISTIC_AI_TEXT =
  'In conclusion, the integration of artificial intelligence into modern organizational workflows represents a transformative paradigm shift that offers substantial opportunities for operational efficiency, strategic innovation, and data-driven decision making. Furthermore, institutions that proactively adopt comprehensive governance frameworks are uniquely positioned to mitigate emerging risks while maximizing long-term value creation across diverse stakeholder ecosystems. Moreover, sustainable digital transformation requires a holistic alignment between technological infrastructure, workforce readiness, and transparent ethical oversight. By fostering cross-functional collaboration and establishing clear accountability mechanisms, enterprises can navigate complex regulatory landscapes while maintaining competitive resilience in an increasingly interconnected global economy. Ultimately, balancing rapid technological advancement with thoughtful human-centered design remains essential for achieving equitable and durable outcomes.';

function levenshtein(a: string, b: string): number {
  const m = a.length;
  const n = b.length;
  const dp: number[] = Array.from({ length: n + 1 }, (_, j) => j);
  for (let i = 1; i <= m; i += 1) {
    let prev = dp[0] ?? 0;
    dp[0] = i;
    for (let j = 1; j <= n; j += 1) {
      const temp = dp[j] ?? 0;
      const cost = a[i - 1] === b[j - 1] ? 0 : 1;
      dp[j] = Math.min((dp[j] ?? 0) + 1, (dp[j - 1] ?? 0) + 1, prev + cost);
      prev = temp;
    }
  }
  return dp[n] ?? 0;
}

function computeCerWer(ref: string, hyp: string): { cer: number; wer: number } {
  const r = ref.replace(/\s+/g, ' ').trim();
  const h = hyp.replace(/\s+/g, ' ').trim();
  const cer = r.length > 0 ? levenshtein(r, h) / r.length : 0;
  const rw = r.split(' ').filter(Boolean);
  const hw = h.split(' ').filter(Boolean);
  const dp: number[] = Array.from({ length: hw.length + 1 }, (_, j) => j);
  for (let i = 1; i <= rw.length; i += 1) {
    let prev = dp[0] ?? 0;
    dp[0] = i;
    for (let j = 1; j <= hw.length; j += 1) {
      const temp = dp[j] ?? 0;
      const cost = rw[i - 1] === hw[j - 1] ? 0 : 1;
      dp[j] = Math.min((dp[j] ?? 0) + 1, (dp[j - 1] ?? 0) + 1, prev + cost);
      prev = temp;
    }
  }
  const wer = rw.length > 0 ? (dp[hw.length] ?? 0) / rw.length : 0;
  return {
    cer: Math.round(cer * 10000) / 10000,
    wer: Math.round(wer * 10000) / 10000,
  };
}

let server: SameOriginDistServer | null = null;

test.beforeAll(async () => {
  execFileSync(
    process.execPath,
    [path.resolve(process.cwd(), 'node_modules/vite/bin/vite.js'), 'build', '--outDir', 'dist-local-ocr-e2e'],
    {
      stdio: 'inherit',
      env: {
        ...process.env,
        VITE_ENABLE_EXPERIMENTAL_INFERENCE: 'true',
        VITE_MODEL_BASE_URL: '/local-models',
      },
    },
  );
  server = await startSameOriginDistServer(distLocalDir, bundleDir);
});

test.afterAll(async () => {
  await server?.close();
  fs.rmSync(distLocalDir, { recursive: true, force: true });
});

test.describe('Phase 09A Realistic-Font OCR + Downstream Inference', () => {
  test('achieves low CER/WER on realistic document font and runs downstream AI inference', async ({
    page,
  }, testInfo) => {
    test.skip(
      testInfo.project.name !== 'chromium',
      'Realistic-font OCR + downstream inference benchmark runs once on Chromium to avoid duplicate 10.42 MiB tessdata downloads.',
    );
    test.setTimeout(180_000);

    await page.goto(server?.baseUrl ?? '');

    // Render realistic anti-aliased document PNG using Georgia/Arial 22px on white page
    const pngBytes = await page.evaluate(async (text: string) => {
      const canvas = document.createElement('canvas');
      canvas.width = 1200;
      canvas.height = 760;
      const ctx = canvas.getContext('2d');
      if (!ctx) {
        return [];
      }
      ctx.fillStyle = '#ffffff';
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.fillStyle = '#111111';
      ctx.font = '24px Georgia, "Times New Roman", serif';
      const words = text.split(' ');
      let line = '';
      let y = 70;
      for (const w of words) {
        const testLine = line ? `${line} ${w}` : w;
        if (ctx.measureText(testLine).width > 1060) {
          ctx.fillText(line, 70, y);
          line = w;
          y += 40;
        } else {
          line = testLine;
        }
      }
      if (line) {
        ctx.fillText(line, 70, y);
      }
      const blob = await new Promise<Blob | null>((res) => {
        canvas.toBlob((b) => {
          res(b);
        }, 'image/png');
      });
      if (!blob) {
        return [];
      }
      return Array.from(new Uint8Array(await blob.arrayBuffer()));
    }, REALISTIC_AI_TEXT);

    const fixtureOut = path.resolve(process.cwd(), 'e2e/fixtures/docs/realistic_clean_scan.png');
    fs.writeFileSync(fixtureOut, Buffer.from(pngBytes));

    // Install model & English OCR
    await page.getByRole('button', { name: /Engine manager/i }).click();
    await page.locator('#load-model-btn').click();
    await expect(page.locator('#load-ready-info')).toBeVisible({ timeout: 60_000 });
    await page.locator('#install-ocr-btn').click();
    await expect(page.locator('#ocr-status')).toHaveText('INSTALLED', { timeout: 120_000 });

    await page.getByRole('button', { name: 'Detector' }).click();
    await page.locator('#file-tab').click();

    const t0 = Date.now();
    await page.locator('#file').setInputFiles(fixtureOut);
    await expect(page.locator('#file-info')).toContainText('confidence', { timeout: 45_000 });
    const ocrMs = Date.now() - t0;

    const infoText = await page.locator('#file-info').innerText();
    const extracted = await page.locator('#file-preview').innerText();
    const err = computeCerWer(REALISTIC_AI_TEXT, extracted);
    const conf = Number.parseFloat(infoText.match(/OCR (\d+(?:\.\d+)?)%/)?.[1] ?? '0');

    expect(conf).toBeGreaterThanOrEqual(80);
    expect(err.cer).toBeLessThan(0.05);
    expect(err.wer).toBeLessThan(0.1);

    // Run downstream AI inference on realistic OCR-extracted text
    await expect(page.locator('#analyse')).toBeEnabled();
    await page.locator('#analyse').click();
    await expect(page.locator('#result-tag')).toHaveText('AI-LIKE', { timeout: 45_000 });

    console.log(
      `REALISTIC_OCR_E2E: ${JSON.stringify({
        cer: err.cer,
        wer: err.wer,
        confidence: conf,
        ocrMs,
        classification: await page.locator('#result-tag').innerText(),
      })}`,
    );
  });
});
