import fs from 'node:fs';
import path from 'node:path';
import { expect, test } from '@playwright/test';
import {
  startLocalHttpsModelServer,
  type LocalHttpsModelServer,
} from './helpers/localHttpsModelServer';

const bundleDir = path.resolve(process.cwd(), 'research/hf_dist_bundle');
const samplesPath = path.resolve(process.cwd(), 'research/fixtures/phase06_e2e_samples.json');
const samples = JSON.parse(fs.readFileSync(samplesPath, 'utf-8')) as { human: string; ai: string };

let modelServer: LocalHttpsModelServer | null = null;

test.beforeAll(async () => {
  modelServer = await startLocalHttpsModelServer(bundleDir);
});

test.afterAll(async () => {
  await modelServer?.close();
});

test.describe('Phase 08 Passage Highlighting & Offline Report Export', () => {
  test('highlights passages with filters/navigation and exports PDF, JSON, CSV, TXT offline with privacy default', async ({
    page,
    context,
  }, testInfo) => {
    test.skip(
      testInfo.project.name === 'webkit',
      'WebKit fetch() rejects self-signed 127.0.0.1 TLS certs and Playwright route.fulfill buffers >100 MB; WebKit live HTTPS inference verified in long_document_analysis.spec.ts.',
    );
    test.setTimeout(120_000);

    const consoleErrors: string[] = [];
    const pageErrors: string[] = [];
    page.on('console', (msg) => {
      if (msg.type() === 'error') {
        consoleErrors.push(msg.text());
      }
    });
    page.on('pageerror', (err) => {
      pageErrors.push(err.message);
    });

    await page.route('https://huggingface.co/cgupta21/lexsift-roberta-onnx-int8/**', async (route) => {
      const fileName = route.request().url().split('/').pop() ?? '';
      if (fileName === 'model_int8.onnx') {
        await route.fulfill({
          status: 302,
          headers: {
            Location: `https://127.0.0.1:${String(modelServer?.port ?? 0)}/cas-bridge/model_int8.onnx`,
            'Access-Control-Allow-Origin': '*',
          },
        });
        return;
      }
      const localPath = path.join(bundleDir, fileName);
      if (!fs.existsSync(localPath)) {
        await route.abort();
        return;
      }
      const body = fs.readFileSync(localPath);
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        headers: {
          'Access-Control-Allow-Origin': '*',
          'Content-Length': String(body.byteLength),
        },
        body,
      });
    });

    await page.goto('/');

    // Load local INT8 model
    await page.getByRole('button', { name: /Engine manager/i }).click();
    await page.locator('#load-model-btn').click();
    await expect(page.locator('#load-ready-info')).toBeVisible({ timeout: 60_000 });

    // Switch to Detector and run mixed Human + AI multi-window analysis
    await page.getByRole('button', { name: 'Detector' }).click();
    const mixed = `${samples.human}\n\n${samples.ai}`;
    await page.locator('#content').fill(mixed);
    await page.locator('#analyse').click();

    await expect(page.locator('#result-tag')).toHaveText('UNCERTAIN', { timeout: 60_000 });
    await expect(page.locator('#result-meta-details')).toContainText('Spans:');
    await expect(page.locator('#view-passages-btn')).toBeEnabled();
    await expect(page.locator('#export-report-btn')).toBeEnabled();
    await expect(page.locator('#copy-summary-btn')).toBeVisible();

    // Open Passage Highlighting dialog
    await page.locator('#view-passages-btn').click();
    await expect(page.locator('#passage-dialog')).toBeVisible();
    const allCount = await page.locator('#passage-list article').count();
    expect(allCount).toBeGreaterThanOrEqual(2);

    // Filter AI-like & Human-like passages and navigate
    await page.locator('#filter-ailike').click();
    await expect(page.locator('#passage-list article').first()).toHaveAttribute('data-span-label', 'AI-like');
    await page.locator('#filter-all').click();
    await page.locator('#next-passage').click();
    await page.locator('#prev-passage').click();
    await page.locator('#close-passages').click();

    // Switch offline and export JSON, CSV, TXT, PDF
    await page.unrouteAll({ behavior: 'ignoreErrors' });
    await context.setOffline(true);

    await page.locator('#export-report-btn').click();
    await expect(page.locator('#export-dialog')).toBeVisible();
    await expect(page.locator('#export-include-text')).not.toBeChecked();

    for (const fmt of ['json', 'csv', 'txt', 'pdf'] as const) {
      const downloadPromise = page.waitForEvent('download');
      await page.locator(`#export-${fmt}-btn`).click();
      const download = await downloadPromise;
      const tmpPath = await download.path();
      expect(tmpPath).toBeTruthy();
      if (tmpPath) {
        const bytes = fs.readFileSync(tmpPath);
        if (fmt === 'json') {
          const parsed = JSON.parse(bytes.toString('utf-8')) as {
            document: { originalTextIncluded: boolean; originalText?: string };
          };
          expect(parsed.document.originalTextIncluded).toBe(false);
          expect(parsed.document.originalText).toBeUndefined();
        } else if (fmt === 'csv') {
          expect(bytes.toString('utf-8')).toContain('span_index,label,overlap_disagreement');
        } else if (fmt === 'txt') {
          expect(bytes.toString('utf-8')).toContain('LEXSIFT — LOCAL ANALYSIS REPORT');
        } else {
          const pdfStr = bytes.toString('latin1');
          expect(pdfStr.startsWith('%PDF-1.4')).toBe(true);
          expect(pdfStr.trimEnd().endsWith('%%EOF')).toBe(true);
        }
      }
    }

    await page.locator('#close-export').click();
    await page.locator('#clear-results-btn').click();
    await expect(page.locator('#result-tag')).toHaveText('READY');

    console.log(`PHASE08_E2E[${testInfo.project.name}]: PASSED (spans=${String(allCount)})`);
    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);
  });
});
