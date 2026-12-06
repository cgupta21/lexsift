import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { expect, test } from '@playwright/test';
import {
  startSameOriginDistServer,
  type SameOriginDistServer,
} from './helpers/sameOriginDistServer';

const bundleDir = path.resolve(process.cwd(), 'research/hf_dist_bundle');
const distLocalDir = path.resolve(process.cwd(), 'dist-workspace-e2e');
const samplesPath = path.resolve(process.cwd(), 'research/fixtures/phase06_e2e_samples.json');
const samples = JSON.parse(fs.readFileSync(samplesPath, 'utf-8')) as { human: string; ai: string };
const scanFixture = path.resolve(process.cwd(), 'e2e/fixtures/docs/realistic_clean_scan.png');

let server: SameOriginDistServer | null = null;

test.beforeAll(async () => {
  execFileSync(
    process.execPath,
    [path.resolve(process.cwd(), 'node_modules/vite/bin/vite.js'), 'build', '--outDir', 'dist-workspace-e2e'],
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

test.describe('Phase 10B Workspace AI & OCR Initialization', () => {
  test('initializes AI from the analysis workspace without visiting Engine Manager and runs inference', async ({
    page,
  }) => {
    test.setTimeout(90_000);
    const consoleErrors: string[] = [];
    const pageErrors: string[] = [];
    page.on('console', (m) => {
      if (m.type() === 'error') {
        consoleErrors.push(m.text());
      }
    });
    page.on('pageerror', (e) => pageErrors.push(e.message));

    const baseUrl = server?.baseUrl ?? '';
    await page.goto(baseUrl);
    await expect(page.locator('#result-tag')).toHaveText('NOT CONNECTED');
    await expect(page.locator('#analyse')).toBeDisabled();

    // Verify no horizontal overflow on desktop or mobile
    const hasOverflow = await page.evaluate(
      () => document.documentElement.scrollWidth > window.innerWidth,
    );
    expect(hasOverflow).toBe(false);

    // Paste text first, then give explicit download consent -> auto-continues to analysis
    await page.locator('#content').fill(samples.ai);
    await expect(page.locator('#workspace-init-ai-btn')).toContainText('Download & analyse');
    await page.locator('#workspace-init-ai-btn').click();
    await expect(page.locator('#result-tag')).toHaveText('AI-LIKE', { timeout: 60_000 });

    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);
  });

  test('initializes OCR from the analysis workspace with explicit consent and re-extracts uploaded image', async ({
    page,
  }) => {
    test.setTimeout(90_000);
    const consoleErrors: string[] = [];
    page.on('console', (m) => {
      if (m.type() === 'error') {
        consoleErrors.push(m.text());
      }
    });

    const ocrFixturePath = path.resolve(process.cwd(), 'research/fixtures/eng.traineddata.gz');
    if (fs.existsSync(ocrFixturePath)) {
      await page.route('https://tessdata.projectnaptha.com/4.0.0/eng.traineddata.gz', async (route) => {
        const body = fs.readFileSync(ocrFixturePath);
        await route.fulfill({
          status: 200,
          contentType: 'application/gzip',
          headers: {
            'Access-Control-Allow-Origin': '*',
            'Content-Length': String(body.byteLength),
          },
          body,
        });
      });
    }

    const baseUrl = server?.baseUrl ?? '';
    await page.goto(baseUrl);
    await page.locator('#file-tab').click();
    await page.locator('#file').setInputFiles(scanFixture);
    await expect(page.locator('#file-info')).toContainText('OCR', { timeout: 15_000 });
    await expect(page.locator('#workspace-init-ocr-btn')).toBeVisible();

    await page.locator('#workspace-init-ocr-btn').click();
    await expect(page.locator('#workspace-init-ocr-btn')).toBeHidden({ timeout: 60_000 });
    await expect(page.locator('#file-preview')).toBeVisible({ timeout: 60_000 });
    await expect(page.locator('#file-preview')).not.toBeEmpty();
    expect(consoleErrors).toEqual([]);
  });
});
