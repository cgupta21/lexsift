import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { expect, test } from '@playwright/test';
import {
  startSameOriginDistServer,
  type SameOriginDistServer,
} from './helpers/sameOriginDistServer';

const bundleDir = path.resolve(process.cwd(), 'research/hf_dist_bundle');
const distLocalDir = path.resolve(process.cwd(), 'dist-local-e2e');
const samplesPath = path.resolve(process.cwd(), 'research/fixtures/phase06_e2e_samples.json');
const samples = JSON.parse(fs.readFileSync(samplesPath, 'utf-8')) as { human: string; ai: string };

let server: SameOriginDistServer | null = null;

test.beforeAll(async () => {
  execFileSync(
    process.execPath,
    [path.resolve(process.cwd(), 'node_modules/vite/bin/vite.js'), 'build', '--outDir', 'dist-local-e2e'],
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

test.describe('Phase 09A Same-Origin Cross-Browser Closure (Chromium, Firefox, WebKit)', () => {
  test('verifies install, offline reload, multi-window inference, passages, offline exports, corrupt recovery, and removal across all 3 browsers', async ({
    page,
    context,
  }, testInfo) => {
    test.setTimeout(180_000);
    const consoleErrors: string[] = [];
    const pageErrors: string[] = [];
    let isOfflinePhase = false;
    const offlineModelRequests: string[] = [];

    page.on('console', (msg) => {
      if (msg.type() === 'error') {
        consoleErrors.push(msg.text());
      }
    });
    page.on('pageerror', (err) => {
      pageErrors.push(err.message);
    });
    page.on('request', (req) => {
      if (isOfflinePhase && req.url().includes('/local-models/model_int8.onnx')) {
        offlineModelRequests.push(req.url());
      }
    });

    const hitsBefore = server?.getModelHits() ?? 0;

    const baseUrl = server?.baseUrl ?? '';
    await page.goto(baseUrl);
    await page.evaluate(async () => {
      if ('serviceWorker' in navigator) {
        await navigator.serviceWorker.ready;
      }
    });
    const hasController = await page.evaluate(() => Boolean(navigator.serviceWorker.controller));
    if (!hasController) {
      await page.reload();
      await page.evaluate(async () => {
        if ('serviceWorker' in navigator) {
          await navigator.serviceWorker.ready;
        }
      });
    }

    // 1. Fresh install & experimental opt-in disclosure
    await page.getByRole('button', { name: /Engine manager/i }).click();
    await expect(page.locator('#experimental-disclosure')).toContainText('300+ English words');
    await page.locator('#load-model-btn').click();
    await expect(page.locator('#load-ready-info')).toContainText('fresh download', {
      timeout: 90_000,
    });
    await expect(page.locator('#offline-status')).toContainText('Ready for offline inference');
    expect((server?.getModelHits() ?? 0) - hitsBefore).toBe(1);

    // 2. Offline reload & cached initialization (0 network model requests)
    isOfflinePhase = true;
    await context.setOffline(true);
    await page.reload();
    await page.getByRole('button', { name: /Engine manager/i }).click();
    await expect(page.locator('#offline-status')).toContainText('Offline mode', { timeout: 15_000 });
    await page.locator('#load-model-btn').click();
    await expect(page.locator('#load-ready-info')).toContainText('from local cache', {
      timeout: 60_000,
    });
    expect(offlineModelRequests).toEqual([]);
    expect((server?.getModelHits() ?? 0) - hitsBefore).toBe(1);

    // 3. Offline multi-window inference + passage highlighting + PDF/JSON/CSV/TXT export
    await page.getByRole('button', { name: 'Detector' }).click();
    await page.locator('#content').fill(`${samples.human}\n\n${samples.ai}`);
    await page.locator('#analyse').click();
    await expect(page.locator('#result-tag')).toHaveText('UNCERTAIN', { timeout: 60_000 });

    await page.locator('#view-passages-btn').click();
    await expect(page.locator('#passage-dialog')).toBeVisible();
    const spanCount = await page.locator('#passage-list article').count();
    expect(spanCount).toBeGreaterThanOrEqual(2);
    await page.locator('#close-passages').click();

    await page.locator('#export-report-btn').click();
    await expect(page.locator('#export-include-text')).not.toBeChecked();
    for (const fmt of ['json', 'csv', 'txt', 'pdf'] as const) {
      const dlPromise = page.waitForEvent('download');
      await page.locator(`#export-${fmt}-btn`).click();
      const dl = await dlPromise;
      const p = await dl.path();
      expect(p).toBeTruthy();
    }
    await page.locator('#close-export').click();

    // 4. Online corrupt cache recovery & removal
    isOfflinePhase = false;
    await context.setOffline(false);
    await page.getByRole('button', { name: /Engine manager/i }).click();
    await page.locator('#unload-model-btn').click();
    await page.evaluate(async () => {
      const cache = await caches.open('lexsift-model-cache-v1');
      const keys = await cache.keys();
      for (const req of keys) {
        if (req.url.includes('model_int8.onnx')) {
          await cache.put(req, new Response('corrupted'));
        }
      }
    });
    await page.locator('#load-model-btn').click();
    await expect(page.locator('#load-ready-info')).toContainText('recovered corrupt cache', {
      timeout: 90_000,
    });
    expect((server?.getModelHits() ?? 0) - hitsBefore).toBe(2);

    await page.locator('#remove-model-btn').click();
    await expect(page.locator('#cache-storage-info')).toContainText('0.00 MB cached');

    console.log(
      `SAME_ORIGIN_CLOSURE[${testInfo.project.name}]: PASSED (hits=${String((server?.getModelHits() ?? 0) - hitsBefore)}, spans=${String(spanCount)})`,
    );
    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);
  });
});
