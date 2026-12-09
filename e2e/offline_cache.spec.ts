import fs from 'node:fs';
import path from 'node:path';
import { expect, test } from '@playwright/test';
import {
  startLocalHttpsModelServer,
  type LocalHttpsModelServer,
} from './helpers/localHttpsModelServer';

interface ParityFixture {
  id: string;
  text: string;
  calibrated_prob_ai?: number;
}

const fixturesPath = path.resolve(process.cwd(), 'research/fixtures/browser_parity_fixtures.json');
const bundleDir = path.resolve(process.cwd(), 'research/hf_dist_bundle');
const fixtures = JSON.parse(fs.readFileSync(fixturesPath, 'utf-8')) as ParityFixture[];
const longAiText = fixtures.find((f) => f.id === 'long_ai_style_ge150')?.text ?? '';

test.use({ ignoreHTTPSErrors: true });

let modelServer: LocalHttpsModelServer | null = null;

test.beforeAll(async () => {
  modelServer = await startLocalHttpsModelServer(bundleDir);
});

test.afterAll(async () => {
  await modelServer?.close();
});

test.describe('Phase 04B/04C Remote Distribution, Persistent Caching & Offline Inference', () => {
  test('installs remote HF model, reloads offline, infers offline, recovers corrupt cache, and removes model', async ({
    page,
    context,
  }, testInfo) => {
    test.skip(
      testInfo.project.name === 'webkit',
      'WebKit fetch() rejects self-signed 127.0.0.1 TLS certs and Playwright route.fulfill buffers >100 MB; WebKit live HTTPS inference verified in long_document_analysis.spec.ts.',
    );
    test.setTimeout(360_000);
    const consoleErrors: string[] = [];
    const pageErrors: string[] = [];
    const fullModelDownloads: Array<{
      url: string;
      rootUrl: string;
      status: number;
      contentLength: number;
      offlinePhase: boolean;
    }> = [];
    const redirectResponses: Array<{ url: string; status: number }> = [];
    const remoteModelRequestsWhileOffline: string[] = [];
    const textLeakRequests: string[] = [];
    let isOfflinePhase = false;

    page.on('console', (msg) => {
      if (msg.type() === 'error') {
        consoleErrors.push(msg.text());
      }
    });
    page.on('pageerror', (err) => {
      pageErrors.push(err.message);
    });
    page.on('request', (req) => {
      if (
        isOfflinePhase &&
        (req.url().includes('model_int8.onnx') || req.url().includes('/cas-bridge/'))
      ) {
        remoteModelRequestsWhileOffline.push(req.url());
      }
      const postData = req.postData() ?? '';
      if (req.url().includes('proliferation') || postData.includes('proliferation')) {
        textLeakRequests.push(req.url());
      }
    });
    page.on('response', (res) => {
      const req = res.request();
      let rootReq = req;
      let prevReq = rootReq.redirectedFrom();
      while (prevReq) {
        rootReq = prevReq;
        prevReq = rootReq.redirectedFrom();
      }
      const rootUrl = rootReq.url();
      if (!rootUrl.includes('model_int8.onnx') && !res.url().includes('model_int8.onnx')) {
        return;
      }
      const status = res.status();
      if (status >= 300 && status < 400) {
        redirectResponses.push({ url: res.url(), status });
        return;
      }
      if (status === 200 && !res.fromServiceWorker()) {
        const contentLength = Number.parseInt(res.headers()['content-length'] ?? '0', 10);
        fullModelDownloads.push({
          url: res.url(),
          rootUrl,
          status,
          contentLength,
          offlinePhase: isOfflinePhase,
        });
      }
    });

    // Simulate Hugging Face 302 redirect to HTTPS streaming CDN using local validated bundle
    const setupModelRoutes = async () => {
      await page.route('https://huggingface.co/cgupta21/lexsift-roberta-onnx-int8/**', async (route) => {
        const url = route.request().url();
        const fileName = url.split('/').pop() ?? '';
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
    };
    await setupModelRoutes();

    await page.goto('/');

    // Ensure Service Worker is registered, active, and controlling the page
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

    // 1. Fresh install
    await page.getByRole('button', { name: /Engine manager/i }).click();
    await expect(page.locator('#load-model-btn')).toBeVisible();
    await page.locator('#load-model-btn').click();
    await expect(page.locator('#load-ready-info')).toContainText('fresh download', {
      timeout: 180_000,
    });
    await expect(page.locator('#offline-status')).toContainText('Ready for offline inference');
    expect(fullModelDownloads.length).toBe(1);
    expect(fullModelDownloads[0]?.rootUrl).toContain(
      'https://huggingface.co/cgupta21/lexsift-roberta-onnx-int8/resolve/7462f5bce6b317b8468c304069d5f302bad15b60/model_int8.onnx',
    );
    expect(fullModelDownloads[0]?.contentLength).toBe(125_487_506);

    // 2. Warm reload offline!
    isOfflinePhase = true;
    await page.unrouteAll({ behavior: 'ignoreErrors' });
    await context.setOffline(true);
    await page.reload();
    await page.getByRole('button', { name: /Engine manager/i }).click();
    await expect(page.locator('#offline-status')).toContainText('Offline mode', { timeout: 15_000 });
    await expect(page.locator('#load-model-btn')).toContainText('Initialize cached INT8 model');
    await page.locator('#load-model-btn').click();
    await expect(page.locator('#load-ready-info')).toContainText('from local cache', {
      timeout: 60_000,
    });
    // Still only 1 full network download and 0 remote model requests while offline!
    expect(fullModelDownloads.length).toBe(1);
    expect(remoteModelRequestsWhileOffline).toEqual([]);

    // 3. Offline text detection
    await page.getByRole('button', { name: 'Detector' }).click();
    await page.locator('#content').fill(longAiText);
    await page.locator('#analyse').click();
    await expect(page.locator('#result-tag')).toHaveText('AI-LIKE', { timeout: 30_000 });

    // 4. Back online: corrupt cache recovery test
    isOfflinePhase = false;
    await setupModelRoutes();
    await context.setOffline(false);
    await page.getByRole('button', { name: /Engine manager/i }).click();
    await page.locator('#unload-model-btn').click();

    await page.evaluate(async () => {
      const cache = await caches.open('lexsift-model-cache-v1');
      const keys = await cache.keys();
      for (const req of keys) {
        if (req.url.includes('model_int8.onnx')) {
          await cache.put(req, new Response('corrupted-model-bytes'));
        }
      }
    });

    await page.locator('#load-model-btn').click();
    await expect(page.locator('#load-ready-info')).toContainText('recovered corrupt cache', {
      timeout: 180_000,
    });
    expect(fullModelDownloads.length).toBe(2);
    expect(fullModelDownloads[1]?.contentLength).toBe(125_487_506);

    // 5. Model removal
    await page.locator('#remove-model-btn').click();
    await expect(page.locator('#cache-storage-info')).toContainText('0.00 MB cached');
    await expect(page.locator('#load-model-btn')).toContainText('Download & install INT8 model');

    console.log(
      `REMOTE_OFFLINE_E2E[${testInfo.project.name}]: PASSED (fullDownloads=${String(fullModelDownloads.length)}, redirects=${String(redirectResponses.length)})`,
    );
    expect(textLeakRequests).toEqual([]);
    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);
  });
});
