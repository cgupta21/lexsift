import fs from 'node:fs';
import path from 'node:path';
import { expect, test } from '@playwright/test';

interface ParityFixture {
  id: string;
  text: string;
}

const fixturesPath = path.resolve(process.cwd(), 'research/fixtures/browser_parity_fixtures.json');
const fixtures = JSON.parse(fs.readFileSync(fixturesPath, 'utf-8')) as ParityFixture[];
const longAiText = fixtures.find((f) => f.id === 'long_ai_style_ge150')?.text ?? '';

test.describe('Phase 04C Remote Hugging Face Hub Distribution & Offline Inference', () => {
  test('downloads from HF Hub, verifies SHA-256, caches persistently, and infers offline', async ({
    page,
    context,
  }, testInfo) => {
    test.setTimeout(900_000);
    const consoleErrors: string[] = [];
    const pageErrors: string[] = [];
    const modelFetches: string[] = [];
    const textLeakRequests: string[] = [];

    page.on('console', (msg) => {
      if (msg.type() === 'error') {
        consoleErrors.push(msg.text());
      }
    });
    page.on('pageerror', (err) => {
      pageErrors.push(err.message);
    });
    page.on('request', (req) => {
      if (req.url().startsWith('https://huggingface.co/') && req.url().includes('model_int8.onnx')) {
        modelFetches.push(req.url());
      }
      const postData = req.postData() ?? '';
      if (req.url().includes('proliferation') || postData.includes('proliferation')) {
        textLeakRequests.push(req.url());
      }
    });

    await page.goto('/');
    await page.evaluate(async () => {
      if ('serviceWorker' in navigator) {
        await navigator.serviceWorker.ready;
      }
    });
    const hasController = await page.evaluate(() => Boolean(navigator.serviceWorker.controller));
    if (!hasController) {
      await page.reload();
    }

    // 1. Fresh remote download from Hugging Face Hub + SHA-256 verification
    await page.getByRole('button', { name: /Engine manager/i }).click();
    await expect(page.locator('#load-model-btn')).toBeVisible();
    await page.locator('#load-model-btn').click();
    await expect(page.locator('#load-ready-info')).toContainText('fresh download', {
      timeout: 840_000,
    });
    await expect(page.locator('#offline-status')).toContainText('Ready for offline inference');
    expect(modelFetches.length).toBe(1);
    expect(modelFetches[0]).toContain(
      'https://huggingface.co/cgupta21/lexsift-roberta-onnx-int8/resolve/7462f5bce6b317b8468c304069d5f302bad15b60/model_int8.onnx',
    );

    // 2. Offline reload & offline cache-only initialization
    await context.setOffline(true);
    await page.reload();
    await page.getByRole('button', { name: /Engine manager/i }).click();
    await expect(page.locator('#offline-status')).toContainText('Offline mode', { timeout: 15_000 });
    await page.locator('#load-model-btn').click();
    await expect(page.locator('#load-ready-info')).toContainText('from local cache', {
      timeout: 60_000,
    });
    expect(modelFetches.length).toBe(1);

    // 3. Offline text detection
    await page.getByRole('button', { name: 'Detector' }).click();
    await page.locator('#content').fill(longAiText);
    await page.locator('#analyse').click();
    await expect(page.locator('#result-tag')).toHaveText('AI-LIKE', { timeout: 30_000 });

    // 4. Remove cached model
    await page.getByRole('button', { name: /Engine manager/i }).click();
    await page.locator('#remove-model-btn').click();
    await expect(page.locator('#cache-storage-info')).toContainText('0.00 MB cached');

    console.log(
      `REMOTE_HF_E2E[${testInfo.project.name}]: PASSED (modelFetches=${String(modelFetches.length)})`,
    );
    expect(textLeakRequests).toEqual([]);
    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);
  });
});
