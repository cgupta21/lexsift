import fs from 'node:fs';
import path from 'node:path';
import { expect, test } from '@playwright/test';

interface ParityFixture {
  id: string;
  category: string;
  text: string;
  cleaned_text?: string;
  word_count?: number;
  total_tokens?: number;
  analyzed_tokens?: number;
  truncated?: boolean;
  token_coverage?: number;
  prob_ai?: number;
  calibrated_prob_ai?: number;
  classification?: string;
  expected_error?: string;
}

const fixturesPath = path.resolve(process.cwd(), 'research/fixtures/browser_parity_fixtures.json');
const fixtures = JSON.parse(fs.readFileSync(fixturesPath, 'utf-8')) as ParityFixture[];

function getFixture(id: string): ParityFixture {
  const found = fixtures.find((f) => f.id === id);
  if (!found) {
    throw new Error(`Fixture ${id} not found`);
  }
  return found;
}

test.describe('Phase 04A Real Browser Inference', () => {
  test('loads INT8 ONNX in Web Worker, verifies parity, safeguards, privacy, and cleanup', async ({
    page,
  }, testInfo) => {
    const consoleErrors: string[] = [];
    const pageErrors: string[] = [];
    const externalRequests: string[] = [];

    page.on('console', (msg) => {
      if (msg.type() === 'error') {
        consoleErrors.push(msg.text());
      }
    });
    page.on('pageerror', (err) => {
      pageErrors.push(err.message);
    });
    page.on('request', (req) => {
      const url = req.url();
      if (!url.startsWith('http://127.0.0.1:4179') && !url.startsWith('blob:') && !url.startsWith('data:')) {
        externalRequests.push(url);
      }
    });

    await page.goto('/');

    // Navigate to Engine manager and load local 119.67 MB INT8 ONNX model
    await page.getByRole('button', { name: /Engine manager/i }).click();
    await expect(page.locator('#load-model-btn')).toBeVisible();
    await page.locator('#load-model-btn').click();

    await expect(page.locator('#load-ready-info')).toBeVisible({ timeout: 60_000 });
    const loadInfoText = await page.locator('#load-ready-info').innerText();

    // Switch back to Detector
    await page.getByRole('button', { name: 'Detector' }).click();

    // Test 1: Cold inference on long_ai_style_ge150
    const longAi = getFixture('long_ai_style_ge150');
    await page.locator('#content').fill(longAi.text);
    const tCold0 = Date.now();
    await page.locator('#analyse').click();
    await expect(page.locator('#result-tag')).not.toHaveText('READY', { timeout: 30_000 });
    const coldWallMs = Date.now() - tCold0;

    const longAiScore = Number.parseFloat(await page.locator('#stat-ai').innerText());
    const longClass = await page.locator('#result-tag').innerText();
    expect(Math.abs(longAiScore - (longAi.calibrated_prob_ai ?? 0))).toBeLessThan(0.02);

    // Test 2: Warm inference on medium_human_50_149
    const medHuman = getFixture('medium_human_50_149');
    await page.locator('#content').fill(medHuman.text);
    const tWarm0 = Date.now();
    await page.locator('#analyse').click();
    await expect(page.locator('#result-warnings')).toContainText('Short text', { timeout: 30_000 });
    const warmWallMs = Date.now() - tWarm0;

    const medAiScore = Number.parseFloat(await page.locator('#stat-ai').innerText());
    const medClass = await page.locator('#result-tag').innerText();
    expect(Math.abs(medAiScore - (medHuman.calibrated_prob_ai ?? 0))).toBeLessThan(0.02);

    // Test 3: Short <50 words safeguard -> Uncertain
    const shortHuman = getFixture('short_human_lt50');
    await page.locator('#content').fill(shortHuman.text);
    await page.locator('#analyse').click();
    await expect(page.locator('#result-tag')).toHaveText('UNCERTAIN', { timeout: 30_000 });
    await expect(page.locator('#result-warnings')).toContainText('Insufficient text');

    // Test 4: Truncated >512 tokens coverage reporting
    const truncatedFix = getFixture('truncated_gt512_tokens');
    await page.locator('#content').fill(truncatedFix.text);
    await page.locator('#analyse').click();
    await expect(page.locator('#result-message')).toContainText('Analysed 512 of', { timeout: 30_000 });
    await expect(page.locator('#result-warnings')).toContainText('Input exceeded 512 tokens');

    // Test 5: WebGPU fallback check in Chromium (if tested) and model unload cleanup
    await page.getByRole('button', { name: /Engine manager/i }).click();
    await page.locator('#unload-model-btn').click();
    await expect(page.locator('#load-model-btn')).toBeVisible();

    if (testInfo.project.name === 'chromium') {
      await page.locator('#provider-select').selectOption('webgpu');
      await page.locator('#load-model-btn').click();
      await expect(page.locator('#load-ready-info')).toBeVisible({ timeout: 60_000 });
      const webgpuInfo = await page.locator('#load-ready-info').innerText();
      console.log(`WEBGPU_CHECK[${testInfo.project.name}]: ${webgpuInfo}`);
      await page.locator('#unload-model-btn').click();
    }

    console.log(
      `BROWSER_METRICS[${testInfo.project.name}]: ${JSON.stringify({
        loadInfoText,
        coldWallMs,
        warmWallMs,
        longAiScore,
        longAiExpected: longAi.calibrated_prob_ai,
        longClass,
        medAiScore,
        medAiExpected: medHuman.calibrated_prob_ai,
        medClass,
        externalRequestsCount: externalRequests.length,
      })}`,
    );

    expect(externalRequests).toEqual([]);
    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);
  });
});
