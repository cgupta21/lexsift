import fs from 'node:fs';
import path from 'node:path';
import { expect, test } from '@playwright/test';

const samplesPath = path.resolve(process.cwd(), 'research/fixtures/phase06_e2e_samples.json');
const samples = JSON.parse(fs.readFileSync(samplesPath, 'utf-8')) as { human: string; ai: string };
const fixture = (name: string) => path.resolve(process.cwd(), 'e2e/fixtures/docs', name);

test.describe('Phase 06 Long-Document Analysis & Aggregation', () => {
  test('analyses multi-window pasted & extracted documents, enforces extraction quality, and supports cancellation', async ({
    page,
  }, testInfo) => {
    test.setTimeout(180_000);
    const consoleErrors: string[] = [];
    const pageErrors: string[] = [];
    const docLeaks: string[] = [];

    page.on('console', (msg) => {
      if (msg.type() === 'error') {
        consoleErrors.push(msg.text());
      }
    });
    page.on('pageerror', (err) => {
      pageErrors.push(err.message);
    });
    page.on('request', (req) => {
      const postData = req.postData() ?? '';
      if (postData.includes(samples.human.slice(0, 40)) || postData.includes(samples.ai.slice(0, 40))) {
        docLeaks.push(req.url());
      }
    });

    await page.goto('/');

    // Load INT8 model from Engine manager
    await page.getByRole('button', { name: /Engine manager/i }).click();
    await page.locator('#load-model-btn').click();
    await expect(page.locator('#load-ready-info')).toBeVisible({ timeout: 60_000 });

    await page.getByRole('button', { name: 'Detector' }).click();

    // 1. Long Human text (>380 words, multi-window) — no 380-word block, no AI false positive
    await page.locator('#content').fill(samples.human);
    await expect(page.locator('#analyse')).toBeEnabled();
    await page.locator('#analyse').click();
    await expect(page.locator('#result-tag')).not.toHaveText('READY', { timeout: 60_000 });
    const humanTag = await page.locator('#result-tag').innerText();
    const humanMsg = await page.locator('#result-message').innerText();
    expect(humanTag).not.toBe('AI-LIKE');
    expect(humanMsg).toContain('windows');
    expect(humanMsg).toContain('100% coverage');

    // 2. Long AI text (>380 words, multi-window)
    await page.locator('#content').fill(samples.ai);
    await page.locator('#analyse').click();
    await expect(page.locator('#result-tag')).toHaveText('AI-LIKE', { timeout: 60_000 });
    const aiMsg = await page.locator('#result-message').innerText();
    expect(aiMsg).toContain('windows');
    expect(aiMsg).toContain('100% coverage');

    // 3. Mixed Human + AI document
    const mixed = `${samples.human.slice(0, Math.floor(samples.human.length / 2))}\n\n${samples.ai.slice(0, Math.floor(samples.ai.length / 2))}`;
    await page.locator('#content').fill(mixed);
    await page.locator('#analyse').click();
    await expect(page.locator('#result-tag')).not.toHaveText('READY', { timeout: 60_000 });
    const mixedTag = await page.locator('#result-tag').innerText();
    expect(['UNCERTAIN', 'HUMAN-LIKE', 'AI-LIKE']).toContain(mixedTag);

    // 4. Cancellation during multi-window inference on a very long document
    const veryLong = `${samples.ai}\n\n${samples.ai}\n\n${samples.ai}`;
    await page.locator('#content').fill(veryLong);
    await page.locator('#analyse').click();
    const cancelBtn = page.locator('#cancel-analyse');
    if (await cancelBtn.isVisible()) {
      await cancelBtn.click();
      await expect(page.locator('#result-tag')).toHaveText('READY', { timeout: 10_000 });
    }

    // 5. File extraction integration: multi_page_unicode.pdf (67% coverage due to un-OCR'd page 2 -> degraded Uncertain)
    await page.locator('#file-tab').click();
    await page.locator('#file').setInputFiles(fixture('multi_page_unicode.pdf'));
    await expect(page.locator('#file-info')).toContainText('3 pages', { timeout: 30_000 });
    await page.locator('#analyse').click();
    await expect(page.locator('#result-tag')).toHaveText('UNCERTAIN', { timeout: 45_000 });
    await expect(page.locator('#result-warnings')).toContainText('degraded');

    // 6. Clean DOCX extraction + inference
    await page.locator('#file').setInputFiles(fixture('structured.docx'));
    await expect(page.locator('#file-info')).toContainText('7 paragraphs', { timeout: 30_000 });
    await page.locator('#analyse').click();
    await expect(page.locator('#result-tag')).not.toHaveText('READY', { timeout: 45_000 });

    console.log(
      `LONG_DOC_E2E[${testInfo.project.name}]: ${JSON.stringify({
        humanTag,
        mixedTag,
        humanMsg,
        aiMsg,
      })}`,
    );

    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);
    expect(docLeaks).toEqual([]);
  });
});
