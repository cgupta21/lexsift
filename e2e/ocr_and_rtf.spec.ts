import fs from 'node:fs';
import path from 'node:path';
import { expect, test } from '@playwright/test';

const fixture = (name: string) => path.resolve(process.cwd(), 'e2e/fixtures/docs', name);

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

function computeCerWer(reference: string, hypothesis: string): { cer: number; wer: number } {
  const refNorm = reference.toUpperCase().replace(/\s+/g, ' ').trim();
  const hypNorm = hypothesis.toUpperCase().replace(/\s+/g, ' ').trim();
  const cer = refNorm.length > 0 ? levenshtein(refNorm, hypNorm) / refNorm.length : 0;

  const refWords = refNorm.split(' ').filter(Boolean);
  const hypWords = hypNorm.split(' ').filter(Boolean);
  const dp: number[] = Array.from({ length: hypWords.length + 1 }, (_, j) => j);
  for (let i = 1; i <= refWords.length; i += 1) {
    let prev = dp[0] ?? 0;
    dp[0] = i;
    for (let j = 1; j <= hypWords.length; j += 1) {
      const temp = dp[j] ?? 0;
      const cost = refWords[i - 1] === hypWords[j - 1] ? 0 : 1;
      dp[j] = Math.min((dp[j] ?? 0) + 1, (dp[j - 1] ?? 0) + 1, prev + cost);
      prev = temp;
    }
  }
  const wer = refWords.length > 0 ? (dp[hypWords.length] ?? 0) / refWords.length : 0;
  return {
    cer: Math.round(cer * 10000) / 10000,
    wer: Math.round(wer * 10000) / 10000,
  };
}

test.describe('Phase 05B OCR & RTF Extraction', () => {
  test('extracts RTF, installs OCR with consent, runs offline OCR on images & mixed PDF, and removes OCR', async ({
    page,
    context,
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
      if (postData.includes('LOCAL BROWSER OCR') || postData.includes('smart quotes')) {
        docLeaks.push(req.url());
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

    // 1. RTF extraction (works without OCR)
    await page.locator('#file-tab').click();
    await page.locator('#file').setInputFiles(fixture('sample_unicode.rtf'));
    await expect(page.locator('#file-info')).toContainText('2 paragraphs', { timeout: 15_000 });
    await expect(page.locator('#file-preview')).toContainText('First paragraph with “smart quotes” and café.');
    await expect(page.locator('#extraction-warnings')).toContainText('Embedded binary objects');

    // 2. Pre-consent image safeguard
    await page.locator('#file').setInputFiles(fixture('clean_scan.png'));
    await expect(page.locator('#file-info')).toContainText('English OCR data (10.42 MiB) is not installed', {
      timeout: 15_000,
    });

    // 3. Explicit OCR installation in Engine manager
    await page.getByRole('button', { name: /Engine manager/i }).click();
    await expect(page.locator('#ocr-status')).toHaveText('NOT INSTALLED');
    await page.locator('#install-ocr-btn').click();
    await expect(page.locator('#ocr-status')).toHaveText('INSTALLED', { timeout: 90_000 });

    // Confirm OCR cache is separate from AI model cache and no AI model was downloaded
    const cacheCheck = await page.evaluate(async () => {
      const ocrCache = await caches.open('lexsift-ocr-cache-v1');
      const modelCache = await caches.open('lexsift-model-cache-v1');
      return {
        ocrKeys: (await ocrCache.keys()).length,
        modelKeys: (await modelCache.keys()).length,
      };
    });
    expect(cacheCheck.ocrKeys).toBeGreaterThanOrEqual(6);
    expect(cacheCheck.modelKeys).toBe(0);

    // 4. Switch offline and reload page!
    await context.setOffline(true);
    await page.reload();
    await page.locator('#file-tab').click();

    // 5. Offline OCR: clean_scan.png
    await page.locator('#file').setInputFiles(fixture('clean_scan.png'));
    await expect(page.locator('#file-info')).toContainText('confidence', { timeout: 45_000 });
    const cleanInfo = await page.locator('#file-info').innerText();
    const cleanOut = await page.locator('#file-preview').innerText();
    const cleanErr = computeCerWer('LOCAL BROWSER OCR TEST PRIVATE DOCUMENT ANALYSIS.', cleanOut);
    expect(cleanErr.cer).toBeLessThan(0.25);

    // 6. Offline OCR: low_contrast_scan.png (validates 60% OCR confidence safeguard)
    await page.locator('#file').setInputFiles(fixture('low_contrast_scan.png'));
    await expect(page.locator('#file-info')).toContainText('confidence', { timeout: 45_000 });
    const lowInfo = await page.locator('#file-info').innerText();
    const lowOut = await page.locator('#file-preview').innerText();
    const lowErr = computeCerWer('LOW CONTRAST SCAN CONTRAST NORMALIZED.', lowOut);
    expect(lowErr.cer).toBeLessThan(0.45);
    await expect(page.locator('#analyse')).toBeDisabled();
    await expect(page.locator('#notice')).toContainText('insufficient');

    // 7. Offline OCR: JPEG & WebP generated from clean_scan.png
    const cleanB64 = fs.readFileSync(fixture('clean_scan.png')).toString('base64');
    const converted = await page.evaluate(async (b64: string) => {
      const resp = await fetch(`data:image/png;base64,${b64}`);
      const blob = await resp.blob();
      const bmp = await createImageBitmap(blob);
      const c = document.createElement('canvas');
      c.width = bmp.width;
      c.height = bmp.height;
      const ctx = c.getContext('2d');
      ctx?.drawImage(bmp, 0, 0);
      bmp.close();

      const toBytes = (mime: string) =>
        new Promise<number[]>((resolve) => {
          c.toBlob((b) => {
            if (!b) {
              resolve([]);
              return;
            }
            void b.arrayBuffer().then((buf) => {
              resolve(Array.from(new Uint8Array(buf)));
            });
          }, mime, 0.92);
        });

      return {
        jpeg: await toBytes('image/jpeg'),
        webp: await toBytes('image/webp'),
      };
    }, cleanB64);

    let jpegErr: { cer: number; wer: number } | null = null;
    let jpegInfo = '';
    if (converted.jpeg.length > 0) {
      await page.locator('#file').setInputFiles({
        name: 'scan.jpg',
        mimeType: 'image/jpeg',
        buffer: Buffer.from(converted.jpeg),
      });
      await expect(page.locator('#file-info')).toContainText('OCR', { timeout: 45_000 });
      jpegInfo = await page.locator('#file-info').innerText();
      const jpegOut = await page.locator('#file-preview').innerText();
      expect(jpegOut).toContain('LOCAL');
      jpegErr = computeCerWer('LOCAL BROWSER OCR TEST PRIVATE DOCUMENT ANALYSIS.', jpegOut);
    }

    let webpErr: { cer: number; wer: number } | null = null;
    let webpInfo = '';
    if (converted.webp.length > 0) {
      await page.locator('#file').setInputFiles({
        name: 'scan.webp',
        mimeType: 'image/webp',
        buffer: Buffer.from(converted.webp),
      });
      await expect(page.locator('#file-info')).toContainText('OCR', { timeout: 45_000 });
      webpInfo = await page.locator('#file-info').innerText();
      const webpOut = await page.locator('#file-preview').innerText();
      expect(webpOut).toContain('LOCAL');
      webpErr = computeCerWer('LOCAL BROWSER OCR TEST PRIVATE DOCUMENT ANALYSIS.', webpOut);
    }

    // 8. Offline OCR: mixed_scanned_text.pdf (Page 1 direct + Page 2 OCR, no duplicates)
    await page.locator('#file').setInputFiles(fixture('mixed_scanned_text.pdf'));
    await expect(page.locator('#file-info')).toContainText('2 pages', { timeout: 45_000 });
    const mixedInfo = await page.locator('#file-info').innerText();
    const mixedOut = await page.locator('#file-preview').innerText();
    expect(mixedOut).toContain('PAGE ONE DIRECT TEXT FROM PDF.');
    expect(mixedOut.toUpperCase()).toContain('IMAGE');
    const mixedPage2Out = mixedOut.replace('PAGE ONE DIRECT TEXT FROM PDF.', '').trim();
    const mixedPage2Err = computeCerWer('PAGE TWO SCANNED IMAGE', mixedPage2Out);

    // 9. Empty & corrupted image handling
    await page.locator('#file').setInputFiles(fixture('empty_blank.png'));
    await expect(page.locator('#file-info')).toContainText('No readable text', { timeout: 30_000 });

    await page.locator('#file').setInputFiles(fixture('corrupted_image.png'));
    await expect(page.locator('#file-info')).toContainText('File signature does not match', {
      timeout: 15_000,
    });

    // 10. Remove OCR data
    await page.getByRole('button', { name: /Engine manager/i }).click();
    await page.locator('#remove-ocr-btn').click();
    await expect(page.locator('#ocr-status')).toHaveText('NOT INSTALLED');

    console.log(
      `OCR_RTF_E2E[${testInfo.project.name}]: ${JSON.stringify({
        cleanCer: cleanErr.cer,
        cleanWer: cleanErr.wer,
        cleanConf: cleanInfo.match(/OCR (\d+(?:\.\d+)?)%/)?.[1] ?? null,
        lowContrastCer: lowErr.cer,
        lowContrastWer: lowErr.wer,
        lowContrastConf: lowInfo.match(/OCR (\d+(?:\.\d+)?)%/)?.[1] ?? null,
        jpegCer: jpegErr?.cer ?? null,
        jpegWer: jpegErr?.wer ?? null,
        jpegConf: jpegInfo.match(/OCR (\d+(?:\.\d+)?)%/)?.[1] ?? null,
        webpCer: webpErr?.cer ?? null,
        webpWer: webpErr?.wer ?? null,
        webpConf: webpInfo.match(/OCR (\d+(?:\.\d+)?)%/)?.[1] ?? null,
        mixedPage2Cer: mixedPage2Err.cer,
        mixedPage2Wer: mixedPage2Err.wer,
        mixedConf: mixedInfo.match(/OCR (\d+(?:\.\d+)?)%/)?.[1] ?? null,
      })}`,
    );

    expect(docLeaks).toEqual([]);
    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);
  });
});
