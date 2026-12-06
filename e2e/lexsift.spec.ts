import { expect, test } from '@playwright/test';

test.describe('LEXSIFT Phase 02A production build', () => {
  test('renders without console errors, missing assets, or horizontal overflow', async ({
    page,
  }) => {
    const consoleErrors: string[] = [];
    const pageErrors: string[] = [];
    const failedResponses: string[] = [];

    page.on('console', (msg) => {
      if (msg.type() === 'error') {
        consoleErrors.push(msg.text());
      }
    });
    page.on('pageerror', (err) => {
      pageErrors.push(err.message);
    });
    page.on('response', (res) => {
      if (res.status() >= 400) {
        failedResponses.push(`${String(res.status())} ${res.url()}`);
      }
    });

    await page.goto('/');
    await expect(page.locator('h1')).toContainText('Look beyond');

    // Verify logo images loaded cleanly
    const imgStatus = await page.evaluate(() =>
      Array.from(document.querySelectorAll('img')).map((img) => ({
        src: img.getAttribute('src'),
        complete: img.complete,
        naturalWidth: img.naturalWidth,
      })),
    );
    expect(imgStatus.length).toBeGreaterThanOrEqual(2);
    for (const img of imgStatus) {
      expect(img.complete).toBe(true);
      expect(img.naturalWidth).toBeGreaterThan(0);
    }

    // Verify no horizontal overflow on all views
    const viewButtons = [
      null,
      page.getByRole('button', { name: 'How it works' }),
      page.getByRole('button', { name: 'Benchmarks' }),
      page.getByRole('button', { name: /Engine manager/i }),
    ];

    for (const btn of viewButtons) {
      if (btn) {
        await btn.click();
      }
      const overflow = await page.evaluate(
        () => document.documentElement.scrollWidth - window.innerWidth,
      );
      expect(overflow).toBeLessThanOrEqual(0);
    }

    // Return to Detector and test Privacy dialog
    await page.getByRole('button', { name: 'Detector' }).click();
    await page.getByRole('button', { name: 'Privacy' }).click();
    await expect(page.locator('#privacy')).toBeVisible();
    await page.getByRole('button', { name: 'Close' }).click();
    await expect(page.locator('#privacy')).toBeHidden();

    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);
    expect(failedResponses).toEqual([]);
  });

  test('runs Lexical Engine animation lifecycle, pause/resume, and local input/extraction', async ({
    page,
  }) => {
    await page.goto('/');

    const canvas = page.locator('#engine-canvas');
    await expect(canvas).toBeVisible();

    const box = await canvas.boundingBox();
    expect(box).not.toBeNull();
    expect(box?.width ?? 0).toBeGreaterThan(200);
    expect(box?.height ?? 0).toBeGreaterThan(100);

    // Confirm canvas animates over time
    const frameA = await page.evaluate(() => {
      const c = document.getElementById('engine-canvas') as HTMLCanvasElement | null;
      return c ? c.toDataURL() : '';
    });
    await page.waitForTimeout(250);
    const frameB = await page.evaluate(() => {
      const c = document.getElementById('engine-canvas') as HTMLCanvasElement | null;
      return c ? c.toDataURL() : '';
    });
    expect(frameA.length).toBeGreaterThan(100);
    expect(frameB).not.toBe(frameA);

    // Pause motion and confirm frame stabilizes
    const motionBtn = page.locator('#motion');
    await motionBtn.click();
    await expect(motionBtn).toHaveText('Resume motion');
    await expect(motionBtn).toHaveAttribute('aria-pressed', 'true');

    const pausedFrameA = await page.evaluate(() => {
      const c = document.getElementById('engine-canvas') as HTMLCanvasElement | null;
      return c ? c.toDataURL() : '';
    });
    await page.waitForTimeout(200);
    const pausedFrameB = await page.evaluate(() => {
      const c = document.getElementById('engine-canvas') as HTMLCanvasElement | null;
      return c ? c.toDataURL() : '';
    });
    expect(pausedFrameB).toBe(pausedFrameA);

    // Resume motion
    await motionBtn.click();
    await expect(motionBtn).toHaveText('Pause motion');

    // Test text input & word counter
    const textarea = page.locator('#content');
    await textarea.fill('Precision local text inspection.');
    await expect(page.locator('#count')).toHaveText('4 words · 32 characters');
    await expect(page.locator('#analyse')).toBeDisabled();

    // Test file upload extraction (.txt)
    await page.locator('#file-tab').click();
    await page.locator('#file').setInputFiles('e2e/fixtures/sample.txt');
    await expect(page.locator('#file-info')).toContainText('Loaded locally. Inference unavailable.');
    await expect(page.locator('#file-preview')).toContainText('Local file extraction test content.');
    await expect(page.locator('#count')).toHaveText('5 words · 35 characters');
  });
});
