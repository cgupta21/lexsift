import path from 'node:path';
import { expect, test } from '@playwright/test';

const fixture = (name: string) => path.resolve(process.cwd(), 'e2e/fixtures/docs', name);

test.describe('Phase 05A PDF & DOCX Local Extraction', () => {
  test('extracts multi-page PDF, structured DOCX, and safely handles errors and ZIP bombs', async ({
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
      if (
        !url.startsWith('http://127.0.0.1:4173') &&
        !url.startsWith('http://127.0.0.1:4179') &&
        !url.startsWith('blob:') &&
        !url.startsWith('data:')
      ) {
        externalRequests.push(url);
      }
    });

    await page.goto('/');
    await page.locator('#file-tab').click();

    // 1. Multi-page PDF with Unicode & scanned page 2
    await page.locator('#file').setInputFiles(fixture('multi_page_unicode.pdf'));
    await expect(page.locator('#file-info')).toContainText('3 pages', { timeout: 20_000 });
    await expect(page.locator('#file-info')).toContainText('67% page coverage');
    await expect(page.locator('#extraction-warnings')).toContainText('Scanned or image-only content');
    await expect(page.locator('#file-preview')).toContainText('Page One: Local Document Inspection');
    await expect(page.locator('#file-preview')).toContainText('café');
    await expect(page.locator('#file-preview')).toContainText('Page Three: Final summary paragraph.');

    // 2. Empty PDF
    await page.locator('#file').setInputFiles(fixture('empty.pdf'));
    await expect(page.locator('#file-info')).toContainText('no extractable text', { timeout: 15_000 });

    // 3. Encrypted PDF
    await page.locator('#file').setInputFiles(fixture('encrypted.pdf'));
    await expect(page.locator('#file-info')).toContainText('password-protected or encrypted', {
      timeout: 15_000,
    });

    // 4. Corrupted PDF
    await page.locator('#file').setInputFiles(fixture('corrupted.pdf'));
    await expect(page.locator('#file-info')).toContainText('Could not extract PDF', {
      timeout: 15_000,
    });

    // 5. Spoofed PDF (wrong magic bytes)
    await page.locator('#file').setInputFiles(fixture('spoofed.pdf'));
    await expect(page.locator('#file-info')).toContainText('File signature does not match', {
      timeout: 15_000,
    });

    // 6. Structured DOCX (headings, Unicode, lists, table)
    await page.locator('#file').setInputFiles(fixture('structured.docx'));
    await expect(page.locator('#file-info')).toContainText('7 paragraphs', { timeout: 15_000 });
    await expect(page.locator('#file-preview')).toContainText('Project Overview');
    await expect(page.locator('#file-preview')).toContainText('naïve café');
    await expect(page.locator('#file-preview')).toContainText('First list item');
    await expect(page.locator('#file-preview')).toContainText('Metric | Value');
    await expect(page.locator('#file-preview')).toContainText('Coverage | 100%');

    // 7. Empty DOCX
    await page.locator('#file').setInputFiles(fixture('empty.docx'));
    await expect(page.locator('#file-info')).toContainText('no extractable text', {
      timeout: 15_000,
    });

    // 8. Corrupted DOCX
    await page.locator('#file').setInputFiles(fixture('corrupted.docx'));
    await expect(page.locator('#file-info')).toContainText('Malformed DOCX archive', {
      timeout: 15_000,
    });

    // 9. ZIP bomb DOCX
    await page.locator('#file').setInputFiles(fixture('zip_bomb.docx'));
    await expect(page.locator('#file-info')).toContainText('50 MiB decompressed size safety limit', {
      timeout: 15_000,
    });

    console.log(`DOC_EXTRACTION_E2E[${testInfo.project.name}]: PASSED (9/9 fixtures)`);
    expect(externalRequests).toEqual([]);
    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);
  });
});
