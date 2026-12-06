import fs from 'node:fs';
import path from 'node:path';
import { describe, expect, it } from 'vitest';
import { detectImageSignature, normalizeGrayscaleContrast } from './imagePreprocessor';
import { isApprovedOcrUrl } from './ocrCache';
import { extractRtfText, validateRtfSignature } from './rtfExtractor';

describe('rtfExtractor, imagePreprocessor & ocrCache security', () => {
  it('extracts RTF paragraphs, Unicode escapes, and ignores embedded objects', () => {
    const rtf = fs.readFileSync(
      path.resolve(process.cwd(), 'e2e/fixtures/docs/sample_unicode.rtf'),
      'latin1',
    );
    expect(validateRtfSignature(rtf)).toBe(true);
    const parsed = extractRtfText(rtf);

    expect(parsed.paragraphs.length).toBe(2);
    expect(parsed.text).toContain('First paragraph with “smart quotes” and café.');
    expect(parsed.text).toContain('Second paragraph after RTF break.');
    expect(parsed.unsupportedContent).toContain('embedded-objects');
  });

  it('rejects invalid RTF signatures and deep nesting', () => {
    expect(validateRtfSignature('Not an RTF')).toBe(false);
    expect(() => extractRtfText('Not an RTF')).toThrowError(/valid RTF/);
    const deep = '{\\rtf1 ' + '{'.repeat(70) + 'x' + '}'.repeat(70) + '}';
    expect(() => extractRtfText(deep)).toThrowError(/nesting exceeded/);
  });

  it('validates PNG, JPEG, WebP signatures and normalizes low-contrast grayscale', () => {
    const png = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
    const jpg = new Uint8Array([0xff, 0xd8, 0xff, 0xe0]);
    const webp = new Uint8Array([
      0x52, 0x49, 0x46, 0x46, 0x00, 0x00, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50,
    ]);
    expect(detectImageSignature(png)).toBe('png');
    expect(detectImageSignature(jpg)).toBe('jpeg');
    expect(detectImageSignature(webp)).toBe('webp');
    expect(detectImageSignature(new Uint8Array([1, 2, 3, 4]))).toBeNull();

    // Low-contrast 135..165 should stretch across 0..255
    const pixels = new Uint8ClampedArray([
      135, 135, 135, 255, 165, 165, 165, 255, 150, 150, 150, 255,
    ]);
    normalizeGrayscaleContrast(pixels);
    expect(pixels[0]).toBe(0);
    expect(pixels[4]).toBe(255);
  });

  it('enforces OCR URL allowlist', () => {
    const origin = 'https://lexsift.pages.dev';
    expect(isApprovedOcrUrl('/ocr-runtime/worker.min.js', origin)).toBe(true);
    expect(isApprovedOcrUrl('https://tessdata.projectnaptha.com/4.0.0/eng.traineddata.gz', origin)).toBe(true);
    expect(isApprovedOcrUrl('https://evil.example.com/eng.traineddata.gz', origin)).toBe(false);
  });
});
