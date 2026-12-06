import { describe, expect, it } from 'vitest';
import {
  MAX_CHARACTERS,
  MAX_FILE_SIZE_BYTES,
  countTextMetrics,
  extractLocalDocument,
  formatTextMetrics,
} from './textExtractor';

describe('textExtractor', () => {
  it('counts words and characters accurately', () => {
    expect(countTextMetrics('')).toEqual({ words: 0, characters: 0 });
    expect(countTextMetrics('   \n\t ')).toEqual({ words: 0, characters: 6 });
    expect(countTextMetrics('Hello world from LEXSIFT')).toEqual({ words: 4, characters: 24 });
    expect(formatTextMetrics({ words: 4, characters: 24 })).toBe('4 words · 24 characters');
  });

  it('extracts local TXT and Markdown files', async () => {
    const file = new File(['# Heading\n\nSample markdown body.'], 'notes.md', {
      type: 'text/markdown',
    });
    const result = await extractLocalDocument(file);

    expect(result.status).toBe('ready');
    expect(result.text).toBe('# Heading\n\nSample markdown body.');
    expect(result.infoMessage).toContain('Loaded locally. Inference unavailable.');
  });

  it('rejects unimplemented formats without faking extraction', async () => {
    const file = new File(['%PDF-1.7'], 'sample.pdf', { type: 'application/pdf' });
    const result = await extractLocalDocument(file);

    expect(result.status).toBe('unsupported');
    expect(result.text).toBe('');
    expect(result.infoMessage).toContain('Extraction is not implemented for this format yet.');
  });

  it('rejects files exceeding 5 MiB limit', async () => {
    const oversized = new File(['a'], 'big.txt', { type: 'text/plain' });
    Object.defineProperty(oversized, 'size', { value: MAX_FILE_SIZE_BYTES + 1 });
    const result = await extractLocalDocument(oversized);

    expect(result.status).toBe('too-large');
    expect(result.infoMessage).toContain('5 MiB local extraction limit');
  });

  it('rejects text exceeding 500,000 characters', async () => {
    const longText = 'x'.repeat(MAX_CHARACTERS + 1);
    const file = new File([longText], 'long.txt', { type: 'text/plain' });
    const result = await extractLocalDocument(file);

    expect(result.status).toBe('text-limit-exceeded');
    expect(result.infoMessage).toContain('500,000-character limit');
  });
});
