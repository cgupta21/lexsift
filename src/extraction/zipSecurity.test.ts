import fs from 'node:fs';
import path from 'node:path';
import { describe, expect, it } from 'vitest';
import { parseMammothHtml } from './docxHtmlParser';
import { inspectDocxZipArchive, validatePdfSignature } from './zipSecurity';

function loadFixtureBuffer(name: string): ArrayBuffer {
  const buf = fs.readFileSync(path.resolve(process.cwd(), 'e2e/fixtures/docs', name));
  return buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
}

describe('zipSecurity & docxHtmlParser', () => {
  it('validates PDF signatures and rejects spoofed PDFs', () => {
    const valid = new Uint8Array(loadFixtureBuffer('multi_page_unicode.pdf'));
    const spoofed = new Uint8Array(loadFixtureBuffer('spoofed.pdf'));
    expect(validatePdfSignature(valid)).toBe(true);
    expect(validatePdfSignature(spoofed)).toBe(false);
  });

  it('accepts valid DOCX archives and blocks ZIP bombs and corrupted archives', () => {
    const validDocx = loadFixtureBuffer('structured.docx');
    const info = inspectDocxZipArchive(validDocx);
    expect(info.hasDocumentXml).toBe(true);
    expect(info.entryCount).toBe(4);

    const corrupted = loadFixtureBuffer('corrupted.docx');
    expect(() => inspectDocxZipArchive(corrupted)).toThrowError(/Malformed DOCX archive/);

    const zipBomb = loadFixtureBuffer('zip_bomb.docx');
    expect(() => inspectDocxZipArchive(zipBomb)).toThrowError(/50 MiB decompressed size safety limit/);
  });

  it('parses headings, paragraphs, lists, and tables safely without HTML injection', () => {
    const html =
      '<h1>Title &amp; Scope</h1>' +
      '<p>Body with &lt;script&gt;alert(1)&lt;/script&gt;</p>' +
      '<ul><li>Item one</li><li>Item two</li></ul>' +
      '<table><tr><th>Col A</th><th>Col B</th></tr><tr><td><p>1</p></td><td><p>2</p></td></tr></table>';
    const parsed = parseMammothHtml(html);

    expect(parsed.paragraphs.map((p) => p.id)).toEqual(['p-1', 'p-2', 'p-3', 'p-4', 'p-5', 'p-6']);
    expect(parsed.paragraphs.map((p) => p.kind)).toEqual([
      'heading',
      'paragraph',
      'list-item',
      'list-item',
      'table-row',
      'table-row',
    ]);
    expect(parsed.text).toContain('Title & Scope');
    expect(parsed.text).toContain('Col A | Col B');
    expect(parsed.text).toContain('1 | 2');
  });
});
