# LEXSIFT — Document Extraction Report (Phase 05A)

## Supported Formats & Limits

| Format | Engine / Library | File Size Limit | Security & Integrity Controls |
| --- | --- | --- | --- |
| `.txt`, `.md` | `plainTextExtractor` (UTF-8) | `5 MiB` / `500,000` chars | Local browser read only; no HTML rendering |
| `.pdf` | `pdfjs-dist@6.5.438` (Web Worker) | `20 MiB` | `%PDF-` signature check, `disableFontFace: true`, `disableAutoFetch: true`, `disableStream: true`, `useSystemFonts: false`, `PasswordException` & `InvalidPDFException` handling |
| `.docx` | `mammoth@1.13.1` + `zipSecurity.ts` (Web Worker) | `20 MiB` compressed / `50 MiB` decompressed | `PK\x03\x04` signature check, Central Directory pre-scan (`<= 5,000` entries, `<= 50 MiB` decompressed, `<= 100:1` compression ratio, `word/document.xml` presence), pure-TS HTML-to-plain-text parser (`parseMammothHtml`, no `innerHTML`) |
| `.rtf` | `extractRtfText` (`src/extraction/rtfExtractor.ts`, Web Worker) | `20 MiB` / `500,000` chars | `{\rtf` signature check, max group depth `64`, ignores `\pict` / `\object` / `\objdata` / `\binN` |
| `.png`, `.jpg`, `.jpeg`, `.webp` | `tesseract.js@7.0.0` + `imagePreprocessor.ts` (Web Worker) | `20 MiB` / `4096px` / `12 MP` | Magic-byte signature check, EXIF orientation, grayscale contrast stretch, explicit OCR consent (`lexsift-ocr-cache-v1`), `< 60%` confidence AI abstention |

See [`OCR-EXTRACTION-REPORT.md`](OCR-EXTRACTION-REPORT.md) for Phase 05B OCR benchmarks, cache isolation, and cross-browser results.

## Structured Extraction Output (`src/types/extraction.ts`)

Every extracted document returns:
- `format`, `fileName`, `fileSizeBytes`, `extension`
- Full `text` (never silently truncated) and UI `previewText` (`3,000` chars with explicit truncation notice on preview only)
- `pageCount`, `pages: PageMapping[]` (`pageNumber`, `startOffset`, `endOffset`, `charCount`, `wordCount`, `isScannedOrEmpty`)
- `paragraphs: ParagraphMapping[]` (`id`, `kind`: `heading | paragraph | list-item | table-row`, `pageNumber?`, `startOffset`, `endOffset`, `text`)
- `wordCount`, `characterCount`, `warnings`, `unsupportedContent`, `extractionCoverage`

## Known Weaknesses & Safeguards

1. **Scanned / Image-Only PDFs**: Pages with zero extractable text operators are flagged in `unsupportedContent: ['scanned-pages-require-ocr']` with page numbers and reduced `extractionCoverage`; OCR is deferred to Phase 05B.
2. **DOCX Embedded Images**: Embedded images are skipped and flagged (`embedded-images`); no external image URLs are fetched.
3. **Complex Multi-Column PDFs**: PDF.js item vertical-gap reconstruction preserves standard reading order but may interleave multi-column layouts.
4. **Long-Document Detection Guard**: Documents exceeding `380` words (~512 tokens) display an explicit limitation notice in `InputPanel` and cannot be classified using only their first token window (full-document segmentation & aggregation deferred to Phase 06).

## Verification Results (`e2e/document_extraction.spec.ts` & `src/extraction/zipSecurity.test.ts`)

Tested across **Chromium (`3.1s`), Firefox (`3.9s`), and WebKit (`2.4s`)** with `0` external requests and `0` console/page errors across all 9 fixtures:
- `multi_page_unicode.pdf`: 3 pages, Unicode `café`, scanned page 2 detected -> `67% page coverage` + OCR warning.
- `empty.pdf`: Safe `empty` status with no-extractable-text warning.
- `encrypted.pdf`: Safe `encrypted` error (`password-protected or encrypted`).
- `corrupted.pdf`: Safe `error` status (`Could not extract PDF`).
- `spoofed.pdf`: Rejected by `%PDF-` signature check.
- `structured.docx`: Extracted `7` paragraphs (`heading`, `paragraph` with Unicode `naïve café`, `list-item`, `table-row` `Metric | Value` / `Coverage | 100%`).
- `empty.docx`: Safe `empty` status.
- `corrupted.docx`: Rejected by Central Directory check (`Malformed DOCX archive`).
- `zip_bomb.docx`: Blocked before inflation (`50 MiB decompressed size safety limit`).
