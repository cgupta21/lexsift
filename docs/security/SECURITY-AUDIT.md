# LEXSIFT — Final Security & Privacy Audit (Phase 09)

## 1. Dependency Audit

- **`npm audit --omit=dev --json` (Production runtime, `85` prod / `437` total deps)**: **`0` vulnerabilities** (`critical: 0`, `high: 0`, `moderate: 0`, `low: 0`).
- **`npm audit --json` (Dev-only)**: `2` critical (`vitest` / `tinypool`), `1` moderate (`@vitest/mocker`) — strictly local/CI test-runner `devDependencies` (`vitest@3.2.7`; remediation requires a breaking major upgrade to `vitest@5.1.2`), never bundled into `dist/` or deployed to Cloudflare Pages.
- **CSP Compatibility Verified (`public/_headers`)**: Verified ONNX WASM (`'wasm-unsafe-eval'`), PDF.js & Tesseract OCR workers (`worker-src 'self' blob:`), HF/Tessdata fetches (`connect-src`), offline Service Worker operation, and client-side PDF/JSON/CSV/TXT exports.

## 2. Application & Parsing Controls

- **Content Security Policy (`public/_headers`)**: Added strict Cloudflare Pages headers (`default-src 'self'`, `script-src 'self' 'wasm-unsafe-eval'`, `worker-src 'self' blob:`, `connect-src 'self' https://huggingface.co https://*.huggingface.co https://*.hf.co https://tessdata.projectnaptha.com https://cdn.jsdelivr.net`, `object-src 'none'`, `frame-ancestors 'none'`, `Referrer-Policy: no-referrer`, `X-Content-Type-Options: nosniff`).
- **Document Parsing**:
  - PDF (`pdfjs-dist`): `%PDF-` signature check, `disableFontFace: true`, `disableAutoFetch: true`, `disableStream: true`, `20 MiB` limit.
  - DOCX (`zipSecurity.ts` + `docxHtmlParser.ts`): `PK\x03\x04` check, Central Directory pre-scan (`<= 5,000` entries, `<= 50 MiB` decompressed, `<= 100:1` ratio), pure-TS HTML-to-text (zero `innerHTML`).
  - RTF (`rtfExtractor.ts`): `{\rtf` check, max group depth `64`, ignores `\pict` / `\object` / `\objdata` / `\binN`.
  - Images (`imagePreprocessor.ts`): PNG/JPEG/WebP magic-byte check, `4096px` / `12 MP` / `20`-page OCR limits.
- **XSS, CSV & Export Privacy**:
  - Zero `dangerouslySetInnerHTML` in passage highlighting (`PassageViewerDialog.tsx`).
  - CSV formula injection neutralized (`escapeCsvCell` prefixes `=`, `+`, `-`, `@`, `\t`, `\r` with `'`), filenames sanitized (`sanitizeReportFilename`).
  - Original document text **excluded by default** across JSON, CSV, TXT, PDF, and clipboard summary (`reportExporter.test.ts` verified via independent `pdfjs-dist` parser).
- **Network & Cache Isolation**: `0` document-content leaks across all E2E suites; separate `lexsift-shell-v1`, `lexsift-model-cache-v1`, and `lexsift-ocr-cache-v1` caches; SHA-256 + byte-length verification on model load; no Hugging Face tokens in `src/` or `public/`.
