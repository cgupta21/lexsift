# LEXSIFT — OCR & Additional Formats Extraction Report (Phase 05B)

## 1. OCR Engine & Runtime Distribution

- **Library**: `tesseract.js@7.0.0` (exact pinned version in `package.json`, Apache-2.0 / MIT).
- **Language Model**: English (`eng`), `https://tessdata.projectnaptha.com/4.0.0/eng.traineddata.gz` (`10,923,060` bytes / `10.42 MiB`, gzip magic `0x1f 0x8b` verified).
- **Runtime Assets (`public/ocr-runtime/`)**:
  - `worker.min.js` (`workerBlobURL: false`, same-origin `/ocr-runtime/worker.min.js`)
  - `tesseract-core-relaxedsimd-lstm.wasm.js` (`3.72 MiB`) & `.wasm` (`2.73 MiB`)
  - `tesseract-core-simd-lstm.wasm.js` (`3.72 MiB`) & `.wasm` (`2.73 MiB`)
  - `tesseract-core-lstm.wasm.js` (`3.72 MiB`) & `.wasm` (`2.72 MiB`)
- **Cloudflare Pages Compliance**: All 30 files in `dist/` pass `npm run check:assets` (`25 MiB` per-file limit; largest OCR asset is `3.72 MiB`, largest overall asset is `ort-wasm-simd-threaded-*.wasm` at `14.16 MiB`).

## 2. Explicit Consent & Cache Isolation

- **Dedicated Cache**: `lexsift-ocr-cache-v1` (`src/extraction/ocrCache.ts`), strictly separate from `lexsift-model-cache-v1` (AI detection model) and `lexsift-shell-v1`.
- **Consent Gate**: Uploading PNG/JPG/WebP or a scanned PDF before explicit installation does **not** fetch `eng.traineddata.gz`; image files return an explicit consent prompt (`Install OCR in Engine manager`), and scanned PDF pages are flagged as `scanned-pages-require-ocr`.
- **Service Worker (`public/sw.js`)**: Serves `/ocr-lang/*` and `/ocr-runtime/*` from `lexsift-ocr-cache-v1` when installed without auto-caching on initial page load.

## 3. Image Preprocessing & Safety Limits (`src/extraction/imagePreprocessor.ts`)

- **Magic-Byte Validation**: `detectImageSignature` verifies PNG (`89 50 4E 47`), JPEG (`FF D8 FF`), and WebP (`RIFF....WEBP`) headers before decoding.
- **Dimension & Resource Caps**: `MAX_IMAGE_DIMENSION = 4096` px, `MAX_IMAGE_PIXELS = 12_000_000` (12 MP), `MAX_OCR_PAGES = 20` per PDF, `20 MiB` file limit.
- **Conservative Preprocessing**:
  - EXIF orientation normalization via `createImageBitmap(blob, { imageOrientation: 'from-image' })`.
  - Resolution scaling (`TARGET_MIN_OCR_WIDTH = 1000` px up to `2.5x`, `TARGET_MAX_OCR_DIMENSION = 2400` px).
  - Grayscale luminance conversion + conservative 1%–99% histogram contrast stretch (`normalizeGrayscaleContrast`).
  - WebKit compatibility: `textExtractor.ts` preprocesses single images on the main thread when OCR is enabled and coordinates main-thread PDF page canvas rendering (`needs_main_render`) when `OffscreenCanvas` is unavailable inside Web Workers.

## 4. Safe RTF Extraction (`src/extraction/rtfExtractor.ts`)

- Validates `{\rtf` header signature (`validateRtfSignature`).
- Decodes `\uN` Unicode escapes (with `\ucN` skip count), `\'hh` Windows-1252 hex escapes, `\par` / `\line` / `\tab`, and standard typography controls (`\emdash`, `\endash`, smart quotes).
- Safely skips `\pict`, `\object`, `\objdata`, `\binN` binary payloads, and metadata destination groups (`\*`, `\fonttbl`, `\colortbl`, `\stylesheet`, `\info`), enforcing max group nesting depth (`64`) and `500,000` character output bound.

## 5. OCR Quality & AI Abstention Safeguards

- `OcrQualityReport` (`src/types/extraction.ts`) tracks `meanConfidence` (0–100%), `lowConfidenceCount`, `lowConfidenceRegions` (word bounding boxes with confidence `< 60%`), `ocrPages`, and `lowQualityAbstain`.
- **Strict Separation**: OCR recognition confidence is never presented as AI authorship probability. When `meanConfidence < 60%`, `InputPanel` disables AI classification (`lowQualityAbstain = true`) with an explicit explanation.

## 6. Cross-Browser E2E & Accuracy Measurements (`e2e/ocr_and_rtf.spec.ts`)

Run against production build (`vite preview` + `playwright.experimental.config.ts`, 34.0s total):

| Browser | Runtime | `clean_scan.png` CER | `clean_scan.png` WER | `low_contrast_scan.png` CER | `low_contrast_scan.png` WER |
| --- | --- | --- | --- | --- | --- |
| Chromium | `6.5s` | `0.2041` | `0.5714` | `0.3158` | `1.2` |
| Firefox | `9.1s` | `0.2041` | `0.5714` | `0.3158` | `1.2` |
| WebKit | `6.9s` | `0.2041` | `0.5714` | `0.3421` | `1.2` |

- Verified in all 3 browsers: RTF Unicode/control extraction (`sample_unicode.rtf`), pre-consent download block, explicit OCR install (`lexsift-ocr-cache-v1` populated while `lexsift-model-cache-v1` stays `0` keys), offline reload, offline PNG/low-contrast PNG/JPEG/WebP/mixed PDF (`PAGE ONE DIRECT TEXT FROM PDF.` + OCR page 2) extraction, empty/corrupted image rejection, `0` leaked document bytes, and OCR cache removal.
