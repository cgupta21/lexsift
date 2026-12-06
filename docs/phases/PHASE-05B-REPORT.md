# LEXSIFT — Phase 05B Report: OCR & Additional Document Formats

## Summary

Phase 05B implemented client-side OCR (`tesseract.js@7.0.0`, English `eng` language data) for PNG, JPG/JPEG, WebP, scanned PDFs, and mixed scanned+text PDFs, along with safe local RTF extraction, conservative image preprocessing, explicit consent-gated offline caching (`lexsift-ocr-cache-v1`), and OCR-quality abstention guards. Public AI inference remains disabled (`VITE_ENABLE_EXPERIMENTAL_INFERENCE=false`).

## Implemented Components

- **OCR Cache & Consent Manager**: [`src/extraction/ocrCache.ts`](src/extraction/ocrCache.ts), [`src/hooks/useOcrManager.ts`](src/hooks/useOcrManager.ts), [`src/components/EngineView.tsx`](src/components/EngineView.tsx), [`public/sw.js`](public/sw.js)
- **Image Preprocessing**: [`src/extraction/imagePreprocessor.ts`](src/extraction/imagePreprocessor.ts) (magic-byte checks, EXIF orientation, scaling, grayscale + 1%–99% contrast normalization, `4096px` / `12 MP` limits)
- **RTF Extractor**: [`src/extraction/rtfExtractor.ts`](src/extraction/rtfExtractor.ts) (nesting limit `64`, Unicode/hex escapes, ignored `\pict` / `\object` / `\binN`)
- **Worker & Orchestration**: [`src/workers/extractionWorker.ts`](src/workers/extractionWorker.ts), [`src/extraction/textExtractor.ts`](src/extraction/textExtractor.ts), [`src/hooks/useDocumentInput.ts`](src/hooks/useDocumentInput.ts), [`src/components/InputPanel.tsx`](src/components/InputPanel.tsx), [`src/types/extraction.ts`](src/types/extraction.ts)
- **Tests & Fixtures**: [`src/extraction/rtfExtractor.test.ts`](src/extraction/rtfExtractor.test.ts), [`research/generate_ocr_fixtures.py`](research/generate_ocr_fixtures.py), [`e2e/ocr_and_rtf.spec.ts`](e2e/ocr_and_rtf.spec.ts)

## Verification Results

- `npm run typecheck`: **PASS** (`tsc --noEmit`, exit 0)
- `npm run lint`: **PASS** (`eslint .`, exit 0)
- `npm test`: **PASS** (`8` test files, `22/22` tests passed)
- `npm run build`: **PASS** (`tsc -b && vite build`, 5.37s, exit 0)
- `npm run check:assets`: **PASS** (`30` files in `dist/` <= `25 MiB` Cloudflare Pages limit; max `14.16 MiB`)
- `npx playwright test -c playwright.experimental.config.ts e2e/ocr_and_rtf.spec.ts --workers=1`: **PASS** (`3/3` browsers: Chromium `6.5s`, Firefox `9.1s`, WebKit `6.9s`; `0` console/page/leak errors)

## Remaining Limitations

1. **English-Only OCR**: Only `eng.traineddata.gz` (`10.42 MiB`) is supported in Phase 05B.
2. **Low-Quality Scan Accuracy**: Severely degraded or very small-font scans (`low_contrast_scan.png` at ~46% confidence) trigger `lowQualityAbstain` and abstain from AI classification rather than risking unreliable predictions.
3. **Long-Document Aggregation & Holdout**: Multi-window aggregation and final `release_holdout.jsonl` validation remain deferred to Phase 06.
