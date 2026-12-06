# LEXSIFT — Performance & Compatibility Benchmark (Phase 09)

## 1. Bundle & Asset Sizes (`npm run build` & `npm run check:assets`)

- **31 files in `dist/`**, all `<= 25 MiB` Cloudflare Pages limit:
  - Largest WASM runtime: `ort-wasm-simd-threaded-*.wasm` (`14.16 MiB` / `3.84 MB` gzip)
  - OCR WASM cores (`public/ocr-runtime/`): `3.72 MiB` (`.wasm.js`), `2.73 MiB` (`.wasm`)
  - PDF worker: `2.14 MiB`
  - Main app JS/CSS: `288.86 kB` JS (`90.91 kB` gzip) + `8.45 kB` CSS (`2.43 kB` gzip)
- **Model & OCR Cache Sizes**: `model_int8.onnx` = `119.67 MiB` (`125,487,506` bytes); `eng.traineddata.gz` = `10.42 MiB` (`10,923,060` bytes).

## 2. Measured Browser Latency & OCR Metrics

- **Public Desktop & Mobile (`e2e/lexsift.spec.ts` + `e2e/document_extraction.spec.ts`)**: `6/6` passed in `7.7s` (`0` overflow on desktop/mobile, `9/9` PDF/DOCX fixtures).
- **Long-Document Multi-Window WASM (`e2e/long_document_analysis.spec.ts`)**:
  - `1,008` tokens (`3` windows): Chromium `3,364.9 ms`, Firefox `3,424 ms`, WebKit `3,790 ms`.
  - `767` tokens (`2` windows): Chromium `2,498 ms`, Firefox `2,446 ms`, WebKit `2,683 ms`.
- **Offline Cache & Phase 08 Report Export (`e2e/offline_cache.spec.ts`, `e2e/phase08_passages_and_reports.spec.ts`)**:
  - Chromium: `7.8s` (offline cache + corrupt recovery), `9.9s` (passage highlight + offline PDF/JSON/CSV/TXT export).
  - Firefox: `10.1s` (offline cache), `10.2s` (Phase 08 export).
  - WebKit: `long_document_analysis.spec.ts` (`28.6s`) & `ocr_and_rtf.spec.ts` (`7.3s`) passed; **Phase 09A same-origin closure (`e2e/webkit_same_origin_closure.spec.ts`) PASSED across all 3 browsers with zero skips**: Chromium `13.5s`, Firefox `16.2s`, WebKit `14.8s` (`hits=2`, `0` offline hits, `spans=7`, offline PDF/JSON/CSV/TXT exports, corrupt recovery, removal).
- **OCR CER/WER (`e2e/ocr_and_rtf.spec.ts` & `e2e/realistic_ocr_eval.spec.ts`)**:
  - `realistic_clean_scan.png` (`24px Georgia` document font, `160+` words): **CER `0.0`**, **WER `0.0`**, **confidence `95%`**, **`2,407 ms`**, downstream **`AI-LIKE`** classification.
  - `clean_scan.png` (`5x7` bitmap font): CER `0.2041`, WER `0.5714`, confidence `47%`
  - `low_contrast_scan.png`: CER `0.3158`–`0.3421`, WER `1.2`, confidence `46%` (abstained)
  - `scan.jpg`: CER `0.2041`, WER `0.5714`, confidence `43%`
  - `scan.webp`: CER `0.1837`, WER `0.5714`, confidence `46%`
  - `mixed_scanned_text.pdf` (Page 2): CER `0.2273`, WER `0.75`, confidence `51%`
- **Hardware Tested**: Windows desktop Playwright Chromium, Firefox, WebKit (`localhost` preview, RTX 4050 for research). Physical mobile devices were not tested.
