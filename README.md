# LEXSIFT (`v1.0.0-beta.5`)

**Look beyond the words.** A private, zero-cost, 100% client-side document extraction and experimental AI-text analysis workspace.

- **Production**: https://lexsift.pages.dev
- **Repository**: https://github.com/cgupta21/lexsift

---

## Overview

LEXSIFT inspects written content locally inside your browser using Web Workers, WebAssembly (ONNX Runtime Web & Tesseract.js), and persistent Cache Storage. No document text, files, or analysis reports are ever uploaded to a backend, stored in a database, or sent to paid APIs.

> **Important Safeguard**: LEXSIFT estimates statistical and linguistic patterns—it cannot prove authorship, plagiarism, or academic misconduct, and does not achieve 100% accuracy.

---

## Supported Document Formats

- **Plain Text & Markdown**: `.txt`, `.md` (`5 MiB` / `500,000` characters)
- **PDF**: `.pdf` (`20 MiB`, `pdfjs-dist@6.5.438` in Web Worker; detects scanned/image-only pages)
- **Word Documents**: `.docx` (`20 MiB` compressed / `50 MiB` decompressed, `mammoth@1.13.1` + Central Directory ZIP-bomb pre-scan)
- **Rich Text**: `.rtf` (`20 MiB`, safe group-depth & embedded-object skipping)
- **Images & Scanned PDFs (Opt-In OCR)**: `.png`, `.jpg`/`.jpeg`, `.webp`, and scanned/mixed PDF pages (`20 MiB`, `4096px` / `12 MP`, max `20` OCR pages via `tesseract.js@7.0.0` English)

---

## Privacy, Local & Offline Operation

- **Zero Server Uploads**: All extraction, tokenization, neural inference, passage highlighting, and report generation execute locally in the browser.
- **Explicit Consent & Separate Caches**:
  - AI inference is **inactive by default** (`NOT CONNECTED`). Using experimental AI detection requires explicit user consent directly in the Detector workspace (or **Engine manager**) to download the `119.67 MiB` INT8 ONNX model (`lexsift-model-cache-v1`).
  - Client-side OCR requires separate explicit consent to download `eng.traineddata.gz` (`10.42 MiB`) into an isolated cache (`lexsift-ocr-cache-v1`).
- **Service Worker & Cache Lifecycle**: `public/sw.js` uses build-versioned shell caching (`lexsift-shell-v1.0.0-beta.3`) and purges obsolete shell caches while preserving `lexsift-model-cache-v1` and `lexsift-ocr-cache-v1`.
- **Documentation**: Historical phase, research, security, and release reports are organized under `docs/phases/`, `docs/research/`, `docs/security/`, and `docs/release/`.
- **Report Privacy Default**: Exported PDF, JSON, CSV, and TXT reports **exclude original document text by default**.

---

## Experimental AI Model, Benchmarks & Limitations

- **Model**: `fakespot-ai/roberta-base-ai-text-detection-v1` (revision `f9cdb14d1f8b105f597d80fa7b56f20c6ea0e9db`), dynamic INT8 ONNX (`119.67 MiB`, SHA-256 `b2302357b2e704b66ac5133032169d55b39cf88d068c3244388dab29b22dc051`), served from Hugging Face (`cgupta21/lexsift-roberta-onnx-int8` at immutable commit `7462f5bce6b317b8468c304069d5f302bad15b60`).
- **Calibration & Windowing**: Phase 03B Platt scaling (`thrAiLike=0.9769`, `thrHumanLike=0.2907`) over overlapping `510`-token windows (`64`-token overlap, deduplicated `cov_logit_platt` aggregation, `MAX_DOCUMENT_WINDOWS=120`).
- **Independent Release Holdout (`release_holdout.jsonl`, `n = 447`: `201` Human / `246` AI)**:
  - **FPR**: **`0.0%`** (`0/201`, 95% CI `[0.0%, 1.88%]`), **Precision**: `100.0%`
  - **Overall AI Recall**: **`59.76%`** (`[53.52%, 65.69%]`) — **`85.71%`** on documents `>= 300` words (`n = 53`), `63.46%` on `100–299` words, `32.73%` on `< 100` words
  - **Overall Coverage**: **`64.43%`** (`288/447` classified, `159` abstained) — **`83.02%`** on `>= 300` words
  - **AUROC / ECE**: `0.9698` / `0.0257`
- **Realistic Document-Font OCR**: `0.0` CER / `0.0` WER / `95%` confidence in `2,407 ms` (`realistic_clean_scan.png`); degraded OCR (`< 60%` confidence) automatically abstains from AI classification.
- **Known Limitations**: Recommended for **300+ English words**. Reliability is reduced on short text (`< 150` words), paraphrased or human-edited AI text, dialogue/short-fragment text, non-English text, and severely degraded scans.

---

## Browser Compatibility

Verified in desktop **Chromium**, **Firefox**, and **WebKit** (`playwright`):
- Core extraction, offline caching, multi-window WASM inference, passage highlighting, and offline PDF/JSON/CSV/TXT exports verified across all 3 engines.
- Hardware tested: Windows desktop browsers (`1280x800` and `390x844` responsive viewports); physical mobile hardware was not tested.

---

## Installation & Development

Requires **Node.js `26.13.1`** (`.nvmrc`).

```bash
npm ci
npm run dev          # Local dev server
npm run typecheck    # Strict TypeScript check
npm run lint         # ESLint
npm test             # Vitest unit suite (35 tests)
npm run build        # Production build (dist/)
npm run check:assets # Verify all dist/ files <= 25 MiB Cloudflare Pages limit
npm run test:e2e     # Playwright E2E suite
```

---

## Licensing & Attribution

- Application source code: project repository (`cgupta21/lexsift`).
- Primary model weights & tokenizer: `fakespot-ai/roberta-base-ai-text-detection-v1` (Apache-2.0 License, Fakespot).
- Runtime libraries: ONNX Runtime Web (MIT), Transformers.js (Apache-2.0), PDF.js (Apache-2.0), Mammoth.js (BSD-2-Clause), Tesseract.js (Apache-2.0).
