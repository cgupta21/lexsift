<p align="center">
  <img src="public/assets/logo-mark.svg" alt="LEXSIFT logo" width="56" height="56" />
</p>

<h1 align="center">LEXSIFT</h1>

<p align="center">
  Client-side document extraction and statistical AI-text analysis in the browser.
</p>

<p align="center">
  <a href="https://lexsift.pages.dev/">Live App</a> ·
  <a href="MODEL_CARD.md">Model Card</a> ·
  <a href="PRIVACY.md">Privacy</a> ·
  <a href="SECURITY.md">Security</a> ·
  <a href="https://github.com/cgupta21">Developer</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/version-v1.0.0--beta.6-C9A85C?style=flat-square" alt="Version v1.0.0-beta.6" />
  <img src="https://img.shields.io/badge/license-MIT-17171A?style=flat-square" alt="License MIT" />
  <img src="https://github.com/cgupta21/lexsift/actions/workflows/ci.yml/badge.svg" alt="CI" />
</p>

---

## Overview

LEXSIFT extracts text from documents and images and runs calibrated AI-text likelihood estimation entirely inside your browser using Web Workers, WebAssembly (ONNX Runtime Web and Tesseract.js), and persistent Cache Storage. No uploaded files, pasted text, or analysis reports are sent to a backend server.

> **Important**: LEXSIFT produces statistical estimates of linguistic patterns, not proof of authorship, plagiarism, or misconduct. Do not use it as the sole basis for academic penalties, employment decisions, or formal accusations.

---

## Key Features

- **100% Client-Side Execution**: Document parsing, OCR, tokenization, neural inference, and report export run locally in Web Workers.
- **Explicit Consent & Offline Caching**: AI detection and OCR are inactive by default and only download assets after explicit user action.
- **Calibrated Scoring & Safeguards**: Reports Human-like, Uncertain, or AI-like classifications with 4-decimal thresholds, passage-level inspection, and mandatory abstention below 50 words.
- **Privacy-First Exports**: Exported PDF, JSON, CSV, and TXT reports exclude original document text by default.

---

## Supported Formats

| Category | Formats | Limits & Engine |
| --- | --- | --- |
| Plain Text & Markdown | `.txt`, `.md` | `5 MiB` / `500,000` characters |
| PDF | `.pdf` | `20 MiB`, `pdfjs-dist@6.5.438` (detects scanned pages) |
| Word Documents | `.docx` | `20 MiB` compressed / `50 MiB` decompressed, `mammoth@1.13.1` + ZIP-bomb pre-scan |
| Rich Text | `.rtf` | `20 MiB`, bounded group-depth & embedded-object skipping |
| Images & Scanned PDFs | `.png`, `.jpg`, `.jpeg`, `.webp` | `20 MiB`, `4096px` / `12 MP`, up to `20` OCR pages via `tesseract.js@7.0.0` (English) |

---

## Architecture & Caching

- **Inference**: `onnxruntime-web@1.31.1` (WASM) + `@huggingface/transformers@4.3.2` tokenizer inside `src/workers/inferenceWorker.ts`.
- **Model Asset**: `fakespot-ai/roberta-base-ai-text-detection-v1` (dynamic INT8 ONNX, `119.67 MiB`, SHA-256 verified) stored in `lexsift-model-cache-v1`.
- **OCR Asset**: `eng.traineddata.gz` (`10.42 MiB`) stored separately in `lexsift-ocr-cache-v1`.
- **App Shell**: Service Worker (`public/sw.js`) caches static shell assets for offline use while preserving model and OCR caches.

---

## Technology Stack & Requirements

- **Frontend**: React 19, TypeScript 5.8, Vite 7
- **Runtime**: Modern desktop or mobile browser with WebAssembly, Web Workers, and Cache Storage
- **Development**: Node.js (see `.nvmrc`) and npm

---

## Local Development & Build

```bash
git clone https://github.com/cgupta21/lexsift.git
cd lexsift
npm ci
npm run dev
```

Verification and production build commands:

```bash
npm run typecheck
npm run lint
npm test
npm run build
npm run check:assets
```

Deploy the `dist/` output to Cloudflare Pages (configured with `public/_headers` for CSP and cache control).

---

## Project Structure

```text
src/
  components/    UI panels, dialogs, navigation, and footer
  extraction/    TXT, MD, PDF, DOCX, RTF, and OCR extractors + ZIP security
  hooks/         Document input, browser inference, and dialog focus hooks
  inference/     Model manifest, Cache Storage manager, calibration, and guidance
  reporting/     PDF, JSON, CSV, TXT, and clipboard report builders
  styles/        Global CSS theme and responsive layout
  workers/       Dedicated extraction and ONNX inference Web Workers
```

---

## Detection Methodology & Benchmarks

- **Windowing**: Overlapping `510`-token windows (`64`-token overlap, `MAX_DOCUMENT_WINDOWS = 120`) with `cov_logit_platt` aggregation.
- **Thresholds**: Platt-calibrated bands (`Human-like <= 0.2907`, `Uncertain 0.2907–0.9769`, `AI-like >= 0.9769`).
- **Independent Holdout (`release_holdout.jsonl`, `n = 447`: `201` Human / `246` AI)**:
  - **Human FPR**: `0.0%` (`0/201`, 95% CI `[0.0%, 1.88%]`)
  - **Precision**: `100.0%`
  - **Overall AI Recall**: `59.76%` (`85.71%` on `>= 300` words, `n = 53`)
  - **Overall Coverage**: `64.43%` (`288/447` classified; `83.02%` on `>= 300` words)
  - **AUROC / ECE**: `0.9698` / `0.0257`

### Known Limitations

Recommended for **300+ English words**. Accuracy degrades on short inputs (`< 150` words), paraphrased or AI-assisted text, scripted dialogue, non-English text, and low-quality scans (`< 60%` OCR confidence abstains automatically). See [MODEL_CARD.md](MODEL_CARD.md) for full details.

---

## Privacy, Security & Contributing

- **Privacy**: [PRIVACY.md](PRIVACY.md)
- **Security**: [SECURITY.md](SECURITY.md)
- **Contributing**: [CONTRIBUTING.md](CONTRIBUTING.md)

---

## License & Acknowledgments

- Application source code: [MIT License](LICENSE)
- Third-party models and dependencies: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)
- Maintainer: [cgupta21](https://github.com/cgupta21)
