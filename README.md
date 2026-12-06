# LEXSIFT

**Look beyond the words.** A private, local-first document intelligence workspace built with React, TypeScript, and Vite.

## Features

- **Local-First Workspace**: Text and supported files stay in the current browser session with no backend, database, analytics, or external tracking.
- **The Lexical Engine**: Dedicated HTML5 Canvas visualization (`LexicalEngineCanvas`) with proportional gear rotation ratios, fixed-length slider-crank piston linkages, conveyor belt tokens, `prefers-reduced-motion` support, and full lifecycle cleanup.
- **Document Input & Extraction**: Paste text or upload/drop local `.txt` and `.md` files with live word/character counters, 5 MiB file-size guard, and 500,000-character limit.
- **Methodology, Benchmarks & Engine Manager Views**: Clear separation of extraction, segmentation, inference, and reporting stages, plus WebGPU/WASM runtime capability detection.
- **Strict TypeScript Architecture**: Cleanly separated UI components, animation math, extraction adapters (`DocumentExtractor`), inference interfaces (`InferenceEngine`), hooks, types, and styles.

## Branding

- **Palette**: `#17171A` (Background), `#C9A85C` (Gold Accent), `#FF2E7E` (Pink Highlight), `#F5F5F5` (Primary Text)
- **Assets**: All 11 SVG/PNG/ICO branding assets (`logo-mark.svg`, `logo-horizontal.svg`, `logo-horizontal-light.svg`, `logo-stacked.svg`, `favicon.svg`, `favicon.ico`, `favicon-16.png`, `favicon-32.png`, `apple-touch-icon.png`, `icon-192.png`, `icon-512.png`) and `manifest.webmanifest` are served from `public/`.

## Installation & Development

Requires **Node.js `26.13.1`** (pinned in `.nvmrc`).

```bash
# Install dependencies cleanly from lockfile
npm ci

# Start local development server
npm run dev

# Run TypeScript checking, ESLint, unit tests, and production build
npm run typecheck
npm run lint
npm test
npm run build

# Preview production build locally
npm run preview

# Run Playwright desktop & mobile verification
npm run test:e2e
```

## Current Limitations (Phase 02B)

- **No AI Detection Model Connected**: `Analyse content`, `View passages`, and `Export report` remain intentionally disabled; no fake detection scores are generated.
- **Document Formats**: Only local `.txt` and `.md` extraction is active. PDF, DOCX, RTF, and OCR extractors are planned for a future phase.
- **Benchmarks**: False positive rate, AI recall, and calibration metrics remain unmeasured (`—`) until real model evaluation is performed.
