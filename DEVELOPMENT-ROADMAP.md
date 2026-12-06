# LEXSIFT — Development Roadmap

## Phase 01 — Approved UI & Animation Prototype (Completed)
- Dark-theme local-first workspace (`#17171A`, `#C9A85C`, `#FF2E7E`).
- Lexical Engine canvas visualization with fixed-length slider-crank piston linkages, proportional gear rotation ratios, and conveyor belt.
- Local TXT/Markdown file loading, drag-and-drop, word/character counters, and multi-view navigation (`Detector`, `How it works`, `Benchmarks`, `Engine manager`, `Privacy`).

## Phase 02A — Production Frontend Foundation (Completed)
- Migrated prototype to React 19 + strict TypeScript + Vite.
- Separated UI components, canvas animation engine, extraction logic, React hooks, types, and styles.
- Preserved exact UI, brand palette, logos, favicons, app icons, and Lexical Engine behavior.
- Added lifecycle cleanup (`ResizeObserver`, `IntersectionObserver`, `matchMedia`, `visibilitychange`, `requestAnimationFrame`).
- Established clean `DocumentExtractor` and `InferenceEngine` interfaces without fake AI scores.
- Verified with `tsc --noEmit`, ESLint, Vitest, Vite production build, and Playwright desktop/mobile E2E tests.

## Phase 02B — GitHub Repository Setup & CI (Current Phase)
- Initialize Git repository on `main`, configure `.gitignore`, pin Node.js `26.13.1` in `.nvmrc`, and include `package-lock.json`.
- Add GitHub Actions CI workflow (`.github/workflows/ci.yml`) running `npm ci`, `typecheck`, `lint`, `test`, and `build`.
- Publish public repository to `https://github.com/cgupta21/lexsift` and verify CI and Cloudflare Pages readiness.

## Phase 02B — Extended Local Document Extraction (Planned)
- Implement `DocumentExtractor` adapters for PDF, DOCX, RTF, and client-side OCR (PNG/JPG) while preserving the 5 MiB / 500k character safety bounds or updated streaming limits.
- Register new extractors in `src/extraction/textExtractor.ts` without modifying UI components.

## Phase 03 — On-Device Neural Inference & Tokenization (Planned)
- Evaluate candidate models (RoBERTa, ModernBERT) for size, quantization, and WebGPU/WASM runtime compatibility.
- Implement `InferenceEngine` using Web Workers so tokenization and neural inference never block the main UI thread.
- Add model download/cache management in the `Engine manager` view with integrity verification.

## Phase 04 — Calibration, Passage Evidence & Benchmarking (Planned)
- Implement token-aware windowing, probability calibration, and uncertainty bands (`Human-like`, `AI-like`, `Uncertain`).
- Enable `View passages` and `Export report` controls once validated inference is connected.
- Populate `Benchmarks` with reproducible evaluation metrics (false positive rate, AI recall, calibration curves, dataset sizes, and known limitations).
