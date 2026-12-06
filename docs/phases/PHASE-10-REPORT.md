# LEXSIFT — Phase 10 Report: Official Experimental Production Release (`v1.0.0-beta.1`)

## Release Summary

- **Release Version**: `1.0.0-beta.1` (`package.json`, `package-lock.json`, `CHANGELOG.md`)
- **Release Commit SHA**: `73ba38fe5964eafa6128b68fabbed431e3873632` (subsequent documentation commit `97ae7d9` added `PHASE-10-REPORT.md` and updated `DEVELOPMENT-ROADMAP.md` without modifying `src/` or `public/`).
- **Annotated Git Tag**: `v1.0.0-beta.1` (`e1fec2cb6bb0e950c0eb0ecba13632e1fc289649`, verified via `git rev-parse v1.0.0-beta.1^{commit}` == `73ba38fe5964eafa6128b68fabbed431e3873632` and `git ls-remote --tags origin v1.0.0-beta.1`).
- **GitHub Prerelease**: Tag `v1.0.0-beta.1` is pushed to `https://github.com/cgupta21/lexsift/releases/tag/v1.0.0-beta.1`. **Owner action required**: `gh` CLI is not installed locally and the repo is private (`HTTP 404` unauthenticated), so publish the GitHub Prerelease entry from tag `v1.0.0-beta.1` in the GitHub Releases UI (`https://github.com/cgupta21/lexsift/releases/new?tag=v1.0.0-beta.1`) and confirm the Actions workflow run on `73ba38f` / `97ae7d9` in the GitHub Actions UI.
- **Cloudflare Pages Production URL**: `https://lexsift.pages.dev` (auto-deployed, serving `index-qhQ5aJ4z.js` — identical bundle hash for `73ba38f` and `97ae7d9` since `97ae7d9` touched docs only — and `public/_headers` CSP/security headers).
- **Infrastructure Cost**: **`$0.00`** (Cloudflare Pages free tier, Hugging Face Hub free public repo, Tessdata CDN, zero backend/APIs).

## Configuration & Opt-In Safeguards

- `EXPERIMENTAL_INFERENCE_ENABLED` (`src/inference/modelManifest.ts`) enables **opt-in availability** in the production build (`import.meta.env.VITE_ENABLE_EXPERIMENTAL_INFERENCE !== 'false'`), while AI inference remains **inactive by default** (`modelState: 'idle'`, `NOT CONNECTED`, `#analyse` disabled, `0` automatic model downloads).
- Frozen production model (`cgupta21/lexsift-roberta-onnx-int8`, rev `7462f5bce6b317b8468c304069d5f302bad15b60`, `model_int8.onnx` SHA-256 `b2302357b2e704b66ac5133032169d55b39cf88d068c3244388dab29b22dc051`), Phase 03B Platt calibration, `300+` English word recommendation, and all abstention safeguards remain active.

## Production Verification Results

- **Local Pre-Push Gate (`task-1781`, `task-1785`)**:
  - `npm run typecheck`, `npm run lint`, `npm test` (`11` files, `35/35` tests), `npm run build` (`5.86s`), `npm run check:assets` (`31` files `<= 25 MiB`): **PASS**.
  - Desktop & mobile smoke tests (`e2e/lexsift.spec.ts`, `e2e/document_extraction.spec.ts`): **`6/6` PASS (`9.2s`)**.
- **Live `https://lexsift.pages.dev` Verification (`task-1810`, Chromium & WebKit)**:
  - HTTP `200 OK` with live `content-security-policy` and `referrer-policy: no-referrer` headers and `index-qhQ5aJ4z.js`.
  - `#result-tag` = `NOT CONNECTED`, `#analyse` disabled, `0` automatic model/OCR requests (`autoModelReqs: []`), `#experimental-disclosure` visible (`300+ English words`), `0` horizontal overflow at `390x844`, local `structured.docx` extraction (`7 paragraphs`), offline reload (`Look beyond the words.`), and `0` console/CSP errors across both **Chromium** and **WebKit**.
  - WebKit opt-in `#load-model-btn` on `https://lexsift.pages.dev` initiated runtime loading with `0` CSP errors; full `119.67 MiB` remote HF download on `https://lexsift.pages.dev` timed out at `300s` (`task-1834`) due to `143 KB/s` external network throughput (`~14.5 min` at current link speed), while full WebKit install, SHA-256 verification, offline reload, multi-window inference, passage highlighting, offline exports, corrupt cache recovery, and cache removal passed in `14.8s` via same-origin streaming (`e2e/webkit_same_origin_closure.spec.ts`).
- **GitHub CI Note**: Local `typecheck`, `lint`, `test`, `build`, and `check:assets` (identical to `.github/workflows/ci.yml`) all passed; `https://github.com/cgupta21/lexsift/actions` and `api.github.com` returned `404` unauthenticated (private repo).
- **Dev Advisory Disposition**: `npm audit --omit=dev` = **`0` prod vulnerabilities**; `vitest` / `tinypool` / `@vitest/mocker` dev-only advisories are isolated to local/CI test tooling and never bundled into `dist/`.

## Remaining Known Limitations

1. Holdout metrics (`release_holdout.jsonl`, `n = 447`): `0.0%` FPR (`[0.0%, 1.88%]`), `59.76%` overall AI recall (`85.71%` on `>= 300w`), `64.43%` overall coverage (`83.02%` on `>= 300w`).
2. Physical mobile devices were not tested (verified at `390x844` responsive desktop emulation).

---

## Phase 10B, 10C & 10D Closure (`v1.0.0-beta.2`)

- **Phase 10B Production Hotfix (`879b171`)**:
  - Fixed production `Unexpected token '<'` by emitting `dist/ort-wasm/ort-wasm-simd-threaded.mjs` (`24.7 KB`) and `dist/ort-wasm/ort-wasm-simd-threaded.wasm` (`14.16 MiB`) in `vite.config.ts` and adding poisoned `/ort-wasm/` cache detection/healing in `src/inference/modelCache.ts` while preserving cached `model_int8.onnx`.
  - Added explicit-consent inline AI & OCR initialization in `InputPanel.tsx` (`#workspace-init-ai-btn`, `#workspace-init-ocr-btn`), making Engine Manager optional.
- **Live `https://lexsift.pages.dev` Verification After `879b171` (`task-2126`)**:
  - Full remote Hugging Face install (`14,718 ms`), `/ort-wasm/` execution, and inference on `https://lexsift.pages.dev`: `AI-LIKE` (`aiScore: "0.990"`), `0` console/page errors.
  - Poisoned `/ort-wasm/ort-wasm-simd-threaded.mjs` (`text/html`) cache recovery on `https://lexsift.pages.dev`: healed runtime and completed inference (`AI-LIKE`, `0.990`) with **`0` Hugging Face `model_int8.onnx` re-downloads** (`hfModelHitsOnRecovery: 0`).
- **Phase 10C Backend Feasibility Prototype (`backend/`, isolated, NOT deployed)**:
  - Prototyped FastAPI + `onnxruntime` CPU (`1.32.0`) + `tokenizers` (`0.23.3`) with exact preprocessing, Platt calibration, aggregation, and abstention parity (`8/8` fixtures matched, `0` token mismatches, `maxLogitDiff: 0.0`, `maxProbDiff: 0.0`).
  - Measured under Render free-tier constraints (`512 MB RAM / 0.1 CPU`): `2,469.82 ms` cold startup, `386.97 MB` peak RSS (`within512MbLimit: true`), `515.62 ms` CPU / `5.16 s` projected at `0.1 CPU` (450w), `1,046.88 ms` CPU / `10.47 s` projected at `0.1 CPU` (900w), `5,281.25 ms` CPU / `52.81 s` projected at `0.1 CPU` (4,500w, 12 windows).
  - **Decision**: **NO-GO** for Render free tier (`512 MB RAM / 0.1 CPU`) due to `0.1 CPU` latency exceeding the `<= 5s` warm target on ordinary `300–1000`-word documents. Client-side architecture retained; `backend/` preserved isolated for future `>= 1 vCPU / >= 1 GB RAM` evaluation.
- **Phase 10D UX Closure (`v1.0.0-beta.2`)**:
  - Added automatic analysis continuation after workspace AI initialization, genuine MB/percentage download progress, worker `error`/`messageerror` guards, distinct cache vs. runtime readiness labels, and removed unavailable `ModernBERT` placeholder card from `EngineView`.
  - Verified `typecheck`, `lint`, `35/35` unit tests, `build`, `check:assets`, and `e2e/workspace_init.spec.ts` (`4/4` passed across `[desktop]` and `[mobile]` `390x844`).

---

## Phase 10F Consolidated UX, SEO & Production Polish (`v1.0.0-beta.3`)

- **P1/P2/P3 Implementation**:
  - Exact 4-decimal calibrated thresholds (`0.2907` / `0.9769`), `describeClassificationGuidance` (`classificationGuidance.ts`), `< 300`-word guidance, pure Markdown formatting span absorption (`passageHighlighter.ts`), single-source `APP_VERSION` (`package.json`), and removal of `prototype`/`Frontend preview` wording.
  - Added `index.html` SEO/OG/Twitter metadata, `1200x630` `public/assets/og-preview.png`, `public/assets/icon-512-maskable.png`, `<noscript>` fallback, build-versioned `SHELL_CACHE_NAME` in `dist/sw.js`, Cloudflare `public/_headers` caching rules, tightened CSP (removed unused `cdn.jsdelivr.net`), accessibility/reduced-motion CSS updates, and organized reports into `docs/{phases,research,security,release}/`.
- **WASM Threading & COOP/COEP Investigation**:
  - Measured `crossOriginIsolated: false`, `numThreads: 1`, `warmInferenceMs: 2616 ms`, `jsHeapMb: 9.54 MB`.
  - Verified `huggingface.co` and `tessdata.projectnaptha.com` do not emit `Cross-Origin-Resource-Policy: cross-origin` and WebKit does not support `COEP: credentialless`. Retained single-threaded WASM without `COOP/COEP` to preserve cross-origin downloads and WebKit compatibility.
- **Verification**:
  - `typecheck`, `lint`, `38/38` unit tests (`12` files), `build`, `check:assets` (`35` files `<= 25 MiB`), `e2e/workspace_init.spec.ts` (`4/4` desktop & mobile), and Phase 10F SW/SEO/offline verification (`task-2265`) passed.
