# LEXSIFT — Phase 10 Report: Official Experimental Production Release (`v1.0.0-beta.1`)

## Release Summary

- **Release Version**: `1.0.0-beta.1` (`package.json`, `package-lock.json`, `CHANGELOG.md`)
- **Release Commit SHA**: `73ba38fe5964eafa6128b68fabbed431e3873632`
- **Annotated Git Tag**: `v1.0.0-beta.1` (`e1fec2cb6bb0e950c0eb0ecba13632e1fc289649`, pushed to `origin`)
- **GitHub Prerelease**: Tag `v1.0.0-beta.1` is pushed to `https://github.com/cgupta21/lexsift/releases/tag/v1.0.0-beta.1`. (`gh` CLI was unavailable locally; publish the GitHub Prerelease entry from tag `v1.0.0-beta.1` in the GitHub Releases UI if not already auto-drafted.)
- **Cloudflare Pages Production URL**: `https://lexsift.pages.dev` (auto-deployed from `main` commit `73ba38f`, serving bundle `index-qhQ5aJ4z.js` and `public/_headers` CSP/security headers).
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
  - WebKit opt-in `#load-model-btn` on `https://lexsift.pages.dev` initiated runtime loading with `0` CSP errors (full `119.67 MiB` remote HF download was already verified in Phase 04C/09A; not repeated under `33 KB/s` external link).
- **GitHub CI Note**: Local `typecheck`, `lint`, `test`, `build`, and `check:assets` (identical to `.github/workflows/ci.yml`) all passed; GitHub REST API `actions/runs` returned `404` unauthenticated (private repo or auth required).
- **Dev Advisory Disposition**: `npm audit --omit=dev` = **`0` prod vulnerabilities**; `vitest` / `tinypool` / `@vitest/mocker` dev-only advisories are isolated to local/CI test tooling and never bundled into `dist/`.

## Remaining Known Limitations

1. Holdout metrics (`release_holdout.jsonl`, `n = 447`): `0.0%` FPR (`[0.0%, 1.88%]`), `59.76%` overall AI recall (`85.71%` on `>= 300w`), `64.43%` overall coverage (`83.02%` on `>= 300w`).
2. Physical mobile devices were not tested (verified at `390x844` responsive desktop emulation).
