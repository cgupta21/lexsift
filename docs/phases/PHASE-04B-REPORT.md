# LEXSIFT — Phase 04B Report

## Summary

Phase 04B prepared the Hugging Face Hub distribution bundle (`research/hf_dist_bundle/`), resolved the Cloudflare Pages 25 MiB per-file asset limit (`ort-wasm-simd-threaded.wasm` at `14.16 MiB`), implemented versioned persistent browser caching (`src/inference/modelCache.ts`) and offline app-shell caching (`public/sw.js`), extended Engine Manager controls (`src/components/EngineView.tsx`), and verified full offline inference in Chromium, Firefox, and WebKit. Experimental inference remains gated (`VITE_ENABLE_EXPERIMENTAL_INFERENCE=false`) in the public production build.

## Verification Results

1. **TypeScript (`npm run typecheck`)**: Passed (`0` errors).
2. **ESLint (`npm run lint`)**: Passed (`0` errors, `0` warnings).
3. **Unit Tests (`npm test`)**: Passed — `6` files, `15/15` tests passed.
4. **Production Build & Cloudflare Asset Check (`npm run build && npm run check:assets`)**: Passed — `18` files in `dist/`, max file `14.16 MiB` (`ort-wasm-simd-threaded.wasm`), `0` files over `25 MiB`.
5. **Cross-Browser Offline E2E (`e2e/offline_cache.spec.ts`)**: Passed in **Chromium (`7.7s`), Firefox (`10.6s`), and WebKit (`9.0s`)** — verified fresh install, offline reload, offline model initialization from cache, offline text detection, corrupt cache recovery, model removal, and `0` console/page errors.

## Unresolved Limitations & Owner Actions

1. **Remote Hugging Face Upload**: Because no Hugging Face authentication token is configured locally, `research/hf_dist_bundle/` was staged and checksum-verified locally (`119.67 MB`, SHA-256 `b2302357b2e704b66ac5133032169d55b39cf88d068c3244388dab29b22dc051`) but **not** uploaded yet. Owner must create the public Hugging Face repo, upload `research/hf_dist_bundle/*`, and set `VITE_MODEL_BASE_URL` to the pinned revision URL.
2. **Release Authorization**: Experimental inference remains disabled in public production (`https://lexsift.pages.dev`) until final release validation against `release_holdout.jsonl` and owner authorization.
3. **WebGPU**: WebGPU JSEP WASM (`28.15 MiB`) exceeds Cloudflare Pages' 25 MiB limit and was excluded; WASM (`14.16 MiB`) is the verified cross-browser runtime.
