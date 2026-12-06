# LEXSIFT — Phase 04C Report

## Summary

Phase 04C published the validated `119.67 MB` INT8 ONNX model and tokenizer bundle (`research/hf_dist_bundle/`) to the public Hugging Face repository `cgupta21/lexsift-roberta-onnx-int8`, verified anonymous downloads, CORS headers, and SHA-256 integrity, configured the immutable revision-pinned URL in `src/inference/modelManifest.ts` and `public/model-manifest.json`, and verified remote installation + offline inference across Chromium, Firefox, and WebKit. Public production inference remains disabled (`VITE_ENABLE_EXPERIMENTAL_INFERENCE=false`).

## Verification Results

1. **Hugging Face Upload**:
   - Authenticated as `cgupta21` and uploaded `research/hf_dist_bundle/` to `cgupta21/lexsift-roberta-onnx-int8`.
   - Recorded immutable commit SHA: `7462f5bce6b317b8468c304069d5f302bad15b60`.
2. **Anonymous Download & CORS**:
   - Verified `HTTP/1.1 302 Found` → `us.aws.cdn.hf.co` `HTTP/1.1 200 OK`, `content-length: 125487506`, `Access-Control-Allow-Origin: https://lexsift.pages.dev` / `*`, and `X-Linked-ETag: "b2302357b2e704b66ac5133032169d55b39cf88d068c3244388dab29b22dc051"`.
3. **Cross-Browser Remote Install & Offline E2E (`e2e/remote_distribution.spec.ts`)**:
   - **Chromium**: Passed (`16.0s`, `modelFetches=1`, `0` text leaks, `0` console/page errors).
   - **Firefox**: Passed (`13.4s`, `modelFetches=1`, `0` text leaks, `0` console/page errors).
   - **WebKit**: Passed (`17.4s`, `modelFetches=1`, `0` text leaks, `0` console/page errors).
4. **TypeScript, ESLint, Unit Tests, Production Build & Cloudflare Asset Check**:
   - `npm run typecheck`, `npm run lint`, `npm test` (`6` files, `15/15` tests), `npm run build`, and `npm run check:assets` (`19` files in `dist/`, max `14.16 MiB` < `25 MiB`) all passed.

## Remaining Limitations

- Experimental inference remains disabled in the public production build (`VITE_ENABLE_EXPERIMENTAL_INFERENCE=false`) until Phase 05 release validation against the untouched `release_holdout.jsonl` split and owner release authorization.
- Concurrent multi-browser stress downloads from `us.aws.cdn.hf.co` on bandwidth-constrained links can hit transient network errors; users have explicit `Retry model load` and `Cancel download` controls.
- Hugging Face token remains strictly local and is never exposed in frontend code or Git.
