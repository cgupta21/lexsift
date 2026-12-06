# Model Distribution & Cloudflare Runtime Plan (Phase 04C)

## Published Hugging Face Hub Repository

- **Repository**: `https://huggingface.co/cgupta21/lexsift-roberta-onnx-int8` (Public, Apache-2.0)
- **Immutable Commit SHA**: `7462f5bce6b317b8468c304069d5f302bad15b60`
- **Commit URL**: `https://huggingface.co/cgupta21/lexsift-roberta-onnx-int8/commit/7462f5bce6b317b8468c304069d5f302bad15b60`
- **Pinned Base URL**: `https://huggingface.co/cgupta21/lexsift-roberta-onnx-int8/resolve/7462f5bce6b317b8468c304069d5f302bad15b60`
- **Upstream Model & Revision**: `fakespot-ai/roberta-base-ai-text-detection-v1` (`f9cdb14d1f8b105f597d80fa7b56f20c6ea0e9db`)

### Published Artifacts

- `model_int8.onnx` (`125,487,506` bytes / `119.67 MB`, SHA-256 `b2302357b2e704b66ac5133032169d55b39cf88d068c3244388dab29b22dc051`)
- `config.json`, `tokenizer.json`, `tokenizer_config.json`, `LICENSE` (Apache-2.0), `README.md`, `bundle_checksums.json`

## Anonymous Download, Redirect & CORS Verification

Verified anonymously (`Origin: https://lexsift.pages.dev`) via `curl.exe -sI -L`:
- `huggingface.co` returned `HTTP/1.1 302 Found` with `Access-Control-Allow-Origin: https://lexsift.pages.dev` and `X-Linked-ETag: "b2302357b2e704b66ac5133032169d55b39cf88d068c3244388dab29b22dc051"`.
- Redirect target `us.aws.cdn.hf.co` returned `HTTP/1.1 200 OK` with `content-length: 125487506` and `access-control-allow-origin: *`.

## Cloudflare Pages 25 MiB Asset-Size Compliance

- `ort-wasm-simd-threaded.wasm` (`14.16 MiB`) and all other files in `dist/` remain strictly under Cloudflare Pages' `25 MiB` per-file limit, enforced by `npm run check:assets` ([scripts/check-cloudflare-assets.mjs](file:///c:/CG_PROJECT/Lexsift/scripts/check-cloudflare-assets.mjs)) in CI.
- The `119.67 MB` ONNX model is never bundled in `dist/` and is fetched client-side from Hugging Face Hub only after explicit user consent.
