# Model Cache Report (Phase 04B)

## Architecture (`src/inference/modelCache.ts`)

- **Storage Backend**: Browser Cache Storage (`lexsift-model-cache-v1`), with graceful in-memory fallback when `caches` is unavailable.
- **Cached Artifacts (Only After Explicit User Consent)**:
  - `model_int8.onnx` (`119.67 MB`)
  - Tokenizer & config (`config.json`, `tokenizer.json`, `tokenizer_config.json`)
  - Minimal WASM runtime (`ort-wasm-simd-threaded.mjs` + `ort-wasm-simd-threaded.wasm`, `14.16 MiB`)
  - Total cached footprint reported in Engine Manager: `~137.23 MB` (observed `123.07 MB`+`14.16 MB` = `137.23 MB`).
- **User Data Policy**: User documents, pasted text, tokens, and predictions are **never** written to Cache Storage, IndexedDB, or `localStorage`.

## Reliability & Security Controls

1. **SHA-256 Integrity Verification**: Verified via `crypto.subtle.digest('SHA-256', buffer)` both on initial download and on every cache read before creating an `ort.InferenceSession`.
2. **Corrupt / Incomplete Cache Recovery**: If cached byte length or SHA-256 fails verification, `removeCachedModel()` purges the corrupt entry and re-downloads cleanly (or surfaces a structured `INTEGRITY_MISMATCH` / `MODEL_LOAD_FAILED` error when offline).
3. **Versioned Cache Keys**: Metadata record `_meta.json` keys entries by `modelId@revision` + `sha256`.
4. **Storage Quota Handling**: Checks `navigator.storage.estimate()` before downloading `119.67 MB`, rejecting early with a structured error when remaining quota is insufficient.
5. **Concurrent Download Deduplication**: `inFlightDownloads` map deduplicates concurrent fetches for the same artifact URL.
6. **URL Allowlist (`isApprovedModelUrl`)**: Restricts network fetches to same-origin `/local-models/`, `/ort-wasm/`, or HTTPS `huggingface.co` / `cdn-lfs*.huggingface.co` / `cdn.jsdelivr.net`.

## Unit Test Coverage (`src/inference/modelCache.test.ts`)

All 4 unit tests passed:
- URL allowlist enforcement (blocks `http://` and unapproved domains).
- Fresh download → SHA-256 verification → warm cache hit → corrupt cache purge & recovery → model removal.
- Storage quota insufficient rejection.
- Graceful fallback when `caches` is unavailable.
