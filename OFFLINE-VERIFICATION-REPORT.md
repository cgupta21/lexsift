# Offline Verification Report (Phase 04B)

## Application-Shell Service Worker (`public/sw.js`)

- **Shell Cache**: `lexsift-shell-v1` precaches `/`, `/index.html`, `/manifest.webmanifest`, `/model-manifest.json`, icons, and `index.html`-referenced `/assets/*` JS/CSS bundles during `install`.
- **Consent Boundary**: `sw.js` **never** auto-caches `/local-models/` (`119.67 MB`) or `/ort-wasm/` (`14.16 MiB`) on initial page load; it serves them from `lexsift-model-cache-v1` only after the user explicitly installs the model.
- **Update Hygiene**: `activate` deletes stale `lexsift-shell-*` caches while preserving `lexsift-model-cache-v1`.

## Cross-Browser Offline E2E Results (`e2e/offline_cache.spec.ts`)

Tested across **Chromium, Firefox, and WebKit** against the production preview (`VITE_ENABLE_EXPERIMENTAL_INFERENCE=true`):

| Browser | Fresh Install | Offline Reload (`setOffline(true)`) | Offline Model Init (`from local cache`) | Offline Text Detection (`AI-LIKE`) | Corrupt Cache Recovery | Model Removal (`0.00 MB`) | Total `model_int8.onnx` Network Fetches | Console/Page Errors |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Chromium** | Passed (`7.7s` total) | Passed | Passed | Passed | Passed | Passed | `2` (1 install + 1 recovery) | `0` |
| **Firefox** | Passed (`10.6s` total) | Passed | Passed | Passed | Passed | Passed | `2` (1 install + 1 recovery) | `0` |
| **WebKit** | Passed (`9.0s` total) | Passed | Passed | Passed | Passed | Passed | `2` (1 install + 1 recovery) | `0` |
