# Security Policy

## Supported Versions

| Version | Supported |
| --- | --- |
| `v1.0.0-beta.6` | Yes |
| `< v1.0.0-beta.6` | No |

## Reporting a Vulnerability

If you discover a security vulnerability in LEXSIFT, please report it responsibly and privately rather than opening a public issue:

- **GitHub**: Contact the maintainer via https://github.com/cgupta21 (or use GitHub Private Vulnerability Reporting if enabled on the repository).

Please include a clear description of the issue, steps to reproduce, and potential impact.

## Local Document Processing Safeguards

Because LEXSIFT processes untrusted user files locally in the browser, it enforces strict input and extraction limits:

- **File Size & Character Limits**:
  - Plain text / Markdown (`.txt`, `.md`): `5 MiB` / `500,000` characters.
  - PDF (`.pdf`): `20 MiB`.
  - Word Documents (`.docx`): `20 MiB` compressed, `50 MiB` decompressed, with Central Directory ZIP-bomb pre-scanning (`src/extraction/zipSecurity.ts`).
  - Rich Text (`.rtf`): `20 MiB`, with bounded group-depth and embedded-object skipping.
  - Images (`.png`, `.jpg`, `.jpeg`, `.webp`): `20 MiB`, `4096px` / `12 MP` maximum, and up to `20` OCR pages for scanned PDFs.
- **Worker Isolation**: Extraction and inference run in dedicated Web Workers so heavy parsing or inference does not block the main UI thread.

## Model Integrity & Browser Security Boundaries

- **SHA-256 Verification**: Downloaded `model_int8.onnx` weights (`125,487,506` bytes) are verified against the pinned SHA-256 digest (`b2302357b2e704b66ac5133032169d55b39cf88d068c3244388dab29b22dc051`) before caching or execution.
- **Approved Hosts**: Model downloads are restricted to an explicit allowlist of approved Hugging Face / CDN hosts (`isApprovedModelUrl` in `src/inference/modelManifest.ts`).
- **Content Security Policy (CSP)**: Configured in `public/_headers` to restrict script, worker, and network origins.
- **Dependency Hygiene**: Production dependencies are audited in CI via `npm audit --omit=dev`.
