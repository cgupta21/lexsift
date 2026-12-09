# Contributing to LEXSIFT

Thank you for your interest in contributing to LEXSIFT.

## Prerequisites

- **Node.js**: Version pinned in `.nvmrc` (Node 22+ recommended)
- **npm**: Included with Node.js

## Setup

```bash
git clone https://github.com/cgupta21/lexsift.git
cd lexsift
npm ci
npm run dev
```

## Coding Conventions

- TypeScript strict mode (`tsc -b --noEmit` must pass).
- ESLint rules configured in `eslint.config.js` (`npm run lint` must pass).
- Keep extraction, inference, and UI logic cleanly separated.
- Preserve existing security limits, model integrity checks, and abstention safeguards.

## Verification Commands

Run these checks before opening a pull request:

```bash
npm run typecheck
npm run lint
npm test
npm run build
npm run check:assets
```

For end-to-end browser tests:

```bash
npm run test:e2e
```

## Branch & Pull Request Workflow

1. Create a feature or fix branch from `main`.
2. Keep changes focused and well-tested.
3. Update relevant documentation (`README.md`, `CHANGELOG.md`, etc.) when user-facing behavior changes.
4. Open a pull request against `main` with a clear summary of changes and test results.

## Repository Restrictions

Do **not** commit:
- Model binaries (`.onnx`, `.gguf`, `.safetensors`, `.bin`, `.pt`)
- Credentials, `.env` files, or API keys
- Raw datasets or per-record evaluation logs containing source text
- Local Python virtual environments (`.venv`), build artifacts (`dist/`), or temporary debug logs
