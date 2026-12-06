# Changelog

## v1.0.0-beta.1 (2026-12-06) — Official Experimental Release

### Added
- **Client-Side Document Extraction**: Local Web Worker extraction for `.txt`, `.md`, `.pdf` (`pdfjs-dist@6.5.438`), `.docx` (`mammoth@1.13.1` + ZIP-bomb pre-scan), `.rtf`, and `.png`/`.jpg`/`.webp`/scanned PDFs (`tesseract.js@7.0.0` English OCR with conservative preprocessing and `< 60%` confidence abstention).
- **Opt-In Browser AI Detection**: `fakespot-ai/roberta-base-ai-text-detection-v1` dynamic INT8 ONNX (`119.67 MiB`, SHA-256 verified, immutable Hugging Face revision `7462f5bce6b317b8468c304069d5f302bad15b60`) running inside a dedicated ONNX Runtime Web WASM worker (`lexsift-model-cache-v1`), inactive by default until explicit user consent in **Engine manager**.
- **Long-Document Segmentation & Aggregation**: Exact `RobertaTokenizer` overlapping windows (`510` content tokens, `64`-token overlap, `MAX_DOCUMENT_WINDOWS=120`), deduplicated `cov_logit_platt` aggregation, heterogeneous mixed-passage detection, and extraction-quality propagation.
- **Passage Highlighting & Offline Report Export**: Disjoint span resolver (`#FF2E7E` AI-like, `#C9A85C` Human-like, neutral grey Uncertain/Unanalysed), accessible `PassageViewerDialog` with filters and page/passage navigation, and offline client-side PDF, JSON, CSV (formula-injection safe), and TXT exports excluding original text by default.
- **Security & Offline Support**: Cloudflare Pages CSP & security headers (`public/_headers`), isolated Service Worker caches (`lexsift-shell-v1`, `lexsift-model-cache-v1`, `lexsift-ocr-cache-v1`), and `0` production dependency vulnerabilities.

### Known Limitations
- Experimental AI inference is recommended for **300+ English words**. On `release_holdout.jsonl` (`n = 447`), holdout FPR is `0.0%` (`[0.0%, 1.88%]`), but overall recall (`59.76%`) and coverage (`64.43%`) are below general-release targets (`85.71%` recall / `83.02%` coverage on `>= 300`-word documents).
