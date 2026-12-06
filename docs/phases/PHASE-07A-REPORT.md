# LEXSIFT — Phase 07A Report: Quantization Recovery & Browser Model Optimization

## Summary

Phase 07A reconciled baseline metrics (`388` vs `398` `dev_eval` records and `5.58%` `test_v2` FPR), evaluated INT8-specific calibration (Platt, Temperature, Isotonic) directly on `phase07_dev_cal` (`n = 387`), and tested dynamic, per-channel, and selective INT8 quantization recovery on **all `398` `phase07_dev_eval` records** (`release_holdout.jsonl` untouched).

## Outcome & Decision

- **Retained Production Baseline (`cgupta21/lexsift-roberta-onnx-int8`, `119.67 MiB`)**:
  - Compact (`<= 150 MiB`) quantized fine-tuned candidates (`C0` `119.74 MiB`, `C1` `120.02 MiB`, `C3` `140.23 MiB`) could not hold `FPR <= 1%` on `phase07_dev_eval` (`1.78%–2.37%` FPR due to `mage_human` boundary flips).
  - Selective quantization excluding embeddings (`C2`, `272.02 MiB`) reached `0.59%` FPR / `81.22%` recall under Isotonic calibration, but exceeded the `~150 MiB` browser budget by `81%`.
  - Therefore, no experimental weights were promoted or integrated into the browser bundle; the validated `119.67 MiB` INT8 model and Phase 03B Platt calibration remain active as the production candidate.

## Verification & Release Blockers

- `npm run typecheck`, `npm run lint`, `npm test` (`9` files, `31/31` tests), `npm run build`, `npm run check:assets` (`30` files `<= 25 MiB`): **PASS**.
- **Explicit Release Blockers Retained**:
  1. WebKit `offline_cache.spec.ts` verification (blocked locally by Playwright's `>100 MB` `route.fulfill` IPC cap and mixed-content `https://` -> `http://127.0.0.1` loopback redirect block).
  2. Extended `ocr_and_rtf.spec.ts` re-run for JPEG/WebP/mixed-PDF CER/WER logging (timed out at `90s` under `80 KB/s` `tessdata.projectnaptha.com` network throttling).
  3. Quantization-aware training (QAT) or larger-scale multi-domain calibration if future >80% recall at `<= 1%` FPR is required in `<= 150 MiB`.
