# LEXSIFT — Phase 07B Report: Final Model Optimization & Selection

## Summary

Phase 07B concluded the final pre-release model optimization round. We investigated C0's `3` false positives (`mage_test:pubmed`, `cnn`, `xsum`), evaluated conservative `0`-FP INT8 calibration (`B1`), Exp D linguistic feature blending (`B2`), and static INT8 QDQ quantization (`B3`) on `phase07_dev_cal` (`n = 387`) -> `phase07_dev_eval` (`n = 398`), and applied the Phase 07B stop condition (`release_holdout.jsonl` untouched, `VITE_ENABLE_EXPERIMENTAL_INFERENCE=false`).

## Outcome

- **No new experimental model promoted**: `B1` (`1.18%` FPR), `B2` (`79.48%` recall, `0.0601` ECE), `B3` (`0.4582` AUROC collapse), and `C2` (`272.02 MiB > 150 MiB`) each missed at least one acceptance target.
- **Safest Existing Model Retained**: `cgupta21/lexsift-roberta-onnx-int8` (`119.67 MiB`, Phase 03B Platt calibration) remains the selected model with all Phase 03B–07 abstention safeguards active (`MODEL-SELECTION-REPORT.md`).
- **Verification**: Existing `typecheck`, `lint`, `test` (`9` files, `31/31` tests), `build`, and `check:assets` (`30` files `<= 25 MiB`) remain green with zero `src/` changes since `task-1442`.
- **Release Blockers Retained**: WebKit `offline_cache.spec.ts` verification and extended `ocr_and_rtf.spec.ts` re-run under throttled `tessdata.projectnaptha.com` connectivity remain pending before public release.
