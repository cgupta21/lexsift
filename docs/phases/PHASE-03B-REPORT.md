# LEXSIFT — Phase 03B Report

## Summary

Phase 03B implemented the modular RoBERTa detection engine (`fakespot-ai/roberta-base-ai-text-detection-v1`, revision `f9cdb14d1f8b105f597d80fa7b56f20c6ea0e9db`), built a group-isolated 3-way dataset split (`calibration_v2`, `test_v2`, and an untouched `release_holdout`), diagnosed MAGE domain failures, selected Platt scaling on calibration-only cross-validation, validated full-suite FP32 vs INT8 ONNX parity, and defined the TypeScript browser inference contract without modifying the approved UI.

## Key Results

1. **Primary Engine (`research/detector_engine.py`, `research/test_detector_engine.py`)**:
   - Verified label mapping (`0=Human`, `1=AI`), deterministic inference, Fakespot `clean_text` preprocessing, truncation/coverage reporting, and structured errors. All 4 unit tests passed.
2. **Dataset Integrity & Robustness (`research/validate_robustness.py`, `research/results/robustness_results.json`)**:
   - Zero group/variant overlap (`0` between `calibration_v2`, `test_v2`, and `release_holdout`) and `0` 5-gram near-duplicates across 300 checked test pairs.
   - **MAGE Diagnosis**: High human FPR on `dialogsum` (`91.30%`), `roct` (`90.91%`), `tldr`/`xsum` (`60.0%`), and `pubmed`/`cnn` (`~42%`) explained the low Phase 03A MAGE accuracy.
   - **Short-Text Minimum**: `25–49` words dropped to `72.83%` accuracy (`0.7646` AUROC), whereas `>= 50` words reached `90.00%+` accuracy (`0.9409+` AUROC). Minimum supported length set to **50 words** (`150+` recommended).
   - **Adversarial & Non-Native Slices**: Paraphrased AI (`122` RAID samples): `98.36%` recall at `0.5`; Machine perturbations (`61`): `100.0%` recall; Genuinely human-edited/mixed AI (`ONE-Lab/MixSet`, `96`): `81.25%` recall; Non-native English (`jfleg`, `96`): `5.21%` FPR at `0.5`.
3. **Calibration & 3-Class Uncertainty (`research/calibrate_detector.py`, `research/results/calibration_results.json`)**:
   - Platt scaling won calibration-only 5-fold `GroupKFold` CV (Brier `0.0646`, ECE `0.0300`) and reduced held-out test ECE from `0.0648` to `0.0214` (Brier `0.0824` → `0.0717`).
   - Targeting `<= 1%` FPR (`thr_ai = 0.9769`, `thr_human = 0.2907`), held-out `test_v2` (`n = 1,289`) achieved **`0.18%` FPR** (`1/556`, 95% CI `0.0003–0.0101`), `63.03%` overall AI recall, `75.56%` classification coverage (`24.44%` `Uncertain`), and `99.78%` decided precision.
4. **Full-Suite FP32 vs INT8 ONNX Parity (`research/validate_quantization.py`, `research/results/quantization_results.json`)**:
   - Across `n = 1,289` test samples: `98.29%` binary agreement (`0.5`), `97.36%` 3-class agreement, `0.01654` mean abs probability diff, AUROC `0.9632` (FP32) vs `0.9614` (INT8), size `475.75 MB` → `119.67 MB`, CPU latency `175.81 ms` → `84.21 ms` (**2.09x faster**).
   - *Note*: `validate_quantization.py` evaluated `thr_ai = 0.9769` on raw ONNX softmax outputs (`0.0558` FP32 / `0.0522` INT8 FPR) rather than Platt-transformed logits; browser integration must apply Platt scaling before thresholding.
5. **TypeScript Contract (`src/types/inference.ts`)**:
   - Added `ModelLoader`, `ModelIntegritySpec`, `ModelLoadOptions`, `DownloadProgressEvent`, `CalibrationConfig`, `ClassificationLabel`, `TokenCoverageInfo`, `RawModelOutput`, and `InferenceError`.
   - Verified `npm run typecheck`, `npm run lint`, `npm test` (9/9), and `npm run build` all pass.

## Suitability Assessment & Unresolved Risks

**Verdict**: **Suitable for experimental browser integration (Phase 04)** with mandatory safeguards:
- **Unresolved Risks**:
  1. `81.25%` recall on genuinely human-edited AI (`MixSet`) and `24.44%` abstention rate at the strict `<= 1%` FPR operating point.
  2. High false-positive rates on dialogue/short-fragment domains (`dialogsum`, `roct`) and `<50`-word inputs.
  3. Unknown exact training-data overlap with Fakespot's `ApolloDFT` corpus.
  4. `119.67 MB` INT8 download size requires explicit user opt-in, external hosting, and SHA-256 verification.
  5. Browser WASM/WebGPU execution has not yet been tested in live browsers (deferred to Phase 04).
