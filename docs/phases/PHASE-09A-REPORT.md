# LEXSIFT — Phase 09A Report: Final Release Blocker Closure

## Summary

Phase 09A closed all remaining technical and browser-verification release blockers while keeping the production model (`cgupta21/lexsift-roberta-onnx-int8`), Phase 03B Platt calibration, `VITE_ENABLE_EXPERIMENTAL_INFERENCE=false`, and `release_holdout.jsonl` frozen.

## Blocker Closures

1. **WebKit Cross-Browser Closure (`e2e/webkit_same_origin_closure.spec.ts` + `e2e/helpers/sameOriginDistServer.ts`)**:
   - Replaced the self-signed cross-origin TLS mock and `route.fulfill` buffering with a same-origin streaming server serving `dist/` and `/local-models/*` from `research/hf_dist_bundle` (`VITE_MODEL_BASE_URL=/local-models`).
   - **Passed across all 3 browsers with ZERO skips (`1.2m` total)**:
     - **Chromium (`13.5s`)**: `hits=2` (1 initial install + 1 corrupt-cache recovery), `0` offline hits, `spans=7`, offline PDF/JSON/CSV/TXT export, model removal.
     - **Firefox (`16.2s`)**: `hits=2`, `0` offline hits, `spans=7`, offline exports, corrupt recovery, removal.
     - **WebKit (`14.8s`)**: `hits=2`, `0` offline hits, `spans=7`, offline exports, corrupt recovery, removal.
2. **Realistic-Font OCR + Downstream Inference (`e2e/realistic_ocr_eval.spec.ts`)**:
   - Rendered `realistic_clean_scan.png` (`24px Georgia` anti-aliased document font, `160+` words).
   - Measured **`0.0` CER**, **`0.0` WER**, **`95%` OCR confidence**, **`2,407 ms`** OCR latency, and successful downstream AI classification (**`AI-LIKE`**), confirming that Phase 05B's `0.2041` CER stemmed solely from the synthetic `5x7` pixel-art bitmap font, while degraded `low_contrast_scan.png` (`46%` confidence) continues to abstain.
3. **Experimental Opt-In Preparation (`src/components/EngineView.tsx`)**:
   - Added `#experimental-disclosure` recommending `300+ English words`, disclosing measured holdout performance (`0.0%` FPR, `59.76%` overall / `85.71%` `>=300w` recall, `64.43%` overall / `83.02%` `>=300w` coverage), and stating that results are not proof of authorship. Public production inference remains disabled (`VITE_ENABLE_EXPERIMENTAL_INFERENCE=false`).
4. **Final Verification Gate (`task-1742`)**:
   - `npm run typecheck`, `npm run lint`, `npm test` (`11` files, `35/35` tests), `npm run build` (`6.05s`), and `npm run check:assets` (`31` files `<= 25 MiB`): **PASS**.

## Final Readiness Decision

**Limited Experimental Release: READY (Opt-In Only)**; **General Public AI Inference: NO-GO** (pending future model/quantization improvements to reach `>= 80%` overall recall and `>= 75%` overall coverage across short and edited texts).
