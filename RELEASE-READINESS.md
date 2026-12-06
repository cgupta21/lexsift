# LEXSIFT — Release Readiness Decision (Phase 09)

## Decision: **CONDITIONAL GO** (Public Extraction Ready; Experimental AI Inference Opt-In Only)

| Criterion | Target | Observed Result | Status |
| --- | --- | --- | --- |
| Holdout FPR (`release_holdout.jsonl`, `n=201` H) | `<= 1%` | **`0.0%`** (`[0.0%, 1.88%]`, `100%` precision) | **MET** (wide CI upper bound due to `n=201`) |
| Holdout AI Recall (`n=246` A) | `>= 80%` | **`59.76%`** (`[53.52%, 65.69%]`; `85.71%` on `>=300w`) | **NOT MET** |
| Holdout Classification Coverage (`n=447`) | `>= 75%` | **`64.43%`** (`83.02%` on `>=300w`) | **NOT MET** |
| Prod Dependency Vulnerabilities | `0` Critical/High | **`0`** (`npm audit --omit=dev`) | **MET** |
| User-Content Network Leakage | `0` leaks | **`0`** leaks + strict CSP (`public/_headers`) | **MET** |
| Cross-Browser E2E & Build Gate | Pass all | `35/35` unit tests, `6/6` public E2E, `3/3` same-origin Chromium/Firefox/WebKit closure (`0` skips), realistic OCR (`0.0` CER/WER) | **MET** |

## Final Readiness Conclusion

- **Public Extraction & UI Workspace (`VITE_ENABLE_EXPERIMENTAL_INFERENCE=false`)**: **GO** — ready for production deployment.
- **Limited Experimental Opt-In AI Mode (`VITE_ENABLE_EXPERIMENTAL_INFERENCE=true`)**: **READY (Opt-In Only)** with `#experimental-disclosure` (`300+` English words recommended, measured holdout limitations disclosed, all abstention safeguards active).
- **General Public AI Inference**: **NO-GO** — overall `release_holdout.jsonl` AI recall (`59.76%`) and coverage (`64.43%`) remain below `>= 80%` / `>= 75%` targets on short/edited texts (`85.71%` recall / `83.02%` coverage on `>= 300w`).

## Scope & Conditions

1. Keep `VITE_ENABLE_EXPERIMENTAL_INFERENCE=false` on public `https://lexsift.pages.dev` until an improved quantized model meets `>= 80%` recall and `>= 75%` coverage on a fresh independent evaluation partition.
2. Public document extraction (TXT, MD, PDF, DOCX, RTF, OCR) and UI workspace are ready with zero backend and zero data leakage.
3. Experimental AI inference may be enabled only as an explicit opt-in preview with all abstention safeguards active.
