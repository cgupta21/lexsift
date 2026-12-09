# LEXSIFT — Phase 12F.1 Report: Independent Validation Readiness

**Date:** 2026-12-07  
**Production Baseline:** `v1.0.0-beta.5` (`7d63cfcc6bb2826b0b70d48ca24abe86bb8fa6cc`, unchanged)  
**Selected Research Candidate:** `hybrid_510_adap256_lex013`  
**Phase 12F.2 Readiness Decision:** **NO-GO for final independent release validation** (candidate & browser verification are **GO**, but independent holdout dataset acquisition is **NO-GO** due to sample shortages)

---

## 1. Reconciled Phase 12E Results (Zero Repeated Inference)

Reconciled from existing checkpoints in [reconcile_12e.py](file:///c:/CG_PROJECT/Lexsift/research/phase12f1/reconcile_12e.py) -> [reconciled_12e.json](file:///c:/CG_PROJECT/Lexsift/research/results/phase12f1/reconciled_12e.json):

- **304 vs 328 Explanation:** `build_phase12d_splits()` returned `328` records (`221` pure binary: `96 human / 125 AI`, `27` `ai_assisted_human`, `80` `mixed_authorship`) in Phase 12E versus `304` records (`197` pure binary: `84 human / 113 AI`, `27` `ai_assisted_human`, `80` `mixed_authorship`) in Phase 12D — a difference of **24** records (`12 human`, `12 raw_ai`).
- **Paired Latency (`n=304` identical samples):**
  - `prod_510_lex013`: mean `202.75 ms`, p50 `140.02 ms`, p95 `647.57 ms`
  - `prod_adap256_lex013`: mean `168.76 ms`, p50 `113.31 ms`, p95 `562.93 ms`
  - `hybrid_510_adap256_lex013`: mean `288.06 ms`, p50 `176.04 ms`, p95 `935.63 ms` (`+85.31 ms` mean overhead over fixed510)
- **Human Recognition & Heterogeneity Safeguard Verification (`n=304`):**
  - Exactly **16** verdict differences occurred between `prod_510_lex013` and `hybrid_510_adap256_lex013`; **16/16 had identical `fixedProb == hybridProb`** and **100% were caused by the changed heterogeneity safeguard** (`fixedHet` vs `hybridHet`):
    - **2 pure `human` documents** (`leg_a6222aaaab1b_0` at `p=0.2452`, `leg_de7d2be8297c_0` at `p=0.0369`) were falsely flagged heterogeneous by `fixed510` (`Uncertain`) and released as **`Human-like`** by `hybrid`, raising `humanRecognitionRate` from `0.5476` (`46/84`) to **`0.5714` (`48/84`)**.
    - **11 `mixed_authorship` documents** (`9` `AI-like`, `2` `Human-like` under `fixed510`) were newly caught as `heterogeneous = true` (`Uncertain`) under `hybrid`, while `3` shifted `Uncertain -> Human-like`.

---

## 2. Independent Dataset Eligibility, Quarantine & Shortages

Audit & curation in [curate_holdout.py](file:///c:/CG_PROJECT/Lexsift/research/phase12f1/curate_holdout.py) -> [manifest.json](file:///c:/CG_PROJECT/Lexsift/research/datasets/phase12f_holdout/manifest.json) (`evaluatedDuringPhase12F1: false`):

- **Quarantined (`113` provisional Phase 12E samples):** Saved to [quarantine.jsonl](file:///c:/CG_PROJECT/Lexsift/research/datasets/phase12f_holdout/quarantine.jsonl) (`SHA-256: 8c4a02d2ccbe524cc32d08ebf0416bff7d0fd4bdce0f3153d957eb4fbc8156c1`):
  - `100` post-2022 arXiv abstracts (`post_2022_arxiv_unverified_human_llm_polishing_risk`)
  - `13` undated random Wikipedia extracts (`undated_wikipedia_extract_missing_pre2022_revid`)
- **Eligible Verified Pre-2022 Human (`57` samples):** Saved to [independent_human_holdout.jsonl](file:///c:/CG_PROJECT/Lexsift/research/datasets/phase12f_holdout/independent_human_holdout.jsonl) (`SHA-256: 2fa1b27cce57e6aa65aa82cc7d9be93549e2836086224d07a0d7dd4a68cebcbb`), SHA-256 + 5-gram deduplicated against all legacy datasets and `release_holdout.jsonl`:
  - `ietf_rfc_pre2022`: `57` (`29` technical, `28` professional; `52` in `100-299w`, `5` in `300-799w`).
- **Reported Shortages (No Paid APIs / No Additional Model Downloads Permitted):**
  - **Human:** `57 / 400` (`343` short; missing academic, conversational, personal, creative, informal, and opinion-based styles, plus `<50w`, `50-99w`, and `800+w` lengths).
  - **Raw AI:** `0 / 400` (`400` short).
  - **Paraphrased AI:** `0 / 100` (`100` short).
  - **AI-assisted Human:** `0 / 100` (`100` short).
  - **Mixed-authorship:** `0 / 100` (`100` short).

---

## 3. Browser Test Failure Investigation & Cross-Browser Parity

### 3.1 Root Cause of Previous Failures
- `browser_inference.spec.ts` timed out at `60s` while downloading `119.67 MiB` from `https://huggingface.co/...` (`6%` at timeout).
- `offline_cache.spec.ts` failed with `Failed to fetch` because `localHttpsModelServer.ts` uses a self-signed TLS certificate on `127.0.0.1` without `ignoreHTTPSErrors` and only serves `/cas-bridge/model_int8.onnx`.
- **Resolution:** Reused `e2e/webkit_same_origin_closure.spec.ts`'s same-origin HTTP dist server (`dist-local-e2e` + `/local-models/` streaming from `research/hf_dist_bundle/`) with zero duplicate model downloads.

### 3.2 Cross-Browser Same-Origin ONNX Results ([cross_browser_parity.json](file:///c:/CG_PROJECT/Lexsift/research/results/phase12f1/cross_browser_parity.json))
All 4 targets ran with **0 console/page errors**, **100% Cache Storage reuse (`hitsAfterReload === hitsAfterColdLoad === 1`)**, **`0 px` horizontal overflow**, and **`maxScoreDiff = 0.0033`** vs Python across the 5 parity fixtures:

| Browser Target | Viewport | Cold Load (ms) | Warm Cache Load (ms) | Warm AI Infer (ms) | Cache Reused | Overflow (px) | JS Heap (MB) | Max Score Diff vs Py |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `chromium_desktop` | `1280x800` | `1847` | `846` | `406` | Yes | `0` | `11.35` | `0.0033` |
| `chromium_mobile_emulated` | `390x844` | `1840` | `854` | `437` | Yes | `0` | `10.11` | `0.0033` |
| `firefox_desktop` | `1280x800` | `4667` | `1345` | `471` | Yes | `0` | `n/a` | `0.0033` |
| `webkit_desktop` | `1280x800` | `1876` | `1444` | `545` | Yes | `0` | `n/a` | `0.0033` |

*(Note: Emulated `390x844` viewport verifies layout only and does NOT establish physical iOS/Android hardware compatibility.)*

### 3.3 Isolated Experimental Hybrid Harness Parity ([hybridInferenceHarness.ts](file:///c:/CG_PROJECT/Lexsift/src/experimental/hybridInferenceHarness.ts))
- Vitest suite [hybridInferenceHarness.test.ts](file:///c:/CG_PROJECT/Lexsift/src/experimental/hybridInferenceHarness.test.ts) passed **4/4** (`7.78s`) using real `onnxruntime-web 1.31.1` + `@huggingface/transformers` `PreTrainedTokenizer` against Python [hybrid_py_reference.json](file:///c:/CG_PROJECT/Lexsift/research/results/phase12f1/hybrid_py_reference.json):
  - `short_human_lt50`: `py=Uncertain (0.6031)` vs `js=Uncertain (0.6031)` (`diff=0.0000`, `0` reused, `0` new)
  - `long_ai_style_ge150`: `py=AI-like (0.9879)` vs `js=AI-like (0.9873)` (`diff=0.0006`, `1` reused, `0` new)
  - `truncated_gt512_tokens`: `py=AI-like (0.9846)` vs `js=AI-like (0.9838)` (`diff=0.0008`, `2` reused, `0` new)
  - `blockquote_abstract`: `py=AI-like (0.9773)` vs `js=Uncertain (0.9747)` (`diff=0.0026`, `1` reused, `0` new; sits `0.0004` above `0.9769` in Python and `0.0022` below in WASM INT8)
  - `unicode_repeated`: `py=Uncertain (0.4116)` vs `js=Uncertain (0.4578)` (`diff=0.0462` near sigmoid midpoint, `0` reused, `2` new, identical passage offsets & lossless spans).

---

## 4. Physical Mobile Testing Checklist (For Owner)

- [ ] **Android (Chrome):** Load `119.67 MiB` INT8 model over Wi-Fi, verify Cache Storage persistence after tab close/reopen, run `<50w`, `300w`, and `1500w` analyses, confirm thermal/memory stability and cancel responsiveness.
- [ ] **iOS (Safari / WebKit):** Verify `119.67 MiB` IndexedDB/Cache Storage quota acceptance, WebAssembly worker allocation without tab jetstream/memory reload, and portrait/landscape overflow.

---

## 5. Frozen Candidate Configuration & Preregistered Phase 12F.2 Protocol

Saved in [validation_protocol.json](file:///c:/CG_PROJECT/Lexsift/research/phase12f1/validation_protocol.json):
- **Commit:** `7d63cfcc6bb2826b0b70d48ca24abe86bb8fa6cc`
- **Model:** `fakespot-ai/roberta-base-ai-text-detection-v1` (`f9cdb14d1f8b105f597d80fa7b56f20c6ea0e9db`, `model_int8.onnx`, SHA-256 `b2302357b2e704b66ac5133032169d55b39cf88d068c3244388dab29b22dc051`)
- **Calibration:** Platt `coef=0.5552`, `intercept=-0.8457`, `thrHumanLike=0.2907`, `thrAiLike=0.9769`, `minRecommendedWords=50`, `minCoverageRatio=0.75`
- **Frozen Holdout Manifest SHA-256:** `0e56715256c20110152fa75d40addcdcbe8bf437cb08d21071c2cefcd51a74ed`
- **Acceptance Targets (Phase 12F.2):** Explicit human FPR `<= 0.02`, eligible-length AI recall `>= 0.60`, passage F1 `>= 0.80`, boundary IoU `>= 0.60`, source-mapping defects `= 0`, reporting both all-input and eligible-length (`>= 50w`) performance with Wilson / cluster-bootstrap 95% CIs.

---

## 6. GO / NO-GO Recommendation

**NO-GO for Phase 12F.2 final validation** until the independent holdout shortage is resolved (`343` more diverse pre-2022 human samples + `400` raw AI + `100` paraphrased AI + `100` AI-assisted + `100` mixed-authorship). The `hybrid_510_adap256_lex013` candidate, isolated TypeScript harness, and cross-browser parity infrastructure are **GO** and ready for evaluation once the dataset is populated.
