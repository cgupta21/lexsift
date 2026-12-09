# LEXSIFT — Phase 12F.1B Report: Final Validation Readiness Closure

**Date:** 2026-12-07  
**Live Production Baseline:** `v1.0.0-beta.5` (`7d63cfcc6bb2826b0b70d48ca24abe86bb8fa6cc`, unchanged on `main`)  
**Frozen Experimental Candidate:** `hybrid_510_adap256_lex013` on local branch `research/phase12f1b-hybrid-candidate`, commit `12bca26ee58b54ee78bcce0e0ee1db59ccfe7a03`  
**Phase 12F.2 Readiness Decision:** **NO-GO for final validation** — experimental browser hybrid candidate (**GO**) and independent human holdout (`667/400`, **GO**) are ready, but independent AI & derivative samples remain **`0/700`** pending owner approval for a local generative model download.

---

## 1. Actual Browser Hybrid Verification (Chromium, Firefox, WebKit)

Executed the complete experimental hybrid pipeline ([experimental-hybrid.html](file:///c:/CG_PROJECT/Lexsift/experimental-hybrid.html), [hybridBrowserEntry.ts](file:///c:/CG_PROJECT/Lexsift/src/experimental/hybridBrowserEntry.ts), [hybridInferenceHarness.ts](file:///c:/CG_PROJECT/Lexsift/src/experimental/hybridInferenceHarness.ts)) directly inside **Chromium**, **Firefox**, and **WebKit** using same-origin `/local-models/` (`research/hf_dist_bundle/`) and `/ort-wasm/` (`onnxruntime-web 1.31.1`) streaming ([verify_browser_hybrid.mjs](file:///c:/CG_PROJECT/Lexsift/research/phase12f1b/verify_browser_hybrid.mjs) -> [browser_hybrid_verification.json](file:///c:/CG_PROJECT/Lexsift/research/results/phase12f1b/browser_hybrid_verification.json)):

| Browser | Cold Load (ms) | Offline Cache Load (ms) | IndexedDB Offline Reuse | Cancel Verified (`cancelMs`) | Errors | Offsets & Lossless Parity | Max Score Diff vs Py |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Chromium** | `1993.7` | `757` | Yes (`hits: 1 -> 1`) | Yes (`1588.2 ms`) | `0` | `5/5` exact | `0.0462` (`0.0000–0.0026` away from midpoint) |
| **Firefox** | `2366.0` | `1208` | Yes (`hits: 1 -> 1`) | Yes (`1910.0 ms`) | `0` | `5/5` exact | `0.0462` |
| **WebKit** | `2380.0` | `1739` | Yes (`hits: 1 -> 1`) | Yes (`1671.0 ms`) | `0` | `5/5` exact | `0.0462` |

*(Note: Switching the experimental harness cache from `CacheStorage` to IndexedDB resolved WebKit's `TypeError: Load failed` on the `119.67 MiB` artifact during offline reload.)*

### 1.1 Score & Classification Parity + Root Cause of `0.0033` / `0.0462` Deltas
All three browsers produced identical outputs across the 5 Python reference fixtures ([hybrid_py_reference.json](file:///c:/CG_PROJECT/Lexsift/research/results/phase12f1/hybrid_py_reference.json)):
- `short_human_lt50`: `py=Uncertain (0.6031)` vs `browser=Uncertain (0.6031)` (`diff=0.0000`)
- `long_ai_style_ge150`: `py=AI-like (0.9879)` vs `browser=AI-like (0.9873)` (`diff=0.0006`)
- `truncated_gt512_tokens`: `py=AI-like (0.9846)` vs `browser=AI-like (0.9838)` (`diff=0.0008`)
- `blockquote_abstract`: `py=AI-like (0.9773)` vs `browser=Uncertain (0.9747)` (`diff=0.0026`; crosses `thrAiLike = 0.9769` solely due to INT8 WASM vs x86 CPU kernel rounding)
- `unicode_repeated`: `py=Uncertain (0.4116)` vs `browser=Uncertain (0.4578)` (`diff=0.0462`; amplified near the steepest `p ≈ 0.5` slope of the Platt sigmoid, while passage boundaries, window reuse `0/2`, and lossless span reconstruction matched `100%`)

**Why `0.0033` / `0.0462` occurs:** `onnxruntime-web` WASM INT8 SIMD kernels vs Python `onnxruntime` CPU x86 INT8 kernels exhibit minor floating-point accumulation rounding (`~0.02–0.18` in raw logits), which translates to `<= 0.0033` at the probability tails and up to `0.0462` near `p = 0.5`.

### 1.2 Paired Browser Latency (`fixed510` vs `hybrid`, `n=5` fixtures) & Memory
| Browser | `fixed510` Mean / p50 / p95 (ms) | `hybrid` Mean / p50 / p95 (ms) | Hybrid Overhead (Mean) | Peak JS Heap (MB) |
| :--- | :---: | :---: | :---: | :---: |
| **Chromium** | `899.72 / 475.7 / 2689.3` | `988.76 / 496.6 / 2565.2` | `+89.04 ms` (`+9.9%`) | `141.14 MB` |
| **Firefox** | `1037.20 / 520.0 / 3190.0` | `1216.20 / 529.0 / 3148.0` | `+179.00 ms` (`+17.3%`) | `n/a` |
| **WebKit** | `997.00 / 630.0 / 2963.0` | `1040.20 / 495.0 / 2622.0` | `+43.20 ms` (`+4.3%`) | `n/a` |

---

## 2. Independent Dataset Counts, Provenance & Shortages

### 2.1 Verified Pre-2022 Independent Human Holdout (`667` eligible samples — Target `400` EXCEEDED)
Collected via [expand_human_holdout.py](file:///c:/CG_PROJECT/Lexsift/research/phase12f1b/expand_human_holdout.py) into [independent_human_holdout.jsonl](file:///c:/CG_PROJECT/Lexsift/research/datasets/phase12f_holdout/independent_human_holdout.jsonl) (`SHA-256: d513f94fe657f47efebc9c3b736d0a7420de358fcd87e215817cfad9608fed16`), strictly deduplicated (SHA-256 + 5-gram Jaccard) against all legacy datasets and `release_holdout.jsonl`, with `113` Phase 12E provisional samples preserved separately in [quarantine.jsonl](file:///c:/CG_PROJECT/Lexsift/research/datasets/phase12f_holdout/quarantine.jsonl) (`evaluatedDuringPhase12F1B: false`):

- **By Source & License (all `<= 2021-12-31` with `author_id` & `doc_id`):**
  - `ietf_rfc_pre2022` (`IETF-Trust-Legal-Provisions`): `57`
  - `arxiv_pre2022` (`arXiv-non-exclusive-or-CC`): `100`
  - `stackexchange_interpersonal_pre2022` (`CC-BY-SA-4.0`): `120`
  - `stackexchange_cooking_pre2022` (`CC-BY-SA-4.0`): `110`
  - `stackexchange_writing_pre2022` (`CC-BY-SA-4.0`): `90`
  - `stackexchange_worldbuilding_pre2022` (`CC-BY-SA-4.0`): `60`
  - `stackexchange_workplace_pre2022` (`CC-BY-SA-4.0`): `65`
  - `stackexchange_philosophy_pre2022` (`CC-BY-SA-4.0`): `65`
- **By Writing Style:** `creative: 120`, `conversational: 120`, `informal: 110`, `academic: 100`, `opinion: 95`, `personal: 65`, `technical: 29`, `professional: 28` (all 8 styles covered).
- **By Length Bucket:** `<50w: 18`, `50-99w: 90`, `100-299w: 392`, `300-799w: 144`, `800+w: 23` (all 5 length buckets covered).
- **Exposure Note:** Pre-2022 timestamps prevent post-2022 LLM contamination; however, exact pre-2023 Fakespot RoBERTa training-corpus overlap for public web texts is unknown.

### 2.2 AI & Derivative Samples Shortage (`0 / 700`) & Local Generator Options
Hardware check confirmed **NVIDIA GeForce RTX 4050 Laptop GPU** (`CUDA: True`, `6 GB VRAM`, `15.3 GB RAM`), **Ollama not installed**, and **zero generative LLMs** in `%USERPROFILE%\.cache\huggingface\hub`. No generative model was downloaded automatically.

- **Current AI/Derivative Counts:** `raw_ai: 0/400`, `paraphrased_ai: 0/100`, `ai_assisted_human: 0/100`, `mixed_authorship: 0/100`.
- **Recommended Free Local Models for Owner Approval (fits RTX 4050 6 GB VRAM):**
  1. **`Qwen/Qwen2.5-3B-Instruct` (4-bit / GGUF Q4_K_M):** `~2.1 GB` download, `~3.5 GB` VRAM, fast batch generation.
  2. **`google/gemma-2-2b-it` (4-bit):** `~1.8 GB` download, `~2.8 GB` VRAM, distinct model family for cross-generator diversity.
  3. **`meta-llama/Llama-3.2-3B-Instruct` (4-bit):** `~2.2 GB` download, `~3.5 GB` VRAM (requires HF license token).
  4. **`Qwen/Qwen2.5-7B-Instruct` (4-bit NF4/GGUF Q4_K_M):** `~4.7 GB` download, `~5.4 GB` VRAM (tight fit on 6 GB VRAM; higher quality paraphrasing/mixed synthesis).

---

## 3. Frozen Candidate & Tiered Acceptance Criteria

- **Experimental Branch & Commit:** `research/phase12f1b-hybrid-candidate` @ **`12bca26ee58b54ee78bcce0e0ee1db59ccfe7a03`** (live `main` untouched at `7d63cfcc6bb2826b0b70d48ca24abe86bb8fa6cc`).
- **Frozen Protocol:** [validation_protocol.json](file:///c:/CG_PROJECT/Lexsift/research/phase12f1/validation_protocol.json) (dataset manifest `SHA-256: 011e23a42935be1337dbdb490f80c37d87b5d16a7dcadf55ed4ee50ee921b6f3`).
- **Acceptance Criteria (Preregistered):**
  1. *General Detection Quality:* Explicit human FPR `<= 0.02`, eligible-length (`>=50w`) AI recall `>= 0.60`, human recognition `>= 0.55`, AUROC `>= 0.90`.
  2. *Passage Localization Improvement:* Passage F1 `>= 0.80`, boundary IoU `>= 0.60`, source-mapping defects `= 0`.
  3. *Experimental Beta Eligibility:* Cross-browser max score diff `<= 0.05`, offline cache reuse `true`, cancellation verified, `0` console/page errors.

---

## 4. Required Owner Actions & GO / NO-GO

- **Decision:** **NO-GO for Phase 12F.2** until the `0/700` AI/derivative holdout shortage is closed.
- **Required Owner Action:** Approve downloading 2–3 diverse 4-bit local generative models (e.g., `Qwen2.5-3B-Instruct` + `gemma-2-2b-it` or `Qwen2.5-7B-Instruct-GGUF`, `~4–7 GB` total) to generate the `400` raw AI, `100` paraphrased AI, `100` AI-assisted human, and `100` mixed-authorship holdout samples with recorded prompts and lineage, then proceed to Phase 12F.2.
