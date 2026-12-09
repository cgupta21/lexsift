# LEXSIFT — Phase 12E Report: Hybrid Inference & Passage Evidence Improvements

**Date:** 2026-12-07  
**Production Baseline:** `v1.0.0-beta.5` (`7d63cfcc6bb2826b0b70d48ca24abe86bb8fa6cc`, unchanged)  
**Model:** Frozen `fakespot-ai/roberta-base-ai-text-detection-v1` INT8 (`119.67 MB`; B2, ModernBERT, OpenAI RoBERTa rejected)  
**Artifacts:** [phase12e_report.json](file:///c:/CG_PROJECT/Lexsift/research/results/phase12e/phase12e_report.json), [phase12e_comparison.csv](file:///c:/CG_PROJECT/Lexsift/research/results/phase12e/phase12e_comparison.csv), [test_phase12e.py](file:///c:/CG_PROJECT/Lexsift/research/phase12e/test_phase12e.py), [manifest.json](file:///c:/CG_PROJECT/Lexsift/research/datasets/phase12e_holdout_pending/manifest.json)

---

## 1. Hybrid Architecture

Implemented in [hybrid.py](file:///c:/CG_PROJECT/Lexsift/research/phase12e/hybrid.py) without modifying the live default engine:
- **Shared Session & Tokenizer:** Single `RobertaOnnxEngine` INT8 ONNX session and tokenizer (`339.76 MB` peak Python CPU RSS; zero duplicate model download).
- **Decoupled Dual-Granularity Pipeline:**
  1. **Document Classification:** `510`-token windows with `64`-token overlap (`MAX_DOCUMENT_WINDOWS = 120`), deduplicated token weighting, and production Platt calibration.
  2. **Passage Evidence:** Adaptive paragraph-aware `256`-token windows (`_build_adaptive_passage_windows_lex013`), mapped via LEX-007 source-offset resolution.
  3. **Safeguard Coupling (Conservative Only):** Maximum passage scores never determine whole-document authorship; only genuine mixed-signal heterogeneity (`AI-like` + `Human-like` passages) triggers `heterogeneous = true` and withholds the document verdict as `Uncertain`.
- **Efficiency Optimizations:**
  - **Window Reuse:** `246 / 527` (`46.68%`) adaptive passage windows matched cached `510`-window `tokenIds` and required `0` extra ONNX runs.
  - **Selective Passage Skipping:** `36` documents below `50` words skipped passage inference (`selectiveSkipped = true`).
  - **Latency Overhead:** Mean CPU latency `278.10 ms` (`209.69 ms` doc + `66.77 ms` passage; `+75.35 ms` over fixed-only `202.75 ms`).

---

## 2. Preprocessing & Source-Mapping Corrections (LEX-013 & LEX-007)

### 2.1 Paired LEX-013 Shifts (`prod_510_orig` -> `prod_510_lex013`, `n=304`)
Paired inspection of `prod_510_orig__sel.jsonl` vs `prod_510_lex013__sel.jsonl` identified **8** exact record shifts explaining the `+5.31` pp AI recall gain (`0.5752 -> 0.6283`):
- **5 recovered `raw_ai` academic abstracts** (previously rejected with `"Input contained only markup or whitespace..."`, now `AI-like`): `leg_a94bf3fa7f68_0` (`0.9865`), `leg_6bab5376ad94_0` (`0.9883`), `leg_287c6c085b9b_0` (`0.9884`), `leg_a0a836cb7abd_1` (`0.9805`), `leg_2e87ebd240ab_0` (`0.9858`).
- **`leg_f28b8e42240d_0` (`raw_ai`):** Shifted `Uncertain` (`0.9612`) -> `AI-like` (`0.9894`) once quoted text was preserved.
- **`mix_val_011` & `mix_val_010` (`mixed_authorship`):** Shifted from false `Human-like` (`0.0202`, `0.0216`) -> `Uncertain` (`0.9036`, `0.9168`) because the AI-generated blockquote passage was no longer deleted.

### 2.2 LEX-007 Exact Source Mapping ([source_mapping.py](file:///c:/CG_PROJECT/Lexsift/research/phase12e/source_mapping.py))
- `snap_to_word_boundaries` and `map_window_to_source_offsets_lex007` anchor start/end matches on Unicode word boundaries (`(?<!\w)...(?!\w)`), track monotonic `min_search_from` across repeated identical paragraphs, and merge contiguous spans via `resolve_passage_spans_lex007` while keeping genuine unanalysed prose explicitly labeled `'Unanalysed'`.
- **Verified Invariants across `328` documents (`phase12e_report.json`):** `midWordCuts = 0`, `spanOverlaps = 0`, `losslessFailures = 0`.

---

## 3. Paired Candidate Comparisons

On the **strictly paired `n=304` intersection** (`197` pure binary `84 H / 113 A`, `80` mixed) and the **full `n=328` `selSplit`** (`221` pure binary `96 H / 125 A`, `80` mixed):

| Candidate | Scope | AI Recall (95% CI) | Explicit FPR (95% CI) | Human Recog | Coverage | Sel Acc | AUROC | ECE | Passage P / R / F1 | Boundary IoU | Mixed Het Rate | Mean ms |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `prod_510_lex013` | `n=304` | **`0.6283`** `[0.5364, 0.7118]` | `0.0` `[0.0, 0.0437]` | `0.5476` | `0.6091` | `0.9750` | `0.9173` | `0.0813` | `0.8057 / 0.5513 / 0.6547` | `0.2895` | `0.2000` (`16/80`) | `202.75` |
| `prod_adap256_lex013` | `n=304` | `0.5752` `[0.4831, 0.6624]` | `0.0` `[0.0, 0.0437]` | `0.5476` | `0.5787` | `0.9737` | `0.9043` | `0.0862` | `0.9874 / 0.7408 / 0.8465` | `0.6339` | `0.6625` (`53/80`) | **`168.76`** |
| **`hybrid_510_adap256_lex013`** | **`n=304` (paired)** | **`0.6283`** `[0.5364, 0.7118]` | **`0.0`** `[0.0, 0.0437]` | **`0.5714`** | **`0.6193`** | **`0.9754`** | **`0.9173`** | `0.0813` | **`0.9879 / 0.7699 / 0.8654`** | **`0.6506`** | `0.4625` (`37/80`) | `278.10` |
| `hybrid_510_adap256_lex013` | `n=328` (full) | `0.6160` `[0.5285, 0.6966]` | `0.0` `[0.0, 0.0385]` | `0.5729` | `0.6109` | `0.9778` | `0.9197` | `0.0748` | `0.9879 / 0.7699 / 0.8654` | `0.6506` | `0.4625` (`37/80`) | `278.10` |

**Acceptance Target Check (Development):**
- Preserves fixed-window doc recall without regression: **PASS** (`0.6283` vs `0.6283` paired).
- Passage F1 `>= 80%`: **PASS** (`0.8654`).
- Boundary IoU `>= 60%`: **PASS** (`0.6506`).
- No material increase in human FPR: **PASS** (`0.0`).
- Zero confirmed source-mapping defects: **PASS** (`0` mid-word cuts, `0` overlaps, `0` lossless failures).

---

## 4. Calibration Recommendation & Result Explanations

- **Calibration Decision:** **Retain existing production Platt calibration (`0.5552, -0.8457`, `thrHuman=0.2907`, `thrAi=0.9769`)** for Phase 12E. In Phase 12D, `isotonic` lowered ECE (`0.0813 -> 0.0531`) and raised `humanRecognitionRate` (`0.5714 -> 0.7381`), but dropped `aiRecall` by `11.50` pp (`0.6283 -> 0.5133`) on `calSplit=148`. Without an independent `400+` human holdout, changing thresholds or recalibrating solely for lower ECE is premature.
- **Result Explanations ([explanations.py](file:///c:/CG_PROJECT/Lexsift/research/phase12e/explanations.py)):** Prototyped distinct, safeguard-first explanations for all 7 required states (`below_50_words_abstention`, `50–299w` `shortTextNote`, `borderline_uncertain` / `borderlineNote`, `heterogeneous_passage_evidence`, `insufficient_coverage_abstention`, `input_validation_failure`, `technical_inference_error`), explicitly distinguishing calibrated likelihood (`0.00–1.00`) from AI-written percentage.

---

## 5. Browser Parity & Performance Verification

- **Vitest Browser Inference/Highlighter/Preprocessor/Guidance Suite:** `16/16 passed` (`4.53s`).
- **Python Phase 12E Unit Suite ([test_phase12e.py](file:///c:/CG_PROJECT/Lexsift/research/phase12e/test_phase12e.py)):** `8/8 passed` (`0.004s`).
- **Playwright UI & Viewport Suite (`e2e/lexsift.spec.ts`, `desktop 1280x800` & `mobile 390x844` emulated):** `4/4 passed` (`6.7s`, `0` console errors, `0` horizontal overflow; emulated viewport does not establish physical mobile device compatibility).
- **Playwright Live Model Download Tests (`browser_inference.spec.ts`, `offline_cache.spec.ts`):** Failed/timed out (`Failed to fetch` / `60s` timeout while attempting network download of the `119.67 MB` ONNX file; per Phase 12E constraints, no second model copy was downloaded). Cross-browser Chromium/Firefox/WebKit live ONNX parity for the experimental hybrid candidate remains a **Phase 12F** gate.

---

## 6. Independent Benchmark Acquisition & Remaining Blockers

- **Actual Collected Independent Human Samples:** **`113`** fresh, SHA-256-deduplicated records saved in protected [research/datasets/phase12e_holdout_pending/](file:///c:/CG_PROJECT/Lexsift/research/datasets/phase12e_holdout_pending/manifest.json) (`100` recent arXiv abstracts post-dating the 2023 model + `13` Wikipedia CC-BY-SA-4.0 articles; **never evaluated** during Phase 12E: `evaluatedDuringPhase12E: false`).
- **Remaining Blockers for Phase 12F:**
  1. Collect **`287+` more independent human samples** (to reach `400+` total) plus fresh AI, AI-assisted, and mixed-authorship controls.
  2. Run cross-browser (Chromium, Firefox, WebKit) ONNX parity & worker cancellation verification for the experimental hybrid + LEX-013 + LEX-007 pipeline before any production integration.
