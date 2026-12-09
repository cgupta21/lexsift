# LEXSIFT — Phase 12D Report: Model Comparison, LEX-013 Preprocessing & Calibration Optimization

**Date:** 2026-12-07  
**Production Baseline:** `v1.0.0-beta.5` (`7d63cfcc6bb2826b0b70d48ca24abe86bb8fa6cc`, unchanged)  
**Corpus:** `phase12b_corpus.jsonl` (`development` + `validation` non-holdout records; **0** `final_holdout` records present)  
**Artifacts:** [phase12d_report.json](file:///c:/CG_PROJECT/Lexsift/research/results/phase12d/phase12d_report.json), [phase12d_comparison.csv](file:///c:/CG_PROJECT/Lexsift/research/results/phase12d/phase12d_comparison.csv), [test_phase12d.py](file:///c:/CG_PROJECT/Lexsift/research/phase12d/test_phase12d.py)

---

## 1. Executive Summary

Phase 12D evaluated local ONNX model candidates, the experimental **LEX-013** blockquote-preserving preprocessing fix, shortlisted windowing strategies (`510/64` vs `W256_O0_adap_cov`), and post-hoc probability calibration methods on strictly lineage-isolated, non-train-exposed splits (`calSplit=148`, `selSplit=304`).

Key findings:
1. **LEX-013 Preprocessing Fix Delivers Immediate Error-Free Gains:** Preserving quoted text inside Markdown blockquotes (`clean_markdown_lex013`) eliminated all **5** validation rejections (`errorCount: 5 -> 0`) on `selSplit`, lifting `prod_510` AI recall from `0.5752` to **`0.6283`** (`+5.31` pp), AUROC from `0.9134` to **`0.9173`**, and mixed-authorship `passageF1` from `0.6204` to **`0.6547`**, while keeping `explicitFpr = 0.0` (`95% CI [0.0, 0.0437]`).
2. **Adaptive 256-Token Windowing Dominates Mixed-Authorship Localization:** `prod_adap256_lex013` achieved **`passageF1 = 0.8465`** (`+19.18` pp over `prod_510_lex013`) and **`meanBoundaryIoU = 0.6339`** (`+34.44` pp), while reducing mean CPU latency from `202.75 ms` to **`168.76 ms`** (`-16.8%`).
3. **Production Fakespot RoBERTa Remains the Strongest Model on Unseen Data:** On the leakage-free `selSplit` (excluding all `1,094` `phase07_dev_train`-exposed records), **B2 fine-tuned INT8** (`auroc=0.6495`, `aiRecall=0.2389`, `humanRecognitionRate=0.0476`) and **B2 FP32** (`auroc=0.6507`, `aiRecall=0.1858`) generalized poorly, showing severe overfitting to `phase07_dev_train`. **ModernBERT INT8** (`aiRecall=0.0`, `auroc=0.6696`, `ece=0.4577`) and **OpenAI RoBERTa INT8** (`aiRecall=0.2301`, `auroc=0.7604`, `ece=0.3114`) also trailed the frozen production model (`auroc=0.9173`).
4. **Isotonic & Length-Aware Platt Cut Calibration Error by ~31–35%:** Fitting Isotonic (PAVA) on `calSplit` reduced `prod_510_lex013` ECE from `0.0813` to **`0.0531`** and Brier from `0.1184` to **`0.1032`**, while raising `humanRecognitionRate` from `0.5714` to **`0.7381`** (`explicitFpr = 0.0`) at `calSelectedThresholds (0.40, 0.94)`, at a tradeoff of `aiRecall = 0.5133`.
5. **Independent Holdout Blocker (`0/400`):** `phase12b_corpus.jsonl` contains `0` independent `final_holdout` human samples. Production promotion remains blocked until an independent, unexposed holdout set is collected.

---

## 2. LEX-013 Preprocessing Correction & Error Recovery

Production `cleanMarkdown` deletes any line starting with `>`. Experimental `clean_markdown_lex013` strips leading Markdown blockquote markers (`^(?:\s*>\s?)+`) while preserving quoted content, nested blockquotes (`>>`, `>>>`), and lines beginning with comparison symbols.

On `selSplit` (`n=304`), `prod_510_orig` failed with `"Input contained only markup or whitespace with no analyzable text."` on **5** `raw_ai` academic abstracts. Under `prod_510_lex013`, all 5 were recovered with `0` errors and classified accurately as `AI-like`:

| Sample ID | Style / Category | Word Count | `prod_510_orig` | `prod_510_lex013` Class | Calibrated Prob |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `leg_a94bf3fa7f68_0` | `academic` / `raw_ai` | 412 | Validation Error | `AI-like` | `0.9865` |
| `leg_6bab5376ad94_0` | `academic` / `raw_ai` | 382 | Validation Error | `AI-like` | `0.9883` |
| `leg_287c6c085b9b_0` | `academic` / `raw_ai` | 398 | Validation Error | `AI-like` | `0.9884` |
| `leg_a0a836cb7abd_1` | `academic` / `raw_ai` | 343 | Validation Error | `AI-like` | `0.9805` |
| `leg_2e87ebd240ab_0` | `academic` / `raw_ai` | 232 | Validation Error | `AI-like` | `0.9858` |

---

## 3. Lineage-Isolated Partitions

`build_phase12d_splits()` excluded `1,094` records with `phase07_dev_train` exposure and isolated `source_doc_id` / `prompt_family` / `paraphrase_lineage` groups between calibration and selection:
- **`calSplit`:** `148` binary records
- **`selSplit`:** `304` records total (`84` `human`, `79` `raw_ai`, `34` `paraphrased_ai`, `27` `ai_assisted_human`, `80` `mixed_authorship`)

Binary evaluation denominators (`selSplit` pure `human` = `84`; pure `raw_ai + paraphrased_ai` = `113`; total binary = `197`).

---

## 4. Model & Strategy Comparison (`selSplit`)

| Candidate ID | ONNX / Tok (MB) | Strategy | Prep | Errors | AI Recall | Explicit FPR | Human Recog | Coverage | Sel Acc | AUROC | ECE | Brier | Mixed F1 | Boundary IoU | Mean Latency | Peak RSS (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`prod_510_lex013`** | `119.67 / 3.39` | `fixed510` | `lex013` | `0` | **`0.6283`** | `0.0` | `0.5476` | `0.6091` | `0.9750` | **`0.9173`** | **`0.0813`** | **`0.1184`** | `0.6547` | `0.2895` | `202.75 ms` | `356.80` |
| **`prod_adap256_lex013`** | `119.67 / 3.39` | `adap256` | `lex013` | `0` | `0.5752` | `0.0` | `0.5476` | `0.5787` | `0.9737` | `0.9043` | `0.0862` | `0.1309` | **`0.8465`** | **`0.6339`** | **`168.76 ms`** | `367.44` |
| `prod_510_orig` | `119.67 / 3.39` | `fixed510` | `orig` | `5` | `0.5752` | `0.0` | `0.5476` | `0.5787` | `0.9737` | `0.9134` | `0.0837` | `0.1215` | `0.6204` | `0.2671` | `202.91 ms` | `344.43` |
| `openai_int8_510_lex013` | `119.67 / 1.29` | `fixed510` | `lex013` | `0` | `0.2301` | `0.0` | **`0.7857`** | `0.6954` | `0.6715` | `0.7604` | `0.3114` | `0.3180` | `0.2822` | `0.0923` | `209.84 ms` | `411.51` |
| `b2_int8_510_lex013` | `119.74 / 3.39` | `fixed510` | `lex013` | `0` | `0.2389` | `0.0` | `0.0476` | `0.1574` | `1.0000` | `0.6495` | `0.2872` | `0.2852` | `0.6387` | `0.2501` | `368.82 ms` | `375.29` |
| `b2_fp32_510_lex013` | `475.79 / 3.39` | `fixed510` | `lex013` | `0` | `0.1858` | `0.0` | `0.0714` | `0.1371` | `1.0000` | `0.6507` | `0.2859` | `0.2880` | `0.6202` | `0.2331` | `712.32 ms` | `732.80` |
| `b2_int8_adap256_lex013` | `119.74 / 3.39` | `adap256` | `lex013` | `0` | `0.1504` | `0.0` | `0.0476` | `0.1066` | `1.0000` | `0.6306` | `0.2611` | `0.2975` | `0.5535` | `0.2725` | `452.63 ms` | `367.74` |
| `modernbert_int8_510_lex013` | `143.73 / 3.42` | `fixed510` | `lex013` | `0` | `0.0000` | `0.0` | `0.7738` | `0.7614` | `0.4333` | `0.6696` | `0.4577` | `0.4410` | `0.0000` | `0.0000` | `372.81 ms` | `450.39` |

### Negative & Quantization Findings
- **B2 Overfitting:** Excluding `phase07_dev_train` exposed severe generalization collapse in B2 (`AUROC = 0.6495` INT8 / `0.6507` FP32 vs `0.9173` for production). B2 is **rejected** for production replacement.
- **B2 Quantization Parity (`INT8` vs `FP32`):** `maxAbsProbDiff = 0.461`, `meanAbsProbDiff = 0.0484`; INT8 saves `356 MB` on disk and `~357 MB` peak RSS (`375.29` vs `732.80 MB`), while running `~1.93x` faster (`368.82` vs `712.32 ms`), with near-identical AUROC (`0.6495` vs `0.6507`).
- **ModernBERT INT8:** Collapsed to `0.0` AI recall and `0.4333` selective accuracy (`ECE=0.4577`); **rejected**.
- **OpenAI RoBERTa INT8 (inverted labels handled):** Stronger human recognition (`0.7857`) but weak AI recall (`0.2301`), poor calibration (`ECE=0.3114`), and weak mixed localization (`passageF1=0.2822`); **rejected**.

---

## 5. Calibration & Threshold Optimization (`prod_510_lex013`)

Calibrators were fit on `calSplit` (`n=148`) and evaluated on `selSplit` (`n=197` binary, mandatory `<50`-word abstention enforced):

| Method | Threshold Set (`thrH, thrA`) | AI Recall | Explicit FPR (95% CI) | Human Recog | Coverage | Sel Acc | ECE | Brier |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `prod_platt` (baseline) | `(0.2907, 0.9769)` | **`0.6283`** | `0.0` `[0.0, 0.0437]` | `0.5714` | `0.6193` | `0.9754` | `0.0813` | `0.1184` |
| `fitted_platt` | `calSelected (0.40, 0.96)` | `0.3097` | `0.0` `[0.0, 0.0437]` | `0.6190` | `0.4569` | `0.9667` | `0.0871` | `0.1135` |
| `temperature` (`T=2.8`) | `calSelected (0.40, 0.9769)` | `0.0000` | `0.0` `[0.0, 0.0437]` | `0.4762` | `0.2132` | `0.9524` | `0.1224` | `0.1246` |
| **`isotonic`** | `prod (0.2907, 0.9769)` | `0.5133` | `0.0` `[0.0, 0.0437]` | `0.6786` | `0.5990` | `0.9746` | **`0.0531`** | **`0.1032`** |
| **`isotonic`** | `calSelected (0.40, 0.94)` | `0.5133` | `0.0` `[0.0, 0.0437]` | **`0.7381`** | **`0.6345`** | `0.9600` | **`0.0531`** | **`0.1032`** |
| `length_aware_platt` | `prod (0.2907, 0.9769)` | `0.4602` | `0.0` `[0.0, 0.0437]` | `0.5476` | `0.5076` | **`0.9800`** | `0.0563` | `0.1034` |
| `length_aware_platt` | `calSelected (0.40, 0.94)` | `0.5133` | `0.0119` `[0.0021, 0.0644]` | `0.6190` | `0.5736` | `0.9735` | `0.0563` | `0.1034` |

*(Note: `prod_platt` in Section 5 evaluates the exact calibration curve without the margin-neutral fallback applied in Section 4's pipeline runner, which explains `hrec=0.5714` vs `0.5476`.)*

---

## 6. Five-Bucket Length, Style & Generator Breakdown (`prod_510_lex013`)

### 6.1 Length Buckets (with 95% Wilson CIs)
| Bucket | `n` (`H / A`) | AI Recall (95% CI) | Explicit FPR (95% CI) | Human Recog | Coverage | Sel Acc | AUROC | ECE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `<50w` | `32 (15 / 17)` | `0.0000` `[0.0, 0.1843]` | `0.0` `[0.0, 0.2039]` | `0.0000` | `0.0000` *(abstained)* | `0.0000` | `0.5608` | `0.3845` |
| `50-99w` | `24 (10 / 14)` | `0.4286` `[0.2138, 0.6741]` | `0.0` `[0.0, 0.2775]` | `0.6000` | `0.6250` | `0.8000` | `0.8714` | `0.2113` |
| `100-299w` | `74 (26 / 48)` | `0.6875` `[0.5467, 0.8005]` | `0.0` `[0.0, 0.1287]` | `0.8462` | `0.7432` | `1.0000` | `0.9888` | `0.0595` |
| `300-799w` | `54 (24 / 30)` | `0.9333` `[0.7868, 0.9815]` | `0.0` `[0.0, 0.1380]` | `0.5833` | `0.7778` | `1.0000` | `0.9917` | `0.1097` |
| `800+w` | `13 (9 / 4)` | `1.0000` `[0.5101, 1.0]` | `0.0` `[0.0, 0.2992]` | `0.4444` | `0.6154` | `1.0000` | `1.0000` | `0.2151` |

### 6.2 Writing Style & Authorship Category (`selSplit`, `prod_510_lex013`)
- **By Category (`n=304`):** `human` (`46` Human-like, `38` Uncertain, `0` FP); `raw_ai` (`51` AI-like, `25` Uncertain, `3` Human-like); `paraphrased_ai` (`20` AI-like, `14` Uncertain); `ai_assisted_human` (`10` AI-like, `12` Uncertain, `5` Human-like); `mixed_authorship` (`14` AI-like, `57` Uncertain, `9` Human-like).
- **By Style (pure `H/A`):** Strongest on `academic` (`H=12/12`, `AI=33/42`) and `conversational` (`H=16/26`, `AI=13/15`); weaker on `opinion` (`H=4/7`, `AI=11/34`), `personal` (`H=0/8`), and `informal` (`H=1/4`).
- **By Generator:** `100%` recall on `chatgpt` (`9/9`), `llama-chat` (`8/8`), `mistral` (`5/5`), `mistral-chat` (`4/4`); `58.8%` on `gpt4` (`20/34`); `0%` on `cmv_machine_continuation_t0_11b` (`0/9`) and `t0_3b` (`0/7`).

---

## 7. Deployment Feasibility & Independent Holdout Plan

- **Browser / Edge Compatibility:** `prod_510_lex013` and `prod_adap256_lex013` reuse the existing `119.67 MB` INT8 ONNX model and `3.39 MB` tokenizer (`~357–367 MB` Python CPU RSS, `168.76–202.75 ms` mean CPU latency). No bundle size regression.
- **Independent Holdout Collection Plan (`0/400` Blocker):** Before any Phase 12E production candidate promotion, collect **>=400 unexposed human** + **>=400 unexposed AI** + **>=150 mixed/paraphrased** samples from post-2025/fresh public-domain or permissively licensed sources (with strict `source_doc_id` / `author_id` / hash deduplication against `phase12b_corpus.jsonl` and `phase07_dev_train`), stratified across `<50w`, `50-99w`, `100-299w`, `300-799w`, `800+w`, and `informal`/`opinion`/`personal`/`academic`/`professional` styles.

---

## 8. Recommended Phase 12E Scope

1. **Adopt LEX-013 preprocessing fix** in `src/` and `backend/pipeline.py` (with parity tests matching `clean_markdown_lex013`).
2. **Evaluate hybrid/document-vs-passage strategy:** Combine `prod_510_lex013` (higher document AI recall `0.6283`) or `prod_adap256_lex013` (`0.8465` passage F1, `0.6339` boundary IoU, `-16.8%` latency) with `isotonic` or `length_aware_platt` calibration.
3. **Collect the independent `400+` human holdout** and freeze it strictly for final pre-release verification.
