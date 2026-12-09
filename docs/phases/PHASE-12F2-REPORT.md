# LEXSIFT — Phase 12F.2 Report: Independent Final Accuracy Validation

**Date:** 2026-12-07  
**Production Baseline:** `v1.0.0-beta.5` (`7d63cfcc6bb2826b0b70d48ca24abe86bb8fa6cc`, unchanged on `main`)  
**Frozen Experimental Hybrid Candidate:** `12bca26ee58b54ee78bcce0e0ee1db59ccfe7a03` (`research/phase12f1b-hybrid-candidate`)  
**Frozen Holdout Corpus:** `phase12f-holdout-v1.0.0` (`n = 1,367`, `manifest.json` `SHA-256: 768833474e0b982841b788414367373fca47970064ee47c311fe65bb61648a12`)  
**Authoritative Runtime:** Headless Chromium `onnxruntime-web 1.31.1` WASM (`@huggingface/transformers 4.3.2`)  
**Artifacts:** [phase12f2_report.json](file:///c:/CG_PROJECT/Lexsift/research/results/phase12f2/phase12f2_report.json), [phase12f2_comparison.csv](file:///c:/CG_PROJECT/Lexsift/research/results/phase12f2/phase12f2_comparison.csv), [paired_wasm_eval.jsonl](file:///c:/CG_PROJECT/Lexsift/research/results/phase12f2/checkpoints/paired_wasm_eval.jsonl)

---

## 1. Acceptance Decisions (Preregistered Targets Unchanged)

| Decision Gate | Verdict | Summary |
| :--- | :---: | :--- |
| **General Detection-Quality Acceptance** | **NO-GO** | Eligible AI recall `74.41%` (`< 80%`), eligible human recognition `77.35%` (`< 90%`), eligible coverage `76.66%` (`< 85%`), human FPR 95% CI upper bound `1.31%` (`> 1.0%`). |
| **Passage-Localization Improvement** | **PASS** | `passageF1 = 81.60%` (`>= 80%`), `meanBoundaryIoU = 65.93%` (`>= 60%`), `0` lossless failures (`+33.90` pp F1 and `+40.63` pp IoU over `beta.5`). |
| **Experimental Beta Eligibility** | **NO-GO** | Fails the preregistered `humanFprUpper95Bound <= 1%` gate (`1.31%` Wilson / `1.05%` cluster-bootstrap), though hybrid strictly matches or outperforms `beta.5` on every accuracy and localization metric. |

---

## 2. Dataset Completion & Pre-Validation Verification

- Completed the remaining `23` Llama-3.2-3B samples under exact Phase 12F.1C criteria (`0` protocol relaxation):
  - `667` verified pre-2022 human (`SHA-256: d513f94fe657f47efebc9c3b736d0a7420de358fcd87e215817cfad9608fed16`)
  - `400` `raw_ai` + `100` `paraphrased_ai` + `100` `ai_assisted_human` + `100` `mixed_authorship` = `700` AI/derivative (`SHA-256: 459b4f5675dec125f66f1033b6b86ef4ee312954022a02472156ff3ba65be2a4`)
  - **Total Frozen Corpus:** **`1,367`** records, `0` internal duplicates, `0` dev contamination; `model_int8.onnx` verified (`125,487,506` B, `SHA-256: b2302357b2e704b66ac5133032169d55b39cf88d068c3244388dab29b22dc051`); legacy `release_holdout.jsonl` untouched.

---

## 3. Paired Production (`beta.5`) vs Experimental Hybrid Benchmark (`n = 1,167` Binary; `0` Errors)

| Metric | `prod` All-Input (`1,167`) | `hybrid` All-Input (`1,167`) | `prod` Eligible `>=50w` (`1,071`) | `hybrid` Eligible `>=50w` (`1,071`) |
| :--- | :---: | :---: | :---: | :---: |
| **AI Precision / Recall / F1** | `0.9905 / 0.6280 / 0.7687` | `0.9905 / 0.6280 / 0.7687` | `0.9905 / 0.7441 / 0.8498` | `0.9905 / 0.7441 / 0.8498` |
| **Explicit Human FPR** | `0.0045` (`3/667`) | `0.0045` (`3/667`) | `0.0046` (`3/649`) | `0.0046` (`3/649`) |
| **FPR 95% CI (Wilson / Cluster)** | `[0.0015, 0.0131]` / `[0.0, 0.0105]` | `[0.0015, 0.0131]` / `[0.0, 0.0105]` | `[0.0016, 0.0135]` / `[0.0, 0.0105]` | `[0.0016, 0.0135]` / `[0.0, 0.0105]` |
| **Human Recognition Rate** | `0.7271` (`485/667`) | **`0.7526`** (`502/667`) | `0.7473` (`485/649`) | **`0.7735`** (`502/649`) |
| **Explicit FNR / Effective Miss** | `0.0040 / 0.3720` | `0.0040 / 0.3720` | `0.0047 / 0.2559` | `0.0047 / 0.2559` |
| **Coverage / Selective Acc** | `0.6889 / 0.9938` | **`0.7035 / 0.9939`** | `0.7507 / 0.9938` | **`0.7666 / 0.9939`** |
| **AUROC / AUPRC** | `0.9888 / 0.9867` | `0.9888 / 0.9867` | `0.9931 / 0.9904` | `0.9931 / 0.9904` |
| **Brier Score / ECE** | `0.0583 / 0.0927` | `0.0583 / 0.0927` | `0.0574 / 0.1027` | `0.0574 / 0.1027` |
| **Abstentions (`<50w` / `Het`)** | `96 / 23` | `96 / 1` | `0 / 23` | `0 / 1` |

### 3.1 Three-Way Confusion Matrices (All-Input `n = 1,167`)
- **Production (`prod`):** Human (`n=667`): `485` Human-like, `179` Uncertain, `3` AI-like | AI (`n=500`): `2` Human-like, `184` Uncertain, `314` AI-like.
- **Hybrid (`hybrid`):** Human (`n=667`): **`502`** Human-like, `162` Uncertain, `3` AI-like | AI (`n=500`): `2` Human-like, `184` Uncertain, `314` AI-like.

### 3.2 Non-Binary Controls (`n = 200`)
- **`ai_assisted_human` (`n=100`):** `prod` -> `39` Human-like, `52` Uncertain, `9` AI-like (`1` het) | `hybrid` -> `40` Human-like, `51` Uncertain, `9` AI-like (`0` het).

---

## 4. Subgroup Breakdowns (`hybrid`, All-Input)

- **By Generator Family (`n=500` AI):**
  - `llama32_3b_instruct` (`n=250`): **AI recall `0.8120`** `[0.7590, 0.8556]`
  - `qwen3_4b_instruct_2507` (`n=250`): **AI recall `0.4440`** `[0.3837, 0.5060]` *(primary driver of overall AI recall shortfall)*
- **Raw vs Paraphrased AI:** `raw_ai` (`n=400`): `0.5825` `[0.5336, 0.6298]` | `paraphrased_ai` (`n=100`): `0.8100` `[0.7222, 0.8749]`.
- **By Writing Style (`n=1,167`):**
  - `academic` (`n=169`): recall `0.8116`, FPR `0.0100`, H-recog `0.8700`, AUROC `0.9935`
  - `opinion` (`n=164`): recall `0.6957`, FPR `0.0000`, H-recog `0.8000`, AUROC `0.9994`
  - `professional` (`n=78`): recall `0.6600`, FPR `0.0000`, H-recog `0.6786`, AUROC `0.9871`
  - `conversational` (`n=190`): recall `0.6143`, FPR `0.0167`, H-recog `0.6000`, AUROC `0.9765`
  - `informal` (`n=177`): recall `0.5821`, FPR `0.0000`, H-recog `0.7636`, AUROC `0.9929`
  - `technical` (`n=79`): recall `0.5800`, FPR `0.0000`, H-recog `0.8276`, AUROC `0.9986`
  - `creative` (`n=189`): recall `0.5507`, FPR `0.0000`, H-recog `0.8000`, AUROC `0.9859`
  - `personal` (`n=121`): recall `0.5000`, FPR `0.0000`, H-recog `0.6769`, AUROC `0.9745`
- **By Length Bucket (`n=1,167`):**
  - `<50w` (`96`: `18 H / 78 A`): `0.0000` recall/FPR/H-recog (`100%` abstained, AUROC `0.9594`)
  - `50-99w` (`198`: `90 H / 108 A`): recall `0.6481`, FPR `0.0000`, H-recog `0.6778`, AUROC `0.9856`
  - `100-299w` (`502`: `392 H / 110 A`): recall `0.8091`, FPR `0.0077`, H-recog `0.7755`, AUROC `0.9961`
  - `300-799w` (`268`: `144 H / 124 A`): recall `0.7661`, FPR `0.0000`, H-recog `0.8125`, AUROC `0.9978`
  - `800+w` (`103`: `23 H / 80 A`): recall `0.7500`, FPR `0.0000`, H-recog `0.8696`, AUROC `0.9984`
- **By Human Source (`n=667`):** `ietf_rfc_pre2022` (`57`, FPR `0.0`, H-recog `0.7544`), `arxiv_pre2022` (`100`, FPR `0.01`, H-recog `0.8700`), `stackexchange_interpersonal` (`120`, FPR `0.0167`, H-recog `0.6000`), `cooking` (`110`, FPR `0.0`, H-recog `0.7636`), `writing` (`90`, FPR `0.0`, H-recog `0.8111`), `philosophy` (`65`, FPR `0.0`, H-recog `0.7692`), `workplace` (`65`, FPR `0.0`, H-recog `0.6769`), `worldbuilding` (`60`, FPR `0.0`, H-recog `0.8167`).

---

## 5. Passage-Localization & Browser Performance (`n = 100` Mixed; `n = 1,367` Perf)

| Metric | `prod` (`beta.5`) | `hybrid` (`12bca26`) | Delta |
| :--- | :---: | :---: | :---: |
| **Passage Precision / Recall / F1** | `0.6469 / 0.3778 / 0.4770` | **`0.9303 / 0.7267 / 0.8160`** | **`+0.3390` F1 (PASS)** |
| **Mean Boundary IoU** | `0.2530` | **`0.6593`** | **`+0.4063` IoU (PASS)** |
| **Heterogeneous Detection Rate** | `0.0200` (`2/100`) | **`0.3800`** (`38/100`) | **`19x`** |
| **False Human Highlight / Missed AI** | `0.3499 / 0.6222` | **`0.0924 / 0.2733`** | **`-0.2575 / -0.3489`** |
| **Lossless Reconstruction Failures** | — | **`0`** | **PASS** |
| **Chromium WASM Latency (`mean / p50 / p95`)** | `1113.43 / 733.5 / 3754.0 ms` | `1956.84 / 1344.7 / 6593.2 ms` | `+843.41 ms` mean |
| **Windows (`doc` / `passage` / `reused`)** | `1,786` / — / — | `1,786` / `2,761` / `272` (`9.85%`) | `99` `<50w` skips |
| **Max JS Heap / Errors** | `— / 0` | `141.14 MB / 0` | `0` errors |

---

## 6. Limitations & Recommended Next Steps

- **Key Limitations:** (1) The 2023 frozen Fakespot RoBERTa model shows strong AUROC (`0.9931` on `>=50w`), but at `thrAiLike = 0.9769` misses `55.6%` of newer `Qwen3-4B-Instruct-2507` outputs (`44.4%` recall vs `81.2%` on `Llama-3.2-3B`); (2) historical StackExchange Q&A (`interpersonal`) and pre-2022 arXiv caused `3/667` (`0.45%`) human FPs; (3) small `3B–4B` Q4_K_M local generators under-represent frontier commercial LLMs.
- **Recommended Next Steps:**
  1. **Do NOT promote** `hybrid` as a general detection-accuracy upgrade (`NO-GO` on `>=80%` AI recall / `>=90%` H-recog / `<=1%` FPR upper CI).
  2. **Owner Decision:** Either (a) integrate the `hybrid` + `LEX-013` + `LEX-007` pipeline strictly as a **passage-localization & UX engineering improvement** (which passed `81.60%` F1 and `65.93%` IoU with zero accuracy regressions over `beta.5`), OR (b) initiate a new **Phase 13** model-training/calibration phase targeting modern 2025+ generators (`Qwen3`, etc.) and conversational human prose.
