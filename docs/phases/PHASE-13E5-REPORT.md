# LEXSIFT — Phase 13E.5 Report: Targeted Safety & Architecture Feasibility

**Date:** 2026-12-08  
**Live Production Baseline:** `v1.0.0-beta.5` (`7d63cfcc6bb2826b0b70d48ca24abe86bb8fa6cc`, unchanged)  
**Model Preserved:** `T2_seed2 ONNX INT8` (`125,487,506` B, `SHA-256: 89d65df4c6707ebead24da3f92e994af25b77fcdf3ad2153a192d7d261d0bb6c`, no retraining)  
**Locked Holdouts:** `phase13e-holdout-v1.0.0`, `phase13e4-holdout-v1.0.0`, `phase12f_holdout`, `release_holdout.jsonl` — **untouched**  
**Recommended Architecture:** **Option B — Separate Document Classification from Experimental Passage Analysis**  
**Status:** **GO for Option B** *(prospective document-only validation protocol; NO production deployment from dev results)*

---

## 1. Targeted Dialogue Safety Findings ([collect_dialogue_dev.py](file:///c:/CG_PROJECT/Lexsift/research/phase13e5/collect_dialogue_dev.py), [feasibility_analysis.json](file:///c:/CG_PROJECT/Lexsift/research/results/phase13e5/feasibility_analysis.json))

Because existing dev data (`dev_eval.jsonl` + `safety_dev`, `n=1,369`) contained only `5` human and `2` AI scripted dialogues, we collected a bounded `80`-record supplement (`40` pre-2022 `knkarthick/dialogsum` human + `40` local `Qwen3`/`Llama-3.2` AI scripted dialogues/interviews). Across all `1,449` dev records:

| Subgroup (`n`) | Model / Policy | AI Recall | Human Recog | Explicit FPR | Coverage |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Scripted Dialogues** (`86`: `44`H, `42`A) | `v1.0.0-beta.5` | `0.5952` | `0.0455` (`2/44`) | `0.0455` (`2/44`) | `0.3372` |
| **Scripted Dialogues** (`86`: `44`H, `42`A) | `T2_seed2` Doc (`0.50/0.97`) | `0.6429` | `0.7045` (`31/44`) | `0.0455` (`2/44`) | `0.7442` |
| **Scripted Dialogues** (`86`: `44`H, `42`A) | `T2_seed2` Strict `0.995` | `0.0000` (`0/42`) | `0.6591` (`29/44`) | **`0.0000`** (`0/44`) | `0.3837` |
| **Natural Conversations** (`111`: `56`H, `55`A) | `T2_seed2` Doc (`0.50/0.97`) | `0.8727` | `0.7857` | **`0.0000`** (`0/56`) | `0.8378` |
| **Ordinary Prose** (`1,252`: `823`H, `429`A) | `T2_seed2` Doc (`0.50/0.97`) | **`0.9277`** | **`0.9149`** | **`0.0024`** (`2/823`, CI `[0.0007, 0.0088]`) | **`0.9225`** |

- **Root Cause:** Stripping `Person1:`/`Interviewer:` speaker prefixes did **not** remove the FPs (`humanFpOrig = 2`, `humanFpStripped = 2`). The model flags short-turn colloquial dialogue prose itself, not just the label tokens.
- **Format-Aware Policy Trade-off:** Requiring `p >= 0.995` when `>= 3` speaker-turn labels appear (`t2_doc_only_dialogue_strict995`) eliminates scripted-dialogue human FPs (`2/44 -> 0/44`) without auto-classifying dialogues as human, though it abstains on AI scripted dialogues (`0/42` recall on that `42`-item format).

---

## 2. Document-Only vs Hybrid Architecture Comparison (`n = 1,449` Dev Records)

| Architecture | AI Recall (`526`) | Human Recog (`923`) | Explicit FPR (`FP/923`) | Wilson 95% CI | Coverage | Mean CPU ms |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `beta5_prod` (Doc-only `510/64`) | `0.7357` | `0.7454` | `0.0022` (`2/923`) | `[0.0006, 0.0079]` | `0.7467` | `124.99` |
| `t2_hybrid_safety` (`510/64` + `adap-256`) | `0.8992` | `0.8895` | `0.0043` (`4/923`) | `[0.0017, 0.0111]` | `0.9006` | `207.61` |
| **`t2_doc_only`** (`510/64` only) | **`0.8992`** | **`0.8971`** | `0.0043` (`4/923`) | `[0.0017, 0.0111]` | **`0.9055`** | **`145.65`** |
| `t2_doc_only_dialogue_strict995` | `0.8479` | `0.8949` | **`0.0022`** (`2/923`) | **`[0.0006, 0.0079]`** | `0.8841` | `~145.65` |

- **Key Finding:** Passage heterogeneity overrides changed **`7` document verdicts** — all `7` were **pure-human documents** downgraded from `Human-like` to `Uncertain`, hurting human recognition (`0.8971 -> 0.8895`) and coverage (`0.9055 -> 0.9006`) while adding **`+42.5%` CPU latency** (`145.65 ms -> 207.61 ms`).

---

## 3. Passage Architecture Diagnosis (`54` Isolated Mixed Dev Controls)

- **Root Cause Identified:** In `adaptive-256`, **`39 / 82` (`47.56%`)** of all passage windows physically **crossed human/AI authorship boundaries** because short paragraphs were merged into `256`-token chunks!
- Evaluating the **exact same `T2_seed2 INT8` model** on **pure paragraph splits (`\n\n`)** without `256`-token cross-boundary merging:
  - `adaptive-256` (`0.50/0.95`): Precision `0.8752`, Recall `0.7840`, **F1 `0.8271`**, **Mean IoU `0.6299`**.
  - **Pure paragraph splits (`\n\n`):** Precision **`1.0000`**, Recall **`0.9277`**, **F1 `0.9625`**, **Mean IoU `0.9487`**.
- **Conclusion:** Passage localization failure is a **window-segmentation defect** (`256`-token cross-paragraph merging), not a weight or threshold defect. However, intra-paragraph sentence-level mixing still cannot be solved without finer-grained training.

---

## 4. Product Architecture Decision & Next Steps

- **Selected Decision: Option B — Separate Document Classification from Experimental Passage Analysis.**
  - **Document Classification:** `T2_seed2 ONNX INT8` (`510/64` doc-only, `0.5000 / 0.9700`, with conservative `0.995` speaker-turn dialogue safeguard) achieves `0.9277` AI recall, `0.9149` human recognition, and `0.24%` FPR on ordinary prose while cutting latency by `~30%` vs hybrid.
  - **Passage Localization:** Keep experimental/isolated from document verdicts until paragraph-aware segmentation (without cross-boundary merging) is validated separately.
- **Estimated Remaining Effort:** `1` focused validation phase (~1–2 days) for a fresh prospective document-only Chromium WASM validation (zero retraining, zero model downloads).
- **Recommendation:** **GO for Option B** (prepare prospective document-only validation protocol); **NO-GO for direct production deployment** prior to that independent validation. Stopping for owner review.
