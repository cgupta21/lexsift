# LEXSIFT — Phase 13E.3 Report: False-Positive Safety Recovery

**Date:** 2026-12-08  
**Live Production Baseline:** `v1.0.0-beta.5` (`7d63cfcc6bb2826b0b70d48ca24abe86bb8fa6cc`, unchanged)  
**Model Weights:** `T2_seed2 ONNX INT8` (`model_int8.onnx`, `125,487,506` B, `SHA-256: 89d65df4c6707ebead24da3f92e994af25b77fcdf3ad2153a192d7d261d0bb6c`, **unchanged — no retraining**)  
**Locked Holdouts:** `phase13e-holdout-v1.0.0`, `phase12f_holdout`, `release_holdout.jsonl` — **completely untouched and excluded**  
**Recommendation:** **GO for Fresh Independent Validation Benchmark** using **Separate Document (`0.5000 / 0.9700`) + Passage (`0.5000 / 0.9500`) Thresholds**

---

## 1. Phase 13E.2 Reconciliation & Dev Safety Power ([reconciliation_13e2.json](file:///c:/CG_PROJECT/Lexsift/research/results/phase13e3/reconciliation_13e2.json))

- **Denominators & Coverage Verified:** Overall == Eligible (`>= 50w`) at `n = 1,798` (`1,200` human, `598` AI); coverage `= (585 + 24 + 1092 + 3) / 1798 = 1704 / 1798 = 0.9477`.
- **False-Human-Highlight Rate (`0.6299`):** Overlapped ground-truth human characters in `AI-like` passage windows divided by total ground-truth human characters across the `100` mixed-authorship docs. Driven by `256`-token windows spanning paragraph boundaries plus the aggressive `thrAiLike = 0.9117`.
- **Grouped FPR & Candidate Snapshot:** `2,000`-resample `author_id` cluster bootstrap (`1,072` clusters) -> `[0.0125, 0.0285]`; exact worker (`768093...`) and engine (`0a7cd5...`) SHA-256 checksums confirmed.
- **Dev Safety Power Gap Resolved:** `dev_eval.jsonl` alone has only `283` human samples (`0/283` gives Wilson 95% upper bound `1.34% > 1.0%`). To enable meaningful low-FPR threshold comparison without touching locked holdouts, we collected a strictly disjoint **safety-development corpus** ([collect_safety_dev.py](file:///c:/CG_PROJECT/Lexsift/research/phase13e3/collect_safety_dev.py)): `600` pre-2022 human samples (`10` new StackExchange sites), `200` `liamdugan/raid` AI samples (disjoint offsets/doc_ids), and `40` isolated `mixed_authorship` controls, bringing combined dev evaluation to **`n = 1,369`** (`883` human, `486` AI; `2/883` gives Wilson upper bound `0.82% <= 1.0%`).

---

## 2. Conservative Document Threshold Research ([eval_safety_recovery.py](file:///c:/CG_PROJECT/Lexsift/research/phase13e3/eval_safety_recovery.py), [safety_recovery_eval.json](file:///c:/CG_PROJECT/Lexsift/research/results/phase13e3/safety_recovery_eval.json))

All thresholds were fitted/selected on `cal.jsonl` (`n=526`) and evaluated on combined development data (`dev_eval.jsonl` + `safety_dev`, `n=1,369`: `883` human, `486` AI):

| Candidate | `thrHuman` | `thrAi` | AI Recall (`486`) | Human Recog (`883`) | Explicit FPR (`FP / 883`) | Wilson 95% CI | Coverage (`1,369`) | Sel. Acc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `deployedFakespotInt8` | `0.2907` | `0.9769` | `0.7469` (`363`) | `0.7769` (`686`) | **`0.0000`** (`0/883`) | `[0.0000, 0.0043]` | `0.7699` | `0.9953` |
| `original_T2_seed2_int8` | `0.6022` | `0.9117` | `0.9403` (`457`) | `0.9173` (`810`) | `0.0091` (`8/883`) | `[0.0046, 0.0178]` *(FAIL)* | `0.9350` | `0.9906` |
| `C1_thrH50_thrAi95` | `0.5000` | `0.9500` | `0.9321` (`453`) | `0.9026` (`797`) | `0.0034` (`3/883`) | `[0.0012, 0.0099]` | `0.9182` | `0.9944` |
| **`C2_thrH50_thrAi97`** | **`0.5000`** | **`0.9700`** | **`0.9198`** (`447`) | **`0.9026`** (`797`) | **`0.0023`** (`2/883`) | **`[0.0006, 0.0082]`** | **`0.9131`** | **`0.9952`** |
| `C3_thrH50_thrAi9769` | `0.5000` | `0.9769` | `0.9074` (`441`) | `0.9026` (`797`) | `0.0023` (`2/883`) | `[0.0006, 0.0082]` | `0.9087` | `0.9952` |
| `C4_thrH40_thrAi9850` | `0.4000` | `0.9850` | `0.8560` (`416`) | `0.8800` (`777`) | `0.0023` (`2/883`) | `[0.0006, 0.0082]` | `0.8758` | `0.9950` |

- **Secondary Window-Agreement Check:** Adding `minWindowAiProb >= 0.50` (`C5`, `C6`) produced identical metrics to `C3` / `C2`, so no extra window-agreement heuristic is needed.
- **Split Breakdown for `C2_thrH50_thrAi97`:** On `dev_eval.jsonl` (`n=569`): `aiRecall=0.8706`, `humanRecog=0.8057`, `FPR=0.0000 (0/283)`. On `safety_dev` (`n=800`): `aiRecall=0.9900`, `humanRecog=0.9483`, `FPR=0.0033 (2/600)`.

---

## 3. Passage Highlighting Safety (`54` Isolated Mixed + `200` Pure-Human Docs)

Sweeping separate passage thresholds (`thrPassageHuman = 0.5000`) while preserving `0` lossless failures:

| `thrPassageHuman` | `thrPassageAi` | Precision | Recall | Passage F1 | Boundary IoU | False-Human Highlight (`chars / 32,634`) | Pure-Human Docs Highlighted (`n=200`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.6022` | `0.9117` | `0.8573` | `0.8355` | `0.8463` | `0.6799` | `0.1940` (`6,330 / 32,634`) | `0.0250` (`5/200`) |
| **`0.5000`** | **`0.9500`** | **`0.8752`** | **`0.7840`** | **`0.8271`** | **`0.6299`** | **`0.1559`** (`5,088 / 32,634`) | **`0.0100`** (`2/200`, `-60%`) |
| `0.5000` | `0.9700` | `0.8834` | `0.6890` | `0.7742` | `0.5475` | `0.1136` | `0.0050` (`1/200`) |
| `0.5000` | `0.9769` | `0.8866` | `0.6261` | `0.7339` | `0.5028` | `0.0993` | `0.0050` (`1/200`) |

- **Why Separate Document & Passage Thresholds Are Essential:** Raising passage `thrPassageAi` to `0.9700` drops Passage F1 below the `80%` gate (`77.42%`) and Boundary IoU below `60%` (`54.75%`), whereas **`thrPassageAi = 0.9500` (`thrPassageHuman = 0.5000`)** cuts pure-human document highlighting by **60%** (`2.5% -> 1.0%`), reduces false-human highlight overlap (`19.40% -> 15.59%`), and keeps **Passage F1 (`82.71%`)** and **Boundary IoU (`62.99%`)** above release gates with `0` lossless failures.

---

## 4. Selected Candidate & Recommendation

- **Selected Candidate:** **Separate Document/Passage Threshold `T2_seed2` ONNX INT8**
  - **Document thresholds:** `thrHumanLike = 0.5000`, `thrAiLike = 0.9700` (with unchanged `plattCoef = 0.558691`, `plattIntercept = -0.941237`)
  - **Passage thresholds:** `thrPassageHumanLike = 0.5000`, `thrPassageAiLike = 0.9500`
- **Rationale:** Cuts dev FPR by **4x** (`0.91% -> 0.23%`, Wilson upper bound `0.82% <= 1.0%`) while preserving `91.98%` AI recall (`>= 80%`), `90.26%` human recognition (`>= 90%`), `91.31%` coverage (`>= 85%`), `82.71%` Passage F1 (`>= 80%`), and `62.99%` Boundary IoU (`>= 60%`) — **with zero retraining and zero new model downloads**.
- **Caveat:** Development safety (`n=883` human) cannot guarantee population-level `<= 1.0%` FPR; a fresh independent holdout (`>= 1,200` human) is required to verify the `<= 1.0%` upper 95% Wilson CI gate in browser WASM.
- **Recommendation:** **GO for a fresh independent validation benchmark** on this threshold-recovered candidate. Stopping for owner review.
