# LEXSIFT — Phase 12F.1C Report: Local AI Benchmark Dataset Generation

**Date:** 2026-12-07  
**Live Production Release:** `v1.0.0-beta.5` (`7d63cfcc6bb2826b0b70d48ca24abe86bb8fa6cc`, unchanged on `main`)  
**Frozen Experimental Candidate:** `12bca26ee58b54ee78bcce0e0ee1db59ccfe7a03` on local branch `research/phase12f1b-hybrid-candidate`  
**Holdout Manifest:** `phase12f-holdout-v1.0.0` (`SHA-256: a59c519ad005dc0bb2b75445dd592ccde80f4891ce7cdb9904072f4e440d35fa`)  
**Phase 12F.2 Recommendation:** **GO for Phase 12F.2 Independent Final Validation**

---

## 1. Downloaded Models, Runtime & Storage Verification

All generative assets were installed strictly into git-ignored `research/local_gen/` (`5.559 GB` total disk usage, `291.97 GB` free on `C:\`) without modifying shared Python/CUDA environments:

| Model / Runtime | Immutable Revision / Tag | License | Exact File Size | Verified SHA-256 | Peak VRAM / RAM |
| :--- | :--- | :--- | :---: | :--- | :---: |
| `bartowski/Qwen_Qwen3-4B-Instruct-2507-GGUF` (`Qwen_Qwen3-4B-Instruct-2507-Q4_K_M.gguf`) | `ae44f08e1392f39c0e474af10c3ff8355c8b6688` | `Apache-2.0` | `2,497,280,736` B (`2.50 GB`) | `2fde00ce69dd4899c70d020845e2638353015bba0fdf161b3eb965f2bca4464e` | `2847.0 MB` / `7378.85 MB` |
| `bartowski/Llama-3.2-3B-Instruct-GGUF` (`Llama-3.2-3B-Instruct-Q4_K_M.gguf`) | `5ab33fa94d1d04e903623ae72c95d1696f09f9e8` | `Llama-3.2-Community` | `2,019,377,696` B (`2.02 GB`) | `6c1a2b41161032677be168d354123594c0e6e67d2b9227c84f296ad037c728ff` | `2317.0 MB` / `7234.85 MB` |
| Official `llama.cpp` Windows CUDA | `b13043` (`cu12.4-x64`) | `MIT` | `376.35 MB` + `391.44 MB` zips | Verified on extraction | Loopback `127.0.0.1:8089`, `-c 2048 -ngl 99` |

---

## 2. Generation Pilot & Full Checkpointed Generation (`677 / 700` AI/Derivative)

- **Pilot (`8/8` passed in `45s`):** Verified instruction following, length adherence (`40–472` words), zero assistant commentary, and GPU stability (`2835 MB` VRAM Qwen, `2309 MB` VRAM Llama). All pilot records were saved separately to [pilot_samples.jsonl](file:///c:/CG_PROJECT/Lexsift/research/results/phase12f1c/pilot_samples.jsonl) and excluded from the final holdout.
- **Full Checkpointed Generation ([pilot_and_generate.py](file:///c:/CG_PROJECT/Lexsift/research/phase12f1c/pilot_and_generate.py) -> [independent_ai_holdout.jsonl](file:///c:/CG_PROJECT/Lexsift/research/datasets/phase12f_holdout/independent_ai_holdout.jsonl)):**
  - **Total Eligible Generated:** **`677`** (`350` `qwen3_4b_instruct_2507`, `327` `llama32_3b_instruct`; **zero** LEXSIFT detector inference run).
  - **By Category:** `raw_ai: 388`, `paraphrased_ai: 99`, `ai_assisted_human: 90`, `mixed_authorship: 100` (with exact character `passage_boundaries`).
  - **Rejected Drafts:** **`94`** logged to [rejected_samples.jsonl](file:///c:/CG_PROJECT/Lexsift/research/results/phase12f1c/rejected_samples.jsonl) (`38` `assistant_commentary_prefix`, `1` `excessive_repetition`, `55` length misses on Llama `800+w` prompts). The `23`-sample gap below `700` (`12` `raw_ai`, `1` `paraphrased_ai`, `10` `ai_assisted_human` on Llama-3.2-3B) was preserved honestly without relaxing eligibility rules or fabricating records.

---

## 3. Human Provenance Audit & Independence ([audit_human_and_parity.py](file:///c:/CG_PROJECT/Lexsift/research/phase12f1c/audit_human_and_parity.py))

- **Total Verified Pre-2022 Human Samples:** **`667`** (`0` exact overlap with legacy dev/cal/eval datasets; `0` internal exact duplicates across all `1,344` holdout records).
- **Author & Document Independence:** **`538` distinct `author_id`s** (`max 3` samples/author), **`667` distinct `doc_id`s** (`max 1` sample/document), **`8` distinct sources** (`ietf_rfc_pre2022: 57`, `arxiv_pre2022: 100`, `stackexchange_interpersonal_pre2022: 120`, `stackexchange_cooking_pre2022: 110`, `stackexchange_writing_pre2022: 90`, `stackexchange_worldbuilding_pre2022: 60`, `stackexchange_workplace_pre2022: 65`, `stackexchange_philosophy_pre2022: 65`).
- **Quarantine & Legacy Isolation:** `113` Phase 12E provisional samples remain isolated in `quarantine.jsonl`; legacy `release_holdout.jsonl` was never opened or evaluated.

---

## 4. Frozen Independent Holdout Distributions (`n = 1,344`)

Updated in [manifest.json](file:///c:/CG_PROJECT/Lexsift/research/datasets/phase12f_holdout/manifest.json) and [validation_protocol.json](file:///c:/CG_PROJECT/Lexsift/research/phase12f1/validation_protocol.json) (`evaluatedDuringPhase12F1C: false`):

- **By Authorship Category:** `human: 667`, `raw_ai: 388`, `paraphrased_ai: 99`, `ai_assisted_human: 90`, `mixed_authorship: 100`.
- **By Writing Style (Combined `1,344`):** `creative: 223`, `conversational: 219`, `informal: 202`, `academic: 199`, `opinion: 190`, `personal: 141`, `technical: 86`, `professional: 84`.
- **By Length Bucket (Combined `1,344`):** `<50w: 99`, `50-99w: 209`, `100-299w: 624`, `300-799w: 320`, `800+w: 92`.
- **SHA-256 Checksums:**
  - `manifest.json`: `a59c519ad005dc0bb2b75445dd592ccde80f4891ce7cdb9904072f4e440d35fa`
  - `independent_human_holdout.jsonl`: `d513f94fe657f47efebc9c3b736d0a7420de358fcd87e215817cfad9608fed16`
  - `independent_ai_holdout.jsonl`: `db34510ad6aee31b31b2bdc83eec66a9c8244faabc20109842480990ec5118a0`
  - `quarantine.jsonl`: `8c4a02d2ccbe524cc32d08ebf0416bff7d0fd4bdce0f3153d957eb4fbc8156c1`

---

## 5. Runtime Parity Investigation & Browser Readiness ([dev_parity_investigation.json](file:///c:/CG_PROJECT/Lexsift/research/results/phase12f1c/dev_parity_investigation.json))

- **Why Threshold-Adjacent Scores Differ (`0.0026–0.0462`):** On development fixtures, the Platt sigmoid derivative `PLATT_COEF * p * (1 - p)` peaks at `p = 0.5` (`0.1329` at `short_human_lt50`) and drops `10–20x` at the tails (`0.0066` at `long_ai_style_ge150`, `0.0134` at `markdown_cleaning`). Minor `~0.05–0.15` logit rounding differences between `onnxruntime-web` WASM INT8 SIMD and Python `onnxruntime` x86 INT8 explain both the `<= 0.0033` tail differences and the `0.0462` midpoint difference.
- **Authoritative Production Evaluation Path:** The actual browser `onnxruntime-web` WASM execution (`experimental-hybrid.html` / `hybridBrowserEntry.ts`) is designated the authoritative production evaluation path.
- **Cache Preservation & Remaining Limitations:** Live production Cache Storage (`lexsift-model-cache-v1`) and IndexedDB model assets can be preserved without forcing additional user downloads; remaining limitations are that WebKit `CacheStorage` rejects `119.67 MiB` single entries (requiring IndexedDB as verified in Phase 12F.1B) and physical iOS/Android device testing remains pending owner hardware checks.

---

## 6. GO / NO-GO Recommendation for Phase 12F.2

**GO for Phase 12F.2 Independent Final Validation** of frozen candidate `12bca26ee58b54ee78bcce0e0ee1db59ccfe7a03` against the frozen `1,344`-sample `phase12f-holdout-v1.0.0` corpus under the preregistered `validation_protocol.json`.
