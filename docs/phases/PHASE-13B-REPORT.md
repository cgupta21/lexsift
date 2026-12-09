# LEXSIFT — Phase 13B Report: Controlled Fine-Tuning Dataset Preparation

**Date:** 2026-12-07  
**Production Baseline:** `v1.0.0-beta.5` (`7d63cfcc6bb2826b0b70d48ca24abe86bb8fa6cc`, unchanged)  
**Frozen Training Manifest:** `phase13b-train-v1.0.0` ([manifest.json](file:///c:/CG_PROJECT/Lexsift/research/datasets/phase13b/manifest.json))  
**Training Configurations:** [training_configs.json](file:///c:/CG_PROJECT/Lexsift/research/phase13b/training_configs.json)  
**Phase 13C Recommendation:** **GO for Controlled Fine-Tuning (`T0–T4`)**

---

## 1. Training Dataset Inventory & Actual Collected Counts

Preserved all existing Phase 12F.2 archives (`ARCHIVE_LOCK.json`), `release_holdout.jsonl`, production ONNX weights, Python GPU environment, and local Qwen3/Llama models. Excluded **`287`** legacy `phase12b` records that overlapped `release_holdout.jsonl` or `phase12f_holdout`.

- **New Verified Pre-2022 Human Samples ([collect_human_train.py](file:///c:/CG_PROJECT/Lexsift/research/phase13b/collect_human_train.py) -> `human_new.jsonl`):** **`850`** (`599` distinct `author_id`s, `850` distinct `doc_id`s, `CC-BY-SA-4.0`, `creation_date <= 2021-12-31`):
  - `gardening` (`informal`): `130` | `diy` (`technical`): `130` | `travel` (`personal`): `130` | `scifi` (`creative`): `120` | `lifehacks` (`conversational`): `120` | `money` (`professional`): `110` | `skeptics` (`opinion`): `110`.
- **New Local CUDA AI Samples ([generate_ai_train.py](file:///c:/CG_PROJECT/Lexsift/research/phase13b/generate_ai_train.py) -> `ai_new.jsonl`):** **`690`** (`440` `raw_ai`, `250` `paraphrased_ai`; `385` `qwen3_4b_instruct_2507`, `305` `llama32_3b_instruct`; `1` rejected draft logged to [rejected_samples.jsonl](file:///c:/CG_PROJECT/Lexsift/research/results/phase13b/rejected_samples.jsonl) for `assistant_commentary_prefix`).
- **Combined Eligible Binary Corpus:** **`3,805`** records (`human: 1,871` [`49.2%`], `raw_ai: 1,524` [`40.1%`], `paraphrased_ai: 410` [`10.8%`]), plus **`328` non-binary controls** (`ai_assisted_human: 128`, `mixed_authorship: 200`) kept strictly separate in `controls.jsonl`.

---

## 2. Frozen Partitions (`70% / 15% / 15%`) & Leakage Verification ([build_partitions.py](file:///c:/CG_PROJECT/Lexsift/research/phase13b/build_partitions.py))

Grouped strictly by `lineage_group` / `source_doc_id` / `author_id` / `prompt_family`:
- **`crossSplitGroupLeakage`: `0`** | **`exactDuplicatesRemoved`: `0`** | **`holdoutOverlapExcluded`: `287`**

| Split | Count | Share | Human / Raw AI / Para AI | SHA-256 |
| :--- | :---: | :---: | :---: | :--- |
| `train.jsonl` | `2,665` | `70.0%` | `1,326 / 1,055 / 284` | `6e318eebca074cab0727ccc44fc30cd0982896bae8208f6d09704a5677a3f0a2` |
| `cal.jsonl` | `571` | `15.0%` | `262 / 249 / 60` | `dba899c6f3d8c419e2f2581d9050777e4229d18f7f986671de530c1f750074b2` |
| `dev_eval.jsonl` | `569` | `15.0%` | `283 / 220 / 66` | `40493c8bb28a7eac3c74bb438bc004df3535c46a5b33c462470173d9f5ba6ba7` |
| `controls.jsonl` | `328` | — | `128 ai_assisted / 200 mixed` | `bdffa6285dd3bdd923922f6e1c7dffb3bc96e612afdf3c6e21b4c7d5e19a972b` |

### Combined Binary Distributions (`n = 3,805`)
- **By Style:** `academic: 859`, `conversational: 713`, `opinion: 587`, `professional: 380`, `personal: 346`, `informal: 325`, `creative: 296`, `technical: 255`, `other: 44`.
- **By Length Bucket:** `<50w: 421`, `50-99w: 732`, `100-149w: 786` (`1,518` short `50-149w` inputs), `150-299w: 1,156`, `300-799w: 678`, `800+w: 32`.
- **Limitations:** Legacy `phase12b` texts carry prior Phase 07/12B exposure; new AI samples come from two local `3B–4B` `Q4_K_M` generator families (`Qwen3-4B` + `Llama-3.2-3B`).

---

## 3. Controlled Training Configurations (`T0–T4`, [training_configs.json](file:///c:/CG_PROJECT/Lexsift/research/phase13b/training_configs.json))

Base model: `fakespot-ai/roberta-base-ai-text-detection-v1` (`f9cdb14d1f8b105f597d80fa7b56f20c6ea0e9db`, `124,647,170` params, `maxSeqLen=512`, `FP16 AMP`, `seed=20261207`, `RTX 4050 6 GB VRAM <= 4.5 GB`):

| Config | Scope | Trainable Params | LR | Batch / Accum | Max Epochs / Patience | Guardrails |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **T0** | Frozen original model | `0` | — | — | — | Baseline control |
| **T1** | Classification head only | `592,130` | `1e-4` | `16 x 2` | `6 / 2` | Optional label smoothing (`0.0, 0.05`) |
| **T2** | LoRA (`r=8, alpha=16` Q/V) + head | `~887,042` | `8e-5` | `8 x 4` | `6 / 2` | Frozen embeddings/lower layers + early stopping |
| **T3** | Top-1 layer (`layer.11`) + head | `7,679,234` | `1e-5` | `8 x 4` | `5 / 2` | Early stopping on dev AUROC/FPR |
| **T4** | Top-2 layers (`layer.10-11`) + head | `14,767,874` | `5e-6` | `8 x 4` | `4 / 2` | Conditional only if T1–T3 miss targets |

---

## 4. Preregistered Selection Criteria & Future Independent Holdout Plan

- **Phase 13C Candidate Selection (`dev_eval.jsonl` + `cal.jsonl`):** `devHumanFpr <= 0.005`, `devHumanRecog >= 0.85`, `devAiRecall >= 0.80`, `devCoverage >= 0.82`, `devAuroc >= 0.985`, `50-149w` AI recall `>= 0.65`, `Qwen3` dev AI recall `>= 0.70`, and `FP32 -> INT8` AUROC drop `<= 0.005`.
- **Future Untouched Holdout Plan (`Phase 13D`):** Target **`1,200` brand-new independent human samples** + `800` AI + `400` derivative/mixed controls (disjoint from `phase12f_holdout` and `phase13b`), satisfying Wilson `<= 1.0%` FPR upper-bound requirements (`0 FP >= 381`, `3 FP >= 878`, `4 FP >= 1,025`, `5 FP >= 1,166`), using grouped cluster-bootstrap CIs where dependent.

---

## 5. GO / NO-GO Recommendation

**GO for Phase 13C** controlled training experiments (`T0–T4`) on the frozen `3,805`-record `phase13b-train-v1.0.0` corpus.
