# LEXSIFT — Phase 13E.6A Report: Document-Only Candidate Readiness

**Date:** 2026-12-08  
**Live Production Baseline:** `v1.0.0-beta.5` (`7d63cfcc6bb2826b0b70d48ca24abe86bb8fa6cc`, unchanged)  
**Approved Architecture:** **Option B — Document-Only Detection** (`T2_seed2 ONNX INT8`, no passage localization in release scope)  
**Base Commit:** `12bca26ee58b54ee78bcce0e0ee1db59ccfe7a03` + isolated Phase 13E.6A worker files  
**Status:** **GO for Phase 13E.6B** *(Prospective Document-Only Independent Validation)*

---

## 1. Bounded Calibration Investigation & Final Development Metrics ([cal_and_dialogue_check.json](file:///c:/CG_PROJECT/Lexsift/research/results/phase13e6a/cal_and_dialogue_check.json))

In Phase 13E.5, `t2_doc_only_dialogue_strict995` achieved `89.49%` human recognition because `thrHumanLike` had been lowered (`0.5000` prose / `0.4000` dialogue). Running one bounded `cal.jsonl`-only check (`n=571`: `262` human, `309` AI) across `thrHumanLike` in `{0.5000, 0.5500, 0.6022}` with fixed `thrAiLike = 0.9700` and scripted-dialogue `0.9950`:
- Restoring `T2_seed2`'s `cal.jsonl`-fitted **`thrHumanLike = 0.6022`** kept `cal.jsonl` FPR at `0.0038` (`1/262`) and AI recall at `0.8091` (`250/309`), while resolving the `< 90%` human-recognition blocker on combined dev (`n=1,449`: `923` human, `526` AI):

| Configuration (`n = 1,449` Dev) | `thrHuman` | `thrAi` | `dlgThrAi` | AI Recall (`526`) | Human Recog (`923`) | Explicit FPR (`FP/923`) | Wilson 95% CI | Coverage |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Phase 13E.5 Baseline (`0.50/0.97`) | `0.5000` | `0.9700` | `0.9950` | `0.8441` (`444`) | `0.8971` (`828`) | `0.0022` (`2/923`) | `[0.0006, 0.0079]` | `0.8841` |
| Bounded Step (`0.55/0.97`) | `0.5500` | `0.9700` | `0.9950` | `0.8441` (`444`) | `0.9036` (`834`) | `0.0022` (`2/923`) | `[0.0006, 0.0079]` | `0.8889` |
| **Selected (`0.6022/0.9700`)** | **`0.6022`** | **`0.9700`** | **`0.9950`** | **`0.8441`** (`444`) | **`0.9133`** (`843`) | **`0.0022`** (`2/923`) | **`[0.0006, 0.0079]`** | **`0.8951`** |

---

## 2. Dialogue Safeguard & Bypass Resistance

- **Dialogue Subgroup (`n=112` matching generalized speaker-turn format: `68` human, `44` AI):** Human recognition `0.8382` (`57/68`), Explicit FPR **`0.0000`** (`0/68`, Wilson 95% CI `[0.0000, 0.0535]`), Coverage `0.5446`, AI recall `0.0000` (`0/44`, `4` FN, `40` Uncertain).
- **Limitation:** Raising `thrAiLike` to `0.9950` on scripted dialogues prevents false positives on colloquial turn-based transcripts, at the cost of abstaining on AI-generated scripted dialogues.
- **Bypass Resistance Fixed in TypeScript Worker:** Initial Python regex missed renamed inline labels (`Alice:/Bob:` -> `0/10` detected). Upgraded `hasScriptedDialogueFormat` in [docOnlyExperimentalWorker.ts](file:///c:/CG_PROJECT/Lexsift/src/experimental/docOnlyExperimentalWorker.ts) to detect any `>= 3` capitalized speaker-turn labels with label repetition or `>= 2` distinct speakers (excluding `http:`, `https:`, `note:`, `example:`), verified by unit tests ([docOnlyCandidate.test.ts](file:///c:/CG_PROJECT/Lexsift/src/experimental/docOnlyCandidate.test.ts)) against `Person1:/Person2:`, `Alice:/Bob:`, and `Q:/A:`.

---

## 3. Preserved Paragraph-Localization Research (Out of Scope)

Preserved Phase 13E.5 paragraph-split research (`F1 = 0.9625`, `IoU = 0.9487` on `54` isolated mixed dev controls) as **experimental research only**, NOT promoted into the document-only candidate. Known limitations:
1. Synthetic `\n\n` paragraph-aligned boundaries overestimate real-world mixed-authorship localization.
2. Mixed authorship within a single paragraph (sentence-level edits) cannot be localized without span-level training.
3. Very short paragraphs (`< 32` confident tokens) force `Uncertain` abstentions.
4. Long paragraphs (`> 510` tokens) still require sub-paragraph windowing.
5. PDF/DOCX extraction frequently fragments or merges paragraphs, altering `\n\n` boundaries.

The document-only worker result (`DocOnlyInferenceResult`) exposes **no** `passages` field or passage highlights.

---

## 4. Browser-Ready Candidate Identity & Verification

- **Worker:** [docOnlyExperimentalWorker.ts](file:///c:/CG_PROJECT/Lexsift/src/experimental/docOnlyExperimentalWorker.ts) (`SHA-256: 6f249a668611874654ac5388c61995a43a222d1a62e9132a8d5e1060a0198898`)
- **Engine:** [docOnlyExperimentalEngine.ts](file:///c:/CG_PROJECT/Lexsift/src/experimental/docOnlyExperimentalEngine.ts) (`SHA-256: 420e6b695b0dc0f057b161be2ab579081ebef2664b3ce8cd391f279d18480459`)
- **Model & Tokenizer:** `model_int8.onnx` (`89d65df4c6707ebead24da3f92e994af25b77fcdf3ad2153a192d7d261d0bb6c`), `tokenizer.json` (`ebea7a057f31d0c355148f865d22538337d0209d3abf1b21a0336879bf927308`)
- **Checks Passed:** `npm run typecheck` (`0` errors), `vitest run src/experimental/docOnlyCandidate.test.ts` (`3/3` passed), and cross-browser smoke test ([verify_doc_only_browser.mjs](file:///c:/CG_PROJECT/Lexsift/research/phase13e6a/verify_doc_only_browser.mjs), [doc_only_browser_verification.json](file:///c:/CG_PROJECT/Lexsift/research/results/phase13e6a/doc_only_browser_verification.json)):

| Browser | Cold Load (ms) | Offline Cache Load (ms) | Mean Warm Infer (ms) | Offline Reused | Integrity Reject | No Passages | Errors |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Chromium** | `1993.6` | `942.1` | `708.24` | Yes | Yes | Yes | `0` |
| **Firefox** | `4424.0` | `1088.0` | `674.00` | Yes | Yes | Yes | `0` |
| **WebKit** | `2149.0` | `1395.0` | `834.00` | Yes | Yes | Yes | `0` |

---

## 5. Prospective Validation Protocol ([validation_protocol_13e6b.json](file:///c:/CG_PROJECT/Lexsift/research/phase13e6a/validation_protocol_13e6b.json))

Frozen (`SHA-256: ec5a11543a9f04effebdaed2bac1dfe3a4f0013e88d0e78c92292cae3e8c2150`) for Phase 13E.6B:
- **Mandatory Document Gates:** Eligible AI recall `>= 80%`, Eligible human recognition `>= 90%`, Coverage `>= 85%`, Human FPR upper 95% Wilson CI `<= 1.0%` (`author_id` cluster-bootstrap reported), `0` technical failures, Chromium WASM authoritative runtime, mean warm inference `<= 2,000 ms`.
- **Holdout Plan:** `>= 1,200` human (including `>= 100` scripted dialogues, `>= 100` natural conversational, `>= 250` academic, `>= 200` professional, `>= 100` personal, `>= 350` creative/technical) + `>= 500` AI + `<= 100` AI-assisted diagnostics, strictly disjoint from all 8 prior datasets.
- **Recommendation:** **GO for Phase 13E.6B** prospective independent document-only validation. Stopping for owner review.
