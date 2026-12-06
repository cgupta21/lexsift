# LEXSIFT — Final Model Selection Report (Phase 07B)

## Selected Production Candidate

**Retained**: `cgupta21/lexsift-roberta-onnx-int8` (`fakespot-ai/roberta-base-ai-text-detection-v1`, rev `f9cdb14d1f8b105f597d80fa7b56f20c6ea0e9db`, dynamic INT8 ONNX `119.67 MiB`, Phase 03B Platt `coef=0.5552, intercept=-0.8457`, `thrAiLike=0.9769, thrHumanLike=0.2907`).

## Rationale (Stop Condition Applied)

1. Every compact (`<= 150 MiB`) post-training quantized variant of the fine-tuned Exp F checkpoint failed the `FPR <= 1%` + `AI recall >= 80%` + `ECE` criteria on `phase07_dev_eval`:
   - `B1` (`119.74 MiB`): `1.18%` FPR (`> 1%`).
   - `B2` (`119.74 MiB`): `79.48%` recall (`< 80%`) and `0.0601` ECE.
   - `B3` (`119.75 MiB`): `0.4582` AUROC (static QDQ collapse).
   - `C2` (`272.02 MiB`): `0.59%` FPR / `81.22%` recall, but exceeded the `<= 150 MiB` browser budget by `81%`.
2. The existing validated production candidate (`119.67 MiB`) achieves **`0.0%` FPR** on `phase07_dev_eval` (`n = 388` matched), **`0.0%` FPR** on Phase 06 long-document `test_v2` (`humans_n = 44`), `0.0%` FPR on `non_native_english`, `0.0304` ECE, and verified Chromium/Firefox/WebKit WASM parity.

## Recommended Abstention Safeguards (All Active)

- `< 50` words insufficient-length abstention and `50–149` words reduced-reliability warning (`textPreprocessor.ts`).
- Dialogue/speaker-turn (`#Person1#:` / `Speaker:`) and short-fragment false-positive guard (`isDialogueOrShortFragment`).
- `< 60%` OCR recognition-confidence AI abstention (`InputPanel.tsx`).
- `< 75%` extraction coverage / un-OCR'd scanned page / `< 75%` `120`-window coverage abstention (`longDocumentAggregator.ts`).
- Heterogeneous mixed-passage `Uncertain` classification (`longDocumentAggregator.ts`).
