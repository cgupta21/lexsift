# Model Card — `fakespot-ai/roberta-base-ai-text-detection-v1`

## Model Details

- **Model ID**: `fakespot-ai/roberta-base-ai-text-detection-v1`
- **Pinned Revision**: `f9cdb14d1f8b105f597d80fa7b56f20c6ea0e9db`
- **Base Architecture**: `FacebookAI/roberta-base` (`RobertaForSequenceClassification`, 124,647,170 parameters)
- **License**: Apache 2.0 (`apache-2.0`)
- **Language**: English (`en`)
- **Label Mapping**: `0` → `Human`, `1` → `AI`
- **Context Window**: 512 tokens (`max_position_embeddings = 514`)
- **Preprocessing**: Strip Markdown/HTML/control whitespace (`clean_text` per upstream `utils.py`).

## Intended Use & Scope

- Local-first probabilistic estimation of whether English prose exhibits statistical patterns associated with AI-generated text vs human-written text.
- **Not** proof of authorship. Cannot be used as the sole basis for academic, employment, or legal decisions.
- Recommended minimum input length: **50 words** (with **150+ words** strongly preferred).

## Training Data & Contamination Caveat

- Upstream documentation references `FakespotAILabs/ApolloDFT`, but exact training document hashes are not published on Hugging Face Hub.
- Consequently, **unseen AI generators do not imply unseen training documents**, and benchmark datasets (RAID, MAGE, HC3) cannot be assumed completely free of training overlap.

## Limitations & Failure Modes (Measured in Phase 03B)

- **Short Text (<50 words)**: Reliability drops sharply in the `25–49` word bucket (`72.83%` accuracy, `0.7646` AUROC, `23.64%` FPR, `32.43%` FNR).
- **Dialogue & Fragmented Prose (`MAGE`)**: Elevated false-positive rates on `dialogsum` (`91.30%` FPR), `roct` (`90.91%` FPR), `tldr`/`xsum` (`60.0%` FPR), and `pubmed`/`cnn` (`~42%` FPR).
- **Human-Edited AI (`ONE-Lab/MixSet`)**: Recall at `0.5` drops from `98.36%` (paraphrased AI) to `81.25%` when AI text is genuinely revised by humans.
- **Truncation**: Texts exceeding 512 tokens (`2.95%` of `test_v2`) are truncated to the first 512 tokens; `token_coverage` is reported explicitly.
