# LEXSIFT — Detection Failure Analysis (Phase 07)

## 1. Baseline Overview (`test_v2_predictions.jsonl`, `n = 1,289`)

Using the validated Phase 03B INT8 RoBERTa model (`fakespot-ai/roberta-base-ai-text-detection-v1`, Platt `coef=0.5552, intercept=-0.8457`, `thrAiLike=0.9769, thrHumanLike=0.2907`):

- **Overall**: FPR **`5.58%`** (95% CI `[3.96%, 7.81%]`), AI Recall **`85.54%`** (`[82.81%, 87.90%]`), Human Specificity **`80.58%`**, Coverage **`88.36%`**.
- **By Length Bucket**:
  - `long_>=300w` (`n=186`): FPR `4.26%`, AI Recall `93.53%`, Coverage `90.86%`.
  - `medium_100_299w` (`n=801`): FPR `6.21%`, AI Recall `89.35%`, Coverage `90.64%`.
  - `short_<100w` (`n=302`): FPR `4.81%`, AI Recall drops to **`60.00%`** (`[50.86%, 68.49%]`), `14.78%` AI misclassified as Human, Coverage `80.79%` (in `25-49w`, AUROC drops to `0.7646`).

## 2. Systematic Weaknesses by Domain & Content Type

| Slice / Domain | `n` | FPR (`<=1%` target) | AI Recall | Human Specificity | Root Cause |
| --- | --- | --- | --- | --- | --- |
| `human` (clean) | `319` | `0.94%` | — | `93.10%` | Well-calibrated on essays/web/abstracts |
| `raid:abstracts` | `468` | `0.47%` | `98.03%` | `94.86%` | Strong academic abstract performance |
| `jfleg:esl_writing` (Non-native) | `96` | **`0.0%`** | — | `88.54%` | No ESL false-positive penalty observed |
| `mage_test:dialogsum` (Dialogue) | `27` | **`65.22%`** | `75.00%` | **`8.70%`** | `#Person1#:` turn-taking structure out-of-distribution |
| `mage_test:roct` | `11` | **`45.45%`** | — | `0.0%` | Short story/prompt completions trigger false positives |
| `mage_test:pubmed` | `35` | **`14.29%`** | `71.43%` | `42.86%` | Dense biomedical phrasing overlaps with formal LLM style |
| `human_edited_ai` (`mixset`) | `96` | — | **`67.71%`** | — | Human post-editing dilutes AI token patterns (`13.54%` FN as Human) |
| `mixset:email_content` | `17` | — | **`23.53%`** | — | Short human-edited AI emails (`47.06%` FN as Human) |
| `paraphrased_ai` (`raid`) | `122` | — | `86.89%` | — | Paraphrasing reduces certainty (`12.30%` Uncertain) |
| `mage_ai` | `153` | — | **`64.71%`** | — | Diverse/older continuation models (`OPT`, `T0`, `Flan-T5`) |

## 3. OCR CER/WER Investigation & Downstream Impact

- **Why `clean_scan.png` had CER `0.2041` / WER `0.5714`**: `research/generate_ocr_fixtures.py` renders text using a blocky `5x7` pixel-art bitmap font (`FONT_5X7` at `scale=5`) rather than an anti-aliased typographic font, causing Tesseract 4/5 LSTM character confusions (`A`/`R`, `T`/`I`, `N`/`M`).
- **Low-Contrast Degraded Scan (`low_contrast_scan.png`)**: `46%` OCR mean confidence (`< 60%`), CER `0.3158`–`0.3421`, WER `1.2` across Chromium, Firefox, and WebKit.
- **Downstream RoBERTa Shift**: Injecting `20%` CER / `46%`-confidence OCR noise into clean human text shifted calibrated RoBERTa AI probability from `0.2442` -> `0.0669` / `0.0816` (irregular subwords mimic noisy human typos, risking false negatives on OCR-corrupted AI documents). Keeping the provisional `60%` OCR-confidence abstention guard (`lowQualityAbstain`) prevents confident verdicts on materially degraded OCR text.
