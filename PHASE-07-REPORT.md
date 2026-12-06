# LEXSIFT — Phase 07 Report: Detection Accuracy & Reliability Improvements

## Summary

Phase 07 audited systematic detection failures across domains, lengths, and OCR noise; constructed leak-free `phase07_dev_train` (`974`), `phase07_dev_cal` (`387`), and independent `phase07_dev_eval` (`398`) partitions (`0` `group_key` or `5-gram` overlap, `release_holdout.jsonl` untouched); ran incremental Experiments A–F including RTX 4050 fine-tuning; investigated OCR CER/WER root causes; and closed outstanding Phase 06A offset/coverage checks.

## Key Results

1. **Failure Root Causes**: Baseline `test_v2` `5.58%` FPR was concentrated in `mage_test:dialogsum` (`65.22%` FPR), `mage_test:roct` (`45.45%`), and `mage_test:pubmed` (`14.29%`), while recall dropped on `short_<100w` (`60.00%`), `human_edited_ai` (`67.71%`), and `mage_ai` (`64.71%`). Clean human (`0.94%` FPR), `raid:abstracts` (`0.47%` FPR, `98.03%` recall), and `jfleg:esl_writing` (`0.0%` FPR) performed strongly.
2. **Experiments A–F**:
   - Exp F (RTX 4050 fine-tuning) achieved **`0.59%` FPR**, **`81.66%` AI recall**, **`88.19%` coverage**, and **`0.9862` AUROC** in FP32 (`475.79 MB`), but dynamic INT8 quantization (`119.74 MB`) drifted to `1.78%` FPR (`max_prob_diff = 0.5274`). Per Phase 07 rules, the existing validated INT8 model is preserved.
   - Extended `isDialogueOrShortFragment` in [`src/inference/textPreprocessor.ts`](src/inference/textPreprocessor.ts) to catch `#Person1#:` dialogue headers.
3. **OCR Investigation**: `clean_scan.png` `0.2041` CER stemmed from the synthetic `5x7` pixel-art bitmap font in `generate_ocr_fixtures.py`; `20%–32%` OCR noise shifted RoBERTa probabilities by `-0.16` to `-0.18`, justifying the provisional `60%` OCR-confidence abstention guard.
4. **Verification**:
   - `npm run typecheck`, `npm run lint`, `npm run build`, `npm run check:assets` (`30` files `<= 25 MiB`): **PASS**.
   - `npm test`: **PASS** (`9` files, `31/31` tests, including repeated-text + Unicode + multi-page offset tests in [`src/inference/longDocumentAggregator.test.ts`](src/inference/longDocumentAggregator.test.ts)).
   - Pending external-network items: WebKit `offline_cache.spec.ts` (Playwright `>100 MB` `route.fulfill` IPC cap + mixed-content loopback block) and full re-run of `ocr_and_rtf.spec.ts` (throttled `80 KB/s` `tessdata.projectnaptha.com` connection) remain explicitly documented as pending before public release.
