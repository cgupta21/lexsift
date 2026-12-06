# LEXSIFT — Long-Document Analysis Architecture (Phase 06)

## 1. Token-Aware Segmentation (`src/inference/longDocumentAggregator.ts` & `src/workers/inferenceWorker.ts`)

- **Exact Tokenizer-Based Segmentation**: Replaced the temporary `380`-word guard in `InputPanel.tsx` with exact `RobertaTokenizer` segmentation inside `inferenceWorker.ts` (`add_special_tokens: false`, wrapped per window with `<s>` and `</s>`).
- **Window & Overlap Configuration**:
  - `WINDOW_CONTENT_TOKENS = 510` (fitting within `PRIMARY_MODEL_MAX_TOKENS = 512` including `<s>` and `</s>`).
  - `WINDOW_OVERLAP_TOKENS = 64` (selected from empirical evaluation on `calibration_v2.jsonl` vs `0`, `128`, and `384`-token windows).
  - **Sentence-Boundary Preference**: Within the final `96` tokens of a window (`BOUNDARY_LOOKBACK_TOKENS = 96`), `inferenceWorker.ts` prefers sentence-ending token positions (`[.!?]\s*$`) to reduce mid-sentence splits while guaranteeing zero skipped tokens.
  - **Document & Memory Bounds**: Capped at `MAX_DOCUMENT_WINDOWS = 120` (~`53,500` tokens). Each ONNX `input_ids`, `attention_mask`, and `logits` tensor is explicitly `.dispose()`d after each window.
- **Short Final Window Safeguard**: In multi-window documents, any trailing window with `< 64` content tokens (`MIN_CONFIDENT_WINDOW_TOKENS = 64`) is marked `shortWindow = true`, forced to `classification: 'Uncertain'`, and downweighted (`0.25x`) so a short fragment cannot issue an unsupported confident classification.

## 2. Multi-Window Execution, Progress & Cancellation

- **Sequential Session Reuse**: `inferenceWorker.ts` reuses the loaded INT8 ONNX `InferenceSession` across all windows, emitting `infer_progress` (`processedWindows`, `totalWindows`, `totalTokens`, `ratio`, `message`) after each window.
- **Cancellation, Timeouts & Stale-Result Prevention**:
  - `BrowserInferenceEngine.analyse()` enforces a `120,000 ms` timeout and forwards `AbortSignal` cancellations (`{ type: 'cancel', requestId }`) checked before and after every window in the worker.
  - `useBrowserInference.ts` uses a monotonic `activeRunIdRef` and clears stale reports whenever input text or uploaded file selection changes (`InputPanel.tsx`).
- **UI & Lexical Engine Synchronization**: `DetectorView.tsx` drives `LexicalEngineCanvas` (`activity="inferring"`) during multi-window inference, while `InputPanel.tsx` displays per-window progress and `ResultsPanel.tsx` displays `windowCount`, deduplicated `analyzedTokens / totalTokens`, coverage percentage, and uncertain region counts.

## 3. Extraction Quality Propagation & Passage Preparation

- `InputPanel.tsx` passes `ExtractionQualityContext` (`extractionCoverage`, `warnings`, `unsupportedContent`, `ocrMeanConfidence`, `lowQualityAbstain`, `paragraphs`, `pages`) into `analyseText()`.
- `aggregateDocumentWindows()` withholds confident whole-document classifications (`classification = 'Uncertain'`) whenever `lowQualityAbstain` is true, `extractionCoverage < 0.75`, or `scanned-pages-require-ocr` is present.
- Every window produces a `PassageEvidence` record with `windowIndex`, `tokenStart`, `tokenEnd`, `uniqueTokenWeight`, `startOffset`, `endOffset`, `text`, `aiProbability`, `classification`, `uncertain`, `shortWindow`, and optional `pageNumber` / `paragraphIds` for Phase 08 highlighting.
