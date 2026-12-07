export const HOLDOUT_BENCHMARK = {
  datasetName: 'release_holdout.jsonl',
  totalSamples: 447,
  humanSamples: 201,
  aiSamples: 246,
  fpr: '0.0%',
  fprCi: '[0.0%, 1.88%]',
  precision: '100.0%',
  overallRecall: '59.76%',
  overallRecallCi: '[53.52%, 65.69%]',
  longRecall: '85.71%',
  longRecallCi: '[70.62%, 93.74%]',
  longSampleCount: 53,
  overallCoverage: '64.43%',
  longCoverage: '83.02%',
  auroc: '0.9698',
  ece: '0.0257',
  paraphrasedRecall: '40.00%',
  humanEditedRecall: '31.25%',
} as const;

export const CONTROLLED_OCR_BENCHMARK = {
  fixtureName: 'realistic_clean_scan.png',
  cer: '0.0',
  wer: '0.0',
  confidence: '95%',
  abstainThreshold: '60%',
  note: 'Controlled clean-font fixture only; real-world degraded, skewed, or handwritten scans have higher error rates and trigger automatic abstention below 60% mean confidence.',
} as const;

export const EXPERIMENTAL_DISCLOSURE_SUMMARY =
  `Experimental opt-in only. Recommended: 300+ English words. Holdout benchmarks (n=${String(HOLDOUT_BENCHMARK.totalSamples)}): ${HOLDOUT_BENCHMARK.fpr} FPR ${HOLDOUT_BENCHMARK.fprCi}, ${HOLDOUT_BENCHMARK.overallRecall} overall AI recall (${HOLDOUT_BENCHMARK.longRecall} on >=300 words), ${HOLDOUT_BENCHMARK.overallCoverage} coverage (${HOLDOUT_BENCHMARK.longCoverage} on >=300 words), ${HOLDOUT_BENCHMARK.auroc} AUROC. Results estimate linguistic patterns and are not proof of authorship.`;
