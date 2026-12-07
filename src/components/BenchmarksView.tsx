import {
  CONTROLLED_OCR_BENCHMARK,
  HOLDOUT_BENCHMARK,
} from '../inference/benchmarkMetadata';

export function BenchmarksView() {
  return (
    <section id="benchmarks" className="view subview">
      <span className="kicker">VALIDATION / 03</span>
      <h1>Benchmarks.</h1>
      <p className="lead">
        Independent holdout evaluation on {HOLDOUT_BENCHMARK.datasetName} (n=
        {String(HOLDOUT_BENCHMARK.totalSamples)}: {String(HOLDOUT_BENCHMARK.humanSamples)} Human /{' '}
        {String(HOLDOUT_BENCHMARK.aiSamples)} AI) using the frozen INT8 ONNX pipeline.
      </p>
      <div className="metric-grid">
        <article>
          <span>FALSE POSITIVE RATE</span>
          <strong>{HOLDOUT_BENCHMARK.fpr}</strong>
          <p>
            0/{String(HOLDOUT_BENCHMARK.humanSamples)} humans flagged (95% CI{' '}
            {HOLDOUT_BENCHMARK.fprCi}); precision {HOLDOUT_BENCHMARK.precision}.
          </p>
        </article>
        <article>
          <span>AI RECALL</span>
          <strong>{HOLDOUT_BENCHMARK.overallRecall}</strong>
          <p>
            95% CI {HOLDOUT_BENCHMARK.overallRecallCi} overall; {HOLDOUT_BENCHMARK.longRecall} (CI{' '}
            {HOLDOUT_BENCHMARK.longRecallCi}) on &gt;=300 words (n=
            {String(HOLDOUT_BENCHMARK.longSampleCount)}).
          </p>
        </article>
        <article>
          <span>CALIBRATION &amp; COVERAGE</span>
          <strong>{HOLDOUT_BENCHMARK.auroc} AUROC</strong>
          <p>
            ECE {HOLDOUT_BENCHMARK.ece}; {HOLDOUT_BENCHMARK.overallCoverage} overall coverage (
            {HOLDOUT_BENCHMARK.longCoverage} on &gt;=300 words).
          </p>
        </article>
      </div>
      <p className="disclaimer" style={{ marginTop: '16px' }}>
        <strong>Controlled OCR fixture ({CONTROLLED_OCR_BENCHMARK.fixtureName}):</strong> CER{' '}
        {CONTROLLED_OCR_BENCHMARK.cer}, WER {CONTROLLED_OCR_BENCHMARK.wer}, mean confidence{' '}
        {CONTROLLED_OCR_BENCHMARK.confidence}. {CONTROLLED_OCR_BENCHMARK.note}
      </p>
      <p className="disclaimer">
        <strong>Known limitations:</strong> Recall drops on paraphrased AI (
        {HOLDOUT_BENCHMARK.paraphrasedRecall}) and human-edited AI (
        {HOLDOUT_BENCHMARK.humanEditedRecall}), as well as short texts (&lt;300 words), dialogue, and
        non-English inputs. Detection estimates do not guarantee accuracy or prove authorship.
      </p>
    </section>
  );
}
