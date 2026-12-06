export function BenchmarksView() {
  return (
    <section id="benchmarks" className="view subview">
      <span className="kicker">VALIDATION / 03</span>
      <h1>Benchmarks.</h1>
      <p className="lead">No accuracy results have been measured for LEXSIFT yet.</p>
      <div className="metric-grid">
        <article>
          <span>FALSE POSITIVE RATE</span>
          <strong>—</strong>
          <p>Not evaluated</p>
        </article>
        <article>
          <span>AI RECALL</span>
          <strong>—</strong>
          <p>Not evaluated</p>
        </article>
        <article>
          <span>CALIBRATION</span>
          <strong>—</strong>
          <p>Not evaluated</p>
        </article>
      </div>
      <p className="disclaimer">
        Future reports will include test datasets, thresholds, sample counts, limitations and
        model versions.
      </p>
    </section>
  );
}
