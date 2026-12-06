export function MethodView() {
  return (
    <section id="method" className="view subview">
      <span className="kicker">METHODOLOGY / 02</span>
      <h1>How it works.</h1>
      <p className="lead">
        The planned pipeline separates extraction from detection and makes uncertainty visible.
      </p>
      <div className="steps">
        <article>
          <span>01</span>
          <h3>Extract</h3>
          <p>Read text locally. PDF, Word and OCR are planned integrations.</p>
        </article>
        <article>
          <span>02</span>
          <h3>Segment</h3>
          <p>Preserve document structure and form token-aware windows.</p>
        </article>
        <article>
          <span>03</span>
          <h3>Infer</h3>
          <p>Run independently evaluated neural classifiers on-device.</p>
        </article>
        <article>
          <span>04</span>
          <h3>Report</h3>
          <p>Calibrate results, indicate uncertainty and show passage-level evidence.</p>
        </article>
      </div>
      <p className="disclaimer">
        AI detection is probabilistic. Results cannot establish authorship or be the sole basis
        for consequential decisions.
      </p>
    </section>
  );
}
