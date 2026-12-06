export function ResultsPanel() {
  return (
    <section className="panel results" aria-labelledby="result-title">
      <div className="panel-title">
        <h3 id="result-title">Detection results</h3>
        <span className="tag">NOT CONNECTED</span>
      </div>

      <div className="empty">
        <div className="result-icon">
          <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 96 96">
            <g fill="none" strokeWidth="4.8" strokeLinejoin="miter" strokeLinecap="square">
              <path stroke="#C9A85C" d="M12 29 48 10 84 29 48 48Z" />
              <path stroke="#FF2E7E" d="M23 43 12 49 48 68 84 49 73 43" />
              <path stroke="#C9A85C" d="M23 63 12 69 48 88 84 69 73 63" />
            </g>
          </svg>
        </div>
        <h3>Awaiting real inference</h3>
        <p id="result-message">
          Your detection report will appear here after a validated model is integrated.
        </p>
      </div>

      <div className="result-stats">
        <div>
          <i className="gold" />
          <span>Human-like</span>
          <b>—</b>
        </div>
        <div>
          <i className="pink" />
          <span>AI-like</span>
          <b>—</b>
        </div>
        <div>
          <i className="gray" />
          <span>Uncertain</span>
          <b>—</b>
        </div>
      </div>

      <div className="report-actions">
        <button type="button" disabled>
          View passages
        </button>
        <button type="button" disabled>
          Export report
        </button>
      </div>

      <p className="small-note">Detection estimates are not proof of authorship.</p>
    </section>
  );
}
