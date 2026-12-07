export function MethodView() {
  return (
    <section id="method" className="view subview">
      <span className="kicker">METHODOLOGY / 02</span>
      <h1>How it works.</h1>
      <p className="lead">
        LEXSIFT separates local extraction from on-device neural inference and makes uncertainty
        explicit before issuing any verdict.
      </p>
      <div className="steps">
        <article>
          <span>01</span>
          <h3>Extract</h3>
          <p>
            Read TXT, Markdown, PDF, DOCX, and RTF locally in a Web Worker, with opt-in English OCR
            for images and scanned PDFs (abstained below 60% mean confidence).
          </p>
        </article>
        <article>
          <span>02</span>
          <h3>Segment</h3>
          <p>
            Normalize markup and split text into overlapping 510-token RoBERTa windows (64-token
            overlap, up to 120 windows) without double-counting overlapping tokens.
          </p>
        </article>
        <article>
          <span>03</span>
          <h3>Infer</h3>
          <p>
            Run the SHA-256 verified INT8 ONNX model locally via ONNX Runtime Web (WASM) with
            explicit user consent and offline Cache Storage reuse.
          </p>
        </article>
        <article>
          <span>04</span>
          <h3>Report</h3>
          <p>
            Apply Platt calibration (0.2907 / 0.9769 thresholds), surface passage-level evidence, and
            export PDF, JSON, CSV, or TXT reports locally.
          </p>
        </article>
      </div>
      <p className="disclaimer">
        AI detection is probabilistic and cannot achieve 100% accuracy. Results estimate linguistic
        patterns only and cannot establish authorship or serve as sole proof in consequential
        decisions.
      </p>
    </section>
  );
}
