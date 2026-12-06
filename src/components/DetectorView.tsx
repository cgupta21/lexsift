import type { DocumentInputState } from '../hooks/useDocumentInput';
import { InputPanel } from './InputPanel';
import { LexicalEngineCanvas } from './LexicalEngineCanvas';
import { ResultsPanel } from './ResultsPanel';

interface DetectorViewProps {
  input: DocumentInputState;
}

export function DetectorView({ input }: DetectorViewProps) {
  return (
    <section id="detector" className="view">
      <div className="hero">
        <div className="eyebrow">
          <span /> LOCAL-FIRST DOCUMENT INTELLIGENCE
        </div>
        <h1>
          Look beyond
          <br className="mobile-break" /> the <em>words.</em>
        </h1>
        <p>Inspect written content with a private, precision-built analysis workspace.</p>
      </div>

      <LexicalEngineCanvas />

      <div className="sectionhead">
        <div>
          <span className="kicker">WORKSPACE / 01</span>
          <h2>Content analysis</h2>
        </div>
        <span className="status">
          <span className="dot" /> Frontend preview
        </span>
      </div>

      <div className="workspace">
        <InputPanel input={input} />
        <ResultsPanel />
      </div>

      <div className="features">
        <div>
          <span>01 / PRIVACY</span>
          <strong>On-device by design</strong>
          <p>Text stays in this browser session.</p>
        </div>
        <div>
          <span>02 / TRANSPARENCY</span>
          <strong>No invented scores</strong>
          <p>Results require a real detection model.</p>
        </div>
        <div>
          <span>03 / ACCESS</span>
          <strong>No account required</strong>
          <p>No paid API or server inference planned.</p>
        </div>
      </div>
    </section>
  );
}
