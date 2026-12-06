import { useMemo } from 'react';
import { CANDIDATE_MODELS, detectRuntimeCapabilities } from '../inference/runtimeCapabilities';

export function EngineView() {
  const capabilities = useMemo(() => detectRuntimeCapabilities(), []);

  return (
    <section id="engine" className="view subview">
      <span className="kicker">SYSTEM / 04</span>
      <h1>Engine manager.</h1>
      <p className="lead">
        Candidate models will be evaluated before integration. No model files are bundled or
        downloaded.
      </p>
      <div className="models">
        {CANDIDATE_MODELS.map((model) => (
          <article key={model.id}>
            <div>
              <h3>{model.name}</h3>
              <p>{model.description}</p>
            </div>
            <span className="tag">{model.status}</span>
          </article>
        ))}
      </div>
      <p className="disclaimer">
        Runtime capability: <span id="runtime">{capabilities.summary}</span>. Availability alone
        does not guarantee model compatibility.
      </p>
    </section>
  );
}
