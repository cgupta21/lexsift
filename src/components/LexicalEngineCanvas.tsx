import { useLexicalEngineCanvas } from '../hooks/useLexicalEngineCanvas';

export function LexicalEngineCanvas() {
  const { canvasRef, paused, togglePaused } = useLexicalEngineCanvas();

  return (
    <div className="machine">
      <div className="machine-meta">
        <span>01 / THE LEXICAL ENGINE</span>
        <button id="motion" type="button" aria-pressed={paused} onClick={togglePaused}>
          {paused ? 'Resume motion' : 'Pause motion'}
        </button>
      </div>
      <canvas id="engine-canvas" ref={canvasRef} aria-hidden="true" />
      <div className="machine-bottom">
        <span>INPUT</span>
        <span>EXTRACTION · TOKENIZATION · INFERENCE</span>
        <span>OUTPUT</span>
      </div>
    </div>
  );
}
