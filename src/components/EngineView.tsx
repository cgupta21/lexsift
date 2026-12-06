import { useMemo, useState } from 'react';
import type { BrowserInferenceController } from '../hooks/useBrowserInference';
import type { OcrManagerController } from '../hooks/useOcrManager';
import { PRIMARY_MODEL_ID, PRIMARY_MODEL_REVISION, PRIMARY_MODEL_SPEC } from '../inference/modelManifest';
import { CANDIDATE_MODELS, detectRuntimeCapabilities } from '../inference/runtimeCapabilities';
import type { BrowserExecutionProvider } from '../types/inference';

interface EngineViewProps {
  inference?: BrowserInferenceController;
  ocr?: OcrManagerController;
}

function formatMb(bytes: number): string {
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function EngineView({ inference, ocr }: EngineViewProps) {
  const capabilities = useMemo(() => detectRuntimeCapabilities(), []);
  const [selectedProvider, setSelectedProvider] = useState<BrowserExecutionProvider>('wasm');

  const isExperimental = Boolean(inference?.enabled);
  const isInstalled = Boolean(inference?.cacheStatus?.installed);

  const robertaStatus = !isExperimental
    ? 'NOT INSTALLED'
    : inference?.modelState === 'ready'
      ? `READY (${inference.loadInfo?.activeProvider.toUpperCase() ?? 'WASM'})`
      : inference?.modelState === 'loading'
        ? 'LOADING'
        : inference?.modelState === 'error'
          ? 'ERROR'
          : isInstalled
            ? 'INSTALLED (CACHED) — NOT LOADED'
            : 'NOT INSTALLED';

  const progressPct =
    inference?.downloadProgress?.ratio !== null && inference?.downloadProgress?.ratio !== undefined
      ? Math.round(inference.downloadProgress.ratio * 100)
      : null;

  const offlineLabel = !inference?.cacheStatus?.storageAvailable
    ? 'Browser cache unavailable (in-memory only)'
    : isInstalled
      ? inference.isOnline
        ? 'Ready for offline inference'
        : 'Offline mode — cached model available'
      : inference.isOnline
        ? 'Download required for offline use'
        : 'Offline — model not installed';

  return (
    <section id="engine" className="view subview">
      <span className="kicker">SYSTEM / 04</span>
      <h1>Engine manager.</h1>
      <p className="lead">
        {isExperimental
          ? 'Experimental local browser inference mode. Explicit consent is required before downloading the 119.67 MB INT8 ONNX model.'
          : 'Candidate models will be evaluated before integration. No model files are bundled or downloaded.'}
      </p>
      <div className="models">
        {CANDIDATE_MODELS.filter((model) => model.id !== 'modernbert').map((model) => {
          const status =
            model.id === 'roberta'
              ? robertaStatus
              : model.id === 'calibration' && isExperimental
                ? 'PLATT (LOCAL)'
                : model.status;
          return (
            <article key={model.id}>
              <div>
                <h3>{model.name}</h3>
                <p>{model.description}</p>
              </div>
              <span className="tag">{status}</span>
            </article>
          );
        })}
      </div>

      {isExperimental && inference && (
        <div className="panel" style={{ marginBottom: '20px' }}>
          <div className="panel-title">
            <h3>Experimental RoBERTa INT8 Loader</h3>
            <span className="tag">
              {PRIMARY_MODEL_ID} · {PRIMARY_MODEL_REVISION.slice(0, 8)}
            </span>
          </div>
          <p className="small-note" style={{ marginTop: 0, marginBottom: '8px' }}>
            Artifact: {PRIMARY_MODEL_SPEC.artifactName} (
            {formatMb(PRIMARY_MODEL_SPEC.expectedBytes)}, Apache-2.0, SHA-256 verified)
          </p>
          <p id="experimental-disclosure" className="small-note" style={{ marginTop: 0, marginBottom: '8px', color: 'var(--gold)' }}>
            Experimental opt-in only. Recommended: 300+ English words. Holdout benchmarks: 0.0% FPR,
            59.76% overall AI recall (85.71% on &gt;=300 words), 64.43% coverage (83.02% on &gt;=300 words).
            Results estimate linguistic patterns and are not proof of authorship.
          </p>
          <p id="cache-storage-info" className="small-note" style={{ marginTop: 0, marginBottom: '12px' }}>
            Storage: {isInstalled ? `${formatMb(inference.cacheStatus?.cachedBytes ?? 0)} cached` : '0.00 MB cached'}
            {inference.cacheStatus?.quotaBytes
              ? ` · Quota ${formatMb(inference.cacheStatus.usageBytes ?? 0)} / ${formatMb(inference.cacheStatus.quotaBytes)}`
              : ''}
            {' · '}
            <span id="offline-status">{offlineLabel}</span>
          </p>

          <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap', alignItems: 'center' }}>
            <label htmlFor="provider-select" className="small-note" style={{ marginTop: 0 }}>
              Backend:
            </label>
            <select
              id="provider-select"
              value={selectedProvider}
              disabled={inference.modelState === 'loading'}
              onChange={(event) => {
                setSelectedProvider(event.target.value as BrowserExecutionProvider);
              }}
              style={{
                background: 'var(--bg)',
                color: 'var(--text)',
                border: '1px solid var(--line)',
                borderRadius: '4px',
                padding: '6px 10px',
                fontSize: '12px',
              }}
            >
              <option value="wasm">WASM (recommended baseline)</option>
              <option value="webgpu">WebGPU (with WASM fallback)</option>
            </select>

            {inference.modelState !== 'ready' && inference.modelState !== 'loading' && (
              <button
                id={inference.modelState === 'error' ? 'retry-load-btn' : 'load-model-btn'}
                type="button"
                className="primary"
                style={{ width: 'auto' }}
                onClick={() => {
                  void inference.loadModel(selectedProvider);
                }}
              >
                {inference.modelState === 'error'
                  ? 'Retry model load'
                  : isInstalled
                    ? 'Initialize cached INT8 model'
                    : 'Download & install INT8 model (119.67 MB)'}
              </button>
            )}

            {inference.modelState === 'loading' && (
              <button
                id="cancel-load-btn"
                type="button"
                className="text-btn"
                onClick={inference.cancelLoad}
              >
                Cancel download
              </button>
            )}

            {inference.modelState === 'ready' && (
              <button
                id="unload-model-btn"
                type="button"
                className="text-btn"
                onClick={() => {
                  void inference.unloadModel();
                }}
              >
                Unload session
              </button>
            )}

            {isInstalled && inference.modelState !== 'loading' && (
              <button
                id="remove-model-btn"
                type="button"
                className="text-btn"
                onClick={() => {
                  void inference.removeModel();
                }}
              >
                Remove cached model
              </button>
            )}
          </div>

          {inference.modelState === 'loading' && (
            <p id="load-progress" className="small-note" aria-live="polite">
              {progressPct !== null
                ? `Loading ${inference.downloadProgress?.file ?? 'model'}: ${String(progressPct)}% (${formatMb(
                    inference.downloadProgress?.loadedBytes ?? 0,
                  )})`
                : 'Initializing tokenizer and ONNX runtime…'}
            </p>
          )}

          {inference.modelState === 'ready' && inference.loadInfo && (
            <p id="load-ready-info" className="small-note" aria-live="polite">
              Loaded on {inference.loadInfo.activeProvider.toUpperCase()} in{' '}
              {String(inference.loadInfo.initTimeMs)} ms (SHA-256 verified,{' '}
              {inference.loadInfo.fromCache ? 'from local cache' : 'fresh download'}
              {inference.loadInfo.recoveredFromCorruptCache ? ', recovered corrupt cache' : ''}).
              {inference.loadInfo.fallbackReason
                ? ` WebGPU note: ${inference.loadInfo.fallbackReason}`
                : ''}
            </p>
          )}

          {inference.errorMessage && (
            <p id="load-error" className="small-note" style={{ color: 'var(--pink)' }} role="alert">
              {inference.errorMessage}
            </p>
          )}
        </div>
      )}

      {ocr && (
        <div className="panel" style={{ marginBottom: '20px' }}>
          <div className="panel-title">
            <h3>Local OCR Engine (Tesseract.js English)</h3>
            <span className="tag" id="ocr-status">
              {ocr.installState === 'installed'
                ? 'INSTALLED'
                : ocr.installState === 'installing'
                  ? 'INSTALLING'
                  : ocr.installState === 'error'
                    ? 'ERROR'
                    : 'NOT INSTALLED'}
            </span>
          </div>
          <p className="small-note" style={{ marginTop: 0, marginBottom: '12px' }}>
            English recognition data (`eng.traineddata.gz`, 10.42 MiB) stored separately from AI
            models (`lexsift-ocr-cache-v1`).
            {ocr.status?.installed ? ` Cached: ${formatMb(ocr.status.cachedBytes)}.` : ''}
          </p>

          <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap', alignItems: 'center' }}>
            {ocr.installState !== 'installed' && ocr.installState !== 'installing' && (
              <button
                id="install-ocr-btn"
                type="button"
                className="primary"
                style={{ width: 'auto' }}
                onClick={() => {
                  void ocr.installOcr();
                }}
              >
                Download &amp; install English OCR (10.42 MiB)
              </button>
            )}
            {ocr.installState === 'installing' && (
              <button
                id="cancel-ocr-btn"
                type="button"
                className="text-btn"
                onClick={ocr.cancelInstall}
              >
                Cancel OCR download
              </button>
            )}
            {ocr.installState === 'installed' && (
              <button
                id="remove-ocr-btn"
                type="button"
                className="text-btn"
                onClick={() => {
                  void ocr.removeOcr();
                }}
              >
                Remove OCR data
              </button>
            )}
          </div>

          {ocr.installState === 'installing' && (
            <p id="ocr-progress" className="small-note" aria-live="polite">
              {ocr.progress
                ? `Downloading English OCR: ${String(Math.round(ocr.progress.ratio * 100))}%`
                : 'Starting OCR download…'}
            </p>
          )}
          {ocr.errorMessage && (
            <p id="ocr-error" className="small-note" style={{ color: 'var(--pink)' }} role="alert">
              {ocr.errorMessage}
            </p>
          )}
        </div>
      )}

      <p className="disclaimer">
        Runtime capability: <span id="runtime">{capabilities.summary}</span>. Availability alone
        does not guarantee model compatibility.
      </p>
    </section>
  );
}
