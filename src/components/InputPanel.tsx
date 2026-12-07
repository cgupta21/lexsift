import { useRef, useState } from 'react';
import {
  ACCEPTED_FILE_EXTENSIONS,
  MAX_CHARACTERS,
  PREVIEW_CHARACTERS,
} from '../extraction/textExtractor';
import type { BrowserInferenceController } from '../hooks/useBrowserInference';
import type { DocumentInputState } from '../hooks/useDocumentInput';
import type { OcrManagerController } from '../hooks/useOcrManager';
import { SAMPLE_DEMO_TEXT } from '../inference/sampleDemoText';
import type { InputMode } from '../types/workspace';

function formatEta(seconds: number | null | undefined): string {
  if (seconds === null || seconds === undefined || !Number.isFinite(seconds)) {
    return 'Estimating time remaining…';
  }
  if (seconds <= 1) {
    return '~1s remaining';
  }
  if (seconds < 60) {
    return `~${String(seconds)}s remaining`;
  }
  const mins = Math.floor(seconds / 60);
  const rem = seconds % 60;
  return `~${String(mins)}m ${String(rem)}s remaining`;
}

interface InputPanelProps {
  input: DocumentInputState;
  inference?: BrowserInferenceController;
  ocr?: OcrManagerController;
}

export function InputPanel({ input, inference, ocr }: InputPanelProps) {
  const {
    mode,
    setMode,
    textValue,
    setTextValue,
    extraction,
    extractionProgress,
    formattedMetrics,
    inputRevision,
    handleFileSelect,
    cancelExtraction,
    clear,
  } = input;

  const [isDragging, setIsDragging] = useState(false);
  const [confirmSampleOverwrite, setConfirmSampleOverwrite] = useState(false);
  const textTabRef = useRef<HTMLButtonElement | null>(null);
  const fileTabRef = useRef<HTMLButtonElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const switchTab = (nextMode: InputMode, focusTab = false) => {
    setMode(nextMode);
    if (focusTab) {
      if (nextMode === 'text') {
        textTabRef.current?.focus();
      } else {
        fileTabRef.current?.focus();
      }
    }
  };

  const handleTabKeyDown = (current: InputMode, event: React.KeyboardEvent<HTMLButtonElement>) => {
    if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) {
      return;
    }
    event.preventDefault();
    const nextMode: InputMode =
      event.key === 'Home'
        ? 'text'
        : event.key === 'End'
          ? 'file'
          : current === 'text'
            ? 'file'
            : 'text';
    switchTab(nextMode, true);
  };

  const handleClear = () => {
    if (mode === 'file' && fileInputRef.current) {
      fileInputRef.current.value = '';
    }
    clear();
    inference?.clearReport();
  };

  const handleDrop = (event: React.DragEvent<HTMLLabelElement>) => {
    event.preventDefault();
    setIsDragging(false);
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
    inference?.clearReport();
    const droppedFile = event.dataTransfer.files[0];
    void handleFileSelect(droppedFile);
  };

  const previewText = extraction?.previewText ?? '';
  const hasPreview = extraction?.status === 'ready' && previewText.length > 0;
  const isExtracting = extraction?.status === 'reading';
  const activeText = mode === 'text' ? textValue : (extraction?.text ?? '');
  const lowOcrQuality = mode === 'file' && Boolean(extraction?.ocrQuality?.lowQualityAbstain);

  const isExperimental = Boolean(inference?.enabled);
  const isModelReady = isExperimental && inference?.modelState === 'ready';
  const isModelLoading = isExperimental && inference?.modelState === 'loading';
  const isModelInstalled = Boolean(inference?.cacheStatus?.installed);
  const isRunning = isExperimental && inference?.inferenceState === 'running';
  const hasInputText = activeText.trim().length > 0 && !lowOcrQuality;
  const canAnalyse =
    hasInputText && !isModelLoading && (isModelReady || isModelInstalled);

  const aiProgressPct =
    inference?.downloadProgress?.ratio !== null && inference?.downloadProgress?.ratio !== undefined
      ? Math.round(inference.downloadProgress.ratio * 100)
      : null;
  const aiLoadedMb = inference?.downloadProgress
    ? (inference.downloadProgress.loadedBytes / (1024 * 1024)).toFixed(1)
    : null;
  const aiTotalMb = inference?.downloadProgress?.totalBytes
    ? (inference.downloadProgress.totalBytes / (1024 * 1024)).toFixed(1)
    : null;
  const aiSpeedMbPerSec =
    inference?.downloadProgress?.bytesPerSecond && inference.downloadProgress.bytesPerSecond > 0
      ? (inference.downloadProgress.bytesPerSecond / (1024 * 1024)).toFixed(2)
      : null;
  const aiEtaText = formatEta(inference?.downloadProgress?.estimatedRemainingSeconds);

  const latestInputRef = useRef({
    activeText,
    mode,
    extraction,
    inputRevision,
    lowOcrQuality,
  });
  latestInputRef.current = {
    activeText,
    mode,
    extraction,
    inputRevision,
    lowOcrQuality,
  };

  const runAnalysisNow = () => {
    if (!inference) {
      return;
    }
    const snap = latestInputRef.current;
    if (snap.activeText.trim().length === 0 || snap.lowOcrQuality) {
      return;
    }
    const extractionContext =
      snap.mode === 'file' && snap.extraction
        ? {
            extractionCoverage: snap.extraction.extractionCoverage ?? null,
            warnings: snap.extraction.warnings ?? [],
            unsupportedContent: snap.extraction.unsupportedContent ?? [],
            ocrMeanConfidence: snap.extraction.ocrQuality?.meanConfidence ?? null,
            lowQualityAbstain: Boolean(snap.extraction.ocrQuality?.lowQualityAbstain),
            ...(snap.extraction.paragraphs ? { paragraphs: snap.extraction.paragraphs } : {}),
            ...(snap.extraction.pages ? { pages: snap.extraction.pages } : {}),
          }
        : undefined;
    void inference.analyseText(
      snap.activeText,
      snap.mode === 'text' ? 'paste' : 'file',
      snap.extraction?.fileName,
      extractionContext,
    );
  };

  const ocrInstalled = Boolean(ocr?.status?.installed);
  const ocrInstalling = ocr?.installState === 'installing';
  const ocrProgressPct =
    ocr?.progress ? Math.round(ocr.progress.ratio * 100) : null;
  const needsOcrHint =
    mode === 'file' &&
    !ocrInstalled &&
    (extraction?.warnings?.some((w) => w.toLowerCase().includes('ocr')) ||
      extraction?.unsupportedContent?.includes('ocr-consent-required') ||
      extraction?.unsupportedContent?.includes('scanned-pages-require-ocr') ||
      ['png', 'jpg', 'jpeg', 'webp'].includes(extraction?.extension ?? '') ||
      extraction?.status === 'empty');

  const noticeText = lowOcrQuality
    ? (extraction?.ocrQuality?.abstainReason ??
      'OCR recognition quality is insufficient for reliable AI classification.')
    : !isExperimental
      ? 'Detection engine not connected. No analysis scores will be generated.'
      : isModelLoading
        ? `Initializing local AI engine${aiProgressPct !== null ? ` (${String(aiProgressPct)}%)` : '…'}`
        : !isModelReady
          ? isModelInstalled
            ? 'Cached INT8 model available. Initialize below to analyse content locally.'
            : 'Explicit consent required before downloading the 119.67 MB INT8 model.'
          : isRunning
            ? (inference.analysisProgress?.message ?? 'Running local multi-window inference inside Web Worker…')
            : 'Experimental INT8 RoBERTa engine ready (local browser execution only).';

  return (
    <section className="panel input-panel" aria-labelledby="input-title">
      <div className="panel-title">
        <h3 id="input-title">Input</h3>
        <div style={{ display: 'flex', gap: '10px', alignItems: 'center' }}>
          <button
            id="try-sample-btn"
            type="button"
            className="text-btn"
            onClick={() => {
              if (mode === 'text' && textValue.trim().length > 0) {
                setConfirmSampleOverwrite(true);
                return;
              }
              setMode('text');
              setConfirmSampleOverwrite(false);
              inference?.clearReport();
              setTextValue(SAMPLE_DEMO_TEXT);
            }}
          >
            Try sample text
          </button>
          <button id="clear" type="button" className="text-btn" onClick={handleClear}>
            Clear
          </button>
        </div>
      </div>

      {confirmSampleOverwrite && (
        <div
          id="sample-overwrite-confirm"
          role="alert"
          style={{
            marginBottom: '10px',
            padding: '8px 10px',
            border: '1px solid var(--gold)',
            borderRadius: '4px',
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'center',
            gap: '8px',
            flexWrap: 'wrap',
          }}
        >
          <span className="small-note" style={{ marginTop: 0 }}>
            Replace existing text with demonstration sample (320+ words, not benchmark evidence)?
          </span>
          <div style={{ display: 'flex', gap: '8px' }}>
            <button
              id="confirm-sample-btn"
              type="button"
              className="text-btn"
              style={{ color: 'var(--gold)' }}
              onClick={() => {
                setMode('text');
                setConfirmSampleOverwrite(false);
                inference?.clearReport();
                setTextValue(SAMPLE_DEMO_TEXT);
              }}
            >
              Replace
            </button>
            <button
              id="cancel-sample-btn"
              type="button"
              className="text-btn"
              onClick={() => {
                setConfirmSampleOverwrite(false);
              }}
            >
              Keep mine
            </button>
          </div>
        </div>
      )}

      <div className="tabs" role="tablist" aria-label="Input method">
        <button
          id="text-tab"
          ref={textTabRef}
          type="button"
          role="tab"
          aria-selected={mode === 'text'}
          aria-controls="text-pane"
          tabIndex={mode === 'text' ? 0 : -1}
          onClick={() => {
            switchTab('text');
          }}
          onKeyDown={(event) => {
            handleTabKeyDown('text', event);
          }}
        >
          Paste text
        </button>
        <button
          id="file-tab"
          ref={fileTabRef}
          type="button"
          role="tab"
          aria-selected={mode === 'file'}
          aria-controls="file-pane"
          tabIndex={mode === 'file' ? 0 : -1}
          onClick={() => {
            switchTab('file');
          }}
          onKeyDown={(event) => {
            handleTabKeyDown('file', event);
          }}
        >
          Upload document
        </button>
      </div>

      <div id="text-pane" role="tabpanel" aria-labelledby="text-tab" hidden={mode !== 'text'}>
        <label className="sr" htmlFor="content">
          Text to inspect
        </label>
        <textarea
          id="content"
          placeholder="Paste or type your content here…"
          spellCheck={false}
          maxLength={MAX_CHARACTERS}
          value={textValue}
          onChange={(event) => {
            inference?.clearReport();
            setTextValue(event.target.value);
          }}
        />
      </div>

      <div id="file-pane" role="tabpanel" aria-labelledby="file-tab" hidden={mode !== 'file'}>
        <label
          id="dropzone"
          className={isDragging ? 'dropzone drag' : 'dropzone'}
          htmlFor="file"
          onDragEnter={(event) => {
            event.preventDefault();
            setIsDragging(true);
          }}
          onDragOver={(event) => {
            event.preventDefault();
            setIsDragging(true);
          }}
          onDragLeave={() => {
            setIsDragging(false);
          }}
          onDrop={handleDrop}
        >
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5">
            <path d="M12 16V3m-5 5 5-5 5 5M4 15v6h16v-6" />
          </svg>
          <strong>Drop a document or browse</strong>
          <span>TXT, Markdown, PDF, DOCX, RTF &amp; PNG/JPG/WebP ready</span>
        </label>
        <input
          ref={fileInputRef}
          type="file"
          id="file"
          accept={ACCEPTED_FILE_EXTENSIONS}
          className="sr"
          onChange={(event) => {
            inference?.clearReport();
            void handleFileSelect(event.target.files?.[0]);
          }}
        />
        <p id="file-info" className="file-info" aria-live="polite">
          {extraction?.infoMessage ?? ''}
        </p>
        {isExtracting && (
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginTop: '6px' }}>
            <span id="extraction-progress" className="small-note" style={{ marginTop: 0 }}>
              {extractionProgress?.message ?? 'Extracting document locally…'}
            </span>
            <button
              id="cancel-extraction"
              type="button"
              className="text-btn"
              onClick={cancelExtraction}
            >
              Cancel
            </button>
          </div>
        )}
        {extraction?.warnings && extraction.warnings.length > 0 && (
          <p id="extraction-warnings" className="small-note" style={{ color: 'var(--gold)' }}>
            {extraction.warnings.join(' ')}
          </p>
        )}
        {ocr && !ocrInstalled && (
          <div
            id="workspace-ocr-init"
            style={{
              marginTop: '8px',
              padding: '8px 10px',
              border: '1px solid var(--line)',
              borderRadius: '4px',
              display: 'flex',
              justifyContent: 'space-between',
              alignItems: 'center',
              gap: '8px',
              flexWrap: 'wrap',
            }}
          >
            <span className="small-note" style={{ marginTop: 0, color: needsOcrHint ? 'var(--gold)' : undefined }}>
              {ocrInstalling
                ? `Downloading English OCR data${ocrProgressPct !== null ? ` (${String(ocrProgressPct)}%)` : '…'}`
                : ocr.installState === 'error'
                  ? (ocr.errorMessage ?? 'OCR download failed.')
                  : 'Scanned PDF or image? Download English OCR (~10.4 MB, cached locally).'}
            </span>
            {ocrInstalling ? (
              <button
                id="workspace-cancel-ocr-btn"
                type="button"
                className="text-btn"
                onClick={ocr.cancelInstall}
              >
                Cancel
              </button>
            ) : (
              <button
                id="workspace-init-ocr-btn"
                type="button"
                className="text-btn"
                onClick={() => {
                  const startRevision = latestInputRef.current.inputRevision;
                  void (async () => {
                    await ocr.installOcr();
                    if (
                      latestInputRef.current.inputRevision === startRevision &&
                      latestInputRef.current.mode === 'file' &&
                      latestInputRef.current.extraction &&
                      latestInputRef.current.extraction.status !== 'reading'
                    ) {
                      await input.reprocessLastFile();
                    }
                  })();
                }}
              >
                {ocr.installState === 'error' ? 'Retry OCR download' : 'Download & enable OCR'}
              </button>
            )}
          </div>
        )}
        <pre id="file-preview" hidden={!hasPreview}>
          {previewText}
          {extraction && extraction.text.length > PREVIEW_CHARACTERS
            ? `\n\n[Preview shows first ${PREVIEW_CHARACTERS.toLocaleString()} of ${extraction.text.length.toLocaleString()} extracted characters]`
            : ''}
        </pre>
      </div>

      <div className="input-meta">
        <span id="count">{formattedMetrics}</span>
        <span>English-first scope</span>
      </div>

      {isExperimental && inference && !isModelReady && (
        <div
          id="workspace-ai-init"
          style={{
            marginBottom: '10px',
            padding: '10px 12px',
            border: '1px solid var(--line)',
            borderRadius: '4px',
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'center',
            gap: '8px',
            flexWrap: 'wrap',
          }}
        >
          <span
            className="small-note"
            style={{
              marginTop: 0,
              color: inference.modelState === 'error' ? 'var(--pink)' : undefined,
            }}
          >
            {isModelLoading
              ? aiLoadedMb && aiTotalMb
                ? `Downloading & verifying AI model: ${aiLoadedMb} / ${aiTotalMb} MB (${String(aiProgressPct ?? 0)}%)${aiSpeedMbPerSec ? ` · ${aiSpeedMbPerSec} MB/s` : ''} · ${aiEtaText}`
                : `Loading local AI engine${aiProgressPct !== null ? ` (${String(aiProgressPct)}%)` : '…'} · ${aiEtaText}`
              : inference.modelState === 'error'
                ? `${inference.errorMessage ?? 'AI model initialization failed.'} Check your network or browser storage and retry.`
                : isModelInstalled
                  ? 'Cached INT8 model (119.67 MB) stored locally — not yet loaded in runtime.'
                  : 'One-time 119.67 MB INT8 model download (SHA-256 verified, cached locally).'}
          </span>
          {isModelLoading ? (
            <button
              id="workspace-cancel-ai-btn"
              type="button"
              className="text-btn"
              onClick={inference.cancelLoad}
            >
              Cancel
            </button>
          ) : (
            <button
              id="workspace-init-ai-btn"
              type="button"
              className="text-btn"
              onClick={() => {
                const startRevision = latestInputRef.current.inputRevision;
                void (async () => {
                  const ok = await inference.loadModel('wasm');
                  if (
                    ok &&
                    latestInputRef.current.inputRevision === startRevision &&
                    latestInputRef.current.activeText.trim().length > 0 &&
                    !latestInputRef.current.lowOcrQuality
                  ) {
                    runAnalysisNow();
                  }
                })();
              }}
            >
              {inference.modelState === 'error'
                ? 'Retry AI setup'
                : isModelInstalled
                  ? hasInputText
                    ? 'Initialize & analyse'
                    : 'Initialize local AI'
                  : hasInputText
                    ? 'Download & analyse (119.67 MB)'
                    : 'Download & enable AI (119.67 MB)'}
            </button>
          )}
        </div>
      )}

      {isRunning ? (
        <button
          className="primary"
          id="cancel-analyse"
          type="button"
          onClick={() => {
            inference.cancelAnalysis();
          }}
        >
          Cancel analysis <span>×</span>
        </button>
      ) : (
        <button
          className="primary"
          id="analyse"
          type="button"
          disabled={!canAnalyse}
          onClick={() => {
            if (canAnalyse && inference) {
              if (isModelReady) {
                runAnalysisNow();
              } else if (isModelInstalled) {
                const startRevision = latestInputRef.current.inputRevision;
                void (async () => {
                  const ok = await inference.loadModel('wasm');
                  if (
                    ok &&
                    latestInputRef.current.inputRevision === startRevision &&
                    latestInputRef.current.activeText.trim().length > 0 &&
                    !latestInputRef.current.lowOcrQuality
                  ) {
                    runAnalysisNow();
                  }
                })();
              }
            }
          }}
        >
          Analyse content <span>→</span>
        </button>
      )}

      <p className="small-note" id="notice" aria-live="polite">
        {noticeText}
      </p>
    </section>
  );
}
