import { useRef, useState } from 'react';
import {
  ACCEPTED_FILE_EXTENSIONS,
  MAX_CHARACTERS,
  PREVIEW_CHARACTERS,
} from '../extraction/textExtractor';
import type { BrowserInferenceController } from '../hooks/useBrowserInference';
import type { DocumentInputState } from '../hooks/useDocumentInput';
import type { InputMode } from '../types/workspace';

interface InputPanelProps {
  input: DocumentInputState;
  inference?: BrowserInferenceController;
}

export function InputPanel({ input, inference }: InputPanelProps) {
  const {
    mode,
    setMode,
    textValue,
    setTextValue,
    extraction,
    extractionProgress,
    formattedMetrics,
    handleFileSelect,
    cancelExtraction,
    clear,
  } = input;

  const [isDragging, setIsDragging] = useState(false);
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
  const isRunning = isExperimental && inference?.inferenceState === 'running';
  const canAnalyse = isModelReady && activeText.trim().length > 0 && !lowOcrQuality;

  const noticeText = lowOcrQuality
    ? (extraction?.ocrQuality?.abstainReason ??
      'OCR recognition quality is insufficient for reliable AI classification.')
    : !isExperimental || !isModelReady
      ? 'Detection engine not connected. No analysis scores will be generated.'
      : isRunning
        ? (inference.analysisProgress?.message ?? 'Running local multi-window inference inside Web Worker…')
        : 'Experimental INT8 RoBERTa engine ready (local browser execution only).';

  return (
    <section className="panel input-panel" aria-labelledby="input-title">
      <div className="panel-title">
        <h3 id="input-title">Input</h3>
        <button id="clear" type="button" className="text-btn" onClick={handleClear}>
          Clear
        </button>
      </div>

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
            if (canAnalyse) {
              const extractionContext =
                mode === 'file' && extraction
                  ? {
                      extractionCoverage: extraction.extractionCoverage ?? null,
                      warnings: extraction.warnings ?? [],
                      unsupportedContent: extraction.unsupportedContent ?? [],
                      ocrMeanConfidence: extraction.ocrQuality?.meanConfidence ?? null,
                      lowQualityAbstain: Boolean(extraction.ocrQuality?.lowQualityAbstain),
                      ...(extraction.paragraphs ? { paragraphs: extraction.paragraphs } : {}),
                      ...(extraction.pages ? { pages: extraction.pages } : {}),
                    }
                  : undefined;
              void inference.analyseText(
                activeText,
                mode === 'text' ? 'paste' : 'file',
                extraction?.fileName,
                extractionContext,
              );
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
