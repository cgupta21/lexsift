import { useRef, useState } from 'react';
import { ACCEPTED_FILE_EXTENSIONS, MAX_CHARACTERS } from '../extraction/textExtractor';
import type { DocumentInputState } from '../hooks/useDocumentInput';
import type { InputMode } from '../types/workspace';

interface InputPanelProps {
  input: DocumentInputState;
}

export function InputPanel({ input }: InputPanelProps) {
  const {
    mode,
    setMode,
    textValue,
    setTextValue,
    extraction,
    formattedMetrics,
    handleFileSelect,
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
  };

  const handleDrop = (event: React.DragEvent<HTMLLabelElement>) => {
    event.preventDefault();
    setIsDragging(false);
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
    const droppedFile = event.dataTransfer.files[0];
    void handleFileSelect(droppedFile);
  };

  const previewText = extraction?.previewText ?? '';
  const hasPreview = extraction?.status === 'ready' && previewText.length > 0;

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
          <span>TXT and Markdown ready · PDF, DOCX, RTF &amp; OCR planned</span>
        </label>
        <input
          ref={fileInputRef}
          type="file"
          id="file"
          accept={ACCEPTED_FILE_EXTENSIONS}
          className="sr"
          onChange={(event) => {
            void handleFileSelect(event.target.files?.[0]);
          }}
        />
        <p id="file-info" className="file-info" aria-live="polite">
          {extraction?.infoMessage ?? ''}
        </p>
        <pre id="file-preview" hidden={!hasPreview}>
          {previewText}
        </pre>
      </div>

      <div className="input-meta">
        <span id="count">{formattedMetrics}</span>
        <span>English-first scope</span>
      </div>

      <button className="primary" id="analyse" type="button" disabled>
        Analyse content <span>→</span>
      </button>

      <p className="small-note" id="notice" aria-live="polite">
        Detection engine not connected. No analysis scores will be generated.
      </p>
    </section>
  );
}
