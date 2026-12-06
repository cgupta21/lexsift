import { useEffect, useRef, useState } from 'react';
import {
  buildExportReportPayload,
  downloadExportReport,
  type ReportExportFormat,
  type ReportMetadataInput,
} from '../reporting/reportExporter';
import type { ExtendedDetectionReport } from '../inference/browserInferenceEngine';
import type { ResolvedPassageSpan } from '../inference/passageHighlighter';

interface ExportReportDialogProps {
  open: boolean;
  onClose: () => void;
  report: ExtendedDetectionReport;
  spans: readonly ResolvedPassageSpan[];
  metadata: ReportMetadataInput;
  originalText: string;
}

export function ExportReportDialog({
  open,
  onClose,
  report,
  spans,
  metadata,
  originalText,
}: ExportReportDialogProps) {
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const [includeOriginalText, setIncludeOriginalText] = useState(false);
  const [lastExported, setLastExported] = useState<string | null>(null);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) {
      return;
    }
    if (open && !dialog.open) {
      if (typeof dialog.showModal === 'function') {
        dialog.showModal();
      } else {
        dialog.setAttribute('open', '');
      }
    } else if (!open && dialog.open) {
      if (typeof dialog.close === 'function') {
        dialog.close();
      } else {
        dialog.removeAttribute('open');
      }
    }
  }, [open]);

  const handleExport = (format: ReportExportFormat) => {
    const payload = buildExportReportPayload({
      report,
      spans,
      metadata,
      includeOriginalText,
      originalText,
    });
    const fileName = downloadExportReport(payload, format);
    setLastExported(`Downloaded ${fileName} locally (not stored).`);
  };

  return (
    <dialog
      ref={dialogRef}
      id="export-dialog"
      className="lexsift-modal"
      aria-labelledby="export-dialog-title"
      onClose={onClose}
    >
      <div className="panel-title" style={{ marginBottom: '10px' }}>
        <div>
          <span className="kicker">LOCAL EXPORT</span>
          <h2 id="export-dialog-title" style={{ margin: '4px 0 0', fontSize: '20px' }}>
            Export analysis report
          </h2>
        </div>
        <button id="close-export" type="button" className="text-btn" onClick={onClose}>
          Close ×
        </button>
      </div>

      <p className="small-note" style={{ marginTop: 0 }}>
        All report files are generated locally in your browser and are never uploaded or stored.
        Detection estimates indicate linguistic patterns and cannot prove authorship.
      </p>

      <label
        style={{
          display: 'flex',
          alignItems: 'center',
          gap: '8px',
          margin: '14px 0',
          fontSize: '13px',
          cursor: 'pointer',
        }}
      >
        <input
          id="export-include-text"
          type="checkbox"
          checked={includeOriginalText}
          onChange={(e) => {
            setIncludeOriginalText(e.target.checked);
          }}
        />
        <span>Include original document text in exported report (excluded by default for privacy)</span>
      </label>

      <div style={{ display: 'flex', flexWrap: 'wrap', gap: '8px', marginTop: '12px' }}>
        {(['pdf', 'json', 'csv', 'txt'] as const).map((fmt) => (
          <button
            key={fmt}
            id={`export-${fmt}-btn`}
            type="button"
            className="primary"
            style={{ width: 'auto', flex: '1 1 110px', padding: '10px 14px' }}
            onClick={() => {
              handleExport(fmt);
            }}
          >
            Export {fmt.toUpperCase()}
          </button>
        ))}
      </div>

      {lastExported && (
        <p id="export-status" className="small-note" style={{ color: 'var(--gold)', marginTop: '10px' }}>
          {lastExported}
        </p>
      )}
    </dialog>
  );
}
