import { useMemo, useState } from 'react';
import type { BrowserInferenceController } from '../hooks/useBrowserInference';
import type { DocumentInputState } from '../hooks/useDocumentInput';
import { describeClassificationGuidance } from '../inference/classificationGuidance';
import {
  resolvePassageSpans,
  summarizeSpanDistribution,
} from '../inference/passageHighlighter';
import {
  buildClipboardSummary,
  buildExportReportPayload,
} from '../reporting/reportExporter';
import { ExportReportDialog } from './ExportReportDialog';
import { PassageViewerDialog } from './PassageViewerDialog';

interface ResultsPanelProps {
  input?: DocumentInputState;
  inference?: BrowserInferenceController;
}

export function ResultsPanel({ input, inference }: ResultsPanelProps) {
  const [passagesOpen, setPassagesOpen] = useState(false);
  const [exportOpen, setExportOpen] = useState(false);
  const [copiedNotice, setCopiedNotice] = useState<string | null>(null);

  const isExperimental = Boolean(inference?.enabled);
  const report = isExperimental ? inference?.report : null;
  const errorMessage =
    isExperimental && inference?.inferenceState === 'error' ? inference.errorMessage : null;

  const activeText =
    input?.mode === 'file' ? (input.extraction?.text ?? '') : (input?.textValue ?? '');
  const extraction = input?.mode === 'file' ? input.extraction : null;

  const resolvedSpans = useMemo(() => {
    if (!report) {
      return [];
    }
    return resolvePassageSpans(
      activeText,
      report.passages,
      extraction?.pages,
      extraction?.paragraphs,
    );
  }, [report, activeText, extraction?.pages, extraction?.paragraphs]);

  const distribution = useMemo(
    () => summarizeSpanDistribution(resolvedSpans),
    [resolvedSpans],
  );

  const tagText =
    !isExperimental || inference?.modelState !== 'ready'
      ? 'NOT CONNECTED'
      : report?.classification
        ? report.classification.toUpperCase()
        : 'READY';

  const humanScore =
    report?.humanLikeScore !== null && report?.humanLikeScore !== undefined
      ? report.humanLikeScore.toFixed(4)
      : '—';
  const aiScore =
    report?.aiLikeScore !== null && report?.aiLikeScore !== undefined
      ? report.aiLikeScore.toFixed(4)
      : '—';

  const guidance = useMemo(() => {
    if (!report) {
      return null;
    }
    return describeClassificationGuidance(report, input?.metrics.words ?? 0);
  }, [report, input?.metrics.words]);

  const totalTokens = report?.tokenCoverage?.totalTokens ?? 0;
  const analyzedTokens = report?.tokenCoverage?.analyzedTokens ?? 0;
  const unanalysedTokens = Math.max(0, totalTokens - analyzedTokens);
  const coveragePct = report?.tokenCoverage
    ? Math.round(report.tokenCoverage.coverageRatio * 100)
    : 100;

  const metadata = {
    source: input?.mode === 'file' ? ('file' as const) : ('paste' as const),
    ...(extraction?.fileName ? { fileName: extraction.fileName } : {}),
    ...(extraction?.format ? { format: extraction.format } : {}),
    wordCount: input?.metrics.words ?? 0,
    characterCount: input?.metrics.characters ?? activeText.length,
    ...(extraction?.warnings ? { extractionWarnings: extraction.warnings } : {}),
    ...(extraction?.unsupportedContent
      ? { unsupportedContent: extraction.unsupportedContent }
      : {}),
    ocrMeanConfidence: extraction?.ocrQuality?.meanConfidence ?? null,
  };

  const handleCopySummary = async () => {
    if (!report) {
      return;
    }
    const payload = buildExportReportPayload({
      report,
      spans: resolvedSpans,
      metadata,
      includeOriginalText: false,
    });
    const summary = buildClipboardSummary(payload);
    try {
      await navigator.clipboard.writeText(summary);
      setCopiedNotice('Summary copied');
      setTimeout(() => {
        setCopiedNotice(null);
      }, 2000);
    } catch {
      setCopiedNotice('Clipboard unavailable');
    }
  };

  const combinedWarnings = report
    ? Array.from(new Set([...(extraction?.warnings ?? []), ...report.warnings]))
    : [];

  return (
    <section className="panel results" aria-labelledby="result-title">
      <div className="panel-title">
        <h3 id="result-title">Detection results</h3>
        <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
          {report && (
            <button
              id="clear-results-btn"
              type="button"
              className="text-btn"
              onClick={() => {
                inference?.clearReport();
              }}
            >
              Clear results
            </button>
          )}
          <span className="tag" id="result-tag">
            {tagText}
          </span>
        </div>
      </div>

      {errorMessage ? (
        <div className="empty">
          <h3>Validation or inference error</h3>
          <p id="result-message" style={{ color: 'var(--pink)' }}>
            {errorMessage}
          </p>
        </div>
      ) : report ? (
        <div className="empty" style={{ minHeight: '164px', textAlign: 'left', alignItems: 'flex-start' }}>
          <h3>
            {report.heterogeneous ? 'Mixed passage signals' : 'Calibrated assessment'}
          </h3>
          <p id="result-message" style={{ maxWidth: '100%' }}>
            {guidance?.explanation}{' '}
            <span style={{ color: 'var(--muted)' }}>
              ({report.activeProvider.toUpperCase()}, {String(report.inferenceTimeMs)} ms
              {report.windowCount
                ? `, ${String(report.windowCount)} window${report.windowCount === 1 ? '' : 's'}`
                : ''}
              )
            </span>
          </p>
          {guidance?.borderlineNote && (
            <p className="small-note" id="result-borderline" style={{ color: 'var(--gold)', marginTop: '4px' }}>
              {guidance.borderlineNote}
            </p>
          )}
          <p className="small-note" id="result-thresholds" style={{ marginTop: '4px' }}>
            {guidance?.thresholdBandText}
          </p>
          <p className="small-note" id="result-meta-details" style={{ marginTop: '4px' }}>
            {String(metadata.wordCount)} words · {String(metadata.characterCount)} chars
            {report.tokenCoverage
              ? ` · ${String(analyzedTokens)}/${String(totalTokens)} tokens (${String(coveragePct)}%${unanalysedTokens > 0 ? `, ${String(unanalysedTokens)} unanalysed` : ''})`
              : ''}
            {' · '}Spans: AI-like {String(distribution.aiSpans)}, Human-like{' '}
            {String(distribution.humanSpans)}, Uncertain {String(distribution.uncertainSpans)}
            {distribution.unanalysedSpans > 0
              ? `, Unanalysed ${String(distribution.unanalysedSpans)}`
              : ''}
            {report.windowCount === 1
              ? ' · Single-window granularity (entire input evaluated as one 512-token window)'
              : ''}
            {' · '}Model {report.modelRevision?.slice(0, 8) ?? 'f9cdb14d'} (
            {report.calibrationMethod ?? 'platt'})
          </p>
          {combinedWarnings.length > 0 && (
            <p className="small-note" id="result-warnings" style={{ color: 'var(--gold)' }}>
              {combinedWarnings.join(' ')}
            </p>
          )}
        </div>
      ) : (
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
          <h3>
            {!isExperimental
              ? 'Detection engine disabled'
              : inference?.modelState === 'ready'
                ? 'Engine ready'
                : inference?.cacheStatus?.installed
                  ? 'Cached model not loaded'
                  : 'Local AI engine not initialized'}
          </h3>
          <p id="result-message">
            {!isExperimental
              ? 'Experimental local inference is disabled in this build.'
              : inference?.modelState === 'ready'
                ? 'Paste text or upload a document, then click Analyse content.'
                : inference?.cacheStatus?.installed
                  ? 'The 119.67 MB INT8 model is cached locally. Initialize it in the Input panel to run analysis.'
                  : 'Download and enable the local INT8 RoBERTa model (119.67 MB) in the Input panel to analyse content on-device.'}
          </p>
        </div>
      )}

      <div className="result-stats">
        <div>
          <i className="gold" />
          <span>Human-like likelihood</span>
          <b id="stat-human">{humanScore}</b>
        </div>
        <div>
          <i className="pink" />
          <span>AI-like likelihood</span>
          <b id="stat-ai">{aiScore}</b>
        </div>
        <div>
          <i className="gray" />
          <span>Threshold band</span>
          <b id="stat-uncertain">
            {report
              ? report.classification === 'Uncertain'
                ? 'Uncertain'
                : 'Resolved'
              : '—'}
          </b>
        </div>
      </div>

      <div className="report-actions">
        <button
          id="view-passages-btn"
          type="button"
          disabled={!report || resolvedSpans.length === 0}
          onClick={() => {
            setPassagesOpen(true);
          }}
        >
          View passages
        </button>
        <button
          id="export-report-btn"
          type="button"
          disabled={!report}
          onClick={() => {
            setExportOpen(true);
          }}
        >
          Export report
        </button>
        {report && (
          <button
            id="copy-summary-btn"
            type="button"
            onClick={() => {
              void handleCopySummary();
            }}
          >
            {copiedNotice ?? 'Copy summary'}
          </button>
        )}
      </div>

      <p className="small-note">
        Estimates linguistic patterns; detection scores are not proof of authorship.
      </p>

      {report && (
        <>
          <PassageViewerDialog
            open={passagesOpen}
            onClose={() => {
              setPassagesOpen(false);
            }}
            spans={resolvedSpans}
            {...(extraction?.pages ? { pages: extraction.pages } : {})}
            {...(extraction?.unsupportedContent
              ? { unsupportedContent: extraction.unsupportedContent }
              : {})}
          />
          <ExportReportDialog
            open={exportOpen}
            onClose={() => {
              setExportOpen(false);
            }}
            report={report}
            spans={resolvedSpans}
            metadata={metadata}
            originalText={activeText}
          />
        </>
      )}
    </section>
  );
}
