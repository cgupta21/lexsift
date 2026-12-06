import { useEffect, useMemo, useRef, useState } from 'react';
import type { ResolvedPassageSpan, ResolvedSpanLabel } from '../inference/passageHighlighter';
import type { PageMapping } from '../types/extraction';

interface PassageViewerDialogProps {
  open: boolean;
  onClose: () => void;
  spans: readonly ResolvedPassageSpan[];
  pages?: readonly PageMapping[];
  unsupportedContent?: readonly string[];
}

type FilterOption = 'All' | ResolvedSpanLabel;

const LABEL_BADGE: Record<ResolvedSpanLabel, { text: string; color: string; bg: string; border: string }> = {
  'AI-like': {
    text: 'AI-LIKE',
    color: '#FF2E7E',
    bg: 'rgba(255, 46, 126, 0.14)',
    border: 'rgba(255, 46, 126, 0.55)',
  },
  'Human-like': {
    text: 'HUMAN-LIKE',
    color: '#C9A85C',
    bg: 'rgba(201, 168, 92, 0.14)',
    border: 'rgba(201, 168, 92, 0.55)',
  },
  Uncertain: {
    text: 'UNCERTAIN',
    color: '#B8B8C2',
    bg: 'rgba(184, 184, 194, 0.12)',
    border: 'rgba(184, 184, 194, 0.4)',
  },
  Unanalysed: {
    text: 'UNANALYSED',
    color: '#8E8E98',
    bg: 'rgba(142, 142, 152, 0.08)',
    border: 'rgba(142, 142, 152, 0.35)',
  },
};

export function PassageViewerDialog({
  open,
  onClose,
  spans,
  pages,
  unsupportedContent,
}: PassageViewerDialogProps) {
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const spanRefs = useRef<Map<number, HTMLElement>>(new Map());
  const [filter, setFilter] = useState<FilterOption>('All');
  const [pageFilter, setPageFilter] = useState<number | 'all'>('all');
  const [activePos, setActivePos] = useState<number>(0);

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

  const counts = useMemo(() => {
    const c: Record<FilterOption, number> = {
      All: spans.length,
      'AI-like': 0,
      'Human-like': 0,
      Uncertain: 0,
      Unanalysed: 0,
    };
    for (const s of spans) {
      c[s.label] += 1;
    }
    return c;
  }, [spans]);

  const filteredSpans = useMemo(() => {
    return spans.filter((s) => {
      if (filter !== 'All' && s.label !== filter) {
        return false;
      }
      if (pageFilter !== 'all' && s.pageNumber !== pageFilter) {
        return false;
      }
      return true;
    });
  }, [spans, filter, pageFilter]);

  const safeActivePos = filteredSpans.length > 0 ? Math.min(activePos, filteredSpans.length - 1) : 0;
  const activeSpan = filteredSpans[safeActivePos];

  const jumpTo = (nextPos: number) => {
    if (filteredSpans.length === 0) {
      return;
    }
    const clamped = (nextPos + filteredSpans.length) % filteredSpans.length;
    setActivePos(clamped);
    const target = filteredSpans[clamped];
    if (target) {
      const el = spanRefs.current.get(target.spanIndex);
      el?.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
      el?.focus();
    }
  };

  const uniquePages = useMemo(() => {
    if (!pages || pages.length === 0) {
      return [];
    }
    return pages.map((p) => p.pageNumber);
  }, [pages]);

  return (
    <dialog
      ref={dialogRef}
      id="passage-dialog"
      className="lexsift-modal"
      aria-labelledby="passage-dialog-title"
      onClose={onClose}
    >
      <div className="panel-title" style={{ marginBottom: '10px' }}>
        <div>
          <span className="kicker">PASSAGE EVIDENCE</span>
          <h2 id="passage-dialog-title" style={{ margin: '4px 0 0', fontSize: '20px' }}>
            Highlighted passages
          </h2>
        </div>
        <button id="close-passages" type="button" className="text-btn" onClick={onClose}>
          Close ×
        </button>
      </div>

      <p className="small-note" style={{ marginTop: 0, marginBottom: '12px' }}>
        Highlights reflect overlapping 510-token window estimates, not sentence-level proof of
        authorship. Overlapping disagreements are marked Uncertain.
      </p>

      {unsupportedContent && unsupportedContent.length > 0 && (
        <p className="small-note" id="passage-unsupported" style={{ color: 'var(--gold)', marginTop: 0 }}>
          Unsupported or skipped extraction items: {unsupportedContent.join(', ')}.
        </p>
      )}

      <div
        role="toolbar"
        aria-label="Passage filters and navigation"
        style={{ display: 'flex', flexWrap: 'wrap', gap: '6px', marginBottom: '12px', alignItems: 'center' }}
      >
        {(['All', 'AI-like', 'Human-like', 'Uncertain', 'Unanalysed'] as const).map((opt) => (
          <button
            key={opt}
            type="button"
            id={`filter-${opt.toLowerCase().replace(/[^a-z]/g, '')}`}
            className="text-btn"
            aria-pressed={filter === opt}
            onClick={() => {
              setFilter(opt);
              setActivePos(0);
            }}
            style={{
              padding: '5px 10px',
              borderRadius: '4px',
              border: '1px solid var(--line)',
              background: filter === opt ? 'var(--gold)' : 'var(--bg)',
              color: filter === opt ? 'var(--bg)' : 'var(--text)',
              fontWeight: filter === opt ? 700 : 400,
            }}
          >
            {opt} ({String(counts[opt])})
          </button>
        ))}

        {uniquePages.length > 1 && (
          <label className="small-note" style={{ margin: 0, marginLeft: 'auto' }}>
            Page:{' '}
            <select
              id="passage-page-filter"
              value={pageFilter === 'all' ? 'all' : String(pageFilter)}
              onChange={(e) => {
                const v = e.target.value;
                setPageFilter(v === 'all' ? 'all' : Number.parseInt(v, 10));
                setActivePos(0);
              }}
              style={{
                background: 'var(--bg)',
                color: 'var(--text)',
                border: '1px solid var(--line)',
                borderRadius: '4px',
                padding: '4px 6px',
              }}
            >
              <option value="all">All ({String(uniquePages.length)})</option>
              {uniquePages.map((pg) => (
                <option key={pg} value={String(pg)}>
                  Page {String(pg)}
                </option>
              ))}
            </select>
          </label>
        )}

        <div style={{ display: 'flex', gap: '6px', marginLeft: uniquePages.length > 1 ? '8px' : 'auto' }}>
          <button
            id="prev-passage"
            type="button"
            className="text-btn"
            disabled={filteredSpans.length === 0}
            onClick={() => {
              jumpTo(safeActivePos - 1);
            }}
            style={{ padding: '5px 9px', border: '1px solid var(--line)', borderRadius: '4px' }}
          >
            ← Prev
          </button>
          <button
            id="next-passage"
            type="button"
            className="text-btn"
            disabled={filteredSpans.length === 0}
            onClick={() => {
              jumpTo(safeActivePos + 1);
            }}
            style={{ padding: '5px 9px', border: '1px solid var(--line)', borderRadius: '4px' }}
          >
            Next →
          </button>
        </div>
      </div>

      <div
        id="passage-list"
        style={{
          maxHeight: '52vh',
          overflowY: 'auto',
          display: 'flex',
          flexDirection: 'column',
          gap: '10px',
          paddingRight: '4px',
        }}
      >
        {filteredSpans.length === 0 ? (
          <p className="small-note" id="passage-empty">
            No passages match the selected filter.
          </p>
        ) : (
          filteredSpans.map((span) => {
            const styleSpec = LABEL_BADGE[span.label];
            const isActive = activeSpan?.spanIndex === span.spanIndex;
            return (
              <article
                key={span.spanIndex}
                ref={(el) => {
                  if (el) {
                    spanRefs.current.set(span.spanIndex, el);
                  } else {
                    spanRefs.current.delete(span.spanIndex);
                  }
                }}
                tabIndex={0}
                data-span-label={span.label}
                style={{
                  background: styleSpec.bg,
                  border: `1px solid ${isActive ? styleSpec.color : styleSpec.border}`,
                  borderLeft: `4px solid ${styleSpec.color}`,
                  borderRadius: '5px',
                  padding: '10px 12px',
                  outline: isActive ? `2px solid ${styleSpec.color}` : 'none',
                }}
              >
                <div
                  style={{
                    display: 'flex',
                    flexWrap: 'wrap',
                    gap: '8px',
                    alignItems: 'center',
                    marginBottom: '6px',
                    fontSize: '11px',
                    fontFamily: 'ui-monospace, monospace',
                  }}
                >
                  <strong style={{ color: styleSpec.color }}>
                    {styleSpec.text}
                    {span.disagreed ? ' (OVERLAP DISAGREEMENT)' : ''}
                  </strong>
                  {span.aiProbability !== null && (
                    <span style={{ color: 'var(--muted)' }}>
                      p(AI-like)={span.aiProbability.toFixed(3)}
                    </span>
                  )}
                  {span.pageNumber !== undefined && (
                    <span style={{ color: 'var(--muted)' }}>Page {String(span.pageNumber)}</span>
                  )}
                  {span.paragraphIds && span.paragraphIds.length > 0 && (
                    <span style={{ color: 'var(--muted)' }}>
                      {span.paragraphIds.join(', ')}
                    </span>
                  )}
                  <span style={{ color: 'var(--muted)', marginLeft: 'auto' }}>
                    chars {String(span.startOffset)}–{String(span.endOffset)}
                  </span>
                </div>
                <p style={{ margin: 0, whiteSpace: 'pre-wrap', lineHeight: 1.55, fontSize: '13.5px' }}>
                  {span.text}
                </p>
              </article>
            );
          })
        )}
      </div>
    </dialog>
  );
}
