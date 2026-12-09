import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import type { BrowserInferenceController } from '../hooks/useBrowserInference';
import type { DocumentInputState } from '../hooks/useDocumentInput';
import { ResultsPanel } from './ResultsPanel';

function makeInput(text = 'First paragraph of text.\n\nSecond paragraph of text.'): DocumentInputState {
  return {
    mode: 'paste',
    textValue: text,
    fileName: null,
    extraction: null,
    metrics: {
      words: text.trim().split(/\s+/).length,
      characters: text.length,
    },
    isExtracting: false,
    errorMessage: null,
    setMode: vi.fn(),
    setTextValue: vi.fn(),
    handleFileSelected: vi.fn(),
    clear: vi.fn(),
  } as unknown as DocumentInputState;
}

function makeInference(withReport: boolean): BrowserInferenceController {
  return {
    enabled: true,
    modelState: 'ready',
    inferenceState: withReport ? 'done' : 'idle',
    errorMessage: null,
    cacheStatus: { installed: true, sizeBytes: 125_000_000, version: '1.0.0' },
    clearReport: vi.fn(),
    report: withReport
      ? {
          classification: 'Human-like',
          humanLikeScore: 0.88,
          aiLikeScore: 0.12,
          activeProvider: 'wasm',
          inferenceTimeMs: 42,
          windowCount: 1,
          heterogeneous: false,
          warnings: [],
          passages: [
            {
              index: 0,
              startOffset: 0,
              endOffset: 24,
              text: 'First paragraph of text.',
              humanLikeScore: 0.9,
              aiLikeScore: 0.1,
              classification: 'Human-like',
            },
          ],
          tokenCoverage: {
            totalTokens: 12,
            analyzedTokens: 12,
            coverageRatio: 1,
          },
          modelRevision: 'f9cdb14d',
          calibrationMethod: 'platt',
        }
      : null,
  } as unknown as BrowserInferenceController;
}

describe('ResultsPanel action buttons', () => {
  it('disables all three actions and renders an accessible hint when no report exists', () => {
    render(<ResultsPanel input={makeInput()} inference={makeInference(false)} />);

    expect(screen.getByRole('button', { name: /view passages/i })).toBeDisabled();
    expect(screen.getByRole('button', { name: /export report/i })).toBeDisabled();
    expect(screen.getByRole('button', { name: /copy summary/i })).toBeDisabled();
    expect(
      screen.getByText(/run an analysis to enable passage inspection, report export, and summary copy/i),
    ).toBeInTheDocument();
  });

  it('opens View passages, opens Export report, and copies summary with Copied confirmation', async () => {
    const writeText = vi.fn().mockResolvedValue(undefined);
    Object.defineProperty(navigator, 'clipboard', {
      value: { writeText },
      configurable: true,
    });

    render(<ResultsPanel input={makeInput()} inference={makeInference(true)} />);

    const viewBtn = screen.getByRole('button', { name: /view passages/i });
    const exportBtn = screen.getByRole('button', { name: /export report/i });
    const copyBtn = screen.getByRole('button', { name: /copy summary/i });

    expect(viewBtn).toBeEnabled();
    expect(exportBtn).toBeEnabled();
    expect(copyBtn).toBeEnabled();

    fireEvent.click(viewBtn);
    expect(screen.getByRole('dialog')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: /close/i }));

    fireEvent.click(exportBtn);
    expect(screen.getByRole('dialog')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: /close/i }));

    fireEvent.click(copyBtn);
    await waitFor(() => {
      expect(writeText).toHaveBeenCalledTimes(1);
      expect(writeText.mock.calls[0]?.[0]).toContain('Human-like');
      expect(screen.getByRole('button', { name: /copied/i })).toBeInTheDocument();
    });
  });
});
