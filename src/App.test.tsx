import { fireEvent, render, screen } from '@testing-library/react';
import { describe, expect, it } from 'vitest';
import { App } from './App';

describe('App', () => {
  it('navigates between all views and preserves no-fake-results state', () => {
    render(<App />);

    expect(screen.getByRole('heading', { name: /Look beyond/i })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Analyse content/i })).toBeDisabled();
    expect(screen.getByRole('button', { name: 'View passages' })).toBeDisabled();
    expect(screen.getByRole('button', { name: 'Export report' })).toBeDisabled();

    const textarea = screen.getByLabelText('Text to inspect');
    fireEvent.change(textarea, { target: { value: 'Alpha beta gamma' } });
    expect(screen.getByText('3 words · 16 characters')).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: 'Clear' }));
    expect(screen.getByText('0 words · 0 characters')).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: 'How it works' }));
    expect(screen.getByRole('heading', { name: 'How it works.' })).toBeInTheDocument();
    expect(screen.queryByText(/planned integrations/i)).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: 'Benchmarks' }));
    expect(screen.getByRole('heading', { name: 'Benchmarks.' })).toBeInTheDocument();
    expect(screen.queryByText(/No accuracy results have been measured/i)).not.toBeInTheDocument();
    expect(screen.getByText('0.0%')).toBeInTheDocument();
    expect(screen.getByText('59.76%')).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: /Engine manager/i }));
    expect(screen.getByRole('heading', { name: 'Engine manager.' })).toBeInTheDocument();

    // Sample text & overwrite confirmation
    fireEvent.click(screen.getByRole('button', { name: 'Detector' }));
    fireEvent.change(screen.getByLabelText('Text to inspect'), {
      target: { value: 'Existing user draft' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Try sample text' }));
    expect(screen.getByText(/Replace existing text/i)).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Keep mine' }));
    expect(screen.getByLabelText<HTMLTextAreaElement>('Text to inspect').value).toBe(
      'Existing user draft',
    );
    fireEvent.click(screen.getByRole('button', { name: 'Try sample text' }));
    fireEvent.click(screen.getByRole('button', { name: 'Replace' }));
    expect(screen.getByLabelText<HTMLTextAreaElement>('Text to inspect').value).toContain(
      'municipal water engineers',
    );
  });
});
