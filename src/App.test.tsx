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

    fireEvent.click(screen.getByRole('button', { name: 'Benchmarks' }));
    expect(screen.getByRole('heading', { name: 'Benchmarks.' })).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: /Engine manager/i }));
    expect(screen.getByRole('heading', { name: 'Engine manager.' })).toBeInTheDocument();
  });
});
