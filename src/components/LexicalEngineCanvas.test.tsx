import { fireEvent, render, screen } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { LexicalEngineCanvas } from './LexicalEngineCanvas';

describe('LexicalEngineCanvas lifecycle', () => {
  const disconnectResize = vi.fn();
  const disconnectIntersection = vi.fn();
  const removeMediaListener = vi.fn();
  const cancelRafSpy = vi.spyOn(window, 'cancelAnimationFrame');
  const requestRafSpy = vi
    .spyOn(window, 'requestAnimationFrame')
    .mockImplementation(() => 42);

  beforeEach(() => {
    disconnectResize.mockClear();
    disconnectIntersection.mockClear();
    removeMediaListener.mockClear();
    cancelRafSpy.mockClear();
    requestRafSpy.mockClear();

    vi.stubGlobal(
      'ResizeObserver',
      class {
        observe = vi.fn();
        disconnect = disconnectResize;
        unobserve = vi.fn();
      },
    );

    vi.stubGlobal(
      'IntersectionObserver',
      class {
        observe = vi.fn();
        disconnect = disconnectIntersection;
        unobserve = vi.fn();
      },
    );

    vi.spyOn(window, 'matchMedia').mockImplementation(
      (query: string) =>
        ({
          matches: false,
          media: query,
          onchange: null,
          addEventListener: vi.fn(),
          removeEventListener: removeMediaListener,
          dispatchEvent: vi.fn(() => false),
        }) as unknown as MediaQueryList,
    );

    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue({
      clearRect: vi.fn(),
      save: vi.fn(),
      restore: vi.fn(),
      translate: vi.fn(),
      scale: vi.fn(),
      rotate: vi.fn(),
      beginPath: vi.fn(),
      closePath: vi.fn(),
      moveTo: vi.fn(),
      lineTo: vi.fn(),
      arc: vi.fn(),
      fill: vi.fn(),
      stroke: vi.fn(),
      fillRect: vi.fn(),
      strokeRect: vi.fn(),
      fillText: vi.fn(),
      setTransform: vi.fn(),
    } as unknown as CanvasRenderingContext2D);
  });

  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it('toggles motion state and cleans up observers, listeners and RAF on unmount', () => {
    const docRemoveSpy = vi.spyOn(document, 'removeEventListener');
    const { unmount } = render(<LexicalEngineCanvas />);

    const motionBtn = screen.getByRole('button', { name: 'Pause motion' });
    expect(motionBtn).toHaveAttribute('aria-pressed', 'false');

    fireEvent.click(motionBtn);
    expect(motionBtn).toHaveTextContent('Resume motion');
    expect(motionBtn).toHaveAttribute('aria-pressed', 'true');

    unmount();

    expect(disconnectResize).toHaveBeenCalledTimes(1);
    expect(disconnectIntersection).toHaveBeenCalledTimes(1);
    expect(removeMediaListener).toHaveBeenCalledTimes(1);
    expect(docRemoveSpy).toHaveBeenCalledWith('visibilitychange', expect.any(Function));
  });
});
