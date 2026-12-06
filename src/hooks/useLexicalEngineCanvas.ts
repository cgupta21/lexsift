import { useCallback, useEffect, useRef, useState } from 'react';
import {
  createInitialEngineState,
  drawLexicalEngine,
  updateEngineState,
} from '../engine/lexicalEngine';
import type { EngineState } from '../types/engineAnimation';

function prefersReducedMotion(): boolean {
  if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') {
    return false;
  }
  return window.matchMedia('(prefers-reduced-motion: reduce)').matches;
}

export type EngineActivity = 'idle' | 'loading' | 'inferring';

export interface UseLexicalEngineCanvasResult {
  canvasRef: React.RefObject<HTMLCanvasElement | null>;
  paused: boolean;
  togglePaused: () => void;
}

export function useLexicalEngineCanvas(
  activity: EngineActivity = 'idle',
): UseLexicalEngineCanvasResult {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [paused, setPaused] = useState<boolean>(() => prefersReducedMotion());

  const engineRef = useRef<EngineState>(createInitialEngineState());
  const activityRef = useRef<EngineActivity>(activity);
  const pausedRef = useRef<boolean>(paused);
  const visibleRef = useRef<boolean>(true);
  const sizeRef = useRef<{ w: number; h: number }>({ w: 0, h: 0 });
  const phaseRef = useRef<number>(0);
  const lastFrameRef = useRef<number | null>(null);
  const rafRef = useRef<number>(0);
  const syncLoopRef = useRef<(() => void) | null>(null);

  pausedRef.current = paused;
  activityRef.current = activity;

  const togglePaused = useCallback(() => {
    setPaused((prev) => !prev);
  }, []);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) {
      return;
    }

    const ctx = canvas.getContext('2d');
    if (!ctx) {
      return;
    }

    let disposed = false;

    const renderFrame = () => {
      const { w, h } = sizeRef.current;
      drawLexicalEngine(ctx, engineRef.current, w, h, phaseRef.current);
    };

    const stopLoop = () => {
      if (rafRef.current) {
        cancelAnimationFrame(rafRef.current);
        rafRef.current = 0;
      }
      lastFrameRef.current = null;
    };

    const tick = (now: number) => {
      rafRef.current = 0;
      if (disposed || pausedRef.current || !visibleRef.current || document.hidden) {
        return;
      }

      if (lastFrameRef.current !== null) {
        const baseDt = Math.min((now - lastFrameRef.current) / 1000, 0.05);
        const speedMultiplier =
          activityRef.current === 'inferring' ? 1.55 : activityRef.current === 'loading' ? 1.25 : 1;
        const dt = baseDt * speedMultiplier;
        phaseRef.current += dt;
        updateEngineState(engineRef.current, dt);
      }

      lastFrameRef.current = now;
      renderFrame();
      rafRef.current = requestAnimationFrame(tick);
    };

    const syncLoop = () => {
      if (disposed) {
        return;
      }
      if (!pausedRef.current && visibleRef.current && !document.hidden) {
        if (!rafRef.current) {
          lastFrameRef.current = null;
          rafRef.current = requestAnimationFrame(tick);
        }
      } else {
        stopLoop();
        renderFrame();
      }
    };

    syncLoopRef.current = syncLoop;

    const handleResize = () => {
      const rect = canvas.getBoundingClientRect();
      if (!rect.width || !rect.height) {
        return;
      }
      sizeRef.current = { w: rect.width, h: rect.height };
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.round(rect.width * dpr);
      canvas.height = Math.round(rect.height * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      renderFrame();
    };

    const resizeObserver =
      typeof ResizeObserver !== 'undefined' ? new ResizeObserver(handleResize) : null;
    resizeObserver?.observe(canvas);

    const intersectionObserver =
      typeof IntersectionObserver !== 'undefined'
        ? new IntersectionObserver(([entry]) => {
            visibleRef.current = entry ? entry.isIntersecting : true;
            syncLoop();
          })
        : null;
    intersectionObserver?.observe(canvas);

    const mediaQuery =
      typeof window.matchMedia === 'function'
        ? window.matchMedia('(prefers-reduced-motion: reduce)')
        : null;

    const handleReducedMotionChange = (event: MediaQueryListEvent) => {
      pausedRef.current = event.matches;
      setPaused(event.matches);
      syncLoop();
    };
    mediaQuery?.addEventListener('change', handleReducedMotionChange);

    const handleVisibilityChange = () => {
      syncLoop();
    };
    document.addEventListener('visibilitychange', handleVisibilityChange);

    handleResize();
    syncLoop();

    return () => {
      disposed = true;
      syncLoopRef.current = null;
      stopLoop();
      resizeObserver?.disconnect();
      intersectionObserver?.disconnect();
      mediaQuery?.removeEventListener('change', handleReducedMotionChange);
      document.removeEventListener('visibilitychange', handleVisibilityChange);
    };
  }, []);

  useEffect(() => {
    syncLoopRef.current?.();
  }, [paused]);

  return { canvasRef, paused, togglePaused };
}
