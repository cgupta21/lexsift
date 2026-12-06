import { useCallback, useEffect, useRef, useState } from 'react';
import {
  getOcrCacheStatus,
  installOcrLanguageData,
  removeOcrLanguageData,
  type OcrCacheStatus,
  type OcrInstallProgress,
} from '../extraction/ocrCache';

export type OcrInstallState = 'idle' | 'installing' | 'installed' | 'error';

export interface OcrManagerController {
  readonly status: OcrCacheStatus | null;
  readonly installState: OcrInstallState;
  readonly progress: OcrInstallProgress | null;
  readonly errorMessage: string | null;
  readonly installOcr: () => Promise<void>;
  readonly cancelInstall: () => void;
  readonly removeOcr: () => Promise<void>;
}

export function useOcrManager(): OcrManagerController {
  const [status, setStatus] = useState<OcrCacheStatus | null>(null);
  const [installState, setInstallState] = useState<OcrInstallState>('idle');
  const [progress, setProgress] = useState<OcrInstallProgress | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  const refresh = useCallback(async () => {
    if (typeof window === 'undefined') {
      return;
    }
    const next = await getOcrCacheStatus(window.location.origin);
    setStatus(next);
    if (next.installed) {
      setInstallState('installed');
    } else {
      setInstallState((prev) => (prev === 'installing' ? prev : 'idle'));
    }
  }, []);

  useEffect(() => {
    void refresh();
    return () => {
      abortRef.current?.abort();
    };
  }, [refresh]);

  const installOcr = useCallback(async () => {
    if (typeof window === 'undefined') {
      return;
    }
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    setInstallState('installing');
    setErrorMessage(null);
    setProgress(null);

    try {
      await installOcrLanguageData({
        origin: window.location.origin,
        signal: controller.signal,
        onProgress: (p) => {
          setProgress(p);
        },
      });
      await refresh();
      setInstallState('installed');
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') {
        setInstallState('idle');
        setErrorMessage('OCR download cancelled.');
        return;
      }
      setInstallState('error');
      setErrorMessage(err instanceof Error ? err.message : 'Failed to install OCR data.');
    } finally {
      if (abortRef.current === controller) {
        abortRef.current = null;
      }
    }
  }, [refresh]);

  const cancelInstall = useCallback(() => {
    abortRef.current?.abort();
  }, []);

  const removeOcr = useCallback(async () => {
    abortRef.current?.abort();
    await removeOcrLanguageData();
    setProgress(null);
    setErrorMessage(null);
    await refresh();
  }, [refresh]);

  return {
    status,
    installState,
    progress,
    errorMessage,
    installOcr,
    cancelInstall,
    removeOcr,
  };
}
