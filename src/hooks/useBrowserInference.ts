import { useCallback, useEffect, useRef, useState } from 'react';
import {
  BrowserInferenceEngine,
  type ExtendedDetectionReport,
  type ModelLoadResult,
} from '../inference/browserInferenceEngine';
import {
  getModelCacheStatus,
  removeCachedModel,
  type ModelCacheStatus,
} from '../inference/modelCache';
import {
  EXPERIMENTAL_INFERENCE_ENABLED,
  LOCAL_MODEL_BASE_URL,
  PRIMARY_MODEL_SPEC,
} from '../inference/modelManifest';
import {
  InferenceError,
  type BrowserExecutionProvider,
  type DownloadProgressEvent,
  type ExtractionQualityContext,
  type InferenceProgressEvent,
} from '../types/inference';

export type ModelLifecycleState = 'disabled' | 'idle' | 'loading' | 'ready' | 'error';
export type InferenceRunState = 'idle' | 'running' | 'done' | 'error';

export interface BrowserInferenceController {
  readonly enabled: boolean;
  readonly modelState: ModelLifecycleState;
  readonly downloadProgress: DownloadProgressEvent | null;
  readonly loadInfo: ModelLoadResult | null;
  readonly cacheStatus: ModelCacheStatus | null;
  readonly isOnline: boolean;
  readonly inferenceState: InferenceRunState;
  readonly analysisProgress: InferenceProgressEvent | null;
  readonly report: ExtendedDetectionReport | null;
  readonly errorMessage: string | null;
  readonly loadModel: (provider: BrowserExecutionProvider) => Promise<boolean>;
  readonly cancelLoad: () => void;
  readonly unloadModel: () => Promise<void>;
  readonly removeModel: () => Promise<void>;
  readonly refreshCacheStatus: () => Promise<void>;
  readonly analyseText: (
    text: string,
    source: 'paste' | 'file',
    fileName?: string,
    extractionContext?: ExtractionQualityContext,
  ) => Promise<void>;
  readonly cancelAnalysis: () => void;
  readonly clearReport: () => void;
}

export function useBrowserInference(): BrowserInferenceController {
  const engineRef = useRef<BrowserInferenceEngine | null>(null);
  const loadAbortRef = useRef<AbortController | null>(null);
  const inferAbortRef = useRef<AbortController | null>(null);
  const activeRunIdRef = useRef<number>(0);

  const [modelState, setModelState] = useState<ModelLifecycleState>(
    EXPERIMENTAL_INFERENCE_ENABLED ? 'idle' : 'disabled',
  );
  const [downloadProgress, setDownloadProgress] = useState<DownloadProgressEvent | null>(null);
  const [loadInfo, setLoadInfo] = useState<ModelLoadResult | null>(null);
  const [cacheStatus, setCacheStatus] = useState<ModelCacheStatus | null>(null);
  const [isOnline, setIsOnline] = useState<boolean>(
    typeof navigator !== 'undefined' ? navigator.onLine : true,
  );
  const [inferenceState, setInferenceState] = useState<InferenceRunState>('idle');
  const [analysisProgress, setAnalysisProgress] = useState<InferenceProgressEvent | null>(null);
  const [report, setReport] = useState<ExtendedDetectionReport | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const refreshCacheStatus = useCallback(async () => {
    if (!EXPERIMENTAL_INFERENCE_ENABLED || typeof window === 'undefined') {
      return;
    }
    const status = await getModelCacheStatus(
      PRIMARY_MODEL_SPEC,
      LOCAL_MODEL_BASE_URL,
      window.location.origin,
    );
    setCacheStatus(status);
  }, []);

  useEffect(() => {
    if (!EXPERIMENTAL_INFERENCE_ENABLED || typeof window === 'undefined') {
      return;
    }
    void refreshCacheStatus();
    const handleOnline = () => {
      setIsOnline(true);
    };
    const handleOffline = () => {
      setIsOnline(false);
    };
    window.addEventListener('online', handleOnline);
    window.addEventListener('offline', handleOffline);
    return () => {
      window.removeEventListener('online', handleOnline);
      window.removeEventListener('offline', handleOffline);
    };
  }, [refreshCacheStatus]);

  useEffect(() => {
    return () => {
      loadAbortRef.current?.abort();
      inferAbortRef.current?.abort();
      void engineRef.current?.dispose();
      engineRef.current = null;
    };
  }, []);

  const loadModel = useCallback(
    async (provider: BrowserExecutionProvider): Promise<boolean> => {
      if (!EXPERIMENTAL_INFERENCE_ENABLED) {
        return false;
      }
      if (loadAbortRef.current) {
        return false;
      }
      if (!engineRef.current) {
        engineRef.current = new BrowserInferenceEngine();
      }

      const controller = new AbortController();
      loadAbortRef.current = controller;

      setModelState('loading');
      setErrorMessage(null);
      setDownloadProgress(null);

      try {
        const res = await engineRef.current.loadModel({
          executionProvider: provider,
          signal: controller.signal,
          verifyIntegrity: true,
          onProgress: (prog) => {
            setDownloadProgress(prog);
          },
        });
        setLoadInfo(res);
        setModelState('ready');
        await refreshCacheStatus();
        return true;
      } catch (err) {
        await refreshCacheStatus();
        if (err instanceof InferenceError && err.code === 'ABORTED') {
          setModelState('idle');
          setErrorMessage('Model loading cancelled.');
          return false;
        }
        setModelState('error');
        setErrorMessage(err instanceof Error ? err.message : 'Failed to load model.');
        return false;
      } finally {
        if (loadAbortRef.current === controller) {
          loadAbortRef.current = null;
        }
      }
    },
    [refreshCacheStatus],
  );

  const cancelLoad = useCallback(() => {
    loadAbortRef.current?.abort();
  }, []);

  const unloadModel = useCallback(async () => {
    inferAbortRef.current?.abort();
    loadAbortRef.current?.abort();
    await engineRef.current?.dispose();
    setLoadInfo(null);
    setDownloadProgress(null);
    setReport(null);
    setInferenceState('idle');
    setModelState(EXPERIMENTAL_INFERENCE_ENABLED ? 'idle' : 'disabled');
  }, []);

  const removeModel = useCallback(async () => {
    await unloadModel();
    if (typeof window !== 'undefined') {
      await removeCachedModel(PRIMARY_MODEL_SPEC, LOCAL_MODEL_BASE_URL, window.location.origin);
    }
    setErrorMessage(null);
    await refreshCacheStatus();
  }, [refreshCacheStatus, unloadModel]);

  const analyseText = useCallback(
    async (
      text: string,
      source: 'paste' | 'file',
      fileName?: string,
      extractionContext?: ExtractionQualityContext,
    ) => {
      if (!EXPERIMENTAL_INFERENCE_ENABLED || !engineRef.current?.isConnected) {
        return;
      }

      inferAbortRef.current?.abort();
      const controller = new AbortController();
      inferAbortRef.current = controller;
      const runId = ++activeRunIdRef.current;

      setInferenceState('running');
      setAnalysisProgress(null);
      setErrorMessage(null);

      try {
        const result = await engineRef.current.analyse({
          text,
          source,
          ...(fileName ? { fileName } : {}),
          ...(extractionContext ? { extractionContext } : {}),
          signal: controller.signal,
          onProgress: (prog) => {
            if (runId === activeRunIdRef.current) {
              setAnalysisProgress(prog);
            }
          },
        });
        if (runId !== activeRunIdRef.current) {
          return;
        }
        setReport(result);
        setAnalysisProgress(null);
        setInferenceState('done');
      } catch (err) {
        if (runId !== activeRunIdRef.current) {
          return;
        }
        setAnalysisProgress(null);
        if (err instanceof InferenceError && err.code === 'ABORTED') {
          setInferenceState('idle');
          return;
        }
        setInferenceState('error');
        setErrorMessage(err instanceof Error ? err.message : 'Inference failed.');
      } finally {
        if (inferAbortRef.current === controller) {
          inferAbortRef.current = null;
        }
      }
    },
    [],
  );

  const cancelAnalysis = useCallback(() => {
    activeRunIdRef.current += 1;
    inferAbortRef.current?.abort();
    setAnalysisProgress(null);
    setInferenceState('idle');
  }, []);

  const clearReport = useCallback(() => {
    activeRunIdRef.current += 1;
    inferAbortRef.current?.abort();
    setAnalysisProgress(null);
    setReport(null);
    setErrorMessage(null);
    setInferenceState('idle');
  }, []);

  return {
    enabled: EXPERIMENTAL_INFERENCE_ENABLED,
    modelState,
    downloadProgress,
    loadInfo,
    cacheStatus,
    isOnline,
    inferenceState,
    analysisProgress,
    report,
    errorMessage,
    loadModel,
    cancelLoad,
    unloadModel,
    removeModel,
    refreshCacheStatus,
    analyseText,
    cancelAnalysis,
    clearReport,
  };
}
