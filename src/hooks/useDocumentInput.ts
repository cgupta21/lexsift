import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  countTextMetrics,
  disposeExtractionWorker,
  extractDocumentWithWorker,
  formatTextMetrics,
} from '../extraction/textExtractor';
import type { ExtractionProgressEvent, ExtractionResult } from '../types/extraction';
import type { InputMode, TextMetrics } from '../types/workspace';

export interface DocumentInputState {
  mode: InputMode;
  setMode: (mode: InputMode) => void;
  textValue: string;
  setTextValue: (value: string) => void;
  extraction: ExtractionResult | null;
  extractionProgress: ExtractionProgressEvent | null;
  metrics: TextMetrics;
  formattedMetrics: string;
  handleFileSelect: (file: File | undefined) => Promise<void>;
  reprocessLastFile: () => Promise<void>;
  cancelExtraction: () => void;
  clear: () => void;
}

export function useDocumentInput(ocrEnabled = false): DocumentInputState {
  const [mode, setMode] = useState<InputMode>('text');
  const [textValue, setTextValue] = useState<string>('');
  const [extraction, setExtraction] = useState<ExtractionResult | null>(null);
  const [extractionProgress, setExtractionProgress] = useState<ExtractionProgressEvent | null>(
    null,
  );
  const fileReadIdRef = useRef<number>(0);
  const abortRef = useRef<AbortController | null>(null);
  const lastFileRef = useRef<File | undefined>(undefined);
  const ocrEnabledRef = useRef<boolean>(ocrEnabled);
  ocrEnabledRef.current = ocrEnabled;

  useEffect(() => {
    return () => {
      abortRef.current?.abort();
      disposeExtractionWorker();
    };
  }, []);

  const handleFileSelect = useCallback(async (file: File | undefined, overrideOcrEnabled?: boolean) => {
    if (!file) {
      return;
    }
    lastFileRef.current = file;
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    const readId = ++fileReadIdRef.current;
    const baseInfo = `${file.name} · ${(file.size / 1024).toFixed(1)} KB`;
    setExtractionProgress(null);
    setExtraction({
      status: 'reading',
      fileName: file.name,
      fileSizeBytes: file.size,
      extension: '',
      text: '',
      previewText: '',
      infoMessage: baseInfo,
    });

    const result = await extractDocumentWithWorker(file, {
      signal: controller.signal,
      ocrEnabled: overrideOcrEnabled ?? ocrEnabledRef.current,
      onProgress: (prog) => {
        if (readId === fileReadIdRef.current) {
          setExtractionProgress(prog);
        }
      },
    });
    if (readId !== fileReadIdRef.current) {
      return;
    }
    setExtractionProgress(null);
    setExtraction(result);
  }, []);

  const reprocessLastFile = useCallback(async () => {
    if (lastFileRef.current) {
      await handleFileSelect(lastFileRef.current, true);
    }
  }, [handleFileSelect]);

  const cancelExtraction = useCallback(() => {
    abortRef.current?.abort();
    setExtractionProgress(null);
  }, []);

  const clear = useCallback(() => {
    abortRef.current?.abort();
    if (mode === 'text') {
      setTextValue('');
    } else {
      fileReadIdRef.current += 1;
      lastFileRef.current = undefined;
      setExtractionProgress(null);
      setExtraction(null);
    }
  }, [mode]);

  const activeText = mode === 'text' ? textValue : (extraction?.text ?? '');

  const metrics = useMemo(() => countTextMetrics(activeText), [activeText]);
  const formattedMetrics = useMemo(() => formatTextMetrics(metrics), [metrics]);

  return {
    mode,
    setMode,
    textValue,
    setTextValue,
    extraction,
    extractionProgress,
    metrics,
    formattedMetrics,
    handleFileSelect,
    reprocessLastFile,
    cancelExtraction,
    clear,
  };
}
