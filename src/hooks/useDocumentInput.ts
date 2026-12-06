import { useCallback, useMemo, useRef, useState } from 'react';
import {
  countTextMetrics,
  extractLocalDocument,
  formatTextMetrics,
} from '../extraction/textExtractor';
import type { ExtractionResult } from '../types/extraction';
import type { InputMode, TextMetrics } from '../types/workspace';

export interface DocumentInputState {
  mode: InputMode;
  setMode: (mode: InputMode) => void;
  textValue: string;
  setTextValue: (value: string) => void;
  extraction: ExtractionResult | null;
  metrics: TextMetrics;
  formattedMetrics: string;
  handleFileSelect: (file: File | undefined) => Promise<void>;
  clear: () => void;
}

export function useDocumentInput(): DocumentInputState {
  const [mode, setMode] = useState<InputMode>('text');
  const [textValue, setTextValue] = useState<string>('');
  const [extraction, setExtraction] = useState<ExtractionResult | null>(null);
  const fileReadIdRef = useRef<number>(0);

  const handleFileSelect = useCallback(async (file: File | undefined) => {
    if (!file) {
      return;
    }
    const readId = ++fileReadIdRef.current;
    const baseInfo = `${file.name} · ${(file.size / 1024).toFixed(1)} KB`;
    setExtraction({
      status: 'reading',
      fileName: file.name,
      fileSizeBytes: file.size,
      extension: '',
      text: '',
      previewText: '',
      infoMessage: baseInfo,
    });

    const result = await extractLocalDocument(file);
    if (readId !== fileReadIdRef.current) {
      return;
    }
    setExtraction(result);
  }, []);

  const clear = useCallback(() => {
    if (mode === 'text') {
      setTextValue('');
    } else {
      fileReadIdRef.current += 1;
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
    metrics,
    formattedMetrics,
    handleFileSelect,
    clear,
  };
}
