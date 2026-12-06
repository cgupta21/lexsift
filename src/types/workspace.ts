export type ViewId = 'detector' | 'method' | 'benchmarks' | 'engine';

export type InputMode = 'text' | 'file';

export interface TextMetrics {
  words: number;
  characters: number;
}
