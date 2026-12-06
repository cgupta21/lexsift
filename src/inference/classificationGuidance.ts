import type { ExtendedDetectionReport } from '../inference/browserInferenceEngine';
import { PRIMARY_CALIBRATION_CONFIG } from './modelManifest';

export interface ClassificationGuidance {
  readonly thresholdBandText: string;
  readonly explanation: string;
  readonly borderlineNote: string | null;
}

const BORDERLINE_MARGIN = 0.05;

export function describeClassificationGuidance(
  report: Pick<
    ExtendedDetectionReport,
    | 'classification'
    | 'aiLikeScore'
    | 'heterogeneous'
    | 'extractionQualityDegraded'
    | 'tokenCoverage'
    | 'warnings'
  >,
  wordCount: number,
): ClassificationGuidance {
  const thrAi = PRIMARY_CALIBRATION_CONFIG.thrAiLike;
  const thrHuman = PRIMARY_CALIBRATION_CONFIG.thrHumanLike;
  const thresholdBandText = `Thresholds: Human-like <= ${thrHuman.toFixed(4)} · Uncertain ${thrHuman.toFixed(4)}–${thrAi.toFixed(4)} · AI-like >= ${thrAi.toFixed(4)}`;

  const p = report.aiLikeScore;
  const pStr = p !== null ? p.toFixed(4) : '—';
  const lowCoverage =
    report.tokenCoverage !== undefined && report.tokenCoverage.coverageRatio < 0.75;
  const hasNonLatinWarning = report.warnings.some((w) =>
    w.toLowerCase().includes('non-latin'),
  );

  // Check non-threshold safeguards first so we never imply a borderline score when another safeguard caused abstention
  if (wordCount < PRIMARY_CALIBRATION_CONFIG.minRecommendedWords) {
    return {
      thresholdBandText,
      explanation: `Abstention safeguard: input has ${String(wordCount)} words (minimum 50 required for a calibrated verdict).`,
      borderlineNote: null,
    };
  }
  if (hasNonLatinWarning) {
    return {
      thresholdBandText,
      explanation:
        'Abstention safeguard: predominantly non-Latin script detected (English-first calibration scope).',
      borderlineNote: null,
    };
  }
  if (report.extractionQualityDegraded) {
    return {
      thresholdBandText,
      explanation:
        'Abstention safeguard: document extraction coverage or OCR confidence is degraded.',
      borderlineNote: null,
    };
  }
  if (lowCoverage) {
    return {
      thresholdBandText,
      explanation:
        'Abstention safeguard: fewer than 75% of document tokens fit within the 120-window analysis limit.',
      borderlineNote: null,
    };
  }
  if (report.heterogeneous) {
    return {
      thresholdBandText,
      explanation:
        'Abstention safeguard: mixed passage signals detected across windows; whole-document verdict withheld.',
      borderlineNote: null,
    };
  }

  let borderlineNote: string | null = null;
  if (p !== null) {
    if (Math.abs(p - thrAi) <= BORDERLINE_MARGIN) {
      borderlineNote = `Borderline score near the AI-like threshold (${thrAi.toFixed(4)}); treat this likelihood signal cautiously.`;
    } else if (Math.abs(p - thrHuman) <= BORDERLINE_MARGIN) {
      borderlineNote = `Borderline score near the Human-like threshold (${thrHuman.toFixed(4)}); treat this likelihood signal cautiously.`;
    }
  }

  if (report.classification === 'Uncertain') {
    return {
      thresholdBandText,
      explanation: `Calibrated AI-like likelihood (${pStr}) falls inside the uncertain band (${thrHuman.toFixed(4)} < p < ${thrAi.toFixed(4)}), so LEXSIFT withholds a binary verdict.`,
      borderlineNote,
    };
  }

  if (report.classification === 'AI-like') {
    return {
      thresholdBandText,
      explanation: `Calibrated AI-like likelihood (${pStr}) meets or exceeds the AI-like threshold (${thrAi.toFixed(4)}). Likelihood scores are not percentages of AI-written text.`,
      borderlineNote,
    };
  }

  return {
    thresholdBandText,
    explanation: `Calibrated AI-like likelihood (${pStr}) is at or below the Human-like threshold (${thrHuman.toFixed(4)}). Likelihood scores are not percentages of AI-written text.`,
    borderlineNote,
  };
}
