import {
  InferenceError,
  type CalibrationConfig,
  type ClassificationLabel,
} from '../types/inference';

function decodeHtmlEntities(input: string): string {
  const named: Record<string, string> = {
    '&amp;': '&',
    '&lt;': '<',
    '&gt;': '>',
    '&quot;': '"',
    '&#39;': "'",
    '&apos;': "'",
    '&nbsp;': '\u00a0',
  };
  return input
    .replace(/&(amp|lt|gt|quot|apos|nbsp|#39);/g, (m) => named[m] ?? m)
    .replace(/&#(\d+);/g, (_, dec: string) => String.fromCodePoint(Number.parseInt(dec, 10)))
    .replace(/&#x([0-9a-fA-F]+);/g, (_, hex: string) =>
      String.fromCodePoint(Number.parseInt(hex, 16)),
    );
}

/**
 * Replicates Fakespot's utils.py clean_markdown() + clean_text() preprocessing.
 */
export function cleanMarkdown(mdText: string): string {
  let out = mdText;
  out = out.replace(/```[\s\S]*?```/g, '');
  out = out.replace(/`[^`]*`/g, '');
  out = out.replace(/!\[.*?\]\(.*?\)/g, '');
  out = out.replace(/\[([^\]]+)\]\(.*?\)/g, '$1');
  out = out.replace(/(\*\*|__)(.*?)\1/g, '$2');
  out = out.replace(/(\*|_)(.*?)\1/g, '$2');
  out = out.replace(/#+ /g, '');
  out = out.replace(/^>.*$/gm, '');
  out = out.replace(/^(\s*[-*+]|\d+\.)\s+/gm, '');
  out = out.replace(/^\s*[-*_]{3,}\s*$/gm, '');
  out = out.replace(/\|.*?\|/g, '');
  out = out.replace(/<.*?>/g, '');
  return decodeHtmlEntities(out);
}

export function cleanText(text: string): string {
  let t = cleanMarkdown(text);
  t = t.replaceAll('\n', ' ').replaceAll('\t', ' ').replaceAll('^M', ' ').replaceAll('\r', ' ');
  t = t.replaceAll(' ,', ',');
  return t.replace(/ +/g, ' ').trim();
}

export interface InputSafeguardResult {
  readonly cleanedText: string;
  readonly wordCount: number;
  readonly insufficientLength: boolean;
  readonly shortTextWarning: boolean;
  readonly unsupportedLanguage: boolean;
  readonly dialogueFragmentWarning: boolean;
  readonly warnings: readonly string[];
}

function isUnsupportedNonLatinScript(text: string): boolean {
  const letters = text.match(/\p{L}/gu);
  if (!letters || letters.length === 0) {
    return false;
  }
  const latinLetters = text.match(/\p{Script=Latin}/gu)?.length ?? 0;
  return latinLetters / letters.length < 0.85;
}

function isDialogueOrShortFragment(rawText: string): boolean {
  const lines = rawText
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter((line) => line.length > 0);

  if (lines.length < 3) {
    return false;
  }

  const speakerLines = lines.filter((line) => /^(?:#?[A-Za-z0-9_ .-]{1,24}#?:)\s+\S/.test(line)).length;
  if (speakerLines / lines.length >= 0.5) {
    return true;
  }

  if (lines.length >= 5) {
    const shortLines = lines.filter((line) => line.split(/\s+/).length <= 4).length;
    if (shortLines / lines.length >= 0.7) {
      return true;
    }
  }

  return false;
}

export function validateAndAssessInput(rawText: string): InputSafeguardResult {
  if (!rawText.trim()) {
    throw new InferenceError('INVALID_INPUT', 'Input text cannot be empty.');
  }

  const cleanedText = cleanText(rawText.trim());
  if (!cleanedText) {
    throw new InferenceError(
      'INVALID_INPUT',
      'Input contained only markup or whitespace with no analyzable text.',
    );
  }

  const wordCount = cleanedText.split(/\s+/u).filter(Boolean).length;
  const insufficientLength = wordCount < 50;
  const shortTextWarning = wordCount >= 50 && wordCount < 300;
  const unsupportedLanguage = isUnsupportedNonLatinScript(cleanedText);
  const dialogueFragmentWarning = isDialogueOrShortFragment(rawText);

  const warnings: string[] = [];
  if (insufficientLength) {
    warnings.push(
      `Insufficient text (${String(wordCount)} words). Minimum 50 words required for a calibrated classification; 300+ English words recommended (longer text does not guarantee accurate classification).`,
    );
  } else if (shortTextWarning) {
    warnings.push(
      `Short text (${String(wordCount)} words). 300+ English words recommended for more reliable analysis; longer text does not guarantee accurate classification.`,
    );
  }

  if (unsupportedLanguage) {
    warnings.push('Unsupported or predominantly non-Latin script detected (English-first scope).');
  }

  if (dialogueFragmentWarning) {
    warnings.push(
      'Dialogue or short-fragment structure detected; classifier false-positive risk is elevated.',
    );
  }

  return {
    cleanedText,
    wordCount,
    insufficientLength,
    shortTextWarning,
    unsupportedLanguage,
    dialogueFragmentWarning,
    warnings,
  };
}

export function softmaxPair(logitHuman: number, logitAi: number): readonly [number, number] {
  const maxLogit = Math.max(logitHuman, logitAi);
  const eH = Math.exp(logitHuman - maxLogit);
  const eA = Math.exp(logitAi - maxLogit);
  const sum = eH + eA;
  return [eH / sum, eA / sum];
}

export function applyPlattCalibration(
  logitHuman: number,
  logitAi: number,
  config: CalibrationConfig,
): number {
  const coef = config.plattCoef ?? 1.0;
  const intercept = config.plattIntercept ?? 0.0;
  const z = coef * (logitAi - logitHuman) + intercept;
  return 1 / (1 + Math.exp(-z));
}

export function classifyCalibratedScore(
  calibratedAiProb: number,
  config: CalibrationConfig,
  safeguards: InputSafeguardResult,
): ClassificationLabel {
  if (
    safeguards.insufficientLength ||
    safeguards.unsupportedLanguage ||
    safeguards.dialogueFragmentWarning
  ) {
    return 'Uncertain';
  }
  if (calibratedAiProb >= config.thrAiLike) {
    return 'AI-like';
  }
  if (calibratedAiProb <= config.thrHumanLike) {
    return 'Human-like';
  }
  return 'Uncertain';
}
