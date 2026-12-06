import { describe, expect, it } from 'vitest';
import parityFixtures from '../../research/fixtures/browser_parity_fixtures.json';
import { PRIMARY_CALIBRATION_CONFIG } from './modelManifest';
import {
  applyPlattCalibration,
  classifyCalibratedScore,
  cleanText,
  softmaxPair,
  validateAndAssessInput,
} from './textPreprocessor';
import { InferenceError } from '../types/inference';

describe('textPreprocessor & Python parity', () => {
  it('matches Python clean_text output across all parity fixtures', () => {
    for (const fixture of parityFixtures) {
      if ('expected_error' in fixture) {
        expect(() => validateAndAssessInput(fixture.text)).toThrowError(InferenceError);
        continue;
      }
      const cleaned = cleanText(fixture.text);
      expect(cleaned).toBe(fixture.cleaned_text);

      const safeguards = validateAndAssessInput(fixture.text);
      expect(safeguards.wordCount).toBe(fixture.word_count);

      if ('raw_logits' in fixture) {
        const [lh, la] = fixture.raw_logits as [number, number];
        const [ph, pa] = softmaxPair(lh, la);
        expect(ph).toBeCloseTo(fixture.prob_human, 5);
        expect(pa).toBeCloseTo(fixture.prob_ai, 5);

        const calP = applyPlattCalibration(lh, la, PRIMARY_CALIBRATION_CONFIG);
        expect(calP).toBeCloseTo(fixture.calibrated_prob_ai, 5);
      }
    }
  });

  it('enforces input safeguards for <50 words, 50-149 words, non-Latin script, and dialogue', () => {
    const shortText = 'One two three four five six seven eight nine ten.';
    const shortAssess = validateAndAssessInput(shortText);
    expect(shortAssess.insufficientLength).toBe(true);
    expect(classifyCalibratedScore(0.999, PRIMARY_CALIBRATION_CONFIG, shortAssess)).toBe(
      'Uncertain',
    );

    const medText = Array.from({ length: 60 }, () => 'word').join(' ');
    const medAssess = validateAndAssessInput(medText);
    expect(medAssess.insufficientLength).toBe(false);
    expect(medAssess.shortTextWarning).toBe(true);
    expect(medAssess.warnings[0]).toContain('300+ English words');

    const below300Text = Array.from({ length: 220 }, () => 'word').join(' ');
    const below300Assess = validateAndAssessInput(below300Text);
    expect(below300Assess.shortTextWarning).toBe(true);
    expect(below300Assess.warnings[0]).toContain('does not guarantee accurate classification');

    const longEnoughText = Array.from({ length: 320 }, () => 'word').join(' ');
    const longEnoughAssess = validateAndAssessInput(longEnoughText);
    expect(longEnoughAssess.shortTextWarning).toBe(false);
    expect(classifyCalibratedScore(0.99, PRIMARY_CALIBRATION_CONFIG, medAssess)).toBe('AI-like');
    expect(classifyCalibratedScore(0.1, PRIMARY_CALIBRATION_CONFIG, medAssess)).toBe('Human-like');
    expect(classifyCalibratedScore(0.5, PRIMARY_CALIBRATION_CONFIG, medAssess)).toBe('Uncertain');

    const nonLatin = Array.from({ length: 60 }, () => 'Привет').join(' ');
    const nonLatinAssess = validateAndAssessInput(nonLatin);
    expect(nonLatinAssess.unsupportedLanguage).toBe(true);
    expect(classifyCalibratedScore(0.999, PRIMARY_CALIBRATION_CONFIG, nonLatinAssess)).toBe(
      'Uncertain',
    );

    const dialogue = [
      'Alice: Did you bring the report?',
      'Bob: Yes, it is on your desk now.',
      'Alice: Thanks, let us review it together.',
      'Bob: Sounds good to me.',
    ].join('\n');
    const dlgAssess = validateAndAssessInput(dialogue);
    expect(dlgAssess.dialogueFragmentWarning).toBe(true);
    expect(classifyCalibratedScore(0.999, PRIMARY_CALIBRATION_CONFIG, dlgAssess)).toBe('Uncertain');
  });
});
