import { describe, expect, it } from 'vitest';
import { describeClassificationGuidance } from './classificationGuidance';

describe('describeClassificationGuidance', () => {
  it('explains scores immediately above and below thresholds with borderline guidance', () => {
    const justAi = describeClassificationGuidance(
      {
        classification: 'AI-like',
        aiLikeScore: 0.9769,
        heterogeneous: false,
        extractionQualityDegraded: false,
        warnings: [],
      },
      350,
    );
    expect(justAi.explanation).toContain('0.9769');
    expect(justAi.borderlineNote).toContain('Borderline');

    const justBelowAi = describeClassificationGuidance(
      {
        classification: 'Uncertain',
        aiLikeScore: 0.9768,
        heterogeneous: false,
        extractionQualityDegraded: false,
        warnings: [],
      },
      350,
    );
    expect(justBelowAi.explanation).toContain('uncertain band');
    expect(justBelowAi.borderlineNote).toContain('0.9769');

    const justHuman = describeClassificationGuidance(
      {
        classification: 'Human-like',
        aiLikeScore: 0.2907,
        heterogeneous: false,
        extractionQualityDegraded: false,
        warnings: [],
      },
      350,
    );
    expect(justHuman.explanation).toContain('0.2907');
    expect(justHuman.borderlineNote).toContain('0.2907');

    const justAboveHuman = describeClassificationGuidance(
      {
        classification: 'Uncertain',
        aiLikeScore: 0.2908,
        heterogeneous: false,
        extractionQualityDegraded: false,
        warnings: [],
      },
      350,
    );
    expect(justAboveHuman.explanation).toContain('uncertain band');
    expect(justAboveHuman.borderlineNote).toContain('0.2907');
  });

  it('does not imply a borderline classification when abstention is caused by another safeguard', () => {
    const shortAbstain = describeClassificationGuidance(
      {
        classification: 'Uncertain',
        aiLikeScore: 0.97,
        heterogeneous: false,
        extractionQualityDegraded: false,
        warnings: [],
      },
      25,
    );
    expect(shortAbstain.explanation).toContain('minimum 50 required');
    expect(shortAbstain.borderlineNote).toBeNull();

    const mixedAbstain = describeClassificationGuidance(
      {
        classification: 'Uncertain',
        aiLikeScore: 0.95,
        heterogeneous: true,
        extractionQualityDegraded: false,
        warnings: [],
      },
      400,
    );
    expect(mixedAbstain.explanation).toContain('mixed passage signals');
    expect(mixedAbstain.borderlineNote).toBeNull();
  });
});
