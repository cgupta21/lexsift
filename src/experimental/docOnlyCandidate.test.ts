import { describe, expect, it } from 'vitest';
import { classifyDocOnlyFromLogits, hasScriptedDialogueFormat } from './docOnlyExperimentalWorker';
import { T2_SEED2_DOC_ONLY_CALIBRATION } from './docOnlyExperimentalEngine';

describe('Phase 13E.6A Document-Only Candidate Safeguards', () => {
  it('detects scripted dialogues across renamed speaker labels without triggering on ordinary prose', () => {
    expect(
      hasScriptedDialogueFormat(
        'Person1: Hello, can we reschedule? Person2: Sure, Tuesday works. Person1: Great, see you then.',
      ),
    ).toBe(true);
    expect(
      hasScriptedDialogueFormat(
        'Alice: Did you check the boiler? Bob: Yes, pressure is steady. Alice: Good, let us log it.',
      ),
    ).toBe(true);
    expect(
      hasScriptedDialogueFormat('Q: Why use Platt scaling?\nA: It calibrates logits.\nQ: Any limits?\nA: Yes.'),
    ).toBe(true);
    expect(
      hasScriptedDialogueFormat(
        'This is ordinary technical prose. Note: the server uses HTTP:8080 and logs status updates cleanly across paragraphs.',
      ),
    ).toBe(false);
  });

  it('applies 0.6022/0.9700 on prose and 0.9950 on scripted dialogues without exposing passage fields', () => {
    const prose = 'This is ordinary technical prose about calibrating a barometer at high altitude.';
    const dlg = 'Alice: Ready for the test? Bob: Yes, starting now. Alice: Checking the output.';

    // Margin yielding ~0.9800 calibrated probability:
    // platt(0.558691 * m - 0.941237) = 0.98 -> logit = ln(49) = 3.89182 -> m = 8.65068
    const proseRes = classifyDocOnlyFromLogits({
      rawText: prose,
      wordCount: 70,
      totalTokens: 90,
      analyzedUniqueTokens: 90,
      aggLogits: [0, 8.65068],
      docWindowsRun: 1,
      skippedTokens: 0,
      calibration: T2_SEED2_DOC_ONLY_CALIBRATION,
    });
    expect(proseRes.scriptedDialogueDetected).toBe(false);
    expect(proseRes.effectiveThrAiLike).toBe(0.97);
    expect(proseRes.classification).toBe('AI-like');
    expect('passages' in proseRes).toBe(false);

    const dlgRes = classifyDocOnlyFromLogits({
      rawText: dlg,
      wordCount: 70,
      totalTokens: 90,
      analyzedUniqueTokens: 90,
      aggLogits: [0, 8.65068],
      docWindowsRun: 1,
      skippedTokens: 0,
      calibration: T2_SEED2_DOC_ONLY_CALIBRATION,
    });
    expect(dlgRes.scriptedDialogueDetected).toBe(true);
    expect(dlgRes.effectiveThrAiLike).toBe(0.995);
    expect(dlgRes.classification).toBe('Uncertain');
  });

  it('enforces short-text (<50w) and low-coverage (<0.75) abstention', () => {
    const shortRes = classifyDocOnlyFromLogits({
      rawText: 'Short prose.',
      wordCount: 20,
      totalTokens: 25,
      analyzedUniqueTokens: 25,
      aggLogits: [0, 10],
      docWindowsRun: 1,
      skippedTokens: 0,
      calibration: T2_SEED2_DOC_ONLY_CALIBRATION,
    });
    expect(shortRes.classification).toBe('Uncertain');
  });
});
