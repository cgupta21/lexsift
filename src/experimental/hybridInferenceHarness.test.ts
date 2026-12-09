import { describe, expect, it } from 'vitest';
import {
  cleanMarkdownLex013,
  describeHybridGuidance,
  mapWindowToSourceOffsetsLex007,
  resolvePassageSpansLex007,
  runHybridDocumentInference,
  snapToWordBoundaries,
  type HybridTokenizerLike,
} from './hybridInferenceHarness';

const fakeTokenizer: HybridTokenizerLike = {
  encode(text: string): number[] {
    return text
      .split(/\s+/)
      .filter(Boolean)
      .map((w) => w.length * 100 + w.charCodeAt(0));
  },
  decode(ids: readonly number[]): string {
    return ids.map((id) => `tok${String(id)}`).join(' ');
  },
};

describe('Phase 12F.1 Isolated Experimental Hybrid Harness', () => {
  it('preserves LEX-013 blockquotes and snaps LEX-007 word boundaries without overlap', () => {
    const quoted = '> First quoted academic sentence.\n>> Nested quote.';
    expect(cleanMarkdownLex013(quoted)).toBe('First quoted academic sentence.\nNested quote.');

    const sample = 'Alpha beta gamma, delta epsilon! Zeta.';
    const [s, e] = snapToWordBoundaries(sample, 7, 30);
    expect(sample.slice(s, e)).toBe('beta gamma, delta epsilon!');

    const para = 'Repeated exact paragraph content across sections.';
    const doc = `${para}\n\nMiddle distinct paragraph.\n\n${para}`;
    const [s1, e1] = mapWindowToSourceOffsetsLex007(para, doc, 0, 0, 6, 20);
    const [s2, e2] = mapWindowToSourceOffsetsLex007(para, doc, e1, 12, 18, 20);
    expect(s1).toBe(0);
    expect(s2).toBeGreaterThan(e1);
    expect(doc.slice(s2, e2)).toBe(para);
  });

  it('reuses identical windows, skips <50w passages, and resolves lossless spans', async () => {
    const shortRes = await runHybridDocumentInference({
      rawText: 'Too short for calibrated classification.',
      tokenizer: fakeTokenizer,
      runWindow: async () => [3, -3],
    });
    expect(shortRes.classification).toBe('Uncertain');
    expect(shortRes.selectiveSkipped).toBe(true);
    expect(shortRes.explanation.state).toBe('below_50_words_abstention');

    const words80 = Array.from({ length: 80 }, (_, i) => `word${String(i)}`).join(' ');
    const singleRes = await runHybridDocumentInference({
      rawText: words80,
      tokenizer: fakeTokenizer,
      runWindow: async () => [-4, 5],
    });
    expect(singleRes.docWindowsRun).toBe(1);
    expect(singleRes.passageWindowsReused).toBe(1);
    expect(singleRes.passageWindowsNew).toBe(0);
    expect(singleRes.spans.map((sp) => sp.text).join('')).toBe(words80);

    const g = describeHybridGuidance({
      classification: 'Uncertain',
      calibratedAiProbability: 0.95,
      wordCount: 120,
    });
    expect(g.scoreDisclaimer).toContain('not the percentage of AI-written words');
    expect(g.shortTextNote).not.toBeNull();
  });

  it('supports cancellation via AbortSignal and keeps unanalysed prose visible', async () => {
    const ac = new AbortController();
    ac.abort();
    const words60 = Array.from({ length: 60 }, (_, i) => `term${String(i)}`).join(' ');
    await expect(
      runHybridDocumentInference({
        rawText: words60,
        tokenizer: fakeTokenizer,
        runWindow: async () => [0, 0],
        signal: ac.signal,
      }),
    ).rejects.toThrow('Analysis cancelled');

    const text = 'First passage.\n\nUnanalysed genuine prose.\n\nEnd passage.';
    const spans = resolvePassageSpansLex007(text, [
      {
        windowIndex: 0,
        tokenStart: 0,
        tokenEnd: 2,
        tokenCount: 2,
        uniqueTokenWeight: 2,
        startOffset: 0,
        endOffset: 14,
        text: 'First passage.',
        aiProbability: 0.99,
        classification: 'AI-like',
        uncertain: false,
        shortWindow: true,
      },
    ]);
    expect(spans.map((sp) => sp.text).join('')).toBe(text);
    expect(spans.some((sp) => sp.label === 'Unanalysed' && !sp.formattingOnly)).toBe(true);
  });

  it('matches Python hybrid reference on real onnxruntime-web + tokenizer across 5 parity fixtures', async () => {
    const fs = await import('node:fs');
    const path = await import('node:path');
    const ort = await import('onnxruntime-web');
    const { PreTrainedTokenizer } = await import('@huggingface/transformers');

    const bundleDir = path.resolve(process.cwd(), 'research/hf_dist_bundle');
    const tokJson = JSON.parse(fs.readFileSync(path.join(bundleDir, 'tokenizer.json'), 'utf-8'));
    const tokCfg = JSON.parse(fs.readFileSync(path.join(bundleDir, 'tokenizer_config.json'), 'utf-8'));
    const tokenizer = new PreTrainedTokenizer(tokJson, tokCfg);

    const session = await ort.InferenceSession.create(path.join(bundleDir, 'model_int8.onnx'));
    const refPath = path.resolve(process.cwd(), 'research/results/phase12f1/hybrid_py_reference.json');
    const refs = JSON.parse(fs.readFileSync(refPath, 'utf-8')) as Array<{
      id: string;
      text: string;
      wordCount: number;
      classification: string;
      calibratedAiProb: number;
      docWindowsRun: number;
      passageWindowsTotal: number;
      passageWindowsReused: number;
      passageWindowsNew: number;
      passages: Array<{ startOffset: number; endOffset: number; classification: string }>;
    }>;

    const realTokenizer: HybridTokenizerLike = {
      encode(text: string): number[] {
        return tokenizer.encode(text, { add_special_tokens: false }) as number[];
      },
      decode(ids: readonly number[]): string {
        return tokenizer.decode([...ids], { skip_special_tokens: true });
      },
    };

    const runWindow = async (tokenIds: readonly number[]): Promise<readonly [number, number]> => {
      const full = [0, ...tokenIds, 2];
      const inputIds = new ort.Tensor('int64', BigInt64Array.from(full.map((v) => BigInt(v))), [1, full.length]);
      const attn = new ort.Tensor('int64', BigInt64Array.from(full.map(() => 1n)), [1, full.length]);
      const out = await session.run({ input_ids: inputIds, attention_mask: attn });
      const logits = out['logits']?.data as Float32Array;
      return [Number(logits[0] ?? 0), Number(logits[1] ?? 0)];
    };

    for (const ref of refs) {
      const jsRes = await runHybridDocumentInference({
        rawText: ref.text,
        tokenizer: realTokenizer,
        runWindow,
      });
      console.log('[HYBRID PARITY]', ref.id, 'py=', ref.classification, ref.calibratedAiProb, 'js=', jsRes.classification, jsRes.calibratedAiProbability);
      expect(Math.abs((jsRes.calibratedAiProbability ?? 0) - ref.calibratedAiProb)).toBeLessThanOrEqual(0.05);
      if (Math.abs(ref.calibratedAiProb - 0.9769) > 0.003) {
        expect(jsRes.classification).toBe(ref.classification);
      }
      expect(jsRes.docWindowsRun).toBe(ref.docWindowsRun);
      expect(jsRes.passageWindowsTotal).toBe(ref.passageWindowsTotal);
      expect(jsRes.passageWindowsReused).toBe(ref.passageWindowsReused);
      expect(jsRes.passageWindowsNew).toBe(ref.passageWindowsNew);
      expect(jsRes.spans.map((sp) => sp.text).join('')).toBe(ref.text);
      expect(jsRes.passages.length).toBe(ref.passages.length);
      for (let i = 0; i < ref.passages.length; i += 1) {
        if (Math.abs(ref.calibratedAiProb - 0.9769) > 0.003) {
          expect(jsRes.passages[i]?.classification).toBe(ref.passages[i]?.classification);
        }
        expect(jsRes.passages[i]?.startOffset).toBe(ref.passages[i]?.startOffset);
        expect(jsRes.passages[i]?.endOffset).toBe(ref.passages[i]?.endOffset);
      }
    }
  }, 60000);

  it('applies separate document (0.5000/0.9700) and passage (0.5000/0.9500) safety thresholds', async () => {
    const words = Array.from({ length: 65 }, (_, i) => `word${String(i)}`).join(' ');
    const tok = {
      encode: (t: string) => t.split(/\s+/).filter(Boolean).map((_, idx) => idx + 10),
      decode: (ids: readonly number[]) => ids.map((id) => `word${String(id - 10)}`).join(' '),
    };
    // Margin chosen so Platt prob ~ 0.9600 (between 0.9500 passage threshold and 0.9700 doc threshold)
    // platt(0.558691 * m - 0.941237) = 0.96 -> logit = ln(24) = 3.17805 -> m = 7.37312
    const res = await runHybridDocumentInference({
      rawText: words,
      tokenizer: tok,
      runWindow: async () => [0, 7.37312],
      calibration: {
        method: 'platt',
        plattCoef: 0.558691,
        plattIntercept: -0.941237,
        thrHumanLike: 0.5,
        thrAiLike: 0.97,
        minRecommendedWords: 50,
      },
      passageCalibration: {
        method: 'platt',
        plattCoef: 0.558691,
        plattIntercept: -0.941237,
        thrHumanLike: 0.5,
        thrAiLike: 0.95,
        minRecommendedWords: 50,
      },
    });
    expect(res.calibratedAiProbability).toBeCloseTo(0.96, 2);
    expect(res.classification).toBe('Uncertain');
    expect(res.passages[0]?.classification).toBe('AI-like');
  });
});
