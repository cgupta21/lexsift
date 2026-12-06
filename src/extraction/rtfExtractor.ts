import type { ParagraphMapping } from '../types/extraction';

const MAX_RTF_NESTING = 64;

const IGNORED_DESTINATIONS = new Set([
  'fonttbl',
  'colortbl',
  'stylesheet',
  'info',
  'pict',
  'object',
  'objdata',
  'fldinst',
  'header',
  'footer',
  'headerl',
  'headerr',
  'headerf',
  'footerl',
  'footerr',
  'footerf',
  'footnote',
  'xe',
  'tc',
  'rxe',
  'bkmkstart',
  'bkmkend',
  'datastore',
  'themedata',
  'colorschememapping',
  'latentstyles',
  'xmlopen',
]);

export function validateRtfSignature(text: string): boolean {
  return text.trimStart().startsWith('{\\rtf');
}

export interface RtfExtractionOutput {
  readonly text: string;
  readonly paragraphs: readonly ParagraphMapping[];
  readonly warnings: readonly string[];
  readonly unsupportedContent: readonly string[];
}

/**
 * Bounded, safe local RTF plain-text extractor.
 * Supports Unicode (\uN), hex escapes (\'hh), paragraphs (\par/\line), tabs,
 * and skips destination/binary/embedded object groups safely.
 */
export function extractRtfText(rawRtf: string): RtfExtractionOutput {
  if (!validateRtfSignature(rawRtf)) {
    throw new Error('File signature does not match a valid RTF document ({\\rtf).');
  }

  const stack: Array<{ uc: number; skip: boolean }> = [{ uc: 1, skip: false }];
  let out = '';
  let i = 0;
  let skippedEmbedded = false;
  const len = rawRtf.length;

  while (i < len) {
    const ch = rawRtf[i] ?? '';
    const state = stack[stack.length - 1] ?? { uc: 1, skip: false };

    if (ch === '{') {
      if (stack.length >= MAX_RTF_NESTING) {
        throw new Error(`RTF group nesting exceeded safety limit (${String(MAX_RTF_NESTING)}).`);
      }
      stack.push({ uc: state.uc, skip: state.skip });
      i += 1;
      continue;
    }

    if (ch === '}') {
      if (stack.length > 1) {
        stack.pop();
      }
      i += 1;
      continue;
    }

    if (ch === '\r' || ch === '\n') {
      i += 1;
      continue;
    }

    if (ch === '\\') {
      i += 1;
      if (i >= len) {
        break;
      }
      const next = rawRtf[i] ?? '';

      if (next === '*' && stack.length > 1) {
        const top = stack[stack.length - 1];
        if (top) {
          top.skip = true;
        }
        i += 1;
        continue;
      }

      if (next === '\\' || next === '{' || next === '}') {
        if (!state.skip) {
          out += next;
        }
        i += 1;
        continue;
      }

      if (next === '~') {
        if (!state.skip) {
          out += ' ';
        }
        i += 1;
        continue;
      }

      if (next === "'" && i + 2 < len) {
        const hex = rawRtf.slice(i + 1, i + 3);
        const code = Number.parseInt(hex, 16);
        if (!state.skip && Number.isFinite(code)) {
          out += String.fromCharCode(code);
        }
        i += 3;
        continue;
      }

      // Parse control word
      const wordMatch = /^([a-zA-Z]+)(-?\d+)? ?/.exec(rawRtf.slice(i));
      if (!wordMatch) {
        i += 1;
        continue;
      }

      const word = wordMatch[1] ?? '';
      const paramStr = wordMatch[2];
      const param = paramStr !== undefined ? Number.parseInt(paramStr, 10) : null;
      i += wordMatch[0].length;

      if (word === 'bin' && param !== null && param > 0) {
        skippedEmbedded = true;
        i += param;
        continue;
      }

      if (IGNORED_DESTINATIONS.has(word)) {
        if (word === 'pict' || word === 'object' || word === 'objdata') {
          skippedEmbedded = true;
        }
        const top = stack[stack.length - 1];
        if (top) {
          top.skip = true;
        }
        continue;
      }

      if (state.skip) {
        continue;
      }

      if (word === 'uc' && param !== null) {
        const top = stack[stack.length - 1];
        if (top) {
          top.uc = Math.max(0, param);
        }
      } else if (word === 'u' && param !== null) {
        const codePoint = param < 0 ? param + 65536 : param;
        out += String.fromCodePoint(codePoint);
        // Skip uc replacement characters
        let skipLeft = state.uc;
        while (skipLeft > 0 && i < len) {
          const c = rawRtf[i] ?? '';
          if (c === '\\' && rawRtf[i + 1] === "'" && i + 3 < len) {
            i += 4;
          } else if (c === '{' || c === '}') {
            break;
          } else {
            i += 1;
          }
          skipLeft -= 1;
        }
      } else if (word === 'par' || word === 'line') {
        out += '\n\n';
      } else if (word === 'tab') {
        out += '\t';
      }
      continue;
    }

    if (!state.skip) {
      out += ch;
    }
    i += 1;
  }

  const lines = out
    .split(/\n{2,}/)
    .map((line) => line.replace(/[ \t]+/g, ' ').trim())
    .filter((line) => line.length > 0);

  const paragraphs: ParagraphMapping[] = [];
  let offset = 0;
  for (const line of lines) {
    if (paragraphs.length > 0) {
      offset += 2;
    }
    const startOffset = offset;
    const endOffset = startOffset + line.length;
    paragraphs.push({
      id: `p-${String(paragraphs.length + 1)}`,
      kind: 'paragraph',
      startOffset,
      endOffset,
      text: line,
    });
    offset = endOffset;
  }

  const warnings: string[] = [];
  const unsupportedContent: string[] = [];
  if (skippedEmbedded) {
    unsupportedContent.push('embedded-objects');
    warnings.push('Embedded binary objects or pictures in RTF were skipped.');
  }

  return {
    text: lines.join('\n\n'),
    paragraphs,
    warnings,
    unsupportedContent,
  };
}
