import type { ParagraphKind, ParagraphMapping } from '../types/extraction';

function decodeBasicEntities(text: string): string {
  const named: Record<string, string> = {
    '&amp;': '&',
    '&lt;': '<',
    '&gt;': '>',
    '&quot;': '"',
    '&#39;': "'",
    '&apos;': "'",
    '&nbsp;': ' ',
  };
  return text
    .replace(/&(amp|lt|gt|quot|apos|nbsp|#39);/g, (m) => named[m] ?? m)
    .replace(/&#(\d+);/g, (_, dec: string) => String.fromCodePoint(Number.parseInt(dec, 10)))
    .replace(/&#x([0-9a-fA-F]+);/g, (_, hex: string) =>
      String.fromCodePoint(Number.parseInt(hex, 16)),
    );
}

function stripTagsToPlainText(htmlFragment: string): string {
  return decodeBasicEntities(htmlFragment.replace(/<[^>]+>/g, ' '))
    .replace(/\s+/g, ' ')
    .trim();
}

export interface ParsedDocxStructure {
  readonly text: string;
  readonly paragraphs: readonly ParagraphMapping[];
}

/**
 * Parses Mammoth HTML into safe plain-text paragraphs (headings, paragraphs, list items, table rows)
 * without using innerHTML or DOM execution.
 */
export function parseMammothHtml(html: string): ParsedDocxStructure {
  const paragraphs: ParagraphMapping[] = [];
  const blockRegex = /<(h[1-6]|p|li|tr)\b[^>]*>([\s\S]*?)<\/\1>/gi;

  // Track table-nested <p> so we don't duplicate table cell text both as <p> and <tr>
  const withoutTableInnerP = html.replace(/<tr\b[^>]*>([\s\S]*?)<\/tr>/gi, (rowHtml) => {
    const cells: string[] = [];
    const cellRegex = /<(?:td|th)\b[^>]*>([\s\S]*?)<\/(?:td|th)>/gi;
    let cellMatch = cellRegex.exec(rowHtml);
    while (cellMatch !== null) {
      const cellText = stripTagsToPlainText(cellMatch[1] ?? '');
      if (cellText) {
        cells.push(cellText);
      }
      cellMatch = cellRegex.exec(rowHtml);
    }
    return `<tr>${cells.join(' | ')}</tr>`;
  });

  const chunks: string[] = [];
  let offset = 0;
  let match = blockRegex.exec(withoutTableInnerP);

  while (match !== null) {
    const tag = (match[1] ?? 'p').toLowerCase();
    const rawInner = match[2] ?? '';
    const plain = stripTagsToPlainText(rawInner);
    if (plain.length > 0) {
      const kind: ParagraphKind = tag.startsWith('h')
        ? 'heading'
        : tag === 'li'
          ? 'list-item'
          : tag === 'tr'
            ? 'table-row'
            : 'paragraph';

      if (chunks.length > 0) {
        offset += 2; // "\n\n" separator
      }
      const startOffset = offset;
      const endOffset = startOffset + plain.length;
      paragraphs.push({
        id: `p-${String(paragraphs.length + 1)}`,
        kind,
        startOffset,
        endOffset,
        text: plain,
      });
      chunks.push(plain);
      offset = endOffset;
    }
    match = blockRegex.exec(withoutTableInnerP);
  }

  return {
    text: chunks.join('\n\n'),
    paragraphs,
  };
}
