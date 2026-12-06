export const MAX_ZIP_ENTRIES = 5000;
export const MAX_ZIP_DECOMPRESSED_BYTES = 50 * 1024 * 1024; // 50 MiB safety ceiling
export const MAX_ZIP_COMPRESSION_RATIO = 100;

export interface ZipInspectionResult {
  readonly entryCount: number;
  readonly totalUncompressedBytes: number;
  readonly totalCompressedBytes: number;
  readonly hasDocumentXml: boolean;
}

export function validatePdfSignature(bytes: Uint8Array): boolean {
  const limit = Math.min(bytes.length, 1024);
  for (let i = 0; i <= limit - 5; i += 1) {
    if (
      bytes[i] === 0x25 && // %
      bytes[i + 1] === 0x50 && // P
      bytes[i + 2] === 0x44 && // D
      bytes[i + 3] === 0x46 && // F
      bytes[i + 4] === 0x2d // -
    ) {
      return true;
    }
  }
  return false;
}

export function validateZipSignature(bytes: Uint8Array): boolean {
  return (
    bytes.length >= 4 &&
    bytes[0] === 0x50 && // P
    bytes[1] === 0x4b && // K
    (bytes[2] === 0x03 || bytes[2] === 0x05) &&
    (bytes[3] === 0x04 || bytes[3] === 0x06)
  );
}

/**
 * Inspects ZIP End-of-Central-Directory & Central Directory headers without inflating entries
 * to detect malformed archives, non-DOCX ZIPs, and ZIP bombs.
 */
export function inspectDocxZipArchive(buffer: ArrayBuffer): ZipInspectionResult {
  const bytes = new Uint8Array(buffer);
  if (!validateZipSignature(bytes)) {
    throw new Error('File signature does not match a valid ZIP/DOCX archive.');
  }

  const view = new DataView(buffer);
  const minEocdOffset = Math.max(0, bytes.length - 65_557);
  let eocdOffset = -1;

  for (let i = bytes.length - 22; i >= minEocdOffset; i -= 1) {
    if (view.getUint32(i, true) === 0x06054b50) {
      eocdOffset = i;
      break;
    }
  }

  if (eocdOffset === -1) {
    throw new Error('Malformed DOCX archive: missing End-of-Central-Directory record.');
  }

  const entryCount = view.getUint16(eocdOffset + 10, true);
  const cdSize = view.getUint32(eocdOffset + 12, true);
  const cdOffset = view.getUint32(eocdOffset + 16, true);

  if (entryCount > MAX_ZIP_ENTRIES) {
    throw new Error(`DOCX archive exceeds maximum entry limit (${String(MAX_ZIP_ENTRIES)}).`);
  }

  if (cdOffset + cdSize > bytes.length) {
    throw new Error('Malformed DOCX archive: Central Directory extends past end of file.');
  }

  let cursor = cdOffset;
  let totalUncompressedBytes = 0;
  let totalCompressedBytes = 0;
  let hasDocumentXml = false;
  const decoder = new TextDecoder('utf-8');

  for (let i = 0; i < entryCount; i += 1) {
    if (cursor + 46 > bytes.length || view.getUint32(cursor, true) !== 0x02014b50) {
      throw new Error('Malformed DOCX archive: invalid Central Directory entry.');
    }

    const compressedSize = view.getUint32(cursor + 20, true);
    const uncompressedSize = view.getUint32(cursor + 24, true);
    const nameLen = view.getUint16(cursor + 28, true);
    const extraLen = view.getUint16(cursor + 30, true);
    const commentLen = view.getUint16(cursor + 32, true);

    if (cursor + 46 + nameLen > bytes.length) {
      throw new Error('Malformed DOCX archive: truncated entry filename.');
    }

    const name = decoder.decode(bytes.subarray(cursor + 46, cursor + 46 + nameLen));
    if (name === 'word/document.xml') {
      hasDocumentXml = true;
    }

    totalCompressedBytes += compressedSize;
    totalUncompressedBytes += uncompressedSize;

    if (totalUncompressedBytes > MAX_ZIP_DECOMPRESSED_BYTES) {
      throw new Error(
        'DOCX archive exceeds the 50 MiB decompressed size safety limit (possible ZIP bomb).',
      );
    }

    cursor += 46 + nameLen + extraLen + commentLen;
  }

  if (
    totalUncompressedBytes > 1024 * 1024 &&
    totalCompressedBytes > 0 &&
    totalUncompressedBytes / totalCompressedBytes > MAX_ZIP_COMPRESSION_RATIO
  ) {
    throw new Error(
      'DOCX archive compression ratio exceeds 100:1 safety limit (possible ZIP bomb).',
    );
  }

  if (!hasDocumentXml) {
    throw new Error('Archive is not a valid DOCX document (missing word/document.xml).');
  }

  return {
    entryCount,
    totalUncompressedBytes,
    totalCompressedBytes,
    hasDocumentXml,
  };
}
