export const MAX_IMAGE_DIMENSION = 4096;
export const MAX_IMAGE_PIXELS = 12_000_000;
export const TARGET_MIN_OCR_WIDTH = 1000;
export const TARGET_MAX_OCR_DIMENSION = 2400;

export type ImageFormat = 'png' | 'jpeg' | 'webp';

export function detectImageSignature(bytes: Uint8Array): ImageFormat | null {
  if (
    bytes.length >= 8 &&
    bytes[0] === 0x89 &&
    bytes[1] === 0x50 &&
    bytes[2] === 0x4e &&
    bytes[3] === 0x47
  ) {
    return 'png';
  }
  if (bytes.length >= 3 && bytes[0] === 0xff && bytes[1] === 0xd8 && bytes[2] === 0xff) {
    return 'jpeg';
  }
  if (
    bytes.length >= 12 &&
    bytes[0] === 0x52 && // R
    bytes[1] === 0x49 && // I
    bytes[2] === 0x46 && // F
    bytes[3] === 0x46 && // F
    bytes[8] === 0x57 && // W
    bytes[9] === 0x45 && // E
    bytes[10] === 0x42 && // B
    bytes[11] === 0x50 // P
  ) {
    return 'webp';
  }
  return null;
}

/**
 * Normalizes RGBA pixel buffer in-place to grayscale with conservative 1%-99% contrast stretch.
 */
export function normalizeGrayscaleContrast(data: Uint8ClampedArray): void {
  const pixelCount = Math.floor(data.length / 4);
  if (pixelCount === 0) {
    return;
  }

  const hist = new Uint32Array(256);
  const gray = new Uint8Array(pixelCount);

  for (let i = 0; i < pixelCount; i += 1) {
    const idx = i * 4;
    const lum = Math.round(
      0.299 * (data[idx] ?? 0) + 0.587 * (data[idx + 1] ?? 0) + 0.114 * (data[idx + 2] ?? 0),
    );
    gray[i] = lum;
    hist[lum] = (hist[lum] ?? 0) + 1;
  }

  const lowTarget = Math.max(1, Math.floor(pixelCount * 0.01));
  const highTarget = Math.max(1, Math.floor(pixelCount * 0.01));
  let cum = 0;
  let lo = 0;
  let hi = 255;

  for (let v = 0; v < 256; v += 1) {
    cum += hist[v] ?? 0;
    if (cum >= lowTarget) {
      lo = v;
      break;
    }
  }
  cum = 0;
  for (let v = 255; v >= 0; v -= 1) {
    cum += hist[v] ?? 0;
    if (cum >= highTarget) {
      hi = v;
      break;
    }
  }

  const span = hi - lo;
  for (let i = 0; i < pixelCount; i += 1) {
    const g = gray[i] ?? 0;
    const stretched =
      span > 10 ? Math.max(0, Math.min(255, Math.round(((g - lo) * 255) / span))) : g;
    const idx = i * 4;
    data[idx] = stretched;
    data[idx + 1] = stretched;
    data[idx + 2] = stretched;
    data[idx + 3] = 255;
  }
}

export async function preprocessImageBlobForOcr(blob: Blob): Promise<{
  pngBlob: Blob;
  width: number;
  height: number;
  scaleApplied: number;
}> {
  const bitmap = await createImageBitmap(blob, { imageOrientation: 'from-image' });
  try {
    const srcW = bitmap.width;
    const srcH = bitmap.height;

    if (srcW <= 0 || srcH <= 0) {
      throw new Error('Image has zero dimensions.');
    }
    if (srcW > MAX_IMAGE_DIMENSION || srcH > MAX_IMAGE_DIMENSION || srcW * srcH > MAX_IMAGE_PIXELS) {
      throw new Error(
        `Image dimensions (${String(srcW)}x${String(srcH)}) exceed safety limits (${String(MAX_IMAGE_DIMENSION)}px / 12 MP).`,
      );
    }

    let scale = 1;
    if (srcW < TARGET_MIN_OCR_WIDTH && srcH < TARGET_MIN_OCR_WIDTH) {
      scale = Math.min(2.5, TARGET_MIN_OCR_WIDTH / Math.max(1, Math.min(srcW, srcH)));
    } else if (Math.max(srcW, srcH) > TARGET_MAX_OCR_DIMENSION) {
      scale = TARGET_MAX_OCR_DIMENSION / Math.max(srcW, srcH);
    }

    const dstW = Math.max(1, Math.round(srcW * scale));
    const dstH = Math.max(1, Math.round(srcH * scale));

    if (typeof OffscreenCanvas !== 'undefined') {
      const canvas = new OffscreenCanvas(dstW, dstH);
      const ctx = canvas.getContext('2d');
      if (!ctx) {
        throw new Error('Could not initialize OffscreenCanvas 2D context for OCR preprocessing.');
      }
      ctx.fillStyle = '#ffffff';
      ctx.fillRect(0, 0, dstW, dstH);
      ctx.drawImage(bitmap, 0, 0, dstW, dstH);
      const imgData = ctx.getImageData(0, 0, dstW, dstH);
      normalizeGrayscaleContrast(imgData.data);
      ctx.putImageData(imgData, 0, 0);
      const pngBlob = await canvas.convertToBlob({ type: 'image/png' });
      return { pngBlob, width: dstW, height: dstH, scaleApplied: Math.round(scale * 100) / 100 };
    }

    if (typeof document !== 'undefined') {
      const canvas = document.createElement('canvas');
      canvas.width = dstW;
      canvas.height = dstH;
      const ctx = canvas.getContext('2d');
      if (!ctx) {
        throw new Error('Could not initialize Canvas 2D context for OCR preprocessing.');
      }
      ctx.fillStyle = '#ffffff';
      ctx.fillRect(0, 0, dstW, dstH);
      ctx.drawImage(bitmap, 0, 0, dstW, dstH);
      const imgData = ctx.getImageData(0, 0, dstW, dstH);
      normalizeGrayscaleContrast(imgData.data);
      ctx.putImageData(imgData, 0, 0);
      const pngBlob = await new Promise<Blob>((resolve, reject) => {
        canvas.toBlob((b) => {
          if (b) {
            resolve(b);
          } else {
            reject(new Error('Canvas PNG export failed.'));
          }
        }, 'image/png');
      });
      return { pngBlob, width: dstW, height: dstH, scaleApplied: Math.round(scale * 100) / 100 };
    }

    throw new Error('Neither OffscreenCanvas nor HTMLCanvasElement is available for preprocessing.');
  } finally {
    bitmap.close();
  }
}
