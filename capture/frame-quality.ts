import type { FrameMetrics } from "./types";

export const THUMBNAIL_WIDTH = 32;
export const THUMBNAIL_HEIGHT = 24;
const HIGHLIGHT_CLIP_LEVEL = 250;
const SHADOW_CLIP_LEVEL = 5;

type LumaBuffer = Uint8ClampedArray | Uint8Array;

/** Rec. 601 luma from an RGBA canvas buffer, integer math to stay fast on phones. */
export function rgbaToLuma(rgba: Uint8ClampedArray | Uint8Array, width: number, height: number): Uint8Array {
  const pixelCount = width * height;
  if (rgba.length < pixelCount * 4) {
    throw new RangeError("RGBA buffer is smaller than width * height * 4");
  }
  const luma = new Uint8Array(pixelCount);
  for (let pixel = 0, offset = 0; pixel < pixelCount; pixel += 1, offset += 4) {
    luma[pixel] = (rgba[offset] * 77 + rgba[offset + 1] * 150 + rgba[offset + 2] * 29) >> 8;
  }
  return luma;
}

/**
 * Variance of the 3x3 Laplacian (kernel 0 1 0 / 1 -4 1 / 0 1 0) over the interior pixels.
 * On a 160x120 analysis frame a crisp interior scene scores in the hundreds, a motion-blurred or
 * defocused one below ~30; a flat frame scores 0.
 */
function laplacianVariance(luma: LumaBuffer, width: number, height: number): number {
  if (width < 3 || height < 3) return 0;
  let sum = 0;
  let sumSquares = 0;
  for (let y = 1; y < height - 1; y += 1) {
    const row = y * width;
    for (let x = 1; x < width - 1; x += 1) {
      const index = row + x;
      const response =
        luma[index - width] + luma[index + width] + luma[index - 1] + luma[index + 1] - 4 * luma[index];
      sum += response;
      sumSquares += response * response;
    }
  }
  const count = (width - 2) * (height - 2);
  const mean = sum / count;
  return sumSquares / count - mean * mean;
}

function boxAverage(
  luma: LumaBuffer,
  width: number,
  columns: [number, number],
  rows: [number, number],
): number {
  let total = 0;
  for (let y = rows[0]; y < rows[1]; y += 1) {
    for (let x = columns[0]; x < columns[1]; x += 1) total += luma[y * width + x];
  }
  return Math.round(total / ((rows[1] - rows[0]) * (columns[1] - columns[0])));
}

function boxRange(index: number, outputSize: number, inputSize: number): [number, number] {
  const start = Math.floor((index * inputSize) / outputSize);
  return [start, Math.max(start + 1, Math.floor(((index + 1) * inputSize) / outputSize))];
}

function boxDownsample(luma: LumaBuffer, width: number, height: number): Uint8Array {
  const thumbnail = new Uint8Array(THUMBNAIL_WIDTH * THUMBNAIL_HEIGHT);
  for (let ty = 0; ty < THUMBNAIL_HEIGHT; ty += 1) {
    const rows = boxRange(ty, THUMBNAIL_HEIGHT, height);
    for (let tx = 0; tx < THUMBNAIL_WIDTH; tx += 1) {
      thumbnail[ty * THUMBNAIL_WIDTH + tx] = boxAverage(
        luma,
        width,
        boxRange(tx, THUMBNAIL_WIDTH, width),
        rows,
      );
    }
  }
  return thumbnail;
}

export function computeFrameMetrics(luma: LumaBuffer, width: number, height: number): FrameMetrics {
  const pixelCount = width * height;
  if (pixelCount === 0 || width < THUMBNAIL_WIDTH || height < THUMBNAIL_HEIGHT) {
    throw new RangeError(`Analysis frame must be at least ${THUMBNAIL_WIDTH}x${THUMBNAIL_HEIGHT} pixels`);
  }
  if (luma.length < pixelCount) {
    throw new RangeError("Luma buffer is smaller than width * height");
  }
  let total = 0;
  let highlights = 0;
  let shadows = 0;
  for (let index = 0; index < pixelCount; index += 1) {
    const value = luma[index];
    total += value;
    if (value >= HIGHLIGHT_CLIP_LEVEL) highlights += 1;
    else if (value <= SHADOW_CLIP_LEVEL) shadows += 1;
  }
  return {
    sharpness: laplacianVariance(luma, width, height),
    brightness: total / pixelCount,
    clippedHighlights: highlights / pixelCount,
    clippedShadows: shadows / pixelCount,
    thumbnail: boxDownsample(luma, width, height),
  };
}

/** Mean absolute luma difference of two thumbnails, normalised to 0..1. */
export function thumbnailDifference(a: Uint8Array, b: Uint8Array): number {
  if (a.length !== b.length) {
    throw new RangeError("Thumbnails must have the same size");
  }
  if (a.length === 0) return 0;
  let total = 0;
  for (let index = 0; index < a.length; index += 1) total += Math.abs(a[index] - b[index]);
  return total / (a.length * 255);
}

export type LumaTile = { luma: LumaBuffer; width: number; height: number };

/**
 * Blur of a full-resolution still: the Laplacian variance of its second-sharpest tile. Blur hides
 * in a downscaled preview, and a blank wall is flat even when sharp, so the still is judged by its
 * most detailed areas at native resolution; the second-best tile ignores one lucky highlight.
 */
export function detailSharpness(tiles: readonly LumaTile[]): number {
  const scores = tiles
    .map((tile) => laplacianVariance(tile.luma, tile.width, tile.height))
    .sort((a, b) => b - a);
  return scores[1] ?? scores[0] ?? 0;
}
