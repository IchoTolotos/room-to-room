// How blurred a photo is, judged by the photo against itself (no-reference blur, Crete et al.
// 2007): blur it once more with a 9-pixel box filter and measure how much of its pixel-to-pixel
// variation survives. A sharp photo loses most of it; a photo already smeared by motion or defocus
// barely changes. The score compares the photo with its own edges, so a plain white wall with a
// few crisp edges scores as sharp, unlike a variance-of-Laplacian measure, which reads plain
// surfaces as blurry. The worse of the two axes counts, so motion blur along one axis is caught.

export type RgbImage = { width: number; height: number; data: Uint8Array };

/** A blur score above this is a smeared photo; sharp phone photos score about 0.3–0.5. */
export const MAX_BLUR = 0.6;

const BOX_RADIUS = 4;
/**
 * Below this mean pixel-to-pixel variation (luma levels) a photo holds too little structure to
 * show blur at all (a blank, evenly lit wall): it scores 0, no evidence of blur.
 */
const MIN_VARIATION = 0.05;

function lumaOf(image: RgbImage): Float32Array {
  const { width, height, data } = image;
  if (data.length < width * height * 3) throw new RangeError("RGB buffer is smaller than width * height * 3");
  const luma = new Float32Array(width * height);
  for (let pixel = 0, offset = 0; pixel < luma.length; pixel += 1, offset += 3) {
    luma[pixel] =
      0.299 * (data[offset] as number) +
      0.587 * (data[offset + 1] as number) +
      0.114 * (data[offset + 2] as number);
  }
  return luma;
}

/** Blur along one axis: the share of variation a box blur does not remove, and that variation. */
function axisBlur(
  luma: Float32Array,
  width: number,
  height: number,
  horizontal: boolean,
): { blur: number; variation: number } {
  const length = horizontal ? width : height;
  const lines = horizontal ? height : width;
  const line = new Float32Array(length);
  const blurred = new Float32Array(length);
  const taps = 2 * BOX_RADIUS + 1;
  let variation = 0;
  let removed = 0;
  for (let l = 0; l < lines; l += 1) {
    for (let i = 0; i < length; i += 1) line[i] = luma[horizontal ? l * width + i : i * width + l] as number;
    // Running box sum, edges clamped.
    let sum = 0;
    for (let i = -BOX_RADIUS; i <= BOX_RADIUS; i += 1)
      sum += line[Math.min(length - 1, Math.max(0, i))] as number;
    for (let i = 0; i < length; i += 1) {
      blurred[i] = sum / taps;
      sum +=
        (line[Math.min(length - 1, i + BOX_RADIUS + 1)] as number) -
        (line[Math.max(0, i - BOX_RADIUS)] as number);
    }
    for (let i = 1; i < length; i += 1) {
      const original = Math.abs((line[i] as number) - (line[i - 1] as number));
      const reblurred = Math.abs((blurred[i] as number) - (blurred[i - 1] as number));
      variation += original;
      removed += Math.max(0, original - reblurred);
    }
  }
  const mean = variation / (lines * Math.max(1, length - 1));
  return { blur: variation > 0 ? (variation - removed) / variation : 0, variation: mean };
}

/** 0 (sharp) to 1 (fully smeared); 0 for a photo with no structure to judge. */
export function blurScore(image: RgbImage): number {
  if (image.width < 2 * BOX_RADIUS + 2 || image.height < 2 * BOX_RADIUS + 2) {
    throw new RangeError(`An image of ${image.width}x${image.height} is too small to judge blur`);
  }
  const luma = lumaOf(image);
  const across = axisBlur(luma, image.width, image.height, true);
  const down = axisBlur(luma, image.width, image.height, false);
  if ((across.variation + down.variation) / 2 < MIN_VARIATION) return 0;
  return Math.round(Math.max(across.blur, down.blur) * 1000) / 1000;
}
