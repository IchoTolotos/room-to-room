import { expect, test } from "vitest";

import { blurScore, MAX_BLUR, type RgbImage } from "./blur";

const WIDTH = 240;
const HEIGHT = 320;

/** A plain white wall with a few crisp dark edges (a socket, a tile joint), or nothing at all. */
function plainWall(withEdges: boolean): RgbImage {
  const data = new Uint8Array(WIDTH * HEIGHT * 3).fill(235);
  if (withEdges) {
    for (let y = 0; y < HEIGHT; y += 1) {
      for (let x = 0; x < WIDTH; x += 1) {
        const socket = x >= 100 && x < 130 && y >= 140 && y < 170;
        const joint = x === 60 || y === 80;
        if (socket || joint) data.fill(60, (y * WIDTH + x) * 3, (y * WIDTH + x) * 3 + 3);
      }
    }
  }
  return { width: WIDTH, height: HEIGHT, data };
}

/** The image smeared sideways over `length` pixels, as a fast pan does. */
function motionBlurred(image: RgbImage, length: number): RgbImage {
  const data = new Uint8Array(image.data.length);
  for (let y = 0; y < HEIGHT; y += 1) {
    for (let x = 0; x < WIDTH; x += 1) {
      for (let channel = 0; channel < 3; channel += 1) {
        let sum = 0;
        for (let k = 0; k < length; k += 1)
          sum += image.data[(y * WIDTH + Math.min(WIDTH - 1, x + k)) * 3 + channel] as number;
        data[(y * WIDTH + x) * 3 + channel] = Math.round(sum / length);
      }
    }
  }
  return { width: WIDTH, height: HEIGHT, data };
}

test("a plain wall with a few crisp edges is sharp", () => {
  expect(blurScore(plainWall(true))).toBeLessThan(MAX_BLUR);
});

test("the same wall smeared by motion is blurry, the more the further it smeared", () => {
  const sharp = blurScore(plainWall(true));
  const slight = blurScore(motionBlurred(plainWall(true), 8));
  expect(slight).toBeGreaterThan(sharp);
  // A pan smearing it over 30 of 240 pixels: what counts as a smeared photo.
  expect(blurScore(motionBlurred(plainWall(true), 30))).toBeGreaterThan(MAX_BLUR);
});

test("a blank wall shows no evidence of blur", () => {
  expect(blurScore(plainWall(false))).toBe(0);
});
