import { describe, expect, test } from "vitest";

import {
  computeFrameMetrics,
  detailSharpness,
  rgbaToLuma,
  THUMBNAIL_HEIGHT,
  THUMBNAIL_WIDTH,
  thumbnailDifference,
} from "./frame-quality";

const WIDTH = 160;
const HEIGHT = 120;

function flat(value: number): Uint8Array {
  return new Uint8Array(WIDTH * HEIGHT).fill(value);
}

function checkerboard(cell: number, low: number, high: number): Uint8Array {
  const luma = new Uint8Array(WIDTH * HEIGHT);
  for (let y = 0; y < HEIGHT; y += 1) {
    for (let x = 0; x < WIDTH; x += 1) {
      luma[y * WIDTH + x] = (Math.floor(x / cell) + Math.floor(y / cell)) % 2 === 0 ? low : high;
    }
  }
  return luma;
}

describe("rgbaToLuma", () => {
  test("weights green highest and keeps white and black at the extremes", () => {
    const rgba = new Uint8ClampedArray([
      255, 255, 255, 255, 0, 0, 0, 255, 255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255,
    ]);
    const luma = rgbaToLuma(rgba, 5, 1);
    expect(luma[0]).toBeGreaterThanOrEqual(254);
    expect(luma[1]).toBe(0);
    expect(luma[3]).toBeGreaterThan(luma[2]);
    expect(luma[2]).toBeGreaterThan(luma[4]);
  });

  test("rejects a buffer smaller than the stated size", () => {
    expect(() => rgbaToLuma(new Uint8ClampedArray(7), 2, 1)).toThrow(RangeError);
  });
});

describe("computeFrameMetrics", () => {
  test("a flat frame has zero sharpness and reports its brightness", () => {
    const metrics = computeFrameMetrics(flat(128), WIDTH, HEIGHT);
    expect(metrics.sharpness).toBe(0);
    expect(metrics.brightness).toBe(128);
    expect(metrics.clippedHighlights).toBe(0);
    expect(metrics.clippedShadows).toBe(0);
  });

  test("fine detail scores sharper than the same scene blurred", () => {
    const sharp = computeFrameMetrics(checkerboard(2, 40, 200), WIDTH, HEIGHT);
    const coarse = computeFrameMetrics(checkerboard(16, 40, 200), WIDTH, HEIGHT);
    const lowContrast = computeFrameMetrics(checkerboard(2, 120, 136), WIDTH, HEIGHT);
    expect(sharp.sharpness).toBeGreaterThan(coarse.sharpness);
    expect(sharp.sharpness).toBeGreaterThan(lowContrast.sharpness);
    expect(lowContrast.sharpness).toBeGreaterThan(0);
  });

  test("clipped fractions count blown and crushed pixels", () => {
    const luma = flat(128);
    luma.fill(255, 0, WIDTH * HEIGHT * 0.25);
    luma.fill(0, WIDTH * HEIGHT * 0.75);
    const metrics = computeFrameMetrics(luma, WIDTH, HEIGHT);
    expect(metrics.clippedHighlights).toBeCloseTo(0.25, 5);
    expect(metrics.clippedShadows).toBeCloseTo(0.25, 5);
    expect(metrics.brightness).toBeCloseTo(128, 0);
  });

  test("the thumbnail is a box average at the fixed thumbnail size", () => {
    const luma = new Uint8Array(WIDTH * HEIGHT);
    for (let y = 0; y < HEIGHT; y += 1) {
      luma.fill(y < HEIGHT / 2 ? 0 : 200, y * WIDTH, (y + 1) * WIDTH);
    }
    const { thumbnail } = computeFrameMetrics(luma, WIDTH, HEIGHT);
    expect(thumbnail).toHaveLength(THUMBNAIL_WIDTH * THUMBNAIL_HEIGHT);
    expect(thumbnail[0]).toBe(0);
    expect(thumbnail[(THUMBNAIL_HEIGHT - 1) * THUMBNAIL_WIDTH]).toBe(200);
  });

  test("accepts Uint8ClampedArray input and rejects undersized frames", () => {
    const clamped = new Uint8ClampedArray(WIDTH * HEIGHT).fill(10);
    expect(computeFrameMetrics(clamped, WIDTH, HEIGHT).brightness).toBe(10);
    expect(() => computeFrameMetrics(new Uint8Array(16), 4, 4)).toThrow(RangeError);
    expect(() => computeFrameMetrics(new Uint8Array(10), WIDTH, HEIGHT)).toThrow(RangeError);
  });
});

describe("thumbnailDifference", () => {
  test("is 0 for identical and 1 for opposite thumbnails", () => {
    const black = new Uint8Array(768);
    const white = new Uint8Array(768).fill(255);
    expect(thumbnailDifference(black, black)).toBe(0);
    expect(thumbnailDifference(black, white)).toBe(1);
  });

  test("is the normalised mean absolute difference", () => {
    const a = new Uint8Array([0, 100]);
    const b = new Uint8Array([51, 100]);
    expect(thumbnailDifference(a, b)).toBeCloseTo(51 / (2 * 255), 10);
  });

  test("rejects thumbnails of different sizes", () => {
    expect(() => thumbnailDifference(new Uint8Array(2), new Uint8Array(3))).toThrow(RangeError);
  });

  test("an empty pair has no difference", () => {
    expect(thumbnailDifference(new Uint8Array(0), new Uint8Array(0))).toBe(0);
  });
});

test("detailSharpness scores a still by its second-sharpest tile", () => {
  const flat = { luma: new Uint8Array(64 * 64).fill(128), width: 64, height: 64 };
  const checker = {
    luma: Uint8Array.from({ length: 64 * 64 }, (_, i) =>
      ((i % 64) + Math.floor(i / 64)) % 2 === 0 ? 0 : 255,
    ),
    width: 64,
    height: 64,
  };
  // One detailed tile among flat ones is a highlight, not a sharp photo.
  expect(detailSharpness([checker, flat, flat])).toBe(0);
  expect(detailSharpness([checker, checker, flat])).toBeGreaterThan(1000);
  expect(detailSharpness([flat])).toBe(0);
  expect(detailSharpness([])).toBe(0);
});
