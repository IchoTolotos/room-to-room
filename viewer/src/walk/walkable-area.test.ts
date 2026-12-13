import { expect, test } from "vitest";

import { decodeSpz, type SplatCloud } from "./splat-cloud";
import { Walk } from "./walk";
import { deriveWalkableArea, type WalkableGrid } from "./walkable-area";

/** One splat: where, how opaque (0–255) and how large (its largest radius, in metres). */
type Splat = { at: [number, number, number]; opacity?: number; scale?: number };

/** A solid surface sampled every 5 cm: a box spanning `from` to `to` (one side may be flat). */
function surface(from: [number, number, number], to: [number, number, number]): Splat[] {
  const splats: Splat[] = [];
  const steps = from.map((start, axis) => Math.max(1, Math.round((to[axis] - start) / 0.05)));
  for (let i = 0; i <= steps[0]; i++) {
    for (let j = 0; j <= steps[1]; j++) {
      for (let k = 0; k <= steps[2]; k++) {
        splats.push({
          at: [
            from[0] + ((to[0] - from[0]) * i) / steps[0],
            from[1] + ((to[1] - from[1]) * j) / steps[1],
            from[2] + ((to[2] - from[2]) * k) / steps[2],
          ],
        });
      }
    }
  }
  return splats;
}

function cloud(splats: Splat[]): SplatCloud {
  return {
    count: splats.length,
    positions: Float32Array.from(splats.flatMap((splat) => splat.at)),
    opacity: Uint8Array.from(splats.map((splat) => splat.opacity ?? 255)),
    maxScale: Float32Array.from(splats.map((splat) => splat.scale ?? 0.02)),
  };
}

const CEILING = 2.6;

/**
 * Two rooms side by side, y up: x from 0 to 8, z from 0 to 4, a wall at x = 4 with a 1 m doorway
 * (z 1.5 to 2.5), and a table in the first room. `openSide` leaves the outer wall at z = 4 out.
 */
function apartment({ openSide = false } = {}): Splat[] {
  const walls = [
    ...surface([0, 0, 0], [8, CEILING, 0]),
    ...surface([0, 0, 0], [0, CEILING, 4]),
    ...surface([8, 0, 0], [8, CEILING, 4]),
    ...(openSide ? [] : surface([0, 0, 4], [8, CEILING, 4])),
    ...surface([4, 0, 0], [4, CEILING, 1.5]),
    ...surface([4, 0, 2.5], [4, CEILING, 4]),
    ...surface([4, 2.05, 1.5], [4, CEILING, 2.5]),
  ];
  // A sideboard, 1 × 1 m and 0.8 m high.
  const sideboard = surface([1.5, 0, 1.5], [2.5, 0.8, 2.5]);
  return [
    ...surface([0, 0, 0], [8, 0, 4]),
    ...surface([0, CEILING, 0], [8, CEILING, 4]),
    ...walls,
    ...sideboard,
  ];
}

const START: [number, number, number] = [1, 1.6, 1];
const UP = { axis: 1, sign: 1 } as const;

function grid(result: ReturnType<typeof deriveWalkableArea>): WalkableGrid {
  if (!result.ok) throw new Error(`No walkable area: ${result.reason}`);
  return result.area;
}

test("the floor, the ceiling and the eye heights come from the splats", () => {
  const area = grid(deriveWalkableArea(cloud(apartment()), START, UP));
  expect(area.floor).toBeCloseTo(0, 1);
  expect(area.ceiling).toBeCloseTo(CEILING, 1);
  expect(area.eye).toBeCloseTo(1.6, 5);
  expect(area.eyeMin).toBeCloseTo(0.6, 1);
  expect(area.eyeMax).toBeCloseTo(2.1, 1);
});

test("walks and glides stop on both sides of a partition and go through the doorway", () => {
  const walk = new Walk(grid(deriveWalkableArea(cloud(apartment()), START, UP)));
  // Horizontal coordinates are (z, x) for a y-up model.
  expect(walk.canStand(1, 1)).toBe(true);
  expect(walk.canStand(2, 6)).toBe(true);
  expect(walk.canStand(2, 2)).toBe(true);
  expect(walk.canStand(0.5, 4)).toBe(false);
  expect(walk.clamp([1, 1.6, 0.5], [6, 1.6, 0.5])[0]).toBeLessThan(3.95);
  expect(walk.clamp([6, 1.6, 0.5], [1, 1.6, 0.5])[0]).toBeGreaterThan(4.05);
  expect(walk.target([1, 1.6, 0.5], [1, 0, 0], [6, 0, 0.5])?.[0]).toBeLessThan(3.95);
  expect(walk.canStand(2, -0.5)).toBe(false);
  expect(walk.canStand(4.5, 2)).toBe(false);
  expect(walk.target([1, 1.6, 2], [1, -1, 0], [6, 0, 2])).toEqual([6, 1.6, 2]);
  const nearOuterWall = walk.clamp([1, 1.6, 2], [-1, 1.6, 2])[0];
  // The wall cell and the clearance cell are both off limits.
  expect(nearOuterWall).toBeGreaterThanOrEqual(0.2);
  expect(nearOuterWall).toBeLessThan(0.25);
});

test("fringe outside the outer walls and huge haze blobs are hidden; the room is kept", () => {
  const splats = [
    ...apartment(),
    { at: [-0.8, 1, 2] as [number, number, number], opacity: 40, scale: 0.1 },
    { at: [3, 1, 5] as [number, number, number] },
    { at: [3, -1, 2] as [number, number, number] },
    { at: [2, 1.2, 3] as [number, number, number], scale: 1.5 },
  ];
  const result = deriveWalkableArea(cloud(splats), START, UP);
  if (!result.ok) throw new Error(result.reason);
  const fringe = [splats.length - 4, splats.length - 3, splats.length - 2, splats.length - 1];
  expect(Array.from(result.hidden)).toEqual(fringe);
  expect(result.count).toBe(splats.length);
});

test("an open space has no walking area", () => {
  const result = deriveWalkableArea(cloud(apartment({ openSide: true })), START, UP);
  expect(result).toMatchObject({ ok: false, reason: "open_boundary" });
});

test("too few splats to find walls leaves walking disabled", () => {
  const result = deriveWalkableArea(cloud(surface([0, 0, 0], [1, 0, 1])), START, UP);
  expect(result).toMatchObject({ ok: false, reason: "too_few_splats" });
});

test("a camera inside a wall cannot walk out through either side", () => {
  expect(deriveWalkableArea(cloud(apartment()), [4, 1.6, 0.5], UP)).toEqual({
    ok: false,
    reason: "start_blocked",
  });
});

/** An SPZ v2 payload (gunzipped) for `splats`: 12 fractional position bits, no spherical harmonics. */
function spzPayload(splats: Splat[]): Uint8Array {
  const count = splats.length;
  const bytes = new Uint8Array(16 + count * (9 + 1 + 3 + 3 + 3));
  const view = new DataView(bytes.buffer);
  view.setUint32(0, 0x5053474e, true);
  view.setUint32(4, 2, true);
  view.setUint32(8, count, true);
  bytes[12] = 0;
  bytes[13] = 12;
  splats.forEach((splat, index) => {
    splat.at.forEach((value, axis) => {
      const fixed = Math.round(value * 4096) & 0xffffff;
      const at = 16 + index * 9 + axis * 3;
      bytes[at] = fixed & 0xff;
      bytes[at + 1] = (fixed >> 8) & 0xff;
      bytes[at + 2] = (fixed >> 16) & 0xff;
    });
    bytes[16 + count * 9 + index] = splat.opacity ?? 255;
    const scale = Math.round((Math.log(splat.scale ?? 0.02) + 10) * 16);
    bytes.fill(scale, 16 + count * 13 + index * 3, 16 + count * 13 + index * 3 + 3);
  });
  return bytes;
}

test("an SPZ payload reads back as positions, opacity and the largest radius", () => {
  const read = decodeSpz(
    spzPayload([{ at: [1.5, -0.25, 3] }, { at: [-2, 0.5, 0], opacity: 40, scale: 0.5 }]),
  );
  expect(read.count).toBe(2);
  expect(Array.from(read.positions)).toEqual([1.5, -0.25, 3, -2, 0.5, 0]);
  expect(Array.from(read.opacity)).toEqual([255, 40]);
  // Radii are stored as 1/16 steps of their logarithm.
  expect(read.maxScale[0]).toBeCloseTo(0.02, 2);
  expect(read.maxScale[1]).toBeCloseTo(0.5, 1);
});

test("anything but an SPZ v2 or v3 payload is refused", () => {
  const payload = spzPayload([{ at: [0, 0, 0] }]);
  new DataView(payload.buffer).setUint32(4, 1, true);
  expect(() => decodeSpz(payload)).toThrow("Unsupported SPZ version 1");
  expect(() => decodeSpz(new Uint8Array(32))).toThrow("Not an SPZ payload");
});
