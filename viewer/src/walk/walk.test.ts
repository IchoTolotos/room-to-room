import { expect, test } from "vitest";

import { easeInOut, glideSeconds, levelStep, MIN_WALK_METRES, Walk } from "./walk";
import type { WalkableGrid } from "./walkable-area";

/**
 * A 4 × 3 m room, y up, cells of 10 cm: walkable everywhere except a 1 m wall stub at z 2..3,
 * x 1.5..1.6 (columns are z, rows are x). Floor at 0, eye at 1.6.
 */
function room(): WalkableGrid {
  const columns = 40;
  const rows = 30;
  const clearance = new Uint8Array(columns * rows).fill(1);
  for (let row = 15; row < 16; row++)
    for (let column = 20; column < 30; column++) clearance[row * columns + column] = 0;
  return {
    kind: "grid",
    up: { axis: 1, sign: 1 },
    ceiling: 2.6,
    cell: 0.1,
    originA: 0,
    originB: 0,
    columns,
    rows,
    clearance,
    floor: 0,
    eye: 1.6,
    eyeMin: 0.6,
    eyeMax: 2.1,
  };
}

/** Positions to the centimetre: moves add up in small steps. */
function rounded(point: number[] | null): number[] | null {
  return point && point.map((value) => Math.round(value * 100) / 100);
}

test("a move inside the area goes all the way; the eye stays between its heights", () => {
  const walk = new Walk(room());
  expect(rounded(walk.clamp([1, 1.6, 1], [1, 5, 2]))).toEqual([1, 2.1, 2]);
  expect(rounded(walk.clamp([1, 1.6, 1], [1, -3, 1]))).toEqual([1, 0.6, 1]);
});

test("a move into a wall stops before it and slides along it", () => {
  const walk = new Walk(room());
  // Straight at the stub (x 1.5..1.6): stops short.
  const [x] = walk.clamp([1, 1.6, 2.5], [2, 1.6, 2.5]);
  expect(x).toBeLessThan(1.5);
  expect(x).toBeGreaterThan(1.4);
  // Diagonally into it: the free axis still moves.
  const [, , z] = walk.clamp([1.45, 1.6, 2.5], [1.8, 1.6, 2.9]);
  expect(z).toBeCloseTo(2.9, 5);
  // Out of the room: never past its edge.
  const [outX] = walk.clamp([2.9, 1.6, 1], [5, 1.6, 1]);
  expect(outX).toBeLessThan(3);
});

test("a pose outside the grid cannot move or glide through a wall to rejoin it", () => {
  const walk = new Walk(room());
  expect(walk.clamp([1.55, 1.6, 2.5], [1, 1.6, 2.5])).toEqual([1.55, 1.6, 2.5]);
  expect(walk.target([1.55, 1.6, 2.5], [-1, 0, 0], [1, 0, 2.5])).toBeNull();
});

test("a long drag and a tap cannot skip a single fine cell", () => {
  const area = room();
  area.cell = 0.02;
  const walk = new Walk(area);
  expect(walk.clamp([0.01, 1.6, 0.51], [6.01, 1.6, 0.51])[0]).toBeLessThan(0.3);
  expect(walk.target([0.01, 1.6, 0.51], [1, 0, 0], [0.57, 0, 0.51])?.[0]).toBeLessThan(0.3);
});

test("two touching wall corners leave no diagonal passage", () => {
  const area = room();
  area.clearance[9 * area.columns + 10] = 0;
  area.clearance[10 * area.columns + 9] = 0;
  const walk = new Walk(area);
  const end = walk.clamp([0.79, 1.6, 0.79], [1.21, 1.6, 1.21]);
  expect(end[0]).toBeLessThan(1);
  expect(end[2]).toBeLessThan(1);
  expect(walk.target([0.79, 1.6, 0.79], [1, 0, 1], [1.21, 0, 1.21])?.[0]).toBeLessThan(1);
});

test("a tap on the floor leads there at eye height", () => {
  const walk = new Walk(room());
  expect(walk.target([1, 1.6, 1], [0, -1, 1], [1, 0, 2.2])).toEqual([1, 1.6, 2.2]);
});

test("a tap on a wall stops on the camera's side of the wall", () => {
  const walk = new Walk(room());
  const target = walk.target([0.5, 1.6, 2.5], [1, 0, 0], [1.55, 1.2, 2.5]);
  expect(target?.[0]).toBeLessThan(1.5);
  expect(target?.[0]).toBeGreaterThan(1.4);
});

test("a tap on furniture leads to the walkable spot beneath the hit", () => {
  const walk = new Walk(room());
  expect(walk.target([1, 1.6, 1], [0, -1, 1], [1, 0.8, 2.2])).toEqual([1, 1.6, 2.2]);
});

test("a tap behind an obstacle glides only up to it, never through it", () => {
  const walk = new Walk(room());
  // The floor beyond the stub (x 1.5..1.6 at z 2.5) is standable, but the straight line crosses it.
  const target = walk.target([1, 1.6, 2.5], [1, -1.6, 0], [2, 0, 2.5]);
  expect(target?.[0]).toBeLessThan(1.5);
  expect(target?.[0]).toBeGreaterThan(1.4);
  expect(target?.[2]).toBeCloseTo(2.5, 5);
  // Pressed against the stub already, a tap beyond it moves nothing.
  expect(walk.target([1.45, 1.6, 2.5], [1, -1.6, 0], [2, 0, 2.5])).toBeNull();
});

test("a tap without a surface takes the ray's meeting with the floor; up into the void, nothing", () => {
  const walk = new Walk(room());
  const target = walk.target([1, 1.6, 1], [0, -1.6, 1], null);
  expect(target?.[2]).toBeCloseTo(2, 5);
  expect(walk.target([1, 1.6, 1], [0, 1, 1], null)).toBeNull();
});

test("a tap right in front of the camera or far off the area does nothing", () => {
  const walk = new Walk(room());
  expect(walk.target([1, 1.6, 1], [0, -1, 0], [1, 0, 1 + MIN_WALK_METRES / 2])).toBeNull();
  expect(walk.target([1, 1.6, 1], [1, -1, 0], [8, 0, 1])).toBeNull();
});

test("glides take longer for longer walks within bounds, easing in and out", () => {
  expect(glideSeconds(0.1)).toBe(0.4);
  expect(glideSeconds(1.8)).toBe(1);
  expect(glideSeconds(10)).toBe(1.4);
  expect(easeInOut(0)).toBe(0);
  expect(easeInOut(0.5)).toBe(0.5);
  expect(easeInOut(1)).toBe(1);
  expect(easeInOut(0.1)).toBeLessThan(0.1);
});

test("keyboard steps stay level: they follow the heading, and up is straight up", () => {
  const round = (point: number[]): number[] => point.map((value) => Math.round(value * 1000) / 1000 + 0);
  // Facing -z (no turn): forward is -z, right is +x.
  expect(round(levelStep({ right: 0, up: 0, forward: 1 }, 0))).toEqual([0, 0, -1]);
  expect(round(levelStep({ right: 1, up: 0, forward: 0 }, 0))).toEqual([1, 0, 0]);
  // Turned a quarter to the left (yaw +90°): forward is -x.
  expect(round(levelStep({ right: 0, up: 0, forward: 1 }, Math.PI / 2))).toEqual([-1, 0, 0]);
  expect(round(levelStep({ right: 0, up: 0.5, forward: 0 }, 1.2))).toEqual([0, 0.5, 0]);
});
