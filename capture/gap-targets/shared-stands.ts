// Places filmed from the same stand spot that fit one frame from there are one card
//: the photographer does one thing, so the list shows one item.

import type { RoomGrid, Vec3 } from "./grid";
import { type GapTarget, STAND_ZONE_M, type StandSpot } from "./model";

/**
 * What one photo frames from where the photographer stands. The phone's main camera sees about 71 x 57
 * degrees in landscape (fx 2792 at 4032 x 3024); the places must sit inside with about 5 degrees to
 * spare at every edge, so a hand that aims a little off still gets them all.
 */
const FRAME_ACROSS_DEG = 60;
const FRAME_UP_DEG = 45;

/** Two stand spots are one when they lie within the stand zone of each other at the same eye height. */
export function sameStandSpot(a: StandSpot, b: StandSpot): boolean {
  return (
    a.eyeHeightM === b.eyeHeightM && Math.hypot(a.eye[0] - b.eye[0], a.eye[2] - b.eye[2]) <= STAND_ZONE_M
  );
}

function unit(v: Vec3): Vec3 {
  const n = Math.hypot(...v);
  return [v[0] / n, v[1] / n, v[2] / n];
}

function dot(a: Vec3, b: Vec3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function degrees(radians: number): number {
  return (radians * 180) / Math.PI;
}

function spread(values: readonly number[]): number {
  return Math.max(...values) - Math.min(...values);
}

/**
 * Whether all cells fit one frame from the eye: seen by a level-held phone (not rolled) aimed at
 * their middle, the cell centres spread at most a frame across and up, so an aim between them
 * frames them all.
 */
export function fitsOneFrame(grid: RoomGrid, cells: readonly number[], eye: Vec3): boolean {
  const centers = cells.map((cell) => grid.center(cell));
  const sum = centers.reduce<Vec3>((s, c) => [s[0] + c[0], s[1] + c[1], s[2] + c[2]], [0, 0, 0]);
  const n = centers.length;
  const forward = unit([sum[0] / n - eye[0], sum[1] / n - eye[1], sum[2] / n - eye[2]]);
  const right = unit([-forward[2], 0, forward[0]]);
  const up: Vec3 = [
    right[1] * forward[2] - right[2] * forward[1],
    right[2] * forward[0] - right[0] * forward[2],
    right[0] * forward[1] - right[1] * forward[0],
  ];
  const across: number[] = [];
  const high: number[] = [];
  for (const c of centers) {
    const d: Vec3 = [c[0] - eye[0], c[1] - eye[1], c[2] - eye[2]];
    const depth = dot(d, forward);
    if (depth <= 0) return false;
    across.push(degrees(Math.atan(dot(d, right) / depth)));
    high.push(degrees(Math.atan(dot(d, up) / depth)));
  }
  return spread(across) <= FRAME_ACROSS_DEG && spread(high) <= FRAME_UP_DEG;
}

type Build = (cells: number[]) => GapTarget | null;

/** The union of two places as one, when it fits one frame from the stand spot it gets. */
function merged(grid: RoomGrid, a: GapTarget, b: GapTarget, build: Build): GapTarget | null {
  const cells = [...a.cells, ...b.cells].sort((x, y) => x - y);
  const union = build(cells);
  if (!union || !fitsOneFrame(grid, cells, (union.stands[0] as StandSpot).eye)) return null;
  return union;
}

/**
 * Joins places that share a stand spot and fit one frame from it, best place first. `build` turns
 * cells into a target (shape, ranking and stand spots), or null when no spot sees enough of them.
 */
export function joinSharedStands(grid: RoomGrid, targets: readonly GapTarget[], build: Build): GapTarget[] {
  const joined: GapTarget[] = [];
  for (const target of targets) {
    const stand = target.stands[0] as StandSpot;
    let placed = false;
    for (let i = 0; i < joined.length && !placed; i += 1) {
      const group = joined[i] as GapTarget;
      const union = sameStandSpot(group.stands[0] as StandSpot, stand)
        ? merged(grid, group, target, build)
        : null;
      if (union) {
        joined[i] = union;
        placed = true;
      }
    }
    if (!placed) joined.push(target);
  }
  return joined.sort((a, b) => b.score - a.score || (a.cells[0] as number) - (b.cells[0] as number));
}
