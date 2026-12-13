// Blind cells grouped into places, one per thing to film, and each place's shape: its box, the
// side it opens to and whether it sits under something.

import { CELL_M, type RoomGrid, type Vec3 } from "./grid";
import { ENOUGH_SHARE, FACE_NEIGHBOURS, type GapTarget, MERGE_M, type StateMap } from "./model";

/**
 * A cell lies under something when a surface is measured at most this far above it (10 cells, 1 m):
 * low enough that the photographer has to get down to look under it.
 */
const UNDER_CELLS = 10;

export type Box = { min: Vec3; max: Vec3 };

const NEIGHBOURS_26: readonly (readonly [number, number, number])[] = [-1, 0, 1].flatMap((dy) =>
  [-1, 0, 1].flatMap((dz) => [-1, 0, 1].map((dx) => [dx, dy, dz] as const)),
);

/** Groups cells into connected clusters (26-neighbourhood), in a fixed order. */
export function clusters(grid: RoomGrid, cells: Int32Array): number[][] {
  const member = new Set(cells);
  const seen = new Set<number>();
  const out: number[][] = [];
  for (const start of cells) {
    if (seen.has(start)) continue;
    const group: number[] = [];
    const queue = [start];
    seen.add(start);
    while (queue.length > 0) {
      const cell = queue.pop() as number;
      group.push(cell);
      const next = NEIGHBOURS_26.map((step) => grid.neighbour(cell, step)).filter(
        (n) => n >= 0 && member.has(n) && !seen.has(n),
      );
      for (const n of next) seen.add(n);
      queue.push(...next);
    }
    out.push(group.sort((a, b) => a - b));
  }
  return out;
}

export function boxOf(grid: RoomGrid, cells: readonly number[]): Box {
  const min: Vec3 = [Infinity, Infinity, Infinity];
  const max: Vec3 = [-Infinity, -Infinity, -Infinity];
  for (const cell of cells) {
    const c = grid.center(cell);
    for (let axis = 0; axis < 3; axis += 1) {
      min[axis] = Math.min(min[axis] as number, (c[axis] as number) - CELL_M / 2);
      max[axis] = Math.max(max[axis] as number, (c[axis] as number) + CELL_M / 2);
    }
  }
  return { min, max };
}

function boxGap(a: Box, b: Box): number {
  let gap = 0;
  for (let axis = 0; axis < 3; axis += 1) {
    const d = Math.max(
      (a.min[axis] as number) - (b.max[axis] as number),
      (b.min[axis] as number) - (a.max[axis] as number),
      0,
    );
    gap += d * d;
  }
  return Math.sqrt(gap);
}

/** Whether some cell of one group lies within MERGE_M (plus a cell) of some cell of the other. */
function cellsClose(a: readonly Vec3[], b: readonly Vec3[]): boolean {
  const limit = (MERGE_M + CELL_M) ** 2;
  return a.some((p) => b.some((q) => (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 + (p[2] - q[2]) ** 2 <= limit));
}

/** Single-link merge: clusters whose nearest cells are closer than MERGE_M become one place. */
export function mergeClose(grid: RoomGrid, groups: number[][]): number[][] {
  const parent = groups.map((_, i) => i);
  const find = (i: number): number => {
    while (parent[i] !== i) i = parent[i] = parent[parent[i] as number] as number;
    return i;
  };
  const boxes = groups.map((group) => boxOf(grid, group));
  const centers = groups.map((group) => group.map((cell) => grid.center(cell)));
  for (let a = 0; a < groups.length; a += 1) {
    for (let b = a + 1; b < groups.length; b += 1) {
      if (find(a) === find(b) || boxGap(boxes[a] as Box, boxes[b] as Box) > MERGE_M) continue;
      if (cellsClose(centers[a] as Vec3[], centers[b] as Vec3[])) parent[find(b)] = find(a);
    }
  }
  const merged = new Map<number, number[]>();
  groups.forEach((group, i) => {
    const root = find(i);
    merged.set(root, [...(merged.get(root) ?? []), ...group]);
  });
  return [...merged.values()].map((group) => group.sort((a, b) => a - b));
}

/**
 * A place cut in two along its longer floor axis, at its middle cell: the cells before that cell's
 * slab, and the rest (so a slab of cells is never cut). Null when every cell lies in one slab.
 */
export function halves(grid: RoomGrid, cells: readonly number[]): [number[], number[]] | null {
  const { min, max } = boxOf(grid, cells);
  const axis = max[0] - min[0] >= max[2] - min[2] ? 0 : 2;
  const along = (cell: number): number => grid.coords(cell)[axis] as number;
  const sorted = [...cells].sort((a, b) => along(a) - along(b) || a - b);
  const middle = along(sorted[Math.floor(sorted.length / 2)] as number);
  let low = sorted.filter((cell) => along(cell) < middle);
  let high = sorted.filter((cell) => along(cell) >= middle);
  if (low.length === 0) {
    low = sorted.filter((cell) => along(cell) <= middle);
    high = sorted.filter((cell) => along(cell) > middle);
  }
  if (low.length === 0 || high.length === 0) return null;
  return [low.sort((a, b) => a - b), high.sort((a, b) => a - b)];
}

export type PlaceShape = Pick<
  GapTarget,
  "center" | "boxMin" | "boxMax" | "openDir" | "midHeightM" | "topHeightM" | "under"
>;

type Openings = { ox: number; oz: number; openUp: number; covered: number };

/** Adds one cell's empty neighbours (the sides it opens to) and whether a surface hangs over it. */
function addOpenings(grid: RoomGrid, states: StateMap, cell: number, into: Openings): void {
  for (const step of FACE_NEIGHBOURS) {
    const next = grid.neighbour(cell, step);
    if (next < 0 || states[next] !== 1) continue;
    into.ox += step[0];
    into.oz += step[2];
    if (step[1] > 0) into.openUp += 1;
  }
  for (let up = 1; up <= UNDER_CELLS; up += 1) {
    const above = grid.neighbour(cell, [0, up, 0]);
    if (above < 0) break;
    if (states[above] === 2) {
      into.covered += 1;
      break;
    }
  }
}

export function describe(grid: RoomGrid, states: StateMap, cells: readonly number[]): PlaceShape {
  const { min, max } = boxOf(grid, cells);
  const center: Vec3 = [0, 0, 0];
  const openings: Openings = { ox: 0, oz: 0, openUp: 0, covered: 0 };
  for (const cell of cells) {
    const c = grid.center(cell);
    center[0] += c[0];
    center[1] += c[1];
    center[2] += c[2];
    addOpenings(grid, states, cell, openings);
  }
  center[0] /= cells.length;
  center[1] /= cells.length;
  center[2] /= cells.length;
  const { ox, oz, openUp, covered } = openings;
  const horizontal = Math.hypot(ox, oz);
  const openDir: [number, number] | null =
    horizontal > 0 && horizontal * 2 >= openUp ? [ox / horizontal, oz / horizontal] : null;
  const midHeightM = center[1] - grid.floorY;
  const topHeightM = max[1] - grid.floorY;
  return {
    center,
    boxMin: min,
    boxMax: max,
    openDir,
    midHeightM,
    topHeightM,
    under: covered >= ENOUGH_SHARE * cells.length,
  };
}
