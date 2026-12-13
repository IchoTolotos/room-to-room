// Where a visitor may walk in a scanned space, derived from the splats alone, and which splats
// are fringe outside the space's outer walls. Every threshold is relative to the scan's own
// density (a typical floor cell's splat count), so dense and sparse scans are judged alike.
//
// 1. The floor and the ceiling are the densest horizontal layers of opaque splats near the
//    model's bottom and top.
// 2. Opaque splats between knee and head height are counted per cell of a 10 cm floor grid.
// 3. Outside is every cell reachable from the grid's border without crossing a cell with any
//    surface; the rest is the inside of the space, outer walls included.
// 4. Keep walls that span all three body-height bands, with a cell of clearance.
//    A low table or overhead light alone won't close a doorway.
//
// Splats outside the inside (after peeling thin haze off its edge, plus a margin for the walls'
// outer face), far below the floor or above the ceiling, and huge or faint blobs are the fringe
// the viewer hides.

import {
  borderCells,
  countSet,
  dilate,
  flood,
  type GridShape,
  medianNonZero,
  peelThinEdge,
} from "./cell-grid";
import type { SplatCloud } from "./splat-cloud";

/** The model's up direction: one of its axes, either way round. */
export type UpAxis = { axis: 0 | 1 | 2; sign: 1 | -1 };

/** Heights along the up axis, in model units (metres for our scans). */
export type EyeBand = { floor: number; eye: number; eyeMin: number; eyeMax: number };

/** A horizontal grid over the space: cell (column, row) covers a + column·cell, b + row·cell. */
export type WalkableGrid = EyeBand & {
  kind: "grid";
  up: UpAxis;
  ceiling: number | null;
  cell: number;
  originA: number;
  originB: number;
  columns: number;
  rows: number;
  /** Zero blocks movement. Higher values allow retreat from near-wall photo positions. */
  clearance: Uint8Array;
};

export type WalkableFailure = "too_few_splats" | "floor_not_found" | "open_boundary" | "start_blocked";

export type WalkableResult =
  | { ok: true; area: WalkableGrid; hidden: Uint32Array; count: number }
  | { ok: false; reason: WalkableFailure };

export const CELL_METRES = 0.1;
/** Larger spaces get coarser cells, so the grid never exceeds this many cells a side. */
const MAX_GRID_SIDE = 800;
/** A splat this opaque (0–255) and at most this large counts as surface, not haze. */
const SOLID_OPACITY = 128;
const SOLID_MAX_SCALE = 0.25;
/** Height bins for finding the floor and ceiling, and how far from the model's ends they are sought. */
const HEIGHT_BIN = 0.02;
const LAYER_SEARCH_METRES = 0.6;
/**
 * Splat density differs between scans, so cells are judged against the scan's own floor:
 * the median number of solid splats in a cell within `FLOOR_LAYER_METRES` of the floor.
 */
const FLOOR_LAYER_METRES = 0.06;
const SURFACE_MIN_SPLATS = 3;
/** A surface needs at least half as many splats as a floor cell. */
const SURFACE_TIMES_FLOOR = 0.5;
/**
 * Real walls hold this many times a floor cell's splats. The haze a reconstruction leaves just
 * outside them (light from windows, half-seen surfaces) is thinner: up to `HAZE_PEEL_CELLS` of
 * it are peeled off the inside's outer edge before the fringe is cut.
 */
const WALL_TIMES_FLOOR = 8;
const HAZE_PEEL_CELLS = 5;
const BODY_FROM = 0.3;
const BODY_TO = 1.7;
/** Gaps in an outer wall up to two cells wide (a missed patch) still close the inside. */
const WALL_CLOSING_CELLS = 1;
/** Eye heights above the floor the camera stays between. */
const EYE_MIN_ABOVE_FLOOR = 0.6;
const EYE_MAX_ABOVE_FLOOR = 2.1;
const EYE_BELOW_CEILING = 0.3;
/** The smallest inside area that still describes a space, and the smallest walkable area, in m². */
const MIN_INSIDE_M2 = 4;
const MIN_WALKABLE_M2 = 1;
/**
 * Fringe: past the inside's edge only solid splats stay, and only this many cells out (the walls'
 * outer face); none stay farther below the floor or above the ceiling than this.
 */
const KEEP_OUTSIDE_CELLS = 1;
const KEEP_BEYOND_FLOOR_CEILING = 0.3;
/** Blobs: any splat this large, or a faint one this large, is haze. */
const BLOB_SCALE = 1;
const FAINT_OPACITY = 26;
const FAINT_BLOB_SCALE = 0.2;

function horizontalAxes(up: UpAxis): [number, number] {
  return [(up.axis + 1) % 3, (up.axis + 2) % 3];
}

/** The value at fraction `p` of the sorted sample. */
function quantile(sorted: Float64Array, p: number): number {
  return sorted[Math.min(sorted.length - 1, Math.max(0, Math.floor(p * (sorted.length - 1))))];
}

type Extent = { minA: number; maxA: number; minB: number; maxB: number; low: number; high: number };

/** Each splat's height along the up axis, and whether it is surface (opaque and small), not haze. */
type Surfaces = { heights: Float32Array; solid: Uint8Array; solidCount: number };

/** The scan as the derivation reads it: the cloud, its axes and its surfaces. */
type Scan = { cloud: SplatCloud; up: UpAxis; axisA: number; axisB: number } & Surfaces;

function readSurfaces(cloud: SplatCloud, up: UpAxis): Surfaces {
  const heights = new Float32Array(cloud.count);
  const solid = new Uint8Array(cloud.count);
  let solidCount = 0;
  for (let i = 0; i < cloud.count; i++) {
    heights[i] = up.sign * cloud.positions[i * 3 + up.axis];
    if (cloud.opacity[i] >= SOLID_OPACITY && cloud.maxScale[i] <= SOLID_MAX_SCALE) {
      solid[i] = 1;
      solidCount++;
    }
  }
  return { heights, solid, solidCount };
}

/** The horizontal and vertical extent of the solid splats, without the farthest percent. */
function solidExtent(scan: Scan): Extent {
  const { cloud, solid, heights, axisA, axisB } = scan;
  const step = Math.max(1, Math.floor(cloud.count / 200_000));
  const a: number[] = [];
  const b: number[] = [];
  const h: number[] = [];
  for (let i = 0; i < cloud.count; i += step) {
    if (!solid[i]) continue;
    a.push(cloud.positions[i * 3 + axisA]);
    b.push(cloud.positions[i * 3 + axisB]);
    h.push(heights[i]);
  }
  const sorted = (values: number[]): Float64Array => Float64Array.from(values).sort();
  const [sa, sb, sh] = [sorted(a), sorted(b), sorted(h)];
  return {
    minA: quantile(sa, 0.01),
    maxA: quantile(sa, 0.99),
    minB: quantile(sb, 0.01),
    maxB: quantile(sb, 0.99),
    low: quantile(sh, 0.01),
    high: quantile(sh, 0.99),
  };
}

/** The densest height bin of solid splats in `range`, if it holds `minShare` of them. */
function densestLayer(scan: Scan, range: { from: number; to: number }, minShare: number): number | null {
  const { from, to } = range;
  if (!(to > from)) return null;
  const bins = new Float64Array(Math.ceil((to - from) / HEIGHT_BIN) + 1);
  for (let i = 0; i < scan.heights.length; i++) {
    const h = scan.heights[i];
    if (scan.solid[i] && h >= from && h < to) bins[Math.floor((h - from) / HEIGHT_BIN)]++;
  }
  let best = -1;
  let bestMass = 0;
  for (let i = 1; i < bins.length - 1; i++) {
    const mass = bins[i - 1] + bins[i] + bins[i + 1];
    if (mass > bestMass) [best, bestMass] = [i, mass];
  }
  return best < 0 || bestMass < minShare * scan.solidCount ? null : from + (best + 0.5) * HEIGHT_BIN;
}

/**
 * The floor and ceiling: the model's lowest and highest broad layers. A search through all
 * heights would take the top of a sideboard or a row of cupboards, which hold more splats than
 * a dim ceiling.
 */
function findLayers(
  scan: Scan,
  extent: Extent,
  startHeight: number,
): { floor: number; ceiling: number | null } | null {
  const floor = densestLayer(
    scan,
    {
      from: extent.low - LAYER_SEARCH_METRES,
      to: Math.min(startHeight - 0.4, extent.low + LAYER_SEARCH_METRES),
    },
    0.01,
  );
  if (floor === null) return null;
  const ceiling = densestLayer(
    scan,
    {
      from: Math.max(startHeight + 0.3, extent.high - LAYER_SEARCH_METRES),
      to: extent.high + LAYER_SEARCH_METRES,
    },
    0.005,
  );
  return { floor, ceiling };
}

function eyeBand(floor: number, ceiling: number | null, startHeight: number): EyeBand {
  const eyeMin = floor + EYE_MIN_ABOVE_FLOOR;
  const highest = Math.min(
    floor + EYE_MAX_ABOVE_FLOOR,
    ceiling === null ? Infinity : ceiling - EYE_BELOW_CEILING,
  );
  const eyeMax = Math.max(eyeMin, highest);
  return { floor, eyeMin, eyeMax, eye: Math.min(eyeMax, Math.max(eyeMin, startHeight)) };
}

/** The grid laid over the space, with a metre to spare around it. */
type Frame = GridShape & { cell: number; originA: number; originB: number };

function frameOver(extent: Extent, startA: number, startB: number): Frame {
  const margin = 1;
  const minA = Math.min(extent.minA, startA) - margin;
  const minB = Math.min(extent.minB, startB) - margin;
  const maxA = Math.max(extent.maxA, startA) + margin;
  const maxB = Math.max(extent.maxB, startB) + margin;
  const cell = Math.max(CELL_METRES, Math.max(maxA - minA, maxB - minB) / MAX_GRID_SIDE);
  return {
    cell,
    originA: minA,
    originB: minB,
    columns: Math.ceil((maxA - minA) / cell),
    rows: Math.ceil((maxB - minB) / cell),
  };
}

/** The cell (a, b) falls in, or -1 off the grid. */
function cellOf(frame: Frame, a: number, b: number): number {
  const column = Math.floor((a - frame.originA) / frame.cell);
  const row = Math.floor((b - frame.originB) / frame.cell);
  return column < 0 || row < 0 || column >= frame.columns || row >= frame.rows
    ? -1
    : row * frame.columns + column;
}

function splatCell(scan: Scan, frame: Frame, index: number): number {
  return cellOf(
    frame,
    scan.cloud.positions[index * 3 + scan.axisA],
    scan.cloud.positions[index * 3 + scan.axisB],
  );
}

/** Per cell: solid splats in the floor and body-height bands. */
function countCells(
  scan: Scan,
  frame: Frame,
  layers: { floor: number; ceiling: number | null },
): { hits: Uint16Array; floorHits: Uint16Array; bands: Uint8Array } {
  const { floor, ceiling } = layers;
  const hits = new Uint16Array(frame.columns * frame.rows);
  const floorHits = new Uint16Array(frame.columns * frame.rows);
  const bands = new Uint8Array(hits.length);
  const bodyBottom = floor + BODY_FROM;
  const bodyTop = ceiling === null ? floor + BODY_TO : Math.min(floor + BODY_TO, ceiling - 0.2);
  for (let i = 0; i < scan.cloud.count; i++) {
    if (!scan.solid[i]) continue;
    const h = scan.heights[i];
    const onFloor = Math.abs(h - floor) <= FLOOR_LAYER_METRES;
    if (!onFloor && (h < bodyBottom || h > bodyTop)) continue;
    const index = splatCell(scan, frame, i);
    if (index < 0) continue;
    const target = onFloor ? floorHits : hits;
    if (target[index] < 65535) target[index]++;
    if (!onFloor) {
      const band = Math.floor((3 * (h - bodyBottom)) / (bodyTop - bodyBottom));
      bands[index] |= 1 << Math.min(2, band);
    }
  }
  return { hits, floorHits, bands };
}

/** Cells whose hits reach `min`. */
function cellsWith(hits: Uint16Array, min: number): Uint8Array {
  return Uint8Array.from(hits, (value) => (value >= min ? 1 : 0));
}

/** The enclosed space, its outer-wall-free interior, and the surface density used to hide fringe. */
type Occupancy = { inside: Uint8Array; interior: Uint8Array; hits: Uint16Array; wallMin: number };

function occupancy(scan: Scan, frame: Frame, layers: { floor: number; ceiling: number | null }): Occupancy {
  const { hits, floorHits, bands } = countCells(scan, frame, layers);
  const floorDensity = medianNonZero(floorHits);
  const surfaceMin = Math.max(SURFACE_MIN_SPLATS, Math.round(SURFACE_TIMES_FLOOR * floorDensity));
  // Outside: everything the grid's border reaches between the (gap-closed) surfaces.
  const body = cellsWith(hits, surfaceMin);
  const closed = dilate(body, frame, WALL_CLOSING_CELLS);
  const outside = flood(
    closed.map((value) => 1 - value),
    frame,
    borderCells(frame),
  );
  // Dilating the height-spanning cells adds clearance at jambs and seals narrow gaps.
  const walls = dilate(
    body.map((solid, i) => (bands[i] === 0b111 ? solid : 0)),
    frame,
    1,
  );
  const outerRim = dilate(outside, frame, WALL_CLOSING_CELLS + 1);
  return {
    inside: outside.map((value) => 1 - value),
    interior: outerRim.map((rim, i) => (rim || walls[i] ? 0 : 1)),
    hits,
    wallMin: Math.max(surfaceMin + 1, Math.round(WALL_TIMES_FLOOR * floorDensity)),
  };
}

/** Which splats are fringe: beyond the space's walls, the floor or the ceiling, or haze blobs. */
function fringeSplats(
  scan: Scan,
  frame: Frame,
  grid: Occupancy,
  layers: { floor: number; ceiling: number | null },
): Uint32Array {
  const kept = peelThinEdge(grid.inside, grid.hits, frame, { keepAt: grid.wallMin, layers: HAZE_PEEL_CELLS });
  const keep = dilate(kept, frame, KEEP_OUTSIDE_CELLS);
  const lowest = layers.floor - KEEP_BEYOND_FLOOR_CEILING;
  const highest = layers.ceiling === null ? Infinity : layers.ceiling + KEEP_BEYOND_FLOOR_CEILING;
  const { cloud, heights, solid } = scan;
  const hidden: number[] = [];
  for (let i = 0; i < cloud.count; i++) {
    const index = splatCell(scan, frame, i);
    const scale = cloud.maxScale[i];
    const outside = index < 0 || !keep[index] || (!kept[index] && !solid[i]);
    const beyond = heights[i] < lowest || heights[i] > highest;
    const blob = scale > BLOB_SCALE || (cloud.opacity[i] < FAINT_OPACITY && scale > FAINT_BLOB_SCALE);
    if (outside || beyond || blob) hidden.push(i);
  }
  return Uint32Array.from(hidden);
}

/** A missing or blocked interior leaves the viewer in look-only mode. */
export function deriveWalkableArea(
  cloud: SplatCloud,
  start: [number, number, number],
  up: UpAxis,
): WalkableResult {
  const [axisA, axisB] = horizontalAxes(up);
  const at = { a: start[axisA], b: start[axisB], h: up.sign * start[up.axis] };
  const scan: Scan = { cloud, up, axisA, axisB, ...readSurfaces(cloud, up) };
  if (scan.solidCount < 1000) return { ok: false, reason: "too_few_splats" };
  const extent = solidExtent(scan);
  const layers = findLayers(scan, extent, at.h);
  if (!layers) return { ok: false, reason: "floor_not_found" };

  const frame = frameOver(extent, at.a, at.b);
  const grid = occupancy(scan, frame, layers);
  const startCell = cellOf(frame, at.a, at.b);
  const cellArea = frame.cell * frame.cell;
  if (startCell < 0 || !grid.inside[startCell] || countSet(grid.inside) * cellArea < MIN_INSIDE_M2)
    return { ok: false, reason: "open_boundary" };

  const reachable = flood(grid.interior, frame, [startCell]);
  if (countSet(reachable) * cellArea < MIN_WALKABLE_M2) return { ok: false, reason: "start_blocked" };
  return {
    ok: true,
    area: {
      kind: "grid",
      up,
      ceiling: layers.ceiling,
      ...frame,
      clearance: reachable,
      ...eyeBand(layers.floor, layers.ceiling, at.h),
    },
    hidden: fringeSplats(scan, frame, grid, layers),
    count: cloud.count,
  };
}
