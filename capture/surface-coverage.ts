// Subdivide measured wall, floor and ceiling outlines into patches. A photo can cover a
// patch in the next room through a doorway. Registered depth vetoes occluded patches.

export type Intrinsics = { fx: number; fy: number; cx: number; cy: number };
import {
  addView,
  MAX_VIEW_DISTANCE,
  type SpotView,
  SURFACE_CELL,
  viewsCover,
  viewWeight,
} from "./surface-rule";

type Vec3 = readonly [number, number, number];

/** 0: in no photo yet; 1: in at least one photo (a grazing view too); 2: covered. */
export type SurfaceCellState = 0 | 1 | 2;

/** Values per cell in the overlay list: x, y, z, nx, ny, nz, state. */
export const SURFACE_CELL_STRIDE = 7;

export type SurfaceKind = "wall" | "floor" | "ceiling";

/** A surface the room's measurement found: its outline (x, y, z per corner) in world space. */
export type RoomSurface = { id: string; kind: SurfaceKind; polygon: readonly number[] };

/**
 * A photo's LiDAR depth as the coverage reads it (depth-file.ts): the depth camera (column-major
 * camera-to-world in the scan frame, looking along -z), its intrinsics and depth along
 * its axis, row-major (0 or NaN: no measurement).
 */
export type DepthView = {
  width: number;
  height: number;
  intrinsics: Intrinsics;
  cameraToWorld: readonly number[];
  depth: Float32Array;
};

/**
 * A kept photo: its camera (column-major 4x4 camera-to-world and 3x3 pixel intrinsics, sensor
 * frame) and its LiDAR depth (null without).
 */
export type PhotoCamera = {
  cameraToWorld: readonly number[];
  intrinsics: readonly number[];
  depth: DepthView | null;
};

/** A wall whose direction turns more than this since it was first seen gets a new grid. */
const WALL_REBASE_DEGREES = 20;
/** Part of the picture's edge where a patch does not count yet (it is barely in the photo). */
const PICTURE_MARGIN = 0.04;
/** A removed patch hands its photos to a new one this close (the measurement merged or re-cut a wall). */
const INHERIT_DISTANCE_M = SURFACE_CELL * 0.75;
/**
 * A wall patch further than this outside the room's floor is another room's wall, seen through a
 * door: the photographer cannot photograph it from this room, so it gets no dot.
 */
const OUTSIDE_FLOOR_M = 0.4;
/** Wall directions around the room's centre, as the progress ring draws them. */
export const SURFACE_SECTORS = 12;
/** A wall direction is done once this share of its patches is covered (leaves room for fixtures in small rooms). */
export const DONE_SHARE = 0.7;
/** The floor or ceiling is done once this share of its patches is covered (furniture and tubs block part of the rectangle). */
export const LEVEL_DONE_SHARE = 0.75;
/** The floor or the ceiling needs this many patches before its share means anything. */
const MIN_LEVEL_CELLS = 4;
/** Directions with no wall patch at all (an open side) that still let the walls be done. */
const MAX_EMPTY_SECTORS = 2;
const DEG = Math.PI / 180;
const UP: Vec3 = [0, 1, 0];
/**
 * The photo's depth confirms a patch when it measures the patch's own distance within this
 * (metres, or this share of the distance, whichever is more).
 */
export const DEPTH_MATCH_M = 0.1;
export const DEPTH_MATCH_SHARE = 0.05;

/**
 * A photo's view of a patch (surface-rule.ts: where it stood relative to the patch, and weight),
 * and the room it was taken in.
 */
type PhotoView = SpotView & { room: string };

type SurfaceCell = {
  /** The room whose measurement laid the patch. */
  room: string;
  kind: SurfaceKind;
  center: Vec3;
  normal: Vec3;
  /** The photos' views of the patch (surface-rule.ts) and the room each was taken in. */
  views: PhotoView[];
  state: SurfaceCellState;
};

/** A wall's grid axes, fixed when it was first seen so its patches keep their keys as it is refined. */
type WallBasis = { tangent: Vec3; normal: Vec3 };

export type SurfaceCoverage = {
  cells: Map<string, SurfaceCell>;
  walls: Map<string, WallBasis>;
};

export type SurfaceSummary = { onePhoto: number; covered: number; open: number };

export function createSurfaceCoverage(): SurfaceCoverage {
  return { cells: new Map(), walls: new Map() };
}

const dot = (a: Vec3, b: Vec3): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const sub = (a: Vec3, b: Vec3): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const scale = (a: Vec3, k: number): Vec3 => [a[0] * k, a[1] * k, a[2] * k];
const add = (...vectors: Vec3[]): Vec3 =>
  vectors.reduce<Vec3>(
    (sum, vector) => [sum[0] + vector[0], sum[1] + vector[1], sum[2] + vector[2]],
    [0, 0, 0],
  );
const length = (a: Vec3): number => Math.hypot(a[0], a[1], a[2]);

function cornersOf(polygon: readonly number[]): Vec3[] {
  const corners: Vec3[] = [];
  for (let index = 0; index + 3 <= polygon.length; index += 3) {
    const corner: Vec3 = [
      polygon[index] as number,
      polygon[index + 1] as number,
      polygon[index + 2] as number,
    ];
    if (corner.every(Number.isFinite)) corners.push(corner);
  }
  return corners;
}

const centroid = (corners: readonly Vec3[]): Vec3 => scale(add(...corners), 1 / corners.length);

/** The wall's horizontal direction: its longest outline edge, flattened. */
function wallTangent(corners: readonly Vec3[]): Vec3 | null {
  let best: Vec3 | null = null;
  let bestLength = 0;
  corners.forEach((corner, index) => {
    const next = corners[(index + 1) % corners.length] as Vec3;
    const edge: Vec3 = [next[0] - corner[0], 0, next[2] - corner[2]];
    const edgeLength = length(edge);
    if (edgeLength > bestLength) {
      bestLength = edgeLength;
      best = scale(edge, 1 / edgeLength);
    }
  });
  return bestLength > 0.05 ? best : null;
}

/** Whether a point (x, z) lies inside an outline's footprint. */
function insideFootprint(x: number, z: number, corners: readonly Vec3[]): boolean {
  let inside = false;
  for (let i = 0, j = corners.length - 1; i < corners.length; j = i, i += 1) {
    const a = corners[i] as Vec3;
    const b = corners[j] as Vec3;
    if (a[2] > z !== b[2] > z && x < ((b[0] - a[0]) * (z - a[2])) / (b[2] - a[2]) + a[0]) inside = !inside;
  }
  return inside;
}

/** How far a point (x, z) lies outside an outline's footprint (0 inside). */
function outsideFootprint(x: number, z: number, corners: readonly Vec3[]): number {
  if (insideFootprint(x, z, corners)) return 0;
  let nearest = Infinity;
  corners.forEach((a, index) => {
    const b = corners[(index + 1) % corners.length] as Vec3;
    const [dx, dz] = [b[0] - a[0], b[2] - a[2]];
    const span = dx * dx + dz * dz;
    const t = span === 0 ? 0 : Math.max(0, Math.min(1, ((x - a[0]) * dx + (z - a[2]) * dz) / span));
    nearest = Math.min(nearest, Math.hypot(x - (a[0] + t * dx), z - (a[2] + t * dz)));
  });
  return nearest;
}

type CellSpec = { key: string; kind: SurfaceKind; center: Vec3; normal: Vec3 };

function wallCells(id: string, corners: readonly Vec3[], basis: WallBasis): CellSpec[] {
  const { tangent, normal } = basis;
  const depth = dot(centroid(corners), normal);
  const along = corners.map((corner) => dot(corner, tangent));
  const heights = corners.map((corner) => corner[1]);
  const [minU, maxU, minV, maxV] = [
    Math.min(...along),
    Math.max(...along),
    Math.min(...heights),
    Math.max(...heights),
  ];
  const cells: CellSpec[] = [];
  for (let iu = Math.floor(minU / SURFACE_CELL); (iu + 0.5) * SURFACE_CELL < maxU; iu += 1) {
    const u = (iu + 0.5) * SURFACE_CELL;
    if (u < minU) continue;
    for (let iv = Math.floor(minV / SURFACE_CELL); (iv + 0.5) * SURFACE_CELL < maxV; iv += 1) {
      const v = (iv + 0.5) * SURFACE_CELL;
      if (v < minV) continue;
      cells.push({
        key: `${id}:${iu}:${iv}`,
        kind: "wall",
        center: add(scale(normal, depth), scale(tangent, u), scale(UP, v)),
        normal,
      });
    }
  }
  return cells;
}

function levelCells(
  id: string,
  kind: "floor" | "ceiling",
  corners: readonly Vec3[],
  height: number,
): CellSpec[] {
  const xs = corners.map((corner) => corner[0]);
  const zs = corners.map((corner) => corner[2]);
  const normal: Vec3 = kind === "floor" ? [0, 1, 0] : [0, -1, 0];
  const cells: CellSpec[] = [];
  for (let ix = Math.floor(Math.min(...xs) / SURFACE_CELL); ix * SURFACE_CELL < Math.max(...xs); ix += 1) {
    for (let iz = Math.floor(Math.min(...zs) / SURFACE_CELL); iz * SURFACE_CELL < Math.max(...zs); iz += 1) {
      const x = (ix + 0.5) * SURFACE_CELL;
      const z = (iz + 0.5) * SURFACE_CELL;
      if (insideFootprint(x, z, corners))
        cells.push({ key: `${id}:${ix}:${iz}`, kind, center: [x, height, z], normal });
    }
  }
  return cells;
}

/**
 * Takes a room's surfaces as measured so far (every update is the whole room) and lays
 * their patches; other rooms' patches stay as they are; `camera` is where the phone is, which side
 * of a new wall faces the room. Without a measured ceiling, the floor's outline at the walls' top is
 * the ceiling. Patches keep their photos across updates. Returns whether the patches changed.
 */
export function updateSurfaces(
  coverage: SurfaceCoverage,
  room: string,
  surfaces: readonly RoomSurface[],
  camera: Vec3,
): boolean {
  const photographedWalls = new Set<string>();
  for (const [key, cell] of coverage.cells) {
    if (cell.room === room && cell.kind === "wall" && cell.views.length > 0) {
      photographedWalls.add(key.split(":").slice(0, -2).join(":"));
    }
  }
  const measured = measuredSpecs(coverage, surfaces, camera, photographedWalls);
  const specs = withoutForeignWalls(measured.specs, measured.floors);
  if (!measured.ceiling && Number.isFinite(measured.wallTop)) {
    for (const floor of measured.floors)
      specs.push(...levelCells(`${floor.id}:ceiling`, "ceiling", floor.corners, measured.wallTop));
  }
  return layRoomCells(coverage, room, specs);
}

type Floor = { id: string; corners: Vec3[] };
type MeasuredSpecs = { specs: CellSpec[]; floors: Floor[]; wallTop: number; ceiling: boolean };

/**
 * A wall's grid basis: kept while the wall keeps its direction, else laid anew facing the camera.
 * While no photo has covered any patch of the wall yet, its normal flips towards the camera if the
 * camera moved to the room's inside (e.g. a wall first glimpsed from a doorway or around a corner).
 */
function wallBasis(
  coverage: SurfaceCoverage,
  wall: { id: string; corners: readonly Vec3[]; hasViews: boolean },
  camera: Vec3,
): WallBasis | null {
  const { id, corners, hasViews } = wall;
  const tangent = wallTangent(corners);
  if (!tangent) return null;
  const known = coverage.walls.get(id);
  if (known && Math.abs(dot(known.tangent, tangent)) >= Math.cos(WALL_REBASE_DEGREES * DEG)) {
    if (!hasViews && dot(sub(camera, centroid(corners)), known.normal) < 0) {
      const flipped = { tangent: known.tangent, normal: scale(known.normal, -1) };
      coverage.walls.set(id, flipped);
      return flipped;
    }
    return known;
  }
  const normal: Vec3 = [tangent[2], 0, -tangent[0]];
  const facing = dot(sub(camera, centroid(corners)), normal) >= 0 ? normal : scale(normal, -1);
  const basis = { tangent, normal: facing };
  coverage.walls.set(id, basis);
  return basis;
}

/** Every measured surface's patches, the floors, the walls' top and whether a ceiling was measured. */
function measuredSpecs(
  coverage: SurfaceCoverage,
  surfaces: readonly RoomSurface[],
  camera: Vec3,
  photographedWalls: ReadonlySet<string>,
): MeasuredSpecs {
  const result: MeasuredSpecs = { specs: [], floors: [], wallTop: -Infinity, ceiling: false };
  for (const surface of surfaces) {
    const corners = cornersOf(surface.polygon);
    if (corners.length < 3) continue;
    if (surface.kind === "wall") {
      const basis = wallBasis(
        coverage,
        { id: surface.id, corners, hasViews: photographedWalls.has(surface.id) },
        camera,
      );
      if (!basis) continue;
      result.specs.push(...wallCells(surface.id, corners, basis));
      result.wallTop = Math.max(result.wallTop, ...corners.map((corner) => corner[1]));
      continue;
    }
    if (surface.kind === "floor") result.floors.push({ id: surface.id, corners });
    else result.ceiling = true;
    result.specs.push(...levelCells(surface.id, surface.kind, corners, centroid(corners)[1]));
  }
  return result;
}

/** Walls of another room, measured through a door, lie outside this room's floor. */
function withoutForeignWalls(specs: CellSpec[], floors: readonly Floor[]): CellSpec[] {
  if (floors.length === 0) return specs;
  return specs.filter(
    (spec) =>
      spec.kind !== "wall" ||
      floors.some(
        (floor) => outsideFootprint(spec.center[0], spec.center[2], floor.corners) <= OUTSIDE_FLOOR_M,
      ),
  );
}

/**
 * Replaces the room's patches with `specs`, keeping each patch's photos; patches that went away (a
 * wall merged or re-cut) hand their photos to a new patch in their place. Returns whether any changed.
 */
function layRoomCells(coverage: SurfaceCoverage, room: string, specs: readonly CellSpec[]): boolean {
  const next = new Map<string, SurfaceCell>();
  for (const [key, cell] of coverage.cells) if (cell.room !== room) next.set(key, cell);
  let changed = false;
  for (const spec of specs) {
    const existing = coverage.cells.get(spec.key);
    if (existing) {
      if (dot(existing.normal, spec.normal) < 0.99) changed = true;
      next.set(spec.key, { ...existing, center: spec.center, normal: spec.normal });
      continue;
    }
    changed = true;
    next.set(spec.key, {
      room,
      kind: spec.kind,
      center: spec.center,
      normal: spec.normal,
      views: [],
      state: 0,
    });
  }
  const removed = [...coverage.cells]
    .filter(([key, cell]) => cell.room === room && !next.has(key))
    .map(([, cell]) => cell);
  if (removed.length > 0) {
    changed = true;
    inheritViews(coverage, next, removed);
  }
  coverage.cells = next;
  return changed;
}

function inheritViews(
  coverage: SurfaceCoverage,
  next: Map<string, SurfaceCell>,
  removed: readonly SurfaceCell[],
): void {
  for (const [key, cell] of next) {
    if (coverage.cells.has(key)) continue;
    const heir = removed.find(
      (old) =>
        old.kind === cell.kind &&
        dot(old.normal, cell.normal) > 0.9 &&
        length(sub(old.center, cell.center)) <= INHERIT_DISTANCE_M,
    );
    if (heir) next.set(key, { ...cell, views: heir.views.map((view) => ({ ...view })), state: heir.state });
  }
}

function stateOf(cell: SurfaceCell): SurfaceCellState {
  if (viewsCover(cell.views)) return 2;
  return cell.views.length > 0 ? 1 : 0;
}

/**
 * What the photo's depth says about a point: `seen` when it measures the point's own distance
 * (DEPTH_MATCH_M / DEPTH_MATCH_SHARE), `other` when it measures something else there (nearer: in
 * front of it; farther: the point is not where we think), `unknown` outside the depth picture or
 * without a measurement at that pixel.
 */
export function depthVerdict(point: Vec3, depth: DepthView): "seen" | "other" | "unknown" {
  const m = depth.cameraToWorld;
  const camera: Vec3 = [m[12] as number, m[13] as number, m[14] as number];
  const offset = sub(point, camera);
  const x = dot(offset, [m[0] as number, m[1] as number, m[2] as number]);
  const y = dot(offset, [m[4] as number, m[5] as number, m[6] as number]);
  const z = -dot(offset, [m[8] as number, m[9] as number, m[10] as number]);
  if (z <= 0.05) return "unknown";
  const k = depth.intrinsics;
  const u = Math.floor((k.fx * x) / z + k.cx);
  const v = Math.floor((k.fy * -y) / z + k.cy);
  if (u < 0 || v < 0 || u >= depth.width || v >= depth.height) return "unknown";
  const measured = depth.depth[v * depth.width + u] as number;
  if (!Number.isFinite(measured) || measured <= 0) return "unknown";
  return Math.abs(measured - z) <= Math.max(DEPTH_MATCH_M, DEPTH_MATCH_SHARE * z) ? "seen" : "other";
}

/** What the photo's view of the patch weighs, the way the review counts it (surface-rule.ts viewWeight); 0 is no view. */
function photoCovers(cell: SurfaceCell, photo: PhotoCamera): number {
  const m = photo.cameraToWorld;
  const camera: Vec3 = [m[12] as number, m[13] as number, m[14] as number];
  const toCamera = sub(camera, cell.center);
  const distance = length(toCamera);
  if (distance === 0 || distance > MAX_VIEW_DISTANCE) return 0;
  const weight = viewWeight(cell.kind, dot(toCamera, cell.normal) / distance);
  if (weight === 0) return 0;
  // Into the camera's frame: x right, y up, looking along -z (the sensor's landscape orientation).
  const offset = sub(cell.center, camera);
  const x = dot(offset, [m[0] as number, m[1] as number, m[2] as number]);
  const y = dot(offset, [m[4] as number, m[5] as number, m[6] as number]);
  const z = dot(offset, [m[8] as number, m[9] as number, m[10] as number]);
  if (z > -0.05) return 0;
  const k = photo.intrinsics;
  const [fx, fy, cx, cy] = [k[0] as number, k[4] as number, k[6] as number, k[7] as number];
  const u = (fx * x) / -z + cx;
  const v = (fy * -y) / -z + cy;
  const width = 2 * cx;
  const height = 2 * cy;
  const inPicture =
    u >= width * PICTURE_MARGIN &&
    u <= width * (1 - PICTURE_MARGIN) &&
    v >= height * PICTURE_MARGIN &&
    v <= height * (1 - PICTURE_MARGIN);
  return inPicture ? weight : 0;
}

/**
 * Records a kept photo taken in `room`: its view joins every patch it shows (surface-rule.ts
 * addView). With the photo's depth, a patch the depth shows something else at is not shown
 * (`rejectedByDepth` counts those). Returns whether a patch's state changed.
 */
export function recordPhoto(
  coverage: SurfaceCoverage,
  room: string,
  photo: PhotoCamera,
): { changed: boolean; rejectedByDepth: number } {
  const m = photo.cameraToWorld;
  const camera: Vec3 = [m[12] as number, m[13] as number, m[14] as number];
  let changed = false;
  let rejectedByDepth = 0;
  for (const cell of coverage.cells.values()) {
    if (cell.state === 2) continue;
    const weight = photoCovers(cell, photo);
    if (weight === 0) continue;
    if (photo.depth && depthVerdict(cell.center, photo.depth) === "other") {
      rejectedByDepth += 1;
      continue;
    }
    if (!addView(cell.views, { offset: sub(camera, cell.center), weight, room })) continue;
    const next = stateOf(cell);
    if (next !== cell.state) changed = true;
    cell.state = next;
  }
  return { changed, rejectedByDepth };
}

/**
 * Forgets a deleted room: its patches (and their walls' grids) go, and its photos no longer count
 * on the other rooms' patches they covered.
 */
export function removeRoom(coverage: SurfaceCoverage, room: string): void {
  const surfaces = new Set<string>();
  for (const [key, cell] of coverage.cells) {
    if (cell.room !== room) continue;
    coverage.cells.delete(key);
    // A patch's key is `${surface id}:${u}:${v}`.
    surfaces.add(key.split(":").slice(0, -2).join(":"));
  }
  for (const surface of surfaces) coverage.walls.delete(surface);
  for (const cell of coverage.cells.values()) {
    if (!cell.views.some((view) => view.room === room)) continue;
    cell.views = cell.views.filter((view) => view.room !== room);
    cell.state = stateOf(cell);
  }
}

/**
 * The room's patches to paint: SURFACE_CELL_STRIDE values each (centre on the surface, normal,
 * state). Only the room the photographer is in shows dots: the earlier rooms' patches stay where their own
 * measurement put them, and the phone's sense of place drifts a little from room to room, so their
 * dots would sit off the real walls and crowd the room being photographed.
 */
export function surfaceCellList(coverage: SurfaceCoverage, room: string): number[] {
  const list: number[] = [];
  for (const cell of coverage.cells.values()) {
    if (cell.room !== room) continue;
    list.push(...cell.center, ...cell.normal, cell.state);
  }
  return list;
}

/** The room's wall, floor and ceiling patches by state. */
export function surfaceSummary(coverage: SurfaceCoverage, room: string): SurfaceSummary {
  const summary: SurfaceSummary = { open: 0, onePhoto: 0, covered: 0 };
  for (const cell of coverage.cells.values()) {
    if (cell.room !== room) continue;
    if (cell.state === 2) summary.covered += 1;
    else if (cell.state === 1) summary.onePhoto += 1;
    else summary.open += 1;
  }
  return summary;
}

/** A wall direction's, the floor's or the ceiling's progress: no surface, unphotographed (red dots), under way (yellow), or done (green). */
export type SurfacePartState = "empty" | "open" | "started" | "done";

/** The step the photographer is on: the walls all round, then the floor, then the ceiling. */
export type SurfaceStep = "walls" | "floor" | "ceiling" | "done";

export type SurfaceProgress = {
  /** SURFACE_SECTORS wall directions around the camera (or room centre); sector 0 starts at yaw 0. */
  sectors: SurfacePartState[];
  floor: SurfacePartState;
  ceiling: SurfacePartState;
  step: SurfaceStep;
};

type Tally = { cells: number; photographed: number; covered: number };

function partState(tally: Tally, minCells: number, doneShare: number): SurfacePartState {
  if (tally.cells === 0) return "empty";
  if (tally.photographed === 0) return "open";
  return tally.cells >= minCells && tally.covered / tally.cells >= doneShare ? "done" : "started";
}

function sectorIndex(point: Vec3, origin: Vec3): number {
  const yaw = (Math.atan2(point[0] - origin[0], -(point[2] - origin[2])) / DEG + 360) % 360;
  return Math.min(SURFACE_SECTORS - 1, Math.floor((yaw / 360) * SURFACE_SECTORS));
}

function countCell(tally: Tally, cell: SurfaceCell): void {
  tally.cells += 1;
  if (cell.state > 0) tally.photographed += 1;
  if (cell.state === 2) tally.covered += 1;
}

function wallSectorProgress(
  walls: readonly SurfaceCell[],
  camera?: Vec3,
): { sectors: SurfacePartState[]; done: boolean } {
  const tallies: Tally[] = Array.from({ length: SURFACE_SECTORS }, () => ({
    cells: 0,
    photographed: 0,
    covered: 0,
  }));
  const centre = walls.length > 0 ? centroid(walls.map((cell) => cell.center)) : ([0, 0, 0] as Vec3);
  const ringOrigin: Vec3 =
    camera && camera.every(Number.isFinite) ? [camera[0], centre[1], camera[2]] : centre;
  const occupiedAroundCentre = new Set<number>();
  for (const wall of walls) {
    countCell(tallies[sectorIndex(wall.center, ringOrigin)] as Tally, wall);
    occupiedAroundCentre.add(sectorIndex(wall.center, centre));
  }
  const sectors = tallies.map((tally) => partState(tally, 1, DONE_SHARE));
  const emptyDirections = SURFACE_SECTORS - occupiedAroundCentre.size;
  const done =
    walls.length > 0 &&
    emptyDirections <= MAX_EMPTY_SECTORS &&
    sectors.every((state) => state === "empty" || state === "done");
  return { sectors, done };
}

/**
 * How far a room is, from the exact same patches the dots show (its own patches, photographed from
 * anywhere). When `camera` is given, wall sectors are binned around where the phone stands now so
 * the top of the compass ring always matches the wall ahead (crucial in hallways and off-centre
 * rooms); completeness of the room's own enclosure is still checked around the walls' centre.
 */
export function surfaceProgress(coverage: SurfaceCoverage, room: string, camera?: Vec3): SurfaceProgress {
  const walls: SurfaceCell[] = [];
  const floor: Tally = { cells: 0, photographed: 0, covered: 0 };
  const ceiling: Tally = { cells: 0, photographed: 0, covered: 0 };
  for (const cell of coverage.cells.values()) {
    if (cell.room !== room) continue;
    if (cell.kind === "wall") walls.push(cell);
    else countCell(cell.kind === "floor" ? floor : ceiling, cell);
  }
  const wallResult = wallSectorProgress(walls, camera);
  const floorState = partState(floor, MIN_LEVEL_CELLS, LEVEL_DONE_SHARE);
  const ceilingState = partState(ceiling, MIN_LEVEL_CELLS, LEVEL_DONE_SHARE);
  const step: SurfaceStep = !wallResult.done
    ? "walls"
    : floorState !== "done"
      ? "floor"
      : ceilingState !== "done"
        ? "ceiling"
        : "done";
  return { sectors: wallResult.sectors, floor: floorState, ceiling: ceilingState, step };
}

/**
 * The coverage as plain data, to keep on the phone across an app restart. 5: no object patches and
 * no capture round on the views (4 had both; the world state's version drops it on restore).
 */
export type SavedSurfaceCoverage = {
  version: 5;
  cells: Array<[string, SurfaceCell]>;
  walls: Array<[string, WallBasis]>;
};

export function saveSurfaceCoverage(coverage: SurfaceCoverage): SavedSurfaceCoverage {
  return { version: 5, cells: [...coverage.cells], walls: [...coverage.walls] };
}

export function restoreSurfaceCoverage(saved: SavedSurfaceCoverage): SurfaceCoverage {
  if (saved.version !== 5) throw new Error(`Unknown saved coverage version ${String(saved.version)}`);
  return { cells: new Map(saved.cells), walls: new Map(saved.walls) };
}
