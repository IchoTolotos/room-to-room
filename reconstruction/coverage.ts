// Coverage hints from a draft: where the walk left thin spots, computed from what the draft really
// measured (the estimated camera poses and depth, and our preview points), never guessed. Two
// signals only:
// - a floor cell whose surfaces only one or two photos saw: it needs more photos from other angles;
// - a jump between two consecutive photos of one room: the camera moved too far or turned too fast.
// Directions are relative to where the photographer started the room (its first photo), the one reference a
// photographer can find again on site. Empty space is not reported: from depth alone, a hole in the walk
// and the far side of a wall look the same.

import type { ScanCoverage, ScanCoverageDirection, ScanViewerPose } from "./types";

import type { PosedCamera } from "./point-cloud";

/** Floor cells of this size (metres) are counted. */
export const COVERAGE_CELL_METRES = 0.5;
/** A cell with fewer sampled points is noise, not a surface. */
const MIN_CELL_POINTS = 24;
/** A surface only this many photos saw is thinly covered. */
const THIN_FRAMES = 2;
/** Cells this far (metres) from every camera are outside the walk (through a window, say). */
const MAX_CELL_DISTANCE = 4;
/** A room direction is reported once this many thin cells point that way. */
const MIN_THIN_CELLS_PER_DIRECTION = 3;
/** Consecutive photos further apart than this, or turned further, leave a gap. */
const GAP_METRES = 1.5;
const GAP_DEGREES = 60;
/** The viewer marks at most this many thin cells. */
const MAX_MARKERS = 300;

type Vec3 = [number, number, number];

function rotate([x, y, z, w]: [number, number, number, number], v: Vec3): Vec3 {
  // v' = q v q*, expanded.
  const ix = w * v[0] + y * v[2] - z * v[1];
  const iy = w * v[1] + z * v[0] - x * v[2];
  const iz = w * v[2] + x * v[1] - y * v[0];
  const iw = -x * v[0] - y * v[1] - z * v[2];
  return [
    ix * w + iw * -x + iy * -z - iz * -y,
    iy * w + iw * -y + iz * -x - ix * -z,
    iz * w + iw * -z + ix * -y - iy * -x,
  ];
}

function dot(a: Vec3, b: Vec3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function cross(a: Vec3, b: Vec3): Vec3 {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}

function normalize(v: Vec3): Vec3 {
  const length = Math.hypot(v[0], v[1], v[2]);
  if (length === 0) throw new Error("Cannot normalize a zero vector");
  return [v[0] / length, v[1] / length, v[2] / length];
}

function scale(v: Vec3, factor: number): Vec3 {
  return [v[0] * factor, v[1] * factor, v[2] * factor];
}

function add(...vectors: Vec3[]): Vec3 {
  return vectors.reduce<Vec3>((sum, v) => [sum[0] + v[0], sum[1] + v[1], sum[2] + v[2]], [0, 0, 0]);
}

function sub(a: Vec3, b: Vec3): Vec3 {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

/** A camera's up, forward and right axes in world space, whatever its axis convention. */
export function cameraAxes(camera: PosedCamera): { up: Vec3; forward: Vec3; right: Vec3 } {
  const q = camera.extrinsics.quaternion;
  // RUB: x right, y up, looks along -z. RDF: x right, y down, looks along +z.
  const rub = camera.extrinsics.coordinateSystem === "rub";
  return {
    up: rotate(q, rub ? [0, 1, 0] : [0, -1, 0]),
    forward: rotate(q, rub ? [0, 0, -1] : [0, 0, 1]),
    right: rotate(q, [1, 0, 0]),
  };
}

/**
 * The floor plane of a walk: world up is the mean of the cameras' up axes (a phone is held about
 * upright), and the plane's first axis is the first photo's view direction.
 */
export type FloorFrame = { origin: Vec3; up: Vec3; ahead: Vec3; side: Vec3 };

export function floorFrameOf(cameras: PosedCamera[]): FloorFrame {
  const first = cameras[0];
  if (!first) throw new Error("A floor frame needs at least one camera");
  const up = normalize(add(...cameras.map((camera) => cameraAxes(camera).up)));
  const forward = cameraAxes(first).forward;
  const ahead = normalize(sub(forward, scale(up, dot(forward, up))));
  return { origin: first.extrinsics.position, up, ahead, side: cross(ahead, up) };
}

function toFloor(frame: FloorFrame, point: Vec3): { u: number; v: number; h: number } {
  const d = sub(point, frame.origin);
  return { u: dot(d, frame.ahead), v: dot(d, frame.side), h: dot(d, frame.up) };
}

function cellKey(u: number, v: number): string {
  return `${Math.floor(u / COVERAGE_CELL_METRES)},${Math.floor(v / COVERAGE_CELL_METRES)}`;
}

/** Per floor cell: sampled points, the photos that saw it, and the sum of their heights. */
export type CoverageCell = { points: number; frames: number; heightSum: number };
export type CoverageCells = Record<string, CoverageCell>;

/** Counts one preview batch's points per floor cell; each photo adds itself once per cell it saw. */
export class CoverageAccumulator {
  readonly cells: CoverageCells = {};
  private frameCells = new Set<string>();

  constructor(private readonly floor: FloorFrame) {}

  addPoint(x: number, y: number, z: number): void {
    const { u, v, h } = toFloor(this.floor, [x, y, z]);
    const key = cellKey(u, v);
    const cell = (this.cells[key] ??= { points: 0, frames: 0, heightSum: 0 });
    cell.points += 1;
    cell.heightSum += h;
    if (!this.frameCells.has(key)) {
      this.frameCells.add(key);
      cell.frames += 1;
    }
  }

  /** Call after each photo, so the next one counts as another viewer of the cells it sees. */
  endFrame(): void {
    this.frameCells = new Set();
  }
}

export function mergeCoverageCells(parts: CoverageCells[]): CoverageCells {
  const merged: CoverageCells = {};
  for (const part of parts) {
    for (const [key, cell] of Object.entries(part)) {
      const target = (merged[key] ??= { points: 0, frames: 0, heightSum: 0 });
      target.points += cell.points;
      target.frames += cell.frames;
      target.heightSum += cell.heightSum;
    }
  }
  return merged;
}

function direction(angle: number): ScanCoverageDirection {
  const degrees = (angle * 180) / Math.PI;
  if (degrees >= -45 && degrees < 45) return "front";
  if (degrees >= 45 && degrees < 135) return "right";
  if (degrees >= -135 && degrees < -45) return "left";
  return "back";
}

function angleBetween(a: PosedCamera, b: PosedCamera): number {
  const fa = cameraAxes(a).forward;
  const fb = cameraAxes(b).forward;
  return (Math.acos(Math.max(-1, Math.min(1, dot(fa, fb)))) * 180) / Math.PI;
}

type RoomId = string | null;
type FloorPoint = { u: number; v: number; h: number };

/** The walk as the hints need it: the floor, each photo on it, and where each room starts. */
type Walk = {
  floor: FloorFrame;
  cameras: PosedCamera[];
  cameraFloor: FloorPoint[];
  roomIds: RoomId[];
  roomStart: Map<RoomId, number>;
};

function walkOf(cameras: PosedCamera[], roomIds: RoomId[]): Walk {
  const floor = floorFrameOf(cameras);
  const roomStart = new Map<RoomId, number>();
  roomIds.forEach((roomId, index) => {
    if (!roomStart.has(roomId)) roomStart.set(roomId, index);
  });
  return {
    floor,
    cameras,
    cameraFloor: cameras.map((camera) => toFloor(floor, camera.extrinsics.position)),
    roomIds,
    roomStart,
  };
}

/** The photo nearest a floor position, and how far it is. */
function nearestCamera(walk: Walk, u: number, v: number): { index: number; distance: number } {
  let index = -1;
  let distance = Number.POSITIVE_INFINITY;
  walk.cameraFloor.forEach((position, candidate) => {
    const candidateDistance = Math.hypot(position.u - u, position.v - v);
    if (candidateDistance < distance) {
      index = candidate;
      distance = candidateDistance;
    }
  });
  return { index, distance };
}

/** Which side of the room's first photo a floor position lies on. */
function sideFromRoomStart(walk: Walk, roomId: RoomId, u: number, v: number): ScanCoverageDirection {
  const start = walk.cameras[walk.roomStart.get(roomId) ?? 0] as PosedCamera;
  const startFloor = toFloor(walk.floor, start.extrinsics.position);
  const axes = cameraAxes(start);
  const forward = toFloor(walk.floor, add(walk.floor.origin, axes.forward));
  const right = toFloor(walk.floor, add(walk.floor.origin, axes.right));
  const du = u - startFloor.u;
  const dv = v - startFloor.v;
  return direction(Math.atan2(du * right.u + dv * right.v, du * forward.u + dv * forward.v));
}

type ThinCells = {
  surfaceCells: number;
  markers: Array<{ position: Vec3; frames: number }>;
  byRoom: Map<RoomId, Map<ScanCoverageDirection, number>>;
};

/** Measured surfaces near the walk, and which of them only one or two photos saw. */
function findThinCells(walk: Walk, cells: CoverageCells): ThinCells {
  const found: ThinCells = { surfaceCells: 0, markers: [], byRoom: new Map() };
  for (const [key, cell] of Object.entries(cells)) {
    if (cell.points < MIN_CELL_POINTS) continue;
    const [i, j] = key.split(",").map(Number) as [number, number];
    const u = (i + 0.5) * COVERAGE_CELL_METRES;
    const v = (j + 0.5) * COVERAGE_CELL_METRES;
    const nearest = nearestCamera(walk, u, v);
    if (nearest.distance > MAX_CELL_DISTANCE) continue;
    found.surfaceCells += 1;
    if (cell.frames > THIN_FRAMES) continue;
    const roomId = walk.roomIds[nearest.index] ?? null;
    const counts = found.byRoom.get(roomId) ?? new Map<ScanCoverageDirection, number>();
    const side = sideFromRoomStart(walk, roomId, u, v);
    counts.set(side, (counts.get(side) ?? 0) + 1);
    found.byRoom.set(roomId, counts);
    const { floor } = walk;
    const height = cell.heightSum / cell.points;
    found.markers.push({
      position: add(floor.origin, scale(floor.ahead, u), scale(floor.side, v), scale(floor.up, height)),
      frames: cell.frames,
    });
  }
  return found;
}

/** Consecutive photos of one room that moved or turned too far apart. */
function countGaps(walk: Walk): Map<RoomId, number> {
  const gaps = new Map<RoomId, number>();
  for (let index = 1; index < walk.cameras.length; index += 1) {
    const roomId = walk.roomIds[index] ?? null;
    if (roomId !== (walk.roomIds[index - 1] ?? null)) continue;
    const previous = walk.cameras[index - 1] as PosedCamera;
    const current = walk.cameras[index] as PosedCamera;
    const distance = Math.hypot(...sub(current.extrinsics.position, previous.extrinsics.position));
    if (distance > GAP_METRES || angleBetween(previous, current) > GAP_DEGREES) {
      gaps.set(roomId, (gaps.get(roomId) ?? 0) + 1);
    }
  }
  return gaps;
}

/** The hints of a draft: its thinly covered cells (for the viewer) and, per room, where to add photos. */
export function computeCoverage(input: {
  cameras: PosedCamera[];
  /** Each photo's room, in the cameras' order. */
  roomIds: RoomId[];
  cells: CoverageCells;
}): ScanCoverage {
  const walk = walkOf(input.cameras, input.roomIds);
  const thin = findThinCells(walk, input.cells);
  const gaps = countGaps(walk);
  const rooms = [...walk.roomStart.keys()].flatMap((roomId) => {
    const directions = [...(thin.byRoom.get(roomId) ?? new Map<ScanCoverageDirection, number>()).entries()]
      .filter(([, count]) => count >= MIN_THIN_CELLS_PER_DIRECTION)
      .sort((a, b) => b[1] - a[1])
      .map(([side]) => side);
    const roomGaps = gaps.get(roomId) ?? 0;
    return directions.length > 0 || roomGaps > 0
      ? [{ room_id: roomId, thin_directions: directions, gaps: roomGaps }]
      : [];
  });
  thin.markers.sort((a, b) => a.frames - b.frames);
  return {
    version: 1,
    cell_size_m: COVERAGE_CELL_METRES,
    surface_cells: thin.surfaceCells,
    thin_cells: thin.markers.length,
    markers: thin.markers.slice(0, MAX_MARKERS).map((marker) => marker.position.map(round) as Vec3),
    rooms,
  };
}

function round(value: number): number {
  return Math.round(value * 100) / 100;
}

/** Where the viewer starts: the first photo's camera. */
export function startPoseOf(camera: PosedCamera): ScanViewerPose {
  return {
    position: camera.extrinsics.position,
    quaternion: camera.extrinsics.quaternion,
    coordinate_system: camera.extrinsics.coordinateSystem,
  };
}
