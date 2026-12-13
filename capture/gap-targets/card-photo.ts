// Which of the photographer's own photos shows a gap target best, and the outline to draw on it
//. The card never shows a render: it shows a sharp scan photo in which
// the place is fully in frame and nothing unrelated stands in front of it, taken from as close to
// the stand direction as the scan has, with one outline around the place.

import { MAX_BLUR } from "../blur";

import { CELL_M, type RoomGrid, unprojectPixel, type Vec3 } from "./grid";
import { hiddenByDepth, standRing } from "./guidance";
import { ENOUGH_SHARE, type GapTarget, MERGE_M, STAND_RING_M, STAND_ZONE_M } from "./model";

export type PhotoCamera = {
  /** Column-major 4x4, the photo's camera (x right, y up, looking along -z) in the scan frame. */
  cameraToWorld: readonly number[];
  intrinsics: { fx: number; fy: number; cx: number; cy: number };
  width: number;
  height: number;
};

/** A photo's depth kept small for the in-front check: every fourth pixel of the LiDAR map. */
export type SmallDepth = {
  width: number;
  height: number;
  intrinsics: { fx: number; fy: number; cx: number; cy: number };
  cameraToWorld: readonly number[];
  depth: Float32Array;
};

export type StoredPhoto = {
  id: string;
  round: number;
  blur: number;
  camera: PhotoCamera;
  depth: SmallDepth;
};

export type CardPhoto = {
  photoId: string;
  /** The outline around the place, in the photo's pixels divided by its width and height (0..1). */
  outline: [number, number][];
  /** Share of the frame the place's box takes. */
  fill: number;
  /** Angle between the photo's view of the place and the stand spot's view, horizontally, in degrees. */
  offAngleDeg: number;
  /** The photo looks at the place from another side than the photographer should film it from. */
  otherSide: boolean;
  /**
   * Most of the place (ENOUGH_SHARE of its sampled cells) lies behind something nearer in this
   * photo: its own LiDAR measured a surface in front of them (guidance.ts hiddenByDepth). The
   * outline then lies on that surface, and the picture's word is "behind".
   */
  hidden: boolean;
  /** Where the photographer stands, in the photo (same units as the outline; may lie outside 0..1). */
  stand: StandInPhoto;
};

/**
 * Where the camera goes, drawn into the card photo, only where the photo itself sees it (`sees`):
 * a mark that lands on furniture in front would point at the furniture.
 * - The path: the last STAND_ZONE_M (an arm's length) of the line from the stand eye into the
 *   place, ending where it enters the place's box. Null when its tip is hidden in this photo or its
 *   start lies behind the camera.
 * - The ring on the floor around the stand spot (guidance.ts standRing); empty when the photo does
 *   not see that floor.
 */
export type StandInPhoto = { path: { from: Point; to: Point } | null; ring: Point[] };

/** The place's box fills this share of a good card photo: big enough to see, with room around it to recognise where it is. */
const FILL_MIN = 0.15;
const FILL_MAX = 0.5;
/** The whole box stays this far (share of the frame) inside the photo's edges. */
const EDGE_MARGIN = 0.02;
/**
 * Most of the place's pixels must show the place's own surroundings (see `showsPlace`); a chair leg
 * or a lamp in front may cover the rest.
 */
const PLACE_IN_SIGHT_SHARE = 0.6;
/** At most this many of the place's cells are checked per photo. */
const PLACE_SAMPLE = 32;
/** Beyond this angle the photo shows the place from another side: the card says so. */
const OTHER_SIDE_DEG = 60;

function project(camera: PhotoCamera | SmallDepth, point: Vec3): [number, number, number] | null {
  const m = camera.cameraToWorld;
  const d = [
    point[0] - (m[12] as number),
    point[1] - (m[13] as number),
    point[2] - (m[14] as number),
  ] as const;
  const x = d[0] * (m[0] as number) + d[1] * (m[1] as number) + d[2] * (m[2] as number);
  const y = d[0] * (m[4] as number) + d[1] * (m[5] as number) + d[2] * (m[6] as number);
  const z = -(d[0] * (m[8] as number) + d[1] * (m[9] as number) + d[2] * (m[10] as number));
  if (z <= 0.15) return null;
  const k = camera.intrinsics;
  return [(k.fx * x) / z + k.cx, (k.fy * -y) / z + k.cy, z];
}

function distanceToBox(point: Vec3, min: Vec3, max: Vec3): number {
  let sum = 0;
  for (let axis = 0; axis < 3; axis += 1) {
    const gap = Math.max(
      (min[axis] as number) - (point[axis] as number),
      (point[axis] as number) - (max[axis] as number),
      0,
    );
    sum += gap * gap;
  }
  return Math.sqrt(sum);
}

/**
 * Whether the photo shows where the place is. No scan photo sees into a blind spot (that is what
 * makes it blind): the furniture around it hides it, the bed when the gap is behind the bed, the
 * desk top when it is under the desk. So the check is not "the place is visible" but "what the
 * photo's own LiDAR measured where the place is lies at the place": within MERGE_M of its box, the
 * distance under which blind spots already count as one place. Something farther in front (a chair
 * before the desk, a door) hides the place from this photo. Pixels without a measurement say nothing.
 */
function showsPlace(photo: StoredPhoto, target: GapTarget, probe: readonly Vec3[]): boolean {
  const depth = photo.depth;
  let shown = 0;
  for (const point of probe) {
    const p = project(depth, point);
    if (!p) continue;
    const u = Math.floor(p[0]);
    const v = Math.floor(p[1]);
    if (u < 0 || v < 0 || u >= depth.width || v >= depth.height) continue;
    const d = depth.depth[v * depth.width + u] as number;
    if (!(d > 0)) {
      shown += 1;
      continue;
    }
    if (distanceToBox(unprojectPixel(depth, u, v, d), target.boxMin, target.boxMax) <= MERGE_M) shown += 1;
  }
  return shown >= PLACE_IN_SIGHT_SHARE * probe.length;
}

type Point = [number, number];

function cross(o: Point, a: Point, b: Point): number {
  return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
}

/** One chain of the hull: points kept while they turn left. */
function hullChain(points: readonly Point[]): Point[] {
  const chain: Point[] = [];
  for (const p of points) {
    while (
      chain.length >= 2 &&
      cross(chain[chain.length - 2] as Point, chain[chain.length - 1] as Point, p) <= 0
    )
      chain.pop();
    chain.push(p);
  }
  return chain;
}

function convexHull(points: Point[]): Point[] {
  const sorted = [...points].sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  if (sorted.length <= 2) return sorted;
  const lower = hullChain(sorted);
  const upper = hullChain([...sorted].reverse());
  return [...lower.slice(0, -1), ...upper.slice(0, -1)];
}

function horizontalAngleDeg(a: [number, number], b: [number, number]): number {
  const cos = (a[0] * b[0] + a[1] * b[1]) / (Math.hypot(...a) * Math.hypot(...b));
  return (Math.acos(Math.max(-1, Math.min(1, cos))) * 180) / Math.PI;
}

function boxCorners(min: Vec3, max: Vec3): Vec3[] {
  const corners: Vec3[] = [];
  for (const x of [min[0], max[0]])
    for (const y of [min[1], max[1]]) for (const z of [min[2], max[2]]) corners.push([x, y, z]);
  return corners;
}

/** The box's corners in the photo, or null when one falls outside the frame's margin or behind the camera. */
function framedBox(
  camera: PhotoCamera,
  corners: readonly Vec3[],
): { minU: number; maxU: number; minV: number; maxV: number } | null {
  const { width, height } = camera;
  const us: number[] = [];
  const vs: number[] = [];
  for (const corner of corners) {
    const p = project(camera, corner);
    if (!p) return null;
    const inside =
      p[0] >= EDGE_MARGIN * width &&
      p[0] <= (1 - EDGE_MARGIN) * width &&
      p[1] >= EDGE_MARGIN * height &&
      p[1] <= (1 - EDGE_MARGIN) * height;
    if (!inside) return null;
    us.push(p[0]);
    vs.push(p[1]);
  }
  return {
    minU: Math.min(...us),
    maxU: Math.max(...us),
    minV: Math.min(...vs),
    maxV: Math.max(...vs),
  };
}

/** 1 when the box fills 15–50 % of the frame, falling off on either side. */
function fillScore(fill: number): number {
  if (fill < FILL_MIN) return fill / FILL_MIN;
  if (fill > FILL_MAX) return Math.max(0, 1 - (fill - FILL_MAX) / FILL_MAX);
  return 1;
}

type Candidate = { score: number; photo: StoredPhoto; fill: number; offAngleDeg: number };

type PhotoCheck = {
  grid: RoomGrid;
  target: GapTarget;
  corners: readonly Vec3[];
  probe: readonly Vec3[];
  standView: Point;
};

/** The photo as a card candidate, or null when it is blurred, cuts the place off or does not show it. */
function candidate(check: PhotoCheck, photo: StoredPhoto): Candidate | null {
  if (photo.blur > MAX_BLUR) return null;
  const box = framedBox(photo.camera, check.corners);
  if (!box || !showsPlace(photo, check.target, check.probe)) return null;
  const fill = ((box.maxU - box.minU) * (box.maxV - box.minV)) / (photo.camera.width * photo.camera.height);
  const m = photo.camera.cameraToWorld;
  const center = check.target.center;
  const photoView: Point = [center[0] - (m[12] as number), center[2] - (m[14] as number)];
  const offAngleDeg = Math.hypot(...photoView) > CELL_M ? horizontalAngleDeg(photoView, check.standView) : 0;
  // Direction counts most (cos of the angle, weight 2), then framing, then sharpness.
  const score =
    2 * Math.cos((offAngleDeg * Math.PI) / 180) +
    fillScore(fill) -
    photo.blur +
    (photo.round === 1 ? 0.05 : 0);
  return { score, photo, fill, offAngleDeg };
}

/** The place's cells drawn into the photo: the hull of their corners, as shares of its width and height. */
function outlineIn(grid: RoomGrid, cells: Int32Array, camera: PhotoCamera): Point[] {
  const points: Point[] = [];
  const half = CELL_M / 2;
  for (const cell of cells) {
    const c = grid.center(cell);
    for (const corner of boxCorners(
      [c[0] - half, c[1] - half, c[2] - half],
      [c[0] + half, c[1] + half, c[2] + half],
    )) {
      const p = project(camera, corner);
      if (p) points.push([p[0] / camera.width, p[1] / camera.height]);
    }
  }
  return convexHull(points);
}

/** A point in the photo as shares of its width and height, or null when it lies behind the camera. */
function inPhoto(camera: PhotoCamera, point: Vec3): Point | null {
  const p = project(camera, point);
  return p ? [p[0] / camera.width, p[1] / camera.height] : null;
}

/** Where the line from the eye to the place's middle enters the place's box (the eye is outside it). */
function boxEntry(eye: Vec3, target: GapTarget): Vec3 {
  let enter = 0;
  for (let axis = 0; axis < 3; axis += 1) {
    const d = (target.center[axis] as number) - (eye[axis] as number);
    if (d === 0) continue;
    const a = ((target.boxMin[axis] as number) - (eye[axis] as number)) / d;
    const b = ((target.boxMax[axis] as number) - (eye[axis] as number)) / d;
    enter = Math.max(enter, Math.min(a, b));
  }
  const t = Math.min(1, enter);
  return [0, 1, 2].map(
    (axis) => (eye[axis] as number) + t * ((target.center[axis] as number) - (eye[axis] as number)),
  ) as Vec3;
}

/**
 * Whether the photo sees the point: its own LiDAR at the point's pixel measured something within
 * STAND_RING_M (the marks' own size) of it. Outside the depth map or without a measurement it says
 * nothing, and the mark is not drawn.
 */
function sees(photo: StoredPhoto, point: Vec3): boolean {
  const depth = photo.depth;
  const p = project(depth, point);
  if (!p) return false;
  const u = Math.floor(p[0]);
  const v = Math.floor(p[1]);
  if (u < 0 || v < 0 || u >= depth.width || v >= depth.height) return false;
  const d = depth.depth[v * depth.width + u] as number;
  if (!(d > 0)) return false;
  const seen = unprojectPixel(depth, u, v, d);
  return Math.hypot(seen[0] - point[0], seen[1] - point[1], seen[2] - point[2]) <= STAND_RING_M;
}

/** The camera's last arm's length into the place, in the photo; null when the photo does not see its tip. */
function pathIn(photo: StoredPhoto, eye: Vec3, target: GapTarget): StandInPhoto["path"] {
  const entry = boxEntry(eye, target);
  if (!sees(photo, entry)) return null;
  const back: Vec3 = [eye[0] - entry[0], eye[1] - entry[1], eye[2] - entry[2]];
  const scale = Math.min(1, STAND_ZONE_M / Math.hypot(...back));
  const from = inPhoto(photo.camera, [
    entry[0] + back[0] * scale,
    entry[1] + back[1] * scale,
    entry[2] + back[2] * scale,
  ]);
  const to = inPhoto(photo.camera, entry);
  return from && to ? { from, to } : null;
}

/** The floor ring around a stand spot in the photo; empty when the photo does not see that floor or part of the ring lies behind the camera. */
function ringIn(photo: StoredPhoto, eye: Vec3, floorY: number): Point[] {
  if (!sees(photo, [eye[0], floorY, eye[2]])) return [];
  const ring: Point[] = [];
  for (const corner of standRing(eye, floorY)) {
    const q = inPhoto(photo.camera, corner);
    if (!q) return [];
    ring.push(q);
  }
  return ring;
}

/**
 * The best scan photo for the card: sharp, the place's whole box in frame, the place not hidden by
 * something in front, looking from as close to the stand direction as possible, the box filling
 * 15–50 % of the frame. Level-round photos win ties. Null when no photo qualifies: then the place
 * is not a card.
 */
export function chooseCardPhoto(
  grid: RoomGrid,
  target: GapTarget,
  photos: readonly StoredPhoto[],
): CardPhoto | null {
  const stand = target.stands[0] as GapTarget["stands"][number];
  const cells = target.cells;
  const count = Math.min(PLACE_SAMPLE, cells.length);
  const check: PhotoCheck = {
    grid,
    target,
    corners: boxCorners(target.boxMin, target.boxMax),
    probe: Array.from({ length: count }, (_, i) =>
      grid.center(cells[Math.floor((i * cells.length) / count)] as number),
    ),
    standView: [target.center[0] - stand.eye[0], target.center[2] - stand.eye[2]],
  };
  let best: Candidate | null = null;
  for (const photo of photos) {
    const next = candidate(check, photo);
    if (next && (!best || next.score > best.score)) best = next;
  }
  if (!best) return null;
  return {
    photoId: best.photo.id,
    outline: outlineIn(grid, cells, best.photo.camera),
    fill: best.fill,
    offAngleDeg: best.offAngleDeg,
    otherSide: best.offAngleDeg > OTHER_SIDE_DEG,
    hidden:
      check.probe.filter((point) => hiddenByDepth(best.photo.depth, point)).length >=
      ENOUGH_SHARE * check.probe.length,
    stand: {
      path: pathIn(best.photo, stand.eye, target),
      ring: ringIn(best.photo, stand.eye, grid.floorY),
    },
  };
}
