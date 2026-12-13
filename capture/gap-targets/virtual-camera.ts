// A photo computed from the room grid, as a LiDAR phone at that pose would record it
//. Used to check, without anyone filming, that following a card
// clears its target and that filming from the wrong spot does not, and to build test rooms. A ray
// stops at a cell marked as surface, at the floor and at the room's walls (RoomPlan measured both,
// so a blind spot's floor is still floor); everything else is taken as open: a blind spot is
// assumed empty behind its opening, the furniture around it is what the scan measured. The point
// lands on the surface's face with the LiDAR's few centimetres of drift.

import { CELL_M, type DepthMap, POINT_STRIDE, type RoomGrid, type Vec3, walkCells } from "./grid";
import type { StateMap } from "./model";
import { DONE_STAND_PHOTOS, type GapCard, type GapTracker, type ItemState, type PhotoInput } from "./tracker";

/** The phone's LiDAR map: 256 x 192, about 71 degrees across (fx 178). */
const WIDTH = 256;
const HEIGHT = 192;
const FX = 178;

const MAX_DEPTH_M = 5;

/**
 * A measured point scatters this far around the surface, either way (ARKit drifts 2–6 cm, grid.ts),
 * the same pseudo-random amount for the same pixel and pose on every run.
 */
const DRIFT_M = 0.04;

/** A fixed pseudo-random number in [-1, 1) for a pixel of a pose. */
function drift(seed: number, pixel: number): number {
  let h = Math.imul(seed ^ pixel, 0x9e3779b1);
  h = Math.imul(h ^ (h >>> 15), 0x85ebca6b);
  h ^= h >>> 13;
  return ((h >>> 0) / 4294967296) * 2 - 1;
}

/** A seed from the pose, so two photos from different poses drift differently. */
function poseSeed(m: readonly number[]): number {
  let h = 0x811c9dc5;
  for (const value of m) h = Math.imul(h ^ Math.round(value * 1e4), 0x01000193);
  return h;
}

/** Column-major camera-to-world for a camera at `eye` looking at `target`, x right and y up (never straight up or down). */
export function lookAt(eye: Vec3, target: Vec3): number[] {
  const f = normalize([target[0] - eye[0], target[1] - eye[1], target[2] - eye[2]]);
  const right = normalize(cross(f, [0, 1, 0]));
  const up = cross(right, f);
  return [...right, 0, ...up, 0, -f[0], -f[1], -f[2], 0, ...eye, 1];
}

function normalize(v: Vec3): Vec3 {
  const n = Math.hypot(...v);
  return [v[0] / n, v[1] / n, v[2] / n];
}

function cross(a: Vec3, b: Vec3): Vec3 {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}

/** The room a virtual photo is taken in: the grid's geometry and which cells are surfaces. */
export type VirtualScene = { grid: RoomGrid; states: StateMap };

/**
 * The map has the phone's size, but only the pixels the grid reads (every POINT_STRIDE-th row and
 * column, grid.ts) are measured; the others are left unmeasured (confidence 0). The grid gets the
 * same evidence as from a full map, at a quarter of the rays.
 */

export function virtualDepth(scene: VirtualScene, cameraToWorld: readonly number[]): DepthMap {
  const m = cameraToWorld;
  const origin: Vec3 = [m[12] as number, m[13] as number, m[14] as number];
  const cx = WIDTH / 2;
  const cy = HEIGHT / 2;
  const depth = new Float32Array(WIDTH * HEIGHT);
  const confidence = new Uint8Array(WIDTH * HEIGHT);
  const seed = poseSeed(cameraToWorld);
  for (let v = 0; v < HEIGHT; v += POINT_STRIDE) {
    for (let u = 0; u < WIDTH; u += POINT_STRIDE) {
      const xc = (u + 0.5 - cx) / FX;
      const yc = -(v + 0.5 - cy) / FX;
      // Camera ray with z = -1, so the distance along the ray parameter t is the depth.
      const dir: Vec3 = [
        (m[0] as number) * xc + (m[4] as number) * yc - (m[8] as number),
        (m[1] as number) * xc + (m[5] as number) * yc - (m[9] as number),
        (m[2] as number) * xc + (m[6] as number) * yc - (m[10] as number),
      ];
      const surface = surfaceDepth(scene, origin, dir);
      if (!(surface < MAX_DEPTH_M)) continue;
      const pixel = v * WIDTH + u;
      depth[pixel] = surface + (DRIFT_M * drift(seed, pixel)) / Math.hypot(...dir);
      confidence[pixel] = 2;
    }
  }
  return {
    width: WIDTH,
    height: HEIGHT,
    intrinsics: { fx: FX, fy: FX, cx, cy },
    cameraToWorld: [...cameraToWorld],
    depth,
    confidence,
  };
}

/** The first surface along the ray: a surface cell's face, or the room's floor or wall. */
function surfaceDepth(scene: VirtualScene, origin: Vec3, dir: Vec3): number {
  const shell = Math.min(MAX_DEPTH_M, shellDepth(scene.grid, origin, dir));
  let hit = -1;
  walkCells(scene.grid, origin, [dir[0] * shell, dir[1] * shell, dir[2] * shell], (cell) => {
    if (scene.states[cell] !== 2) return true;
    hit = cell;
    return false;
  });
  return hit >= 0 ? faceDepth(scene.grid, hit, origin, dir) : shell;
}

/** Where the ray meets the face of the cell it hit, as a LiDAR measures a surface. The ray's axis component is -1, so the parameter is the depth. */
function faceDepth(grid: RoomGrid, cell: number, origin: Vec3, dir: Vec3): number {
  const [ix, iy, iz] = grid.coords(cell);
  const index = [ix, iy, iz];
  let enter = -Infinity;
  for (let axis = 0; axis < 3; axis += 1) {
    const d = dir[axis] as number;
    if (d === 0) continue;
    const low = (grid.origin[axis] as number) + (index[axis] as number) * CELL_M;
    const a = (low - (origin[axis] as number)) / d;
    const b = (low + CELL_M - (origin[axis] as number)) / d;
    enter = Math.max(enter, Math.min(a, b));
  }
  return enter;
}

/** Where the ray meets the room itself: the floor plane or a wall of the outline, whichever comes first. */
function shellDepth(grid: RoomGrid, origin: Vec3, dir: Vec3): number {
  let t = dir[1] < 0 ? (grid.floorY - origin[1]) / dir[1] : Infinity;
  const outline = grid.outline;
  for (let i = 0; i < outline.length; i += 1) {
    const [ax, az] = outline[i] as readonly [number, number];
    const [bx, bz] = outline[(i + 1) % outline.length] as readonly [number, number];
    const ex = bx - ax;
    const ez = bz - az;
    const denominator = dir[0] * ez - dir[2] * ex;
    if (denominator === 0) continue;
    // Ray origin + t * dir meets the edge a + s * e, with s in [0, 1].
    const along = ((ax - origin[0]) * ez - (az - origin[2]) * ex) / denominator;
    const s = ((ax - origin[0]) * dir[2] - (az - origin[2]) * dir[0]) / denominator;
    if (along > 0 && s >= 0 && s <= 1) t = Math.min(t, along);
  }
  return t;
}

/** A whole photo for the tracker: the virtual depth, and a camera of the same size and view. */
export function virtualPhoto(
  scene: VirtualScene,
  cameraToWorld: readonly number[],
  id: string,
  round: number,
): PhotoInput {
  const depth = virtualDepth(scene, cameraToWorld);
  return {
    id,
    round,
    blur: 0,
    camera: {
      cameraToWorld: depth.cameraToWorld,
      intrinsics: depth.intrinsics,
      width: depth.width,
      height: depth.height,
    },
    depth,
  };
}

export type FilmedItem = { photos: number; state: ItemState };

/** Where a virtual photographer films from: the room as the photos will show it, the eye, and how many photos at most. */
export type Take = {
  states: StateMap;
  eye: Vec3;
  maxPhotos: number;
  /** Stop once the camera guides to another stand spot than this one (null: film on regardless). */
  spot: number | null;
};

/**
 * A virtual photographer films a card's place from one eye position: the first photo at the place's
 * centre, then panning across its cells, until the item is no longer open, the camera sends the
 * photographer to another stand spot than `spot`, or `maxPhotos` are taken. Runs on the tracker it is
 * given (pass a clone to keep the real one untouched).
 */
export function filmFrom(tracker: GapTracker, card: GapCard, take: Take): FilmedItem {
  const { eye, maxPhotos, spot } = take;
  const scene: VirtualScene = { grid: tracker.grid, states: take.states };
  const looks: Vec3[] = [card.center];
  for (let i = 1; i < maxPhotos; i += 1) {
    looks.push(
      tracker.grid.center(card.cells[Math.floor(((i - 1) * card.cells.length) / (maxPhotos - 1))] as number),
    );
  }
  let state = itemOf(tracker, card.id);
  let photos = 0;
  for (const look of looks) {
    if (state.status !== "open" || (spot !== null && state.spot !== spot)) break;
    tracker.addPhoto(virtualPhoto(scene, lookAt(eye, look), `virtual-${card.id}-${photos}`, 4));
    photos += 1;
    state = itemOf(tracker, card.id);
  }
  return { photos, state };
}

export type FollowedItem = FilmedItem & { spots: number[] };

/**
 * A virtual photographer doing what the phone says: it films from the stand spot the camera guides to,
 * moves on when the camera sends it to the next one, and stops when the item is ticked off or after
 * DONE_STAND_PHOTOS photos per stand spot. `spots` lists the stand spots it filmed from, in order.
 */
export function followCard(tracker: GapTracker, card: GapCard, states: StateMap): FollowedItem {
  let state = itemOf(tracker, card.id);
  let photos = 0;
  const spots: number[] = [];
  const most = card.stands.length * DONE_STAND_PHOTOS;
  while (state.status === "open" && photos < most) {
    const spot = state.spot;
    const stand = card.stands[spot];
    if (!stand) throw new Error(`Gap item ${card.id} guides to a missing stand spot ${spot}`);
    spots.push(spot);
    const filmed = filmFrom(tracker, card, {
      states,
      eye: stand.eye,
      maxPhotos: Math.min(DONE_STAND_PHOTOS, most - photos),
      spot,
    });
    photos += filmed.photos;
    state = filmed.state;
  }
  return { photos, state, spots };
}

function itemOf(tracker: GapTracker, id: number): ItemState {
  const item = tracker.items().find((entry) => entry.id === id);
  if (!item) throw new Error(`No gap item ${id}`);
  return item;
}
