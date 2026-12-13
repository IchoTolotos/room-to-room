// Discretize measured room polygons and score which patches each camera can see.
// For live occlusion checks against depth, see surface-coverage.ts.

import type { RoomSurface } from "./surface-coverage";
import { MAX_VIEW_DISTANCE, SURFACE_CELL, viewWeight } from "./surface-rule";

export type Vec3 = readonly [number, number, number];

/** One SURFACE_CELL patch of a measured surface: its centre and the normal facing the room. */
export type SurfacePatch = { kind: RoomSurface["kind"]; center: Vec3; normal: Vec3 };

/** A photo's camera: column-major 4x4 camera-to-world (rub, the image as uploaded) and intrinsics in its pixels. */
export type PatchCamera = {
  cameraToWorld: readonly number[];
  fx: number;
  fy: number;
  cx: number;
  cy: number;
  width: number;
  height: number;
};

/** Part of the picture's edge where a patch does not count yet (it is barely in the photo). */
const PICTURE_MARGIN = 0.04;
/** A wall patch further than this outside every floor is another room's wall seen through a door. */
const OUTSIDE_FLOOR_M = 0.4;

const dot = (a: Vec3, b: Vec3): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const sub = (a: Vec3, b: Vec3): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];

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

function centroid(corners: readonly Vec3[]): Vec3 {
  const sum = corners.reduce<[number, number, number]>(
    (s, c) => [s[0] + c[0], s[1] + c[1], s[2] + c[2]],
    [0, 0, 0],
  );
  return [sum[0] / corners.length, sum[1] / corners.length, sum[2] / corners.length];
}

function insideFootprint(x: number, z: number, corners: readonly Vec3[]): boolean {
  let inside = false;
  for (let i = 0, j = corners.length - 1; i < corners.length; j = i, i += 1) {
    const a = corners[i] as Vec3;
    const b = corners[j] as Vec3;
    if (a[2] > z !== b[2] > z && x < ((b[0] - a[0]) * (z - a[2])) / (b[2] - a[2]) + a[0]) inside = !inside;
  }
  return inside;
}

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

/** The wall's horizontal direction: its longest outline edge, flattened; null for a sliver. */
function wallTangent(corners: readonly Vec3[]): Vec3 | null {
  let best: Vec3 | null = null;
  let bestLength = 0;
  corners.forEach((corner, index) => {
    const next = corners[(index + 1) % corners.length] as Vec3;
    const edge: Vec3 = [next[0] - corner[0], 0, next[2] - corner[2]];
    const edgeLength = Math.hypot(edge[0], edge[2]);
    if (edgeLength > bestLength) {
      bestLength = edgeLength;
      best = [edge[0] / edgeLength, 0, edge[2] / edgeLength];
    }
  });
  return bestLength > 0.05 ? best : null;
}

/**
 * Which side of a wall (horizontal unit `flat`, along `tangent` with extent `[minU, maxU]`) faces
 * the room: weighted by inverse distance over cameras that project onto the wall's span (so cameras
 * in the other leg of an L-shaped room do not flip an inner corner wall), falling back to all nearby
 * cameras, else towards `fallback` (the floor's centre).
 */
function roomSide(
  centre: Vec3,
  flat: Vec3,
  span: { tangent: Vec3; minU: number; maxU: number },
  input: { cameras: readonly Vec3[]; fallback: Vec3 },
): Vec3 {
  const SPAN_SLACK_M = 0.5;
  let spanBalance = 0;
  let allBalance = 0;
  for (const camera of input.cameras) {
    const offset = sub(camera, centre);
    const side = dot(offset, flat);
    if (side === 0) continue;
    const u = dot(camera, span.tangent);
    const alongExcess = u < span.minU ? span.minU - u : u > span.maxU ? u - span.maxU : 0;
    const dist = Math.hypot(side, alongExcess);
    if (dist > MAX_VIEW_DISTANCE) continue;
    const sign = side > 0 ? 1 : -1;
    allBalance += sign;
    if (alongExcess <= SPAN_SLACK_M) {
      spanBalance += sign / Math.max(0.5, dist);
    }
  }
  const balance = spanBalance !== 0 ? spanBalance : allBalance;
  const facesFlat = balance !== 0 ? balance > 0 : dot(sub(input.fallback, centre), flat) >= 0;
  return facesFlat ? flat : [-flat[0], 0, -flat[2]];
}

function wallPatches(
  corners: readonly Vec3[],
  side: { cameras: readonly Vec3[]; fallback: Vec3 },
): SurfacePatch[] {
  const tangent = wallTangent(corners);
  if (!tangent) return [];
  const centre = centroid(corners);
  const along = corners.map((corner) => dot(corner, tangent));
  const heights = corners.map((corner) => corner[1]);
  const [minU, maxU, minV, maxV] = [
    Math.min(...along),
    Math.max(...along),
    Math.min(...heights),
    Math.max(...heights),
  ];
  const normal = roomSide(centre, [tangent[2], 0, -tangent[0]], { tangent, minU, maxU }, side);
  const depth = dot(centre, normal);
  const patches: SurfacePatch[] = [];
  for (let iu = Math.floor(minU / SURFACE_CELL); (iu + 0.5) * SURFACE_CELL < maxU; iu += 1) {
    const u = (iu + 0.5) * SURFACE_CELL;
    if (u < minU) continue;
    for (let iv = Math.floor(minV / SURFACE_CELL); (iv + 0.5) * SURFACE_CELL < maxV; iv += 1) {
      const v = (iv + 0.5) * SURFACE_CELL;
      if (v < minV) continue;
      patches.push({
        kind: "wall",
        center: [normal[0] * depth + tangent[0] * u, v, normal[2] * depth + tangent[2] * u],
        normal,
      });
    }
  }
  return patches;
}

function levelPatches(kind: "floor" | "ceiling", corners: readonly Vec3[]): SurfacePatch[] {
  const xs = corners.map((corner) => corner[0]);
  const zs = corners.map((corner) => corner[2]);
  const height = centroid(corners)[1];
  const normal: Vec3 = kind === "floor" ? [0, 1, 0] : [0, -1, 0];
  const patches: SurfacePatch[] = [];
  for (let ix = Math.floor(Math.min(...xs) / SURFACE_CELL); ix * SURFACE_CELL < Math.max(...xs); ix += 1) {
    for (let iz = Math.floor(Math.min(...zs) / SURFACE_CELL); iz * SURFACE_CELL < Math.max(...zs); iz += 1) {
      const x = (ix + 0.5) * SURFACE_CELL;
      const z = (iz + 0.5) * SURFACE_CELL;
      if (insideFootprint(x, z, corners)) patches.push({ kind, center: [x, height, z], normal });
    }
  }
  return patches;
}

/**
 * The patches of one room's measured surfaces. Walls face the room: the side where more of its
 * photos (`cameras`, their positions) were taken, else its floor's centre (the phone's floor often
 * runs on under a door, so its centre may lie past a wall). Walls of another room seen through a
 * door (outside every floor) are left out, as the phone leaves them out.
 */
export function surfacePatches(surfaces: readonly RoomSurface[], cameras: readonly Vec3[]): SurfacePatch[] {
  const floors = surfaces
    .filter((surface) => surface.kind === "floor")
    .map((surface) => cornersOf(surface.polygon))
    .filter((corners) => corners.length >= 3);
  const centre =
    floors.length > 0
      ? centroid(floors.map(centroid))
      : cameras.length > 0
        ? centroid(cameras)
        : ([0, 0, 0] as Vec3);
  const patches: SurfacePatch[] = [];
  for (const surface of surfaces) {
    const corners = cornersOf(surface.polygon);
    if (corners.length < 3) continue;
    if (surface.kind !== "wall") {
      patches.push(...levelPatches(surface.kind, corners));
      continue;
    }
    for (const patch of wallPatches(corners, {
      cameras,
      fallback: [centre[0], corners[0]?.[1] ?? 0, centre[2]],
    })) {
      if (
        floors.length === 0 ||
        floors.some((floor) => outsideFootprint(patch.center[0], patch.center[2], floor) <= OUTSIDE_FLOOR_M)
      )
        patches.push(patch);
    }
  }
  return patches;
}

/** Square metres the patches cover. */
export function patchArea(patches: readonly SurfacePatch[]): number {
  return patches.length * SURFACE_CELL * SURFACE_CELL;
}

/**
 * A patch (index) a photo sees, what the view weighs (surface-rule.ts viewWeight) and where the
 * photo's camera stood relative to it (camera minus patch centre, surface-rule.ts SpotView).
 */
export type SeenPatch = { patch: number; weight: number; offset: Vec3 };

/** What the photo's view of the patch weighs, the way the review counts it (surface-coverage.ts photoCovers); 0 is no view. */
export function photoViewWeight(patch: SurfacePatch, photo: PatchCamera): number {
  const m = photo.cameraToWorld;
  const camera: Vec3 = [m[12] as number, m[13] as number, m[14] as number];
  const toCamera = sub(camera, patch.center);
  const distance = Math.hypot(toCamera[0], toCamera[1], toCamera[2]);
  if (distance === 0 || distance > MAX_VIEW_DISTANCE) return 0;
  const weight = viewWeight(patch.kind, dot(toCamera, patch.normal) / distance);
  if (weight === 0) return 0;
  // Into the camera's frame: x right, y up, looking along -z.
  const offset = sub(patch.center, camera);
  const x = dot(offset, [m[0] as number, m[1] as number, m[2] as number]);
  const y = dot(offset, [m[4] as number, m[5] as number, m[6] as number]);
  const z = dot(offset, [m[8] as number, m[9] as number, m[10] as number]);
  if (z > -0.05) return 0;
  const u = (photo.fx * x) / -z + photo.cx;
  const v = (photo.fy * -y) / -z + photo.cy;
  const inPicture =
    u >= photo.width * PICTURE_MARGIN &&
    u <= photo.width * (1 - PICTURE_MARGIN) &&
    v >= photo.height * PICTURE_MARGIN &&
    v <= photo.height * (1 - PICTURE_MARGIN);
  return inPicture ? weight : 0;
}

/** The patches a photo sees, with what each view weighs. */
export function patchesSeenBy(patches: readonly SurfacePatch[], photo: PatchCamera): SeenPatch[] {
  const m = photo.cameraToWorld;
  const camera: Vec3 = [m[12] as number, m[13] as number, m[14] as number];
  const seen: SeenPatch[] = [];
  for (let index = 0; index < patches.length; index += 1) {
    const patch = patches[index] as SurfacePatch;
    const weight = photoViewWeight(patch, photo);
    if (weight > 0) seen.push({ patch: index, weight, offset: sub(camera, patch.center) });
  }
  return seen;
}
