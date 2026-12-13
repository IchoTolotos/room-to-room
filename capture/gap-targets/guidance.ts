// What the camera draws while the photographer films a gap item, as pure
// geometry: the ring on the floor at the stand spot and the frame on the place's open side, both in
// the scan frame (the native overlay projects them every display frame), and, from the camera's
// pose, the arrow at the screen's edge when the place is off screen and the hint to hold the phone
// higher or lower. The replay tool draws the same on recorded photos.

import type { DepthMap, Vec3 } from "./grid";
import { type GapTarget, STAND_HEIGHT_M, STAND_RING_M, type StandSpot } from "./model";

/** Corners of the ring: enough for a round look at any size on screen. */
const RING_POINTS = 24;
/** The ring floats this far above the floor, so the floor's own drift never hides it. */
const RING_LIFT_M = 0.01;
/** Points nearer than this in front of the camera are not drawn (ARKit's own near plane). */
const NEAR_M = 0.05;

/** A camera as the screen or a photo shows it: pose in the scan frame, pixel intrinsics, size (x right, y down). */
export type ViewCamera = {
  position: Vec3;
  right: Vec3;
  up: Vec3;
  /** Where the camera looks (its -z axis). */
  forward: Vec3;
  fx: number;
  fy: number;
  cx: number;
  cy: number;
  width: number;
  height: number;
};

/** A photo's camera (column-major camera-to-world, x right, y up, looking along -z) as a view. */
export function viewOfPhoto(
  cameraToWorld: readonly number[],
  intrinsics: { fx: number; fy: number; cx: number; cy: number },
  size: { width: number; height: number },
): ViewCamera {
  const m = cameraToWorld;
  const at = (i: number): number => m[i] as number;
  return {
    position: [at(12), at(13), at(14)],
    right: [at(0), at(1), at(2)],
    up: [at(4), at(5), at(6)],
    forward: [-at(8), -at(9), -at(10)],
    ...intrinsics,
    ...size,
  };
}

function dot(a: Vec3, b: Vec3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

/** The point in the camera's axes: right, up, and depth along the view. */
function inCamera(view: ViewCamera, point: Vec3): Vec3 {
  const d: Vec3 = [point[0] - view.position[0], point[1] - view.position[1], point[2] - view.position[2]];
  return [dot(d, view.right), dot(d, view.up), dot(d, view.forward)];
}

/** The point on screen (pixels, y down), or null when it lies behind or at the camera. */
export function projectInView(view: ViewCamera, point: Vec3): [number, number] | null {
  const [x, y, z] = inCamera(view, point);
  if (z <= NEAR_M) return null;
  return [(view.fx * x) / z + view.cx, (view.fy * -y) / z + view.cy];
}

/** The ring on the floor around a stand spot: STAND_RING_M across a footprint, closed. */
export function standRing(eye: Vec3, floorY: number): Vec3[] {
  return Array.from({ length: RING_POINTS }, (_, i) => {
    const angle = (2 * Math.PI * i) / RING_POINTS;
    return [
      eye[0] + STAND_RING_M * Math.cos(angle),
      floorY + RING_LIFT_M,
      eye[2] + STAND_RING_M * Math.sin(angle),
    ] as Vec3;
  });
}

/**
 * The frame around the place: its box's upright face on the side of the stand spot the photographer films
 * from (the axis along which that spot lies farther from the box's middle), so it outlines the
 * opening the photographer films into, not the furniture's top. Closed, four corners.
 */
export function placeFrame(
  target: Pick<GapTarget, "boxMin" | "boxMax" | "center">,
  stand: StandSpot,
): Vec3[] {
  const { boxMin: lo, boxMax: hi } = target;
  const dx = stand.eye[0] - target.center[0];
  const dz = stand.eye[2] - target.center[2];
  if (Math.abs(dx) >= Math.abs(dz)) {
    const x = dx >= 0 ? hi[0] : lo[0];
    return [
      [x, lo[1], lo[2]],
      [x, lo[1], hi[2]],
      [x, hi[1], hi[2]],
      [x, hi[1], lo[2]],
    ];
  }
  const z = dz >= 0 ? hi[2] : lo[2];
  return [
    [lo[0], lo[1], z],
    [hi[0], lo[1], z],
    [hi[0], hi[1], z],
    [lo[0], hi[1], z],
  ];
}

/** An arrow at the screen's edge: where it sits (pixels) and the way it points (radians, 0 right, clockwise as y runs down). */
export type EdgeArrow = { x: number; y: number; angle: number };

/**
 * The arrow at the screen's edge toward a point that is off screen (null while it is on screen,
 * `insetPx` inside the edges). It points from the screen's middle toward where the point lies;
 * behind the camera, toward the side to turn to (the point's sideways and up offset, as the camera
 * sees it). Placed where that line meets the inset edge.
 */
export function edgeArrow(view: ViewCamera, point: Vec3, insetPx: number): EdgeArrow | null {
  const [x, y, z] = inCamera(view, point);
  const middle: [number, number] = [view.width / 2, view.height / 2];
  let dx: number;
  let dy: number;
  if (z > NEAR_M) {
    const u = (view.fx * x) / z + view.cx;
    const v = (view.fy * -y) / z + view.cy;
    const inside = u >= insetPx && v >= insetPx && u <= view.width - insetPx && v <= view.height - insetPx;
    if (inside) return null;
    dx = u - middle[0];
    dy = v - middle[1];
  } else {
    // Behind: turn toward its side; straight behind, turn right.
    dx = x === 0 && y === 0 ? 1 : x;
    dy = -y;
  }
  const halfW = middle[0] - insetPx;
  const halfH = middle[1] - insetPx;
  const scale = Math.min(halfW / Math.max(Math.abs(dx), 1e-9), halfH / Math.max(Math.abs(dy), 1e-9));
  return { x: middle[0] + dx * scale, y: middle[1] + dy * scale, angle: Math.atan2(dy, dx) };
}

/**
 * Whether the camera is at the stand spot's height: "lower" or "higher" when it is more than
 * STAND_HEIGHT_M off (the tracker then does not count the photo as taken from the stand spot),
 * else null.
 */
export function heightHint(cameraY: number, stand: StandSpot): "lower" | "higher" | null {
  if (cameraY > stand.eye[1] + STAND_HEIGHT_M) return "lower";
  if (cameraY < stand.eye[1] - STAND_HEIGHT_M) return "higher";
  return null;
}

/**
 * The edge arrow's shape: a notched dart, twice as long as it is wide, so its point reads at a
 * glance at any edge (a near-equilateral triangle at the bottom edge read as "up").
 */
const ARROW_HALF_WIDTH = 0.25;
/** The notch cuts this share of the length into the dart's back. */
const ARROW_NOTCH = 0.35;

/** The edge arrow (SVG path data): a notched dart `size` long, its point `size / 2` beyond its seat toward the place. */
export function edgeArrowPath(arrow: EdgeArrow, size: number): string {
  const ax = Math.cos(arrow.angle);
  const ay = Math.sin(arrow.angle);
  const tip: [number, number] = [arrow.x + ax * size * 0.5, arrow.y + ay * size * 0.5];
  const at = (back: number, side: number): string =>
    `${(tip[0] - ax * back * size - ay * side * size).toFixed(1)} ${(tip[1] - ay * back * size + ax * side * size).toFixed(1)}`;
  return `M${tip[0].toFixed(1)} ${tip[1].toFixed(1)} L${at(1, ARROW_HALF_WIDTH)} L${at(1 - ARROW_NOTCH, 0)} L${at(1, -ARROW_HALF_WIDTH)} Z`;
}

/**
 * A point the depth shows to be behind something nearer: the measured depth at its pixel is more
 * than max(OCCLUSION_MARGIN_M, OCCLUSION_SHARE of its distance) nearer than the point. The coverage
 * depth test. Outside the map or without a
 * measurement it is not hidden.
 */
export const OCCLUSION_MARGIN_M = 0.15;
export const OCCLUSION_SHARE = 0.05;

export function hiddenByDepth(
  map: Pick<DepthMap, "width" | "height" | "intrinsics" | "cameraToWorld" | "depth">,
  point: Vec3,
): boolean {
  const m = map.cameraToWorld;
  const at = (i: number): number => m[i] as number;
  const d: Vec3 = [point[0] - at(12), point[1] - at(13), point[2] - at(14)];
  const x = dot(d, [at(0), at(1), at(2)]);
  const y = dot(d, [at(4), at(5), at(6)]);
  const z = -dot(d, [at(8), at(9), at(10)]);
  if (z <= NEAR_M) return false;
  const u = Math.floor((map.intrinsics.fx * x) / z + map.intrinsics.cx);
  const v = Math.floor((map.intrinsics.fy * -y) / z + map.intrinsics.cy);
  if (u < 0 || v < 0 || u >= map.width || v >= map.height) return false;
  const measured = map.depth[v * map.width + u] as number;
  if (!(measured > 0)) return false;
  return measured < z - Math.max(OCCLUSION_MARGIN_M, OCCLUSION_SHARE * z);
}

/**
 * A closed world polyline on screen as SVG path data; segments with an end behind the camera, or
 * that `shown` rejects (hidden behind something), are left out.
 */
export function polylinePath(
  view: ViewCamera,
  points: readonly Vec3[],
  shown: (point: Vec3) => boolean,
): string {
  const projected = points.map((point) => (shown(point) ? projectInView(view, point) : null));
  const parts: string[] = [];
  for (let i = 0; i < projected.length; i += 1) {
    const a = projected[i];
    const b = projected[(i + 1) % projected.length];
    if (a && b) parts.push(`M${a[0].toFixed(1)} ${a[1].toFixed(1)} L${b[0].toFixed(1)} ${b[1].toFixed(1)}`);
  }
  return parts.join(" ");
}
