// The similarity transform (rotation, translation, scale) between two separately posed runs of one
// location, from the photos both posed: it carries one run's cameras into the other's frame, and
// its scale carries that run's depth maps along (room-links.ts joins neighbouring room runs so).
//
// The solve is robust: rotation is the average of the per-photo rotations that agree with the
// largest consistent group (others are outliers), then scale and translation are a least-squares
// fit of the camera centres (Umeyama with the rotation fixed), refit without centres that miss by
// far more than the rest.

import type { DepthImage } from "./codecs/exr";
import type { PosedCamera } from "./point-cloud";

export type Vec3 = [number, number, number];
export type Quat = [number, number, number, number]; // x, y, z, w

/** Per-photo rotations further than this from the consensus are outliers. */
export const ROTATION_INLIER_DEGREES = 5;
/** A centre whose residual exceeds this many times the median residual is an outlier... */
export const POSITION_OUTLIER_FACTOR = 3;
/** ...unless it is within this share of the run's spread, which any good fit may leave. */
export const POSITION_OUTLIER_FLOOR = 0.02;
/** Fewer shared photos than this cannot place a run. */
export const MIN_SHARED_PHOTOS = 3;

export type Similarity = { rotation: Quat; scale: number; translation: Vec3 };

export type SimilarityFit = Similarity & {
  /** Indices (into the pairs) used for the final fit. */
  inliers: number[];
  /** Per pair, after the fit: centre distance (target run units) and rotation difference (degrees). */
  positionResiduals: number[];
  rotationResiduals: number[];
};

export class JoinError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "JoinError";
  }
}

export function mul(a: Quat, b: Quat): Quat {
  const [ax, ay, az, aw] = a;
  const [bx, by, bz, bw] = b;
  return [
    aw * bx + ax * bw + ay * bz - az * by,
    aw * by - ax * bz + ay * bw + az * bx,
    aw * bz + ax * by - ay * bx + az * bw,
    aw * bw - ax * bx - ay * by - az * bz,
  ];
}

export function conjugate([x, y, z, w]: Quat): Quat {
  return [-x, -y, -z, w];
}

export function normalizeQuat(q: Quat): Quat {
  const length = Math.hypot(...q);
  if (length === 0) throw new JoinError("A rotation averaged to nothing");
  return [q[0] / length, q[1] / length, q[2] / length, q[3] / length];
}

export function rotate(q: Quat, v: Vec3): Vec3 {
  const p = mul(mul(q, [v[0], v[1], v[2], 0]), conjugate(q));
  return [p[0], p[1], p[2]];
}

/** The angle (degrees) between two rotations. */
export function rotationDistance(a: Quat, b: Quat): number {
  const dot = Math.abs(a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]);
  return (2 * Math.acos(Math.min(1, dot)) * 180) / Math.PI;
}

function median(values: number[]): number {
  const sorted = [...values].sort((a, b) => a - b);
  const middle = Math.floor(sorted.length / 2);
  return sorted.length % 2
    ? (sorted[middle] as number)
    : ((sorted[middle - 1] as number) + (sorted[middle] as number)) / 2;
}

/** The mean of nearby rotations: sign-aligned quaternion sum, normalised. */
function averageRotation(rotations: Quat[]): Quat {
  const reference = rotations[0] as Quat;
  const sum: Quat = [0, 0, 0, 0];
  for (const q of rotations) {
    const sign =
      q[0] * reference[0] + q[1] * reference[1] + q[2] * reference[2] + q[3] * reference[3] < 0 ? -1 : 1;
    for (let k = 0; k < 4; k += 1) sum[k] = (sum[k] as number) + sign * (q[k] as number);
  }
  return normalizeQuat(sum);
}

function fitScaleTranslation(rotation: Quat, from: Vec3[], to: Vec3[]): { scale: number; translation: Vec3 } {
  const rotated = from.map((p) => rotate(rotation, p));
  const mean = (points: Vec3[]): Vec3 =>
    [0, 1, 2].map((k) => points.reduce((sum, p) => sum + p[k]!, 0) / points.length) as Vec3;
  const mp = mean(rotated);
  const mq = mean(to);
  let numerator = 0;
  let denominator = 0;
  rotated.forEach((p, index) => {
    const q = to[index] as Vec3;
    for (let k = 0; k < 3; k += 1) {
      numerator += (p[k]! - mp[k]!) * (q[k]! - mq[k]!);
      denominator += (p[k]! - mp[k]!) ** 2;
    }
  });
  if (denominator === 0)
    throw new JoinError("The shared photos stand in one spot: their scale cannot be measured");
  const scale = numerator / denominator;
  if (!(scale > 0)) throw new JoinError(`The shared photos give a scale of ${scale}`);
  return { scale, translation: [0, 1, 2].map((k) => mq[k]! - scale * mp[k]!) as Vec3 };
}

function findRotationInliers(perPhoto: Quat[]): number[] {
  // The largest group that agrees within ROTATION_INLIER_DEGREES, seeded by each photo in turn.
  let rotationInliers: number[] = [];
  for (const seed of perPhoto) {
    const group = perPhoto.flatMap((q, index) =>
      rotationDistance(q, seed) <= ROTATION_INLIER_DEGREES ? [index] : [],
    );
    if (group.length > rotationInliers.length) rotationInliers = group;
  }
  if (rotationInliers.length < MIN_SHARED_PHOTOS) {
    throw new JoinError("The shared photos disagree on the run's rotation");
  }
  return rotationInliers;
}

/**
 * The similarity carrying a run's cameras onto another run's cameras of the same photos.
 * `pairs` are the shared photos: their camera in the run (`from`) and in the target run (`to`).
 */
export function solveSimilarity(pairs: Array<{ from: PosedCamera; to: PosedCamera }>): SimilarityFit {
  if (pairs.length < MIN_SHARED_PHOTOS) {
    throw new JoinError(`${pairs.length} shared photos cannot place a run; ${MIN_SHARED_PHOTOS} are needed`);
  }
  for (const pair of pairs) {
    if (pair.from.extrinsics.coordinateSystem !== pair.to.extrinsics.coordinateSystem) {
      throw new JoinError("The runs use different camera conventions");
    }
  }
  // Each shared photo's own idea of the rotation: target orientation times the run's inverse.
  const perPhoto = pairs.map((pair) =>
    normalizeQuat(mul(pair.to.extrinsics.quaternion, conjugate(pair.from.extrinsics.quaternion))),
  );
  const rotationInliers = findRotationInliers(perPhoto);
  const rotation = averageRotation(rotationInliers.map((index) => perPhoto[index] as Quat));

  const from = pairs.map((pair) => pair.from.extrinsics.position);
  const to = pairs.map((pair) => pair.to.extrinsics.position);
  let inliers = rotationInliers;
  let fit = fitScaleTranslation(
    rotation,
    inliers.map((i) => from[i] as Vec3),
    inliers.map((i) => to[i] as Vec3),
  );
  const residualOf = (index: number, current: typeof fit): number => {
    const p = rotate(rotation, from[index] as Vec3);
    const q = to[index] as Vec3;
    return Math.hypot(
      ...([0, 1, 2].map((k) => current.scale * p[k]! + current.translation[k]! - q[k]!) as Vec3),
    );
  };
  const spread = Math.max(...to.map((q) => Math.hypot(q[0] - to[0]![0], q[1] - to[0]![1], q[2] - to[0]![2])));
  for (let round = 0; round < 3; round += 1) {
    const residuals = inliers.map((index) => residualOf(index, fit));
    const limit = Math.max(POSITION_OUTLIER_FACTOR * median(residuals), POSITION_OUTLIER_FLOOR * spread);
    const kept = inliers.filter((_, k) => (residuals[k] as number) <= limit);
    if (kept.length === inliers.length) break;
    if (kept.length < MIN_SHARED_PHOTOS)
      throw new JoinError("Too few shared photos agree on the run's position");
    inliers = kept;
    fit = fitScaleTranslation(
      rotation,
      inliers.map((i) => from[i] as Vec3),
      inliers.map((i) => to[i] as Vec3),
    );
  }
  return {
    rotation,
    ...fit,
    inliers,
    positionResiduals: pairs.map((_, index) => residualOf(index, fit)),
    rotationResiduals: perPhoto.map((q) => rotationDistance(q, rotation)),
  };
}

/** A run's camera in the target frame. Intrinsics are per photo and do not change. */
export function transformCamera(camera: PosedCamera, similarity: Similarity): PosedCamera {
  const p = rotate(similarity.rotation, camera.extrinsics.position);
  return {
    intrinsics: camera.intrinsics,
    extrinsics: {
      coordinateSystem: camera.extrinsics.coordinateSystem,
      position: [0, 1, 2].map((k) => similarity.scale * p[k]! + similarity.translation[k]!) as Vec3,
      quaternion: normalizeQuat(mul(similarity.rotation, camera.extrinsics.quaternion)),
    },
  };
}

/** A run's depth map in target units. No-depth pixels (NaN) stay without depth. */
export function scaleDepth(depth: DepthImage, scale: number): DepthImage {
  if (!(scale > 0) || !Number.isFinite(scale)) throw new JoinError(`Cannot scale depth by ${scale}`);
  const data = new Float32Array(depth.data.length);
  for (let index = 0; index < data.length; index += 1) data[index] = (depth.data[index] as number) * scale;
  return { width: depth.width, height: depth.height, data };
}

export type JoinedPhoto = {
  camera: PosedCamera;
  /** Which run's pose and depth the photo keeps: "backbone" or the room's id. */
  source: string;
  /** The factor its depth map is scaled by (1 for backbone photos). */
  depthScale: number;
};

/**
 * Joins the runs: backbone photos keep the backbone's pose; every other photo of a room run is
 * carried over by that room's similarity. Photos are keyed by a stable photo id.
 */
export function joinRuns(input: {
  backbone: Map<string, PosedCamera>;
  rooms: Array<{ roomId: string; cameras: Map<string, PosedCamera> }>;
}): { photos: Map<string, JoinedPhoto>; fits: Map<string, SimilarityFit> } {
  const photos = new Map<string, JoinedPhoto>();
  const fits = new Map<string, SimilarityFit>();
  for (const [photoId, camera] of input.backbone)
    photos.set(photoId, { camera, source: "backbone", depthScale: 1 });
  for (const room of input.rooms) {
    const shared = [...room.cameras.keys()].filter((photoId) => input.backbone.has(photoId));
    const fit = solveSimilarity(
      shared.map((photoId) => ({
        from: room.cameras.get(photoId) as PosedCamera,
        to: input.backbone.get(photoId) as PosedCamera,
      })),
    );
    fits.set(room.roomId, fit);
    for (const [photoId, camera] of room.cameras) {
      if (input.backbone.has(photoId)) continue;
      if (photos.has(photoId)) throw new JoinError(`Photo ${photoId} is in two room runs`);
      photos.set(photoId, {
        camera: transformCamera(camera, fit),
        source: room.roomId,
        depthScale: fit.scale,
      });
    }
  }
  return { photos, fits };
}
