import { describe, expect, test } from "vitest";

import { decodeDepthExr, encodeDepthExr } from "./codecs/exr";
import {
  JoinError,
  joinRuns,
  rotationDistance,
  scaleDepth,
  type Similarity,
  solveSimilarity,
  transformCamera,
} from "./join";
import type { PosedCamera } from "./point-cloud";

const INTRINSICS = { fx: 850, fy: 850, cx: 360, cy: 640, width: 720, height: 1280 };

function axisAngle(axis: [number, number, number], degrees: number): [number, number, number, number] {
  const length = Math.hypot(...axis);
  const half = (degrees * Math.PI) / 360;
  return [
    (axis[0] / length) * Math.sin(half),
    (axis[1] / length) * Math.sin(half),
    (axis[2] / length) * Math.sin(half),
    Math.cos(half),
  ];
}

/** A phone at a spot in the room, turned by `yaw` and tilted a little. */
function camera(position: [number, number, number], yaw: number, tilt = 5): PosedCamera {
  const q = axisAngle([0, 1, 0], yaw);
  const t = axisAngle([1, 0, 0], tilt);
  const quaternion: [number, number, number, number] = [
    q[3] * t[0] + q[0] * t[3] + q[1] * t[2] - q[2] * t[1],
    q[3] * t[1] - q[0] * t[2] + q[1] * t[3] + q[2] * t[0],
    q[3] * t[2] + q[0] * t[1] - q[1] * t[0] + q[2] * t[3],
    q[3] * t[3] - q[0] * t[0] - q[1] * t[1] - q[2] * t[2],
  ];
  return { intrinsics: INTRINSICS, extrinsics: { position, quaternion, coordinateSystem: "rub" } };
}

/** A room walk of `count` photos around a 4 x 3 m room. */
function roomWalk(count: number): PosedCamera[] {
  return Array.from({ length: count }, (_, index) => {
    const a = (index / count) * Math.PI * 2;
    return camera(
      [2 + 1.5 * Math.cos(a), 1.4 + 0.1 * Math.sin(3 * a), 1.5 + 1.1 * Math.sin(a)],
      (index * 360) / count + 10,
    );
  });
}

/** The inverse of `truth` applied: how a separate posing run would see the same cameras. */
function asSeenByRun(cameras: PosedCamera[], truth: Similarity): PosedCamera[] {
  const inverse: Similarity = (() => {
    const [x, y, z, w] = truth.rotation;
    const rotation: [number, number, number, number] = [-x, -y, -z, w];
    const back = transformCamera(
      {
        intrinsics: INTRINSICS,
        extrinsics: { position: truth.translation, quaternion: [0, 0, 0, 1], coordinateSystem: "rub" },
      },
      { rotation, scale: 1 / truth.scale, translation: [0, 0, 0] },
    ).extrinsics.position;
    return { rotation, scale: 1 / truth.scale, translation: [-back[0], -back[1], -back[2]] };
  })();
  return cameras.map((c) => transformCamera(c, inverse));
}

const TRUTH: Similarity = {
  rotation: axisAngle([0.2, 1, 0.1], 73),
  scale: 0.78,
  translation: [1.2, -0.4, 3.1],
};

describe("solveSimilarity", () => {
  test("recovers the run's rotation, scale and translation from its shared photos", () => {
    const backbone = roomWalk(10);
    const run = asSeenByRun(backbone, TRUTH);
    const fit = solveSimilarity(run.map((from, index) => ({ from, to: backbone[index] as PosedCamera })));
    expect(rotationDistance(fit.rotation, TRUTH.rotation)).toBeLessThan(1e-6);
    expect(fit.scale).toBeCloseTo(TRUTH.scale, 9);
    fit.translation.forEach((value, k) => expect(value).toBeCloseTo(TRUTH.translation[k] as number, 9));
    expect(Math.max(...fit.positionResiduals)).toBeLessThan(1e-9);
  });

  test("ignores a shared photo the run posed wrongly", () => {
    const backbone = roomWalk(10);
    const run = asSeenByRun(backbone, TRUTH);
    // Photo 4 posed 40 cm off and turned 25 degrees in the run.
    const bad = run[4] as PosedCamera;
    run[4] = camera(
      [bad.extrinsics.position[0] + 0.4, bad.extrinsics.position[1], bad.extrinsics.position[2]],
      25,
    );
    const fit = solveSimilarity(run.map((from, index) => ({ from, to: backbone[index] as PosedCamera })));
    expect(fit.inliers).not.toContain(4);
    expect(fit.scale).toBeCloseTo(TRUTH.scale, 6);
    expect(Math.max(...fit.positionResiduals.filter((_, index) => index !== 4))).toBeLessThan(1e-6);
  });

  test("refuses to place a run on fewer than three shared photos", () => {
    const backbone = roomWalk(2);
    expect(() => solveSimilarity(backbone.map((c) => ({ from: c, to: c })))).toThrow(JoinError);
  });
});

describe("joinRuns", () => {
  test("keeps backbone poses for backbone photos and carries the rest of a room over", () => {
    const world = roomWalk(40);
    const backboneIds = [0, 4, 8, 12, 16, 20, 24, 28, 32, 36];
    const run = asSeenByRun(world, TRUTH);
    const { photos, fits } = joinRuns({
      backbone: new Map(backboneIds.map((i) => [`p${i}`, world[i] as PosedCamera])),
      rooms: [{ roomId: "kitchen", cameras: new Map(run.map((c, i) => [`p${i}`, c])) }],
    });
    expect(photos.size).toBe(40);
    expect(photos.get("p4")).toMatchObject({ source: "backbone", depthScale: 1, camera: world[4] });
    const joined = photos.get("p5");
    expect(joined?.source).toBe("kitchen");
    expect(joined?.depthScale).toBeCloseTo(TRUTH.scale, 9);
    (joined?.camera.extrinsics.position ?? []).forEach((v, k) =>
      expect(v).toBeCloseTo((world[5] as PosedCamera).extrinsics.position[k] as number, 9),
    );
    expect(
      rotationDistance(
        joined?.camera.extrinsics.quaternion ?? [0, 0, 0, 1],
        (world[5] as PosedCamera).extrinsics.quaternion,
      ),
    ).toBeLessThan(1e-6);
    expect(fits.get("kitchen")?.inliers).toHaveLength(10);
  });
});

describe("depth in joined runs", () => {
  test("scales depth by the run's factor and keeps pixels without depth empty", () => {
    const scaled = scaleDepth({ width: 2, height: 1, data: Float32Array.from([2.5, Number.NaN]) }, 0.8);
    expect(scaled.data[0]).toBeCloseTo(2, 6);
    expect(Number.isNaN(scaled.data[1])).toBe(true);
  });

  test("a scaled depth map survives the OpenEXR round trip", async () => {
    const depth = { width: 3, height: 2, data: Float32Array.from([1, 2.25, Number.NaN, 4, 5.5, 0.125]) };
    const bytes = encodeDepthExr(scaleDepth(depth, 2));
    const back = await decodeDepthExr(
      bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer,
    );
    expect(back.width).toBe(3);
    expect(back.height).toBe(2);
    expect([...back.data].map((v) => (Number.isNaN(v) ? null : v))).toEqual([2, 4.5, null, 8, 11, 0.25]);
  });
});
