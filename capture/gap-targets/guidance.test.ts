import { describe, expect, test } from "vitest";

import type { Vec3 } from "./grid";
import {
  edgeArrow,
  edgeArrowPath,
  heightHint,
  placeFrame,
  projectInView,
  standRing,
  type ViewCamera,
} from "./guidance";
import { STAND_HEIGHT_M, STAND_RING_M, type StandSpot } from "./model";

// A landscape screen 800 x 400 pixels, the camera at the origin 1 m up, looking along +z.
const VIEW: ViewCamera = {
  position: [0, 1, 0],
  right: [-1, 0, 0],
  up: [0, 1, 0],
  forward: [0, 0, 1],
  fx: 400,
  fy: 400,
  cx: 400,
  cy: 200,
  width: 800,
  height: 400,
};

const stand = (eye: Vec3): StandSpot => ({ eye, eyeHeightM: eye[1], posture: "crouch", sees: 1 });

// A desk's knee space: 1 m wide (x), 0.6 m deep (z 0..0.6), 0.6 m high; the photographer crouches in front (z 1.5).
const DESK = {
  boxMin: [-0.5, 0, 0] as Vec3,
  boxMax: [0.5, 0.6, 0.6] as Vec3,
  center: [0, 0.3, 0.3] as Vec3,
};
const FRONT = stand([0.1, 0.5, 1.5]);

describe("gap guidance", () => {
  test("a point straight ahead lands in the middle of the screen; one behind is not drawn", () => {
    expect(projectInView(VIEW, [0, 1, 2])).toEqual([400, 200]);
    expect(projectInView(VIEW, [0, 1, -2])).toBeNull();
  });

  test("the ring lies on the floor around the stand spot, a footprint across", () => {
    const ring = standRing([2, 0.5, 3], 0);

    expect(ring.length).toBeGreaterThanOrEqual(16);
    for (const [x, y, z] of ring) {
      expect(Math.hypot(x - 2, z - 3)).toBeCloseTo(STAND_RING_M);
      expect(y).toBeGreaterThan(0);
      expect(y).toBeLessThan(0.05);
    }
  });

  test("the frame is the place's upright face toward the stand spot, the opening the photographer films into", () => {
    const frame = placeFrame(DESK, FRONT);

    expect(frame).toHaveLength(4);
    for (const corner of frame) expect(corner[2]).toBe(0.6);
    expect(Math.min(...frame.map((c) => c[1]))).toBe(0);
    expect(Math.max(...frame.map((c) => c[1]))).toBe(0.6);
    // From the side, the side face.
    expect(placeFrame(DESK, stand([2, 0.5, 0.3])).every((c) => c[0] === 0.5)).toBe(true);
  });

  test("no edge arrow while the place is on screen", () => {
    expect(edgeArrow(VIEW, [0.2, 1, 3], 24)).toBeNull();
  });

  test.each([
    // Off to the camera's right (world -x is screen right here), level: the arrow at the right edge, pointing right.
    { name: "right", point: [-5, 1, 2] as Vec3, x: 776, angle: 0 },
    // Off to the left.
    { name: "left", point: [5, 1, 2] as Vec3, x: 24, angle: Math.PI },
  ])("an edge arrow at the $name edge points $name", ({ point, x, angle }) => {
    const arrow = edgeArrow(VIEW, point, 24);

    expect(arrow?.x).toBeCloseTo(x);
    expect(arrow?.y).toBeCloseTo(200);
    expect(Math.abs(arrow?.angle ?? Number.NaN)).toBeCloseTo(angle);
  });

  test("a place behind the camera gets an arrow toward the side to turn to, and below for a place low behind", () => {
    const behindRight = edgeArrow(VIEW, [-1, 1, -2], 24);
    expect(behindRight?.x).toBeCloseTo(776);

    const behindLow = edgeArrow(VIEW, [0, 0, -0.5], 24);
    expect(behindLow?.y).toBeCloseTo(376);
    expect(behindLow?.angle).toBeCloseTo(Math.PI / 2);
  });

  test.each([
    { cameraY: 0.5, hint: null },
    { cameraY: 0.5 + STAND_HEIGHT_M + 0.05, hint: "lower" },
    { cameraY: 0.5 - STAND_HEIGHT_M - 0.05, hint: "higher" },
  ] as const)("a camera at $cameraY m for a crouch at 0.5 m: $hint", ({ cameraY, hint }) => {
    expect(heightHint(cameraY, FRONT)).toBe(hint);
  });

  test.each([0, Math.PI / 2, Math.PI, -Math.PI / 2, 0.7])(
    "the edge arrow at angle %f is a notched dart: its point farthest along the way it points, twice as long as wide",
    (angle) => {
      const path = edgeArrowPath({ x: 100, y: 100, angle }, 40);
      const points = [...path.matchAll(/(-?[\d.]+) (-?[\d.]+)/gu)].map(
        (m) => [Number(m[1]), Number(m[2])] as const,
      );
      expect(points).toHaveLength(4);
      const along = points.map(([x, y]) => (x - 100) * Math.cos(angle) + (y - 100) * Math.sin(angle));
      const across = points.map(([x, y]) => -(x - 100) * Math.sin(angle) + (y - 100) * Math.cos(angle));
      // Point, back corner, notch, back corner.
      expect(Math.max(...along)).toBeCloseTo(along[0] as number, 5);
      expect(along[0]).toBeCloseTo(20, 0);
      expect(along[2] as number).toBeGreaterThan(along[1] as number);
      const length = (along[0] as number) - (along[1] as number);
      const width = Math.max(...across) - Math.min(...across);
      expect(length / width).toBeCloseTo(2, 1);
    },
  );
});
