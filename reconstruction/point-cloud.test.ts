import { describe, expect, it } from "vitest";

import { BoundedPointMerge } from "./bounded-merge";
import {
  addPosedFrame,
  deserializeCloud,
  type PosedCamera,
  serializeCloud,
  VoxelPointCloud,
} from "./point-cloud";

const SAMPLING = { pixelStep: 1, minConfidence: 128 };

function camera(input: Partial<PosedCamera["extrinsics"]> = {}): PosedCamera {
  return {
    extrinsics: {
      position: [0, 0, 0],
      quaternion: [0, 0, 0, 1],
      coordinateSystem: "rub",
      ...input,
    },
    intrinsics: { fx: 2, fy: 2, cx: 1, cy: 1, width: 2, height: 2 },
  };
}

function frame(input: {
  camera: PosedCamera;
  depth: number[];
  confidence?: number[];
}): Parameters<typeof addPosedFrame>[1] {
  return {
    camera: input.camera,
    depth: { width: 2, height: 2, data: new Float32Array(input.depth) },
    confidence: {
      width: 2,
      height: 2,
      data: new Uint8Array(input.confidence ?? [255, 255, 255, 255]),
    },
    color: {
      width: 2,
      height: 2,
      data: new Uint8Array([255, 0, 0, 0, 255, 0, 0, 0, 255, 9, 9, 9]),
    },
  };
}

function points(cloud: VoxelPointCloud): number[][] {
  const { positions } = cloud.toCloud();
  return Array.from({ length: positions.length / 3 }, (_, i) =>
    [...positions.subarray(i * 3, i * 3 + 3)].map((value) => Math.round(value * 1000) / 1000),
  );
}

describe("addPosedFrame", () => {
  it("unprojects depth along the RUB camera's -Z axis with +Y up", () => {
    const cloud = new VoxelPointCloud(0.001);
    addPosedFrame(cloud, frame({ camera: camera(), depth: [2, 2, 2, 2] }), SAMPLING);
    // Pixel (0, 0) centre is 0.5 px left of and above the principal point: x = -0.25·d, y = +0.25·d.
    expect(points(cloud)).toEqual([
      [-0.5, 0.5, -2],
      [0.5, 0.5, -2],
      [-0.5, -0.5, -2],
      [0.5, -0.5, -2],
    ]);
  });

  it("applies the camera-to-world pose", () => {
    const cloud = new VoxelPointCloud(0.001);
    // Rotated 90° about +Y: the camera looks along world -X instead of -Z.
    const half = Math.SQRT1_2;
    addPosedFrame(
      cloud,
      frame({
        camera: camera({ position: [10, 1, 0], quaternion: [0, half, 0, half] }),
        depth: [Number.NaN, Number.NaN, Number.NaN, 4],
      }),
      SAMPLING,
    );
    expect(points(cloud)).toEqual([[6, 0, -1]]);
  });

  it("drops missing depth and low-confidence pixels, and keeps pixel colors", () => {
    const cloud = new VoxelPointCloud(0.001);
    addPosedFrame(
      cloud,
      frame({ camera: camera(), depth: [1, Number.NaN, 1, 0], confidence: [255, 255, 10, 255] }),
      SAMPLING,
    );
    const result = cloud.toCloud();
    expect(result.positions.length / 3).toBe(1);
    expect([...result.colors]).toEqual([255, 0, 0]);
  });

  it("refuses a depth grid that does not match the camera", () => {
    const mismatched = {
      ...frame({ camera: camera(), depth: [1, 1, 1, 1] }),
      depth: { width: 1, height: 4, data: new Float32Array(4) },
    };
    expect(() => addPosedFrame(new VoxelPointCloud(0.01), mismatched, SAMPLING)).toThrow("Depth grid");
  });
});

describe("VoxelPointCloud", () => {
  it("keeps one point per voxel and thins evenly above the cap", () => {
    const cloud = new VoxelPointCloud(0.1);
    cloud.add({ x: 0.01, y: 0.01, z: 0.01, r: 1, g: 1, b: 1 });
    cloud.add({ x: 0.02, y: 0.02, z: 0.02, r: 2, g: 2, b: 2 });
    for (let i = 1; i <= 9; i += 1) cloud.add({ x: i, y: 0, z: 0, r: 3, g: 3, b: 3 });
    expect(cloud.size).toBe(10);
    expect(cloud.toCloud(5).positions.length / 3).toBe(5);
  });

  it("round-trips through its intermediate bytes", () => {
    const cloud = new VoxelPointCloud(0.01);
    cloud.add({ x: 1, y: 2, z: 3, r: 4, g: 5, b: 6 });
    cloud.add({ x: -1, y: -2, z: -3, r: 7, g: 8, b: 9 });
    const restored = deserializeCloud(serializeCloud(cloud.toCloud()));
    expect([...restored.positions]).toEqual([1, 2, 3, -1, -2, -3]);
    expect([...restored.colors]).toEqual([4, 5, 6, 7, 8, 9]);
  });
});

function gridCloud(
  count: number,
  input: { offset?: number; spacing?: number } = {},
): {
  positions: Float32Array;
  colors: Uint8Array;
} {
  const spacing = input.spacing ?? 0.05;
  const positions = new Float32Array(count * 3);
  const colors = new Uint8Array(count * 3).fill(7);
  for (let i = 0; i < count; i += 1) {
    positions[i * 3] = ((i % 100) + (input.offset ?? 0)) * spacing;
    positions[i * 3 + 1] = Math.floor(i / 100) * spacing;
    positions[i * 3 + 2] = 0;
  }
  return { positions, colors };
}

describe("BoundedPointMerge", () => {
  it("keeps one point per voxel across parts", () => {
    const merge = new BoundedPointMerge(1000, 0.01);
    merge.add(gridCloud(200), 200);
    // The same surface seen again from a second batch.
    merge.add(gridCloud(200), 200);
    expect(merge.toCloud(10_000).positions.length / 3).toBe(200);
  });

  it("takes at most a part's budget, spread evenly over it", () => {
    const merge = new BoundedPointMerge(1000, 0.01);
    merge.add(gridCloud(400), 100);
    expect(merge.size).toBe(100);
    const { positions } = merge.toCloud(10_000);
    // Every fourth point: the part's whole extent stays represented.
    const ys = new Set(Array.from({ length: positions.length / 3 }, (_, i) => positions[i * 3 + 1]));
    expect(ys.size).toBe(4);
  });

  it("never holds more than its capacity, however many parts come", () => {
    const merge = new BoundedPointMerge(500, 0.01);
    for (let part = 0; part < 20; part += 1) merge.add(gridCloud(100, { offset: part * 100 }), 100);
    expect(merge.size).toBe(500);
    expect(merge.toCloud(10_000).positions.length / 3).toBe(500);
  });

  it("thins the merged points to the model's limit", () => {
    const merge = new BoundedPointMerge(1000, 0.01);
    merge.add(gridCloud(1000), 1000);
    const { positions, colors } = merge.toCloud(250);
    expect(positions.length / 3).toBe(250);
    expect(colors.length / 3).toBe(250);
  });
});

describe("deserializeCloud", () => {
  it("refuses a part whose size does not match its count", () => {
    const bytes = serializeCloud(gridCloud(3));
    expect(() => deserializeCloud(bytes.subarray(0, bytes.length - 1))).toThrow("wrong size");
    expect(() => deserializeCloud(new Uint8Array(2))).toThrow("truncated");
  });
});
