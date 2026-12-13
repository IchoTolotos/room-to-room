import { describe, expect, test } from "vitest";

import {
  MAX_BLUR,
  MIN_FRAMES_PER_ROOM,
  roomQuotas,
  type SelectionCandidate,
  selectSplatFrames,
  SPLAT_FRAME_LIMIT,
} from "./frame-selection";
import type { PosedCamera } from "./point-cloud";
import { packCell, VISIBILITY_CELL } from "./visibility";

const INTRINSICS = { fx: 500, fy: 500, cx: 360, cy: 640, width: 720, height: 1280 };

/** An upright phone at `x` metres along the walk, turned `yawDegrees` left of -z. */
function camera(x: number, yawDegrees = 0, z = 0): PosedCamera {
  const half = (yawDegrees * Math.PI) / 360;
  return {
    extrinsics: {
      position: [x, 1.4, z],
      quaternion: [0, Math.sin(half), 0, Math.cos(half)],
      coordinateSystem: "rub",
    },
    intrinsics: INTRINSICS,
  };
}

/** The wall 2 m ahead of a camera at `x`: the cells of the metre either side of it. */
function wallCells(x: number): number[] {
  const cells: number[] = [];
  for (let i = Math.floor((x - 1) / VISIBILITY_CELL); i <= Math.floor((x + 1) / VISIBILITY_CELL); i += 1) {
    cells.push(packCell(i, 5, -8) as number);
  }
  return cells;
}

function candidate(x: number, overrides: Partial<SelectionCandidate> = {}, yaw = 0): SelectionCandidate {
  return {
    camera: camera(x, yaw),
    roomId: "room-a",
    blur: 0.35,
    confidence: 200,
    depth: 2,
    cells: wallCells(x),
    ...overrides,
  };
}

/** A walk along x, 5 cm a photo, slowly panning, split into rooms by photo count. */
function walk(rooms: Array<[string, number]>): SelectionCandidate[] {
  const out: SelectionCandidate[] = [];
  for (const [roomId, count] of rooms) {
    for (let i = 0; i < count; i += 1) {
      const index = out.length;
      out.push(candidate(index * 0.05, { roomId }, (index * 7) % 360));
    }
  }
  return out;
}

describe("selectSplatFrames", () => {
  test("takes every sharp photo of a scan within the target, in capture order", () => {
    const scan = walk([
      ["room-a", 300],
      ["room-b", 200],
    ]);
    const selection = selectSplatFrames(scan);
    expect(selection.indices).toEqual(scan.map((_, index) => index));
    expect(selection.stats).toMatchObject({
      candidates: 500,
      selected: 500,
      dropped_blurry: 0,
      pose_gap_max: 0,
    });
  });

  test("picks exactly the limit from a large walk, in capture order, with every room in it", () => {
    const scan = walk([
      ["hall", 1800],
      ["kitchen", 900],
      ["bath", 5],
      ["office", 300],
    ]);
    const { indices, stats } = selectSplatFrames(scan);
    expect(indices).toHaveLength(SPLAT_FRAME_LIMIT);
    expect(indices).toEqual([...indices].sort((a, b) => a - b));
    expect(new Set(indices).size).toBe(indices.length);
    const perRoom = (room: string): number => indices.filter((index) => scan[index]?.roomId === room).length;
    // A tiny room keeps all its photos; the rest split by size.
    expect(perRoom("bath")).toBe(5);
    expect(perRoom("hall")).toBeGreaterThan(perRoom("kitchen"));
    expect(perRoom("kitchen")).toBeGreaterThan(perRoom("office"));
    expect(stats).toMatchObject({ candidates: 3005, selected: 512, rooms: 4, rooms_represented: 4 });
  });

  test("chooses a target per room below the photo budget", () => {
    const scan = walk([
      ["a", 200],
      ["b", 120],
      ["c", 90],
    ]);
    const { indices, stats } = selectSplatFrames(scan, { perRoom: 8 });
    expect(stats.target).toBe(24);
    expect(indices).toHaveLength(24);
    for (const room of ["a", "b", "c"])
      expect(indices.filter((index) => scan[index]?.roomId === room)).toHaveLength(8);
  });

  test("spreads the photos evenly along the walk instead of bunching them", () => {
    // 2,000 photos facing one way over 100 m, seeing a wall 2 m away. Perfectly even picks would
    // leave no photo more than 10 cm from a chosen one; farthest-point sampling stays within twice that.
    const scan = Array.from({ length: 2000 }, (_, index) => candidate(index * 0.05));
    const { stats } = selectSplatFrames(scan);
    // A pose unit is a quarter of the 2 m viewing depth, so 0.4 is 20 cm.
    expect(stats.pose_gap_max).toBeLessThanOrEqual(0.4);
  });

  test("chooses the same photos whatever scale the posing came out in", () => {
    // Spreading only (no cells): the coverage cells scale with the scan the same way.
    const scan = walk([
      ["a", 700],
      ["b", 400],
    ]).map((photo) => ({ ...photo, cells: [] }));
    const scaled = scan.map((photo) => ({
      ...photo,
      camera: {
        ...photo.camera,
        extrinsics: {
          ...photo.camera.extrinsics,
          position: photo.camera.extrinsics.position.map((v) => v * 4) as [number, number, number],
        },
      },
      // A power of two keeps the arithmetic exact, so even ties break the same way.
      depth: photo.depth * 4,
    }));
    expect(selectSplatFrames(scaled, { total: 64 }).indices).toEqual(
      selectSplatFrames(scan, { total: 64 }).indices,
    );
  });

  test("keeps one of each near-duplicate pair and every distinct view", () => {
    const distinct = Array.from({ length: 300 }, (_, index) =>
      candidate(index * 0.3, {}, (index * 40) % 360),
    );
    const scan = distinct.flatMap((photo) => [photo, { ...photo }]);
    const { indices, stats } = selectSplatFrames(scan, { total: 300 });
    expect(indices).toHaveLength(300);
    expect(stats.pose_gap_max).toBe(0);
  });

  test("covers view directions, not only positions", () => {
    // Standing in one spot turning a full circle, twice over: the choice keeps every direction.
    const scan = Array.from({ length: 720 }, (_, index) => candidate(0, {}, index % 360));
    const { indices } = selectSplatFrames(scan, { total: 36 });
    const yaws = indices.map((index) => index % 360).sort((a, b) => a - b);
    const gaps = yaws.map((yaw, i) => ((yaws[(i + 1) % yaws.length] as number) - yaw + 360) % 360);
    expect(Math.max(...gaps)).toBeLessThanOrEqual(15);
  });

  test("drops only smeared photos, even below the target", () => {
    const scan = walk([["room-a", 100]]).map((photo, index) => ({
      ...photo,
      blur: index % 10 === 0 ? 0.75 : 0.35,
    }));
    const { indices, stats } = selectSplatFrames(scan);
    expect(indices.some((index) => index % 10 === 0)).toBe(false);
    expect(stats).toMatchObject({ dropped_blurry: 10, selected: 90 });
  });

  test("keeps plain-wall photos with unsure depth: no cut on depth confidence", () => {
    // A bin corner: plain wall, close up, the depth estimate unsure. Not blurry by the photo's own
    // edges, so every such photo stays a candidate.
    const scan = walk([["kitchen", 100]]).map((photo, index) =>
      index >= 40 && index < 50 ? { ...photo, blur: MAX_BLUR - 0.2, confidence: 20 } : photo,
    );
    const { indices, stats } = selectSplatFrames(scan);
    expect(stats.dropped_blurry).toBe(0);
    expect(indices.filter((index) => index >= 40 && index < 50)).toHaveLength(10);
  });

  test("swaps in the photos that alone see a hidden corner, keeping the count", () => {
    // 200 photos along a wall; at x = 5 m three photos taken where walk photos were, weaker in
    // quality, also see a corner behind the fridge that no walk photo sees. Spreading alone skips them.
    const scan = walk([["kitchen", 200]]).map((photo) => ({
      ...photo,
      camera: camera(photo.camera.extrinsics.position[0], 0),
    }));
    const corner = packCell(20, 2, -30) as number;
    for (const x of [5, 5.15, 5.3]) {
      scan.push(
        candidate(x, { roomId: "kitchen", blur: 0.45, confidence: 60, cells: [...wallCells(x), corner] }),
      );
    }
    const sees = (index: number): boolean => scan.length - 3 <= index;

    const spreadOnly = selectSplatFrames(
      scan.map((photo) => ({ ...photo, cells: wallCells(photo.camera.extrinsics.position[0]) })),
      { total: 32 },
    );
    expect(spreadOnly.indices.filter(sees)).toHaveLength(0);

    const { indices, swaps } = selectSplatFrames(scan, { total: 32 });
    expect(indices).toHaveLength(32);
    // Two views of the corner came in by swaps; nothing that sees it went out.
    expect(indices.filter(sees)).toHaveLength(2);
    expect(swaps.filter((swap) => sees(swap.added))).toHaveLength(2);
    expect(swaps.every((swap) => !sees(swap.removed))).toBe(true);
  });

  test("keeps a room whose photos are all smeared", () => {
    const scan = walk([
      ["living", 1500],
      ["cellar", 40],
    ]).map((photo) => (photo.roomId === "cellar" ? { ...photo, blur: 0.8 } : photo));
    const { indices, stats } = selectSplatFrames(scan);
    expect(indices.filter((index) => scan[index]?.roomId === "cellar")).toHaveLength(MIN_FRAMES_PER_ROOM);
    expect(stats.rooms_represented).toBe(2);
  });

  test("is deterministic", () => {
    const scan = walk([
      ["a", 1200],
      ["b", 700],
    ]);
    expect(selectSplatFrames(scan)).toEqual(selectSplatFrames(scan));
  });
});

describe("roomQuotas", () => {
  test("gives each room its floor and splits the rest by size, summing to the limit", () => {
    const quotas = roomQuotas(
      new Map([
        ["a", 3000],
        ["b", 1000],
        ["c", 4],
      ]),
      512,
    );
    expect(quotas.get("c")).toBe(4);
    expect((quotas.get("a") as number) + (quotas.get("b") as number) + 4).toBe(512);
    expect(quotas.get("a")).toBeGreaterThan(3 * ((quotas.get("b") as number) - MIN_FRAMES_PER_ROOM));
  });

  test("never hands a room more than it has", () => {
    const quotas = roomQuotas(
      new Map([
        ["a", 10],
        ["b", 20],
      ]),
      512,
    );
    expect([...quotas.values()]).toEqual([10, 20]);
  });
});
