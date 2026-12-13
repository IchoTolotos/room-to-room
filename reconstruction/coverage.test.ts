import { describe, expect, test } from "vitest";

import {
  cameraAxes,
  computeCoverage,
  CoverageAccumulator,
  type CoverageCells,
  floorFrameOf,
  startPoseOf,
} from "./coverage";
import type { PosedCamera } from "./point-cloud";

const INTRINSICS = { fx: 500, fy: 500, cx: 320, cy: 240, width: 640, height: 480 };
const QUARTER_TURN_RIGHT: [number, number, number, number] = [0, -Math.SQRT1_2, 0, Math.SQRT1_2];

/** A phone held upright (three.js axes: y up, looking along -z), at `position`. */
function camera(
  position: [number, number, number],
  quaternion: [number, number, number, number] = [0, 0, 0, 1],
): PosedCamera {
  return { extrinsics: { position, quaternion, coordinateSystem: "rub" }, intrinsics: INTRINSICS };
}

/**
 * Floor cells as the preview counts them. With the walk starting at the origin and looking along
 * -z, a cell's first index is metres ahead and its second metres to the right (0.5 m cells).
 */
function cell(frames: number, points = 40): CoverageCells[string] {
  return { points, frames, heightSum: points * 1.2 };
}

function round(vector: number[]): number[] {
  return vector.map((value) => Math.round(value * 1000) / 1000 + 0);
}

describe("cameraAxes", () => {
  test("reads both axis conventions", () => {
    const rub = cameraAxes(camera([0, 0, 0]));
    expect(round(rub.up)).toEqual([0, 1, 0]);
    expect(round(rub.forward)).toEqual([0, 0, -1]);
    const rdf = cameraAxes({
      ...camera([0, 0, 0]),
      extrinsics: { position: [0, 0, 0], quaternion: [1, 0, 0, 0], coordinateSystem: "rdf" },
    });
    // An RDF camera turned half about x looks the way the RUB one does.
    expect(round(rdf.up)).toEqual([0, 1, 0]);
    expect(round(rdf.forward)).toEqual([0, 0, -1]);
  });

  test("the floor's first axis is the first photo's view, flattened", () => {
    // One photo pitched down, one up: the walk's up is their mean.
    const down: [number, number, number, number] = [Math.sin(-0.2), 0, 0, Math.cos(-0.2)];
    const up: [number, number, number, number] = [Math.sin(0.2), 0, 0, Math.cos(0.2)];
    const floor = floorFrameOf([camera([0, 1.5, 0], down), camera([0, 1.5, -1], up)]);
    expect(round(floor.up)).toEqual([0, 1, 0]);
    expect(round(floor.ahead)).toEqual([0, 0, -1]);
    expect(round(floor.side)).toEqual([1, 0, 0]);
  });
});

describe("CoverageAccumulator", () => {
  test("counts each photo once per cell it sees", () => {
    const accumulator = new CoverageAccumulator(floorFrameOf([camera([0, 0, 0])]));
    accumulator.addPoint(0.1, 1, -0.1);
    accumulator.addPoint(0.2, 1, -0.2);
    accumulator.endFrame();
    accumulator.addPoint(0.3, 1, -0.3);
    accumulator.endFrame();
    expect(accumulator.cells).toEqual({ "0,0": { points: 3, frames: 2, heightSum: 3 } });
  });
});

describe("computeCoverage", () => {
  const walk = [camera([0, 0, 0]), camera([0, 0, -0.5]), camera([0, 0, -1])];
  const kitchen = ["kitchen", "kitchen", "kitchen"];

  test("names the side of the room that few photos saw, from the room's first photo", () => {
    const cells: CoverageCells = {
      // Two metres to the left: three cells only one photo saw.
      "0,-4": cell(1),
      "1,-4": cell(1),
      "2,-4": cell(2),
      // Straight ahead, well covered.
      "4,0": cell(6),
      "5,0": cell(5),
    };
    const coverage = computeCoverage({ cameras: walk, roomIds: kitchen, cells });
    expect(coverage).toMatchObject({
      surface_cells: 5,
      thin_cells: 3,
      rooms: [{ room_id: "kitchen", thin_directions: ["left"], gaps: 0 }],
    });
    // Markers sit where the thin surfaces are: left (negative x), at their mean height.
    expect(coverage.markers).toHaveLength(3);
    for (const [x, y] of coverage.markers) {
      expect(x).toBeLessThan(-1.5);
      expect(y).toBeCloseTo(1.2);
    }
  });

  test("a single thin spot is marked but not worth a hint", () => {
    const coverage = computeCoverage({
      cameras: walk,
      roomIds: kitchen,
      cells: { "0,3": cell(1), "1,3": cell(1) },
    });
    expect(coverage.thin_cells).toBe(2);
    expect(coverage.rooms).toEqual([]);
  });

  test("ignores noise and surfaces far from the walk (seen through a window)", () => {
    const coverage = computeCoverage({
      cameras: walk,
      roomIds: kitchen,
      cells: { "0,-4": cell(1, 5), "0,20": cell(1), "1,20": cell(1), "2,20": cell(1) },
    });
    expect(coverage).toMatchObject({ surface_cells: 0, thin_cells: 0, markers: [], rooms: [] });
  });

  test("directions turn with the room's first photo", () => {
    // The hallway starts facing right (+x); its thin cells lie at -z, which is to its left.
    const cameras = [
      camera([0, 0, 0]),
      camera([2, 0, 0], QUARTER_TURN_RIGHT),
      camera([2.5, 0, 0], QUARTER_TURN_RIGHT),
    ];
    const coverage = computeCoverage({
      cameras,
      roomIds: ["kitchen", "hallway", "hallway"],
      cells: { "4,5": cell(1), "4,6": cell(1), "5,5": cell(1) },
    });
    expect(coverage.rooms).toEqual([{ room_id: "hallway", thin_directions: ["left"], gaps: 0 }]);
  });

  test("counts camera jumps within a room, not between rooms", () => {
    const cameras = [
      camera([0, 0, 0]),
      camera([0, 0, -2]), // two metres in one step
      camera([0, 0, -2.3], QUARTER_TURN_RIGHT), // a quarter turn in one step
      camera([5, 0, -2.3], QUARTER_TURN_RIGHT), // a new room may start anywhere
    ];
    const coverage = computeCoverage({ cameras, roomIds: ["a", "a", "a", "b"], cells: {} });
    expect(coverage.rooms).toEqual([{ room_id: "a", thin_directions: [], gaps: 2 }]);
  });

  test("marks at most 300 spots, the thinnest first", () => {
    const cells: CoverageCells = {};
    for (let i = 0; i < 40; i += 1)
      for (let j = -5; j < 5; j += 1) cells[`${i},${j}`] = cell(i % 2 === 0 ? 1 : 2);
    const coverage = computeCoverage({
      cameras: Array.from({ length: 21 }, (_, index) => camera([0, 0, 10 - index])),
      roomIds: new Array(21).fill("hall"),
      cells,
    });
    expect(coverage.thin_cells).toBe(400);
    expect(coverage.markers).toHaveLength(300);
  });

  test("the viewer starts at the first photo", () => {
    expect(startPoseOf(camera([1, 2, 3]))).toEqual({
      position: [1, 2, 3],
      quaternion: [0, 0, 0, 1],
      coordinate_system: "rub",
    });
  });
});
