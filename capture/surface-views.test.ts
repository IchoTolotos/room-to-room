import { describe, expect, test } from "vitest";

import type { RoomSurface } from "./surface-coverage";
import { surfacePatches } from "./surface-views";

describe("surfacePatches", () => {
  test("a wall faces where the room's photos were taken, also when the measured floor runs on far past it", () => {
    // A 4 × 3 m room (x -2..2, z -1.5..1.5); its floor runs on 6 m past the x+ wall, under a door.
    const xPlus: RoomSurface = {
      id: "x+",
      kind: "wall",
      polygon: [2, 0, -1.5, 2, 0, 1.5, 2, 2.5, 1.5, 2, 2.5, -1.5],
    };
    const floor: RoomSurface = {
      id: "floor",
      kind: "floor",
      polygon: [-2, 0, -1.5, 8, 0, -1.5, 8, 0, 1.5, -2, 0, 1.5],
    };
    const cameras: Array<[number, number, number]> = [
      [-1, 1.4, 0],
      [0, 1.4, 0.5],
      [1, 1.4, -0.5],
    ];
    const walls = surfacePatches([xPlus, floor], cameras).filter((patch) => patch.kind === "wall");
    expect(walls.length).toBeGreaterThan(0);
    expect(walls.every((patch) => patch.normal[0] === -1)).toBe(true);
    // Without photos the floor's centre decides (here past the wall).
    expect(
      surfacePatches([xPlus, floor], [])
        .filter((patch) => patch.kind === "wall")
        .every((patch) => patch.normal[0] === 1),
    ).toBe(true);
  });

  test("an inner corner wall of an L-shaped room keeps its inward normal instead of flipping into the void", () => {
    // Leg 1: x in [-2, 2], z in [-2, 0] (40 cameras at x > 0). Leg 2: x in [-2, 0], z in [0, 2] (12 cameras at x < 0).
    // Inner corner wall stands at x = 0, z in [0, 2]: inward into Leg 2 is -x; +x is the void outside the L!
    const innerWall: RoomSurface = {
      id: "inner",
      kind: "wall",
      polygon: [0, 0, 0, 0, 0, 2, 0, 2.5, 2, 0, 2.5, 0],
    };
    const lFloor: RoomSurface = {
      id: "floor",
      kind: "floor",
      polygon: [-2, 0, -2, 2, 0, -2, 2, 0, 0, 0, 0, 0, 0, 0, 2, -2, 0, 2],
    };
    const cameras: Array<[number, number, number]> = [
      ...Array.from({ length: 40 }, (_, k): [number, number, number] => [
        0.5 + (k % 5) * 0.3,
        1.4,
        -0.8 - Math.floor(k / 5) * 0.12,
      ]),
      ...Array.from({ length: 12 }, (_, k): [number, number, number] => [
        -0.8 - (k % 3) * 0.3,
        1.4,
        0.4 + Math.floor(k / 3) * 0.35,
      ]),
    ];
    const patches = surfacePatches([innerWall, lFloor], cameras).filter((p) => p.kind === "wall");
    expect(patches.length).toBeGreaterThan(0);
    // Must point into Leg 2 (-x), NOT into the void (+x).
    expect(patches.every((p) => p.normal[0] === -1)).toBe(true);
  });

  test("orients a wall longer than 12 m using cameras near its ends (distance to segment, not centre)", () => {
    // 16 m long wall along z = 0 (x in [-8, 8]); floor runs past it to z = -6 so floor centroid sits on the wrong side (z < 0).
    // Cameras stand at z = +1.5 near the x = +7.5 end (7.65 m from wall centre, only 1.5 m from wall segment!).
    const longWall: RoomSurface = {
      id: "long",
      kind: "wall",
      polygon: [-8, 0, 0, 8, 0, 0, 8, 2.5, 0, -8, 2.5, 0],
    };
    const floor: RoomSurface = {
      id: "floor",
      kind: "floor",
      polygon: [-8, 0, -6, 8, 0, -6, 8, 0, 2, -8, 0, 2],
    };
    const cameras: Array<[number, number, number]> = [
      [7.0, 1.4, 1.5],
      [7.5, 1.4, 1.5],
    ];
    const patches = surfacePatches([longWall, floor], cameras).filter((p) => p.kind === "wall");
    expect(patches.length).toBeGreaterThan(0);
    // Must face +z toward the cameras, NOT -z toward the floor centroid.
    expect(patches.every((p) => p.normal[2] === 1)).toBe(true);
  });
});
