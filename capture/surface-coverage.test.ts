import { describe, expect, test } from "vitest";

import {
  createSurfaceCoverage,
  depthVerdict,
  type DepthView,
  type PhotoCamera,
  recordPhoto,
  removeRoom,
  restoreSurfaceCoverage,
  type RoomSurface,
  saveSurfaceCoverage,
  SURFACE_CELL_STRIDE,
  surfaceCellList,
  surfaceProgress,
  surfaceSummary,
  updateSurfaces,
} from "./surface-coverage";
import { GRAZING_VIEW_WEIGHT, MIN_BASELINE_M } from "./surface-rule";

type Vec3 = [number, number, number];

// A 4 x 4 m room around the origin, 2.5 m high: four walls and the floor, as RoomPlan reports them.
const rect = (corners: Vec3[]): number[] => corners.flat();
function room(shift = 0): RoomSurface[] {
  return [
    {
      id: "north",
      kind: "wall",
      polygon: rect([
        [-2, 0, -2 + shift],
        [2, 0, -2 + shift],
        [2, 2.5, -2 + shift],
        [-2, 2.5, -2 + shift],
      ]),
    },
    {
      id: "south",
      kind: "wall",
      polygon: rect([
        [-2, 0, 2],
        [2, 0, 2],
        [2, 2.5, 2],
        [-2, 2.5, 2],
      ]),
    },
    {
      id: "west",
      kind: "wall",
      polygon: rect([
        [-2, 0, -2],
        [-2, 0, 2],
        [-2, 2.5, 2],
        [-2, 2.5, -2],
      ]),
    },
    {
      id: "east",
      kind: "wall",
      polygon: rect([
        [2, 0, -2],
        [2, 0, 2],
        [2, 2.5, 2],
        [2, 2.5, -2],
      ]),
    },
    {
      id: "floor",
      kind: "floor",
      polygon: rect([
        [-2, 0, -2],
        [2, 0, -2],
        [2, 0, 2],
        [-2, 0, 2],
      ]),
    },
  ];
}

/** A camera at `at` looking towards yaw (0 along -z, 90 along +x) and pitch, in degrees. */
function camera(at: Vec3, yawDeg: number, pitchDeg = 0, focal = 1400): PhotoCamera {
  const yaw = (yawDeg * Math.PI) / 180;
  const pitch = (pitchDeg * Math.PI) / 180;
  const forward: Vec3 = [Math.sin(yaw) * Math.cos(pitch), Math.sin(pitch), -Math.cos(yaw) * Math.cos(pitch)];
  const right: Vec3 = [Math.cos(yaw), 0, Math.sin(yaw)];
  const up: Vec3 = [
    right[1] * forward[2] - right[2] * forward[1],
    right[2] * forward[0] - right[0] * forward[2],
    right[0] * forward[1] - right[1] * forward[0],
  ];
  return {
    cameraToWorld: [...right, 0, ...up, 0, -forward[0], -forward[1], -forward[2], 0, ...at, 1],
    intrinsics: [focal, 0, 0, 0, focal, 0, 960, 720, 1],
    depth: null,
  };
}

function wallStates(coverage: ReturnType<typeof createSurfaceCoverage>, normalZ: number): number[] {
  const list = surfaceCellList(coverage, "a");
  const states: number[] = [];
  for (let index = 0; index < list.length; index += SURFACE_CELL_STRIDE) {
    if (list[index + 5] === normalZ && list[index + 4] === 0) states.push(list[index + 6] as number);
  }
  return states;
}

describe("surface coverage on the measured room", () => {
  test("lays a fixed grid on every wall and the floor, and the ceiling at the walls' top", () => {
    const coverage = createSurfaceCoverage();
    expect(updateSurfaces(coverage, "a", room(), [0, 1.5, 0])).toBe(true);
    // 16 x 10 patches per wall, 16 x 16 on the floor and on the ceiling.
    expect(surfaceSummary(coverage, "a")).toEqual({ open: 4 * 160 + 2 * 256, onePhoto: 0, covered: 0 });
    const list = surfaceCellList(coverage, "a");
    const north = list.findIndex((value, index) => index % SURFACE_CELL_STRIDE === 5 && value === 1);
    // The north wall's patches face into the room (+z) and sit on it.
    expect(list[north - 3]).toBeCloseTo(-2);
  });

  test("a refined wall keeps its patches and their photos", () => {
    const coverage = createSurfaceCoverage();
    updateSurfaces(coverage, "a", room(), [0, 1.5, 0]);
    recordPhoto(coverage, "a", camera([0, 1.5, 0.5], 0));
    const photographed = surfaceSummary(coverage, "a").onePhoto;
    expect(photographed).toBeGreaterThan(0);
    expect(updateSurfaces(coverage, "a", room(0.03), [0, 1.5, 0])).toBe(false);
    expect(surfaceSummary(coverage, "a").onePhoto).toBe(photographed);
  });

  test("photos turning on one spot leave a patch at one photo; a step aside covers it", () => {
    const coverage = createSurfaceCoverage();
    updateSurfaces(coverage, "a", room(), [0, 1.5, 0]);
    for (let turn = -10; turn <= 10; turn += 5) recordPhoto(coverage, "a", camera([0, 1.5, 0.5], turn));
    expect(wallStates(coverage, 1).filter((state) => state === 2)).toHaveLength(0);
    recordPhoto(coverage, "a", camera([MIN_BASELINE_M + 0.1, 1.5, 0.5], 0));
    expect(wallStates(coverage, 1).filter((state) => state === 2).length).toBeGreaterThan(20);
  });

  test("only what is in the picture counts: the wall behind the camera stays open", () => {
    const coverage = createSurfaceCoverage();
    updateSurfaces(coverage, "a", room(), [0, 1.5, 0]);
    recordPhoto(coverage, "a", camera([0, 1.5, 0], 0));
    expect(wallStates(coverage, -1).every((state) => state === 0)).toBe(true);
  });

  test("progress goes walls, then floor, then ceiling, from the same patches as the dots", () => {
    const coverage = createSurfaceCoverage();
    updateSurfaces(coverage, "a", room(), [0, 1.5, 0]);
    expect(surfaceProgress(coverage, "a").step).toBe("walls");
    // Three standing spots apart (two on one line would see the walls on that line from one angle),
    // turning all round: the walls level and a little down with the phone's own lens, then the floor
    // and the ceiling tilted far with a wide one.
    const spots: Vec3[] = [
      [-0.3, 1.5, 0.2],
      [0.3, 1.5, 0.2],
      [0, 1.5, -0.3],
    ];
    const shoot = (pitch: number, focal = 1400): void => {
      for (const spot of spots)
        for (let yaw = 0; yaw < 360; yaw += 20) recordPhoto(coverage, "a", camera(spot, yaw, pitch, focal));
    };
    shoot(0);
    shoot(-25);
    expect(surfaceProgress(coverage, "a")).toMatchObject({
      step: "floor",
      sectors: Array.from({ length: 12 }, () => "done"),
    });
    shoot(-70, 500);
    expect(surfaceProgress(coverage, "a")).toMatchObject({ step: "ceiling", floor: "done" });
    shoot(70, 500);
    expect(surfaceProgress(coverage, "a")).toMatchObject({ step: "done", ceiling: "done" });
  });

  test("another room's wall seen through a door gets no dots", () => {
    const coverage = createSurfaceCoverage();
    const beyond: RoomSurface = {
      id: "next-room",
      kind: "wall",
      polygon: rect([
        [-1, 0, -4],
        [1, 0, -4],
        [1, 2.5, -4],
        [-1, 2.5, -4],
      ]),
    };
    updateSurfaces(coverage, "a", [...room(), beyond], [0, 1.5, 0]);
    expect(surfaceSummary(coverage, "a").open).toBe(4 * 160 + 2 * 256);
  });
});

describe("a small room", () => {
  // A 1.6 x 2 m bathroom, 2.4 m high, around the origin.
  function bathroom(): RoomSurface[] {
    return [
      {
        id: "b-north",
        kind: "wall",
        polygon: rect([
          [-0.8, 0, -1],
          [0.8, 0, -1],
          [0.8, 2.4, -1],
          [-0.8, 2.4, -1],
        ]),
      },
      {
        id: "b-south",
        kind: "wall",
        polygon: rect([
          [-0.8, 0, 1],
          [0.8, 0, 1],
          [0.8, 2.4, 1],
          [-0.8, 2.4, 1],
        ]),
      },
      {
        id: "b-west",
        kind: "wall",
        polygon: rect([
          [-0.8, 0, -1],
          [-0.8, 0, 1],
          [-0.8, 2.4, 1],
          [-0.8, 2.4, -1],
        ]),
      },
      {
        id: "b-east",
        kind: "wall",
        polygon: rect([
          [0.8, 0, -1],
          [0.8, 0, 1],
          [0.8, 2.4, 1],
          [0.8, 2.4, -1],
        ]),
      },
      {
        id: "b-floor",
        kind: "floor",
        polygon: rect([
          [-0.8, 0, -1],
          [0.8, 0, -1],
          [0.8, 0, 1],
          [-0.8, 0, 1],
        ]),
      },
    ];
  }

  /**
   * The photographer stands on one spot (`body`) and turns all round, the phone held 0.35 m out in front at
   * eye level: no step aside at all.
   */
  function turnOnTheSpot(
    coverage: ReturnType<typeof createSurfaceCoverage>,
    body: Vec3,
    pitches: number[],
    focal = 1400,
  ): void {
    for (const pitch of pitches) {
      for (let yaw = 0; yaw < 360; yaw += 15) {
        const radians = (yaw * Math.PI) / 180;
        const at: Vec3 = [body[0] + 0.35 * Math.sin(radians), body[1], body[2] - 0.35 * Math.cos(radians)];
        recordPhoto(coverage, "a", camera(at, yaw, pitch, focal));
      }
    }
  }

  test("turning on one spot with the phone held out covers the walls: the phone's own swing is the baseline", () => {
    const coverage = createSurfaceCoverage();
    updateSurfaces(coverage, "a", bathroom(), [0, 1.5, 0]);
    turnOnTheSpot(coverage, [0, 1.45, 0], [0, -35, 35], 1000);
    expect(surfaceProgress(coverage, "a").sectors.every((state) => state === "done")).toBe(true);
    expect(surfaceProgress(coverage, "a").step).toBe("floor");
  });

  test("turning the phone about itself, without its swing, still covers nothing", () => {
    const coverage = createSurfaceCoverage();
    updateSurfaces(coverage, "a", bathroom(), [0, 1.5, 0]);
    for (const pitch of [0, -35, 35])
      for (let yaw = 0; yaw < 360; yaw += 15)
        recordPhoto(coverage, "a", camera([0, 1.45, 0], yaw, pitch, 1000));
    expect(surfaceSummary(coverage, "a").covered).toBe(0);
  });

  test("an unphotographed wall first glimpsed from the wrong side flips its normal once the camera enters the room", () => {
    const coverage = createSurfaceCoverage();
    // First update while standing outside the south wall (z = 2.5, outside z = 1): south wall faces +z (outward).
    updateSurfaces(coverage, "a", bathroom(), [0, 1.5, 2.5]);
    expect(wallStates(coverage, -1)).toHaveLength(0);
    // Once inside the bathroom (z = 0), the unphotographed south wall flips to face inward (-z) and reports changed.
    expect(updateSurfaces(coverage, "a", bathroom(), [0, 1.5, 0])).toBe(true);
    expect(wallStates(coverage, -1).length).toBeGreaterThan(0);
    turnOnTheSpot(coverage, [0, 1.45, 0], [0, -35, 35], 1000);
    expect(surfaceProgress(coverage, "a", [0, 1.45, 0]).sectors.every((state) => state === "done")).toBe(
      true,
    );
    // Walking behind a wall that already has photos must NOT flip its normal.
    expect(updateSurfaces(coverage, "a", bathroom(), [0, 1.5, 2.5])).toBe(false);
  });

  test("bins ring sectors around the current camera in an elongated hallway so ahead matches sector 0", () => {
    const coverage = createSurfaceCoverage();
    // An 8 m long, 1.5 m wide hallway along x from 0 to 8, z from -0.75 to 0.75.
    const hallway: RoomSurface[] = [
      {
        id: "h-north",
        kind: "wall",
        polygon: rect([
          [0, 0, -0.75],
          [8, 0, -0.75],
          [8, 2.4, -0.75],
          [0, 2.4, -0.75],
        ]),
      },
      {
        id: "h-south",
        kind: "wall",
        polygon: rect([
          [0, 0, 0.75],
          [8, 0, 0.75],
          [8, 2.4, 0.75],
          [0, 2.4, 0.75],
        ]),
      },
      {
        id: "h-west",
        kind: "wall",
        polygon: rect([
          [0, 0, -0.75],
          [0, 0, 0.75],
          [0, 2.4, 0.75],
          [0, 2.4, -0.75],
        ]),
      },
      {
        id: "h-east",
        kind: "wall",
        polygon: rect([
          [8, 0, -0.75],
          [8, 0, 0.75],
          [8, 2.4, 0.75],
          [8, 2.4, -0.75],
        ]),
      },
      {
        id: "h-floor",
        kind: "floor",
        polygon: rect([
          [0, 0, -0.75],
          [8, 0, -0.75],
          [8, 0, 0.75],
          [0, 0, 0.75],
        ]),
      },
    ];
    updateSurfaces(coverage, "a", hallway, [1, 1.5, 0]);
    // Photograph only the north wall right in front of the west end (x ≈ 1, looking north = yaw 0).
    for (const x of [0.8, 1.2]) {
      for (const pitch of [-30, 0, 30]) recordPhoto(coverage, "a", camera([x, 1.5, 0.3], 0, pitch, 1000));
    }
    // Centered on the camera at x = 1: sector 0 (straight north, ahead) is started/done, whereas
    // centered on the hallway's global centre (x = 4) sector 0 would be the unphotographed middle!
    const atCamera = surfaceProgress(coverage, "a", [1, 1.5, 0]);
    const atWallCentre = surfaceProgress(coverage, "a");
    expect(atCamera.sectors[0]).not.toBe("open");
    expect(atWallCentre.sectors[0]).toBe("open");
  });
});

describe("one coverage for the whole location", () => {
  // Room "b" lies north of room "a" (z from -6 to -2), sharing a's north wall line.
  function northRoom(): RoomSurface[] {
    return [
      {
        id: "b-north",
        kind: "wall",
        polygon: rect([
          [-2, 0, -6],
          [2, 0, -6],
          [2, 2.5, -6],
          [-2, 2.5, -6],
        ]),
      },
      {
        id: "b-west",
        kind: "wall",
        polygon: rect([
          [-2, 0, -6],
          [-2, 0, -2],
          [-2, 2.5, -2],
          [-2, 2.5, -6],
        ]),
      },
      {
        id: "b-east",
        kind: "wall",
        polygon: rect([
          [2, 0, -6],
          [2, 0, -2],
          [2, 2.5, -2],
          [2, 2.5, -6],
        ]),
      },
      {
        id: "b-floor",
        kind: "floor",
        polygon: rect([
          [-2, 0, -6],
          [2, 0, -6],
          [2, 0, -2],
          [-2, 0, -2],
        ]),
      },
    ];
  }

  test("a new room's measurement keeps the earlier room's patches and their photos", () => {
    const coverage = createSurfaceCoverage();
    updateSurfaces(coverage, "a", room(), [0, 1.5, 0]);
    recordPhoto(coverage, "a", camera([-1, 1.5, 1], 180));
    const before = surfaceSummary(coverage, "a");
    updateSurfaces(coverage, "b", northRoom(), [0, 1.5, -4]);
    expect(surfaceSummary(coverage, "a")).toEqual(before);
    expect(surfaceSummary(coverage, "b").open).toBeGreaterThan(0);
  });

  test("only the given room's patches are painted", () => {
    const coverage = createSurfaceCoverage();
    updateSurfaces(coverage, "a", room(), [0, 1.5, 0]);
    const onlyA = surfaceCellList(coverage, "a");
    updateSurfaces(coverage, "b", northRoom(), [0, 1.5, -4]);
    expect(surfaceCellList(coverage, "a")).toEqual(onlyA);
    expect(surfaceCellList(coverage, "b").length).toBeGreaterThan(0);
    expect(surfaceCellList(coverage, "b")).not.toEqual(onlyA);
  });

  test("a photo from one room covers the other room's patches it shows, and progress stays per room", () => {
    const coverage = createSurfaceCoverage();
    updateSurfaces(coverage, "a", room(), [0, 1.5, 0]);
    updateSurfaces(coverage, "b", northRoom(), [0, 1.5, -4]);
    // Standing in room b, looking south: room a's south wall, through the open door line.
    recordPhoto(coverage, "b", camera([0, 1.5, -3], 180, 0, 900));
    expect(surfaceSummary(coverage, "a").onePhoto).toBeGreaterThan(0);
    const bProgress = surfaceProgress(coverage, "b");
    expect(bProgress.sectors.every((state) => state === "empty" || state === "open")).toBe(true);
    expect(bProgress.sectors.includes("open")).toBe(true);
  });

  test("a deleted room's patches go, and its photos no longer count on the other room's patches", () => {
    const measured = (): ReturnType<typeof createSurfaceCoverage> => {
      const coverage = createSurfaceCoverage();
      updateSurfaces(coverage, "a", room(), [0, 1.5, 0]);
      updateSurfaces(coverage, "b", northRoom(), [0, 1.5, -4]);
      return coverage;
    };
    const coverage = measured();
    // Room b's photo covers some of room a's patches too.
    recordPhoto(coverage, "b", camera([0, 1.5, -3], 180, 0, 900));
    expect(surfaceSummary(coverage, "a").onePhoto).toBeGreaterThan(0);
    recordPhoto(coverage, "a", camera([-1, 1.5, 1], 180));

    removeRoom(coverage, "b");
    const onlyA = measured();
    recordPhoto(onlyA, "a", camera([-1, 1.5, 1], 180));
    removeRoom(onlyA, "b");
    expect(surfaceSummary(coverage, "a")).toEqual(surfaceSummary(onlyA, "a"));
    expect(surfaceSummary(coverage, "b")).toEqual({ open: 0, onePhoto: 0, covered: 0 });
    expect(surfaceCellList(coverage, "a").length / SURFACE_CELL_STRIDE).toBe(4 * 160 + 2 * 256);
  });

  test("survives a save and restore unchanged", () => {
    const coverage = createSurfaceCoverage();
    updateSurfaces(coverage, "a", room(), [0, 1.5, 0]);
    recordPhoto(coverage, "a", camera([-1, 1.5, 1], 180));
    const restored = restoreSurfaceCoverage(JSON.parse(JSON.stringify(saveSurfaceCoverage(coverage))));
    // JSON turns -0 into 0; the values are the same.
    const plain = (list: number[]): number[] => list.map((value) => value + 0);
    expect(plain(surfaceCellList(restored, "a"))).toEqual(plain(surfaceCellList(coverage, "a")));
    expect(surfaceProgress(restored, "a")).toEqual(surfaceProgress(coverage, "a"));
  });
});

describe("walls seen at a graze", () => {
  // One patch of the east wall (x = 2, facing -x), photographed straight at from where the photographer stands.
  type Coverage = ReturnType<typeof createSurfaceCoverage>;
  function eastPatch(coverage: Coverage): Vec3 {
    const list = surfaceCellList(coverage, "a");
    let best: Vec3 = [0, 0, 0];
    for (let index = 0; index < list.length; index += SURFACE_CELL_STRIDE) {
      const centre: Vec3 = [list[index] as number, list[index + 1] as number, list[index + 2] as number];
      const near = (point: Vec3): number => Math.hypot(point[0] - 2, point[1] - 1.4, point[2]);
      if (list[index + 3] === -1 && near(centre) < near(best)) best = centre;
    }
    return best;
  }
  /** Aims the phone at the patch from `along` metres beside it on the wall and `out` metres into the room, `rise` above it. */
  function shoot(
    coverage: Coverage,
    patch: Vec3,
    place: { along: number; out: number; rise?: number },
  ): void {
    const at: Vec3 = [patch[0] - place.out, patch[1] + (place.rise ?? 0), patch[2] + place.along];
    const forward: Vec3 = [patch[0] - at[0], patch[1] - at[1], patch[2] - at[2]];
    const yaw = (Math.atan2(forward[0], -forward[2]) * 180) / Math.PI;
    const pitch = (Math.asin(forward[1] / Math.hypot(...forward)) * 180) / Math.PI;
    recordPhoto(coverage, "a", camera(at, yaw, pitch));
  }
  function stateOf(coverage: Coverage, patch: Vec3): number {
    const list = surfaceCellList(coverage, "a");
    for (let index = 0; index < list.length; index += SURFACE_CELL_STRIDE) {
      if (list[index] === patch[0] && list[index + 1] === patch[1] && list[index + 2] === patch[2])
        return list[index + 6] as number;
    }
    throw new Error("no such patch");
  }
  /** `degrees` from the wall's normal, `distance` metres from the patch, level with it. */
  const at = (degrees: number, distance: number): { along: number; out: number } => ({
    along: distance * Math.sin((degrees * Math.PI) / 180),
    out: distance * Math.cos((degrees * Math.PI) / 180),
  });
  function measured(): { coverage: Coverage; patch: Vec3 } {
    const coverage = createSurfaceCoverage();
    updateSurfaces(coverage, "a", room(), [0, 1.5, 0]);
    return { coverage, patch: eastPatch(coverage) };
  }

  test("a grazing view shows the patch in a photo; one full and one grazing view leave it short", () => {
    const { coverage, patch } = measured();
    shoot(coverage, patch, at(82, 1.5));
    expect(stateOf(coverage, patch)).toBe(1);
    shoot(coverage, patch, at(30, 1.5));
    expect(stateOf(coverage, patch)).toBe(1);
    // Further along the same line is the same view of the patch: no new spot.
    shoot(coverage, patch, at(82, 2.2));
    expect(stateOf(coverage, patch)).toBe(1);
    // A second grazing view from the other side covers it.
    shoot(coverage, patch, at(-82, 1.5));
    expect(stateOf(coverage, patch)).toBe(2);
  });

  test("four grazing views from spread spots cover a patch, three do not", () => {
    const { coverage, patch } = measured();
    for (const degrees of [80, 83, -80]) shoot(coverage, patch, at(degrees, 1.5));
    expect(stateOf(coverage, patch)).toBe(1);
    shoot(coverage, patch, at(-83, 1.5));
    expect(stateOf(coverage, patch)).toBe(2);
  });

  test("a wall seen flatter than 85° is no view", () => {
    const { coverage, patch } = measured();
    for (const distance of [1.0, 1.5, 2.0, 2.5, 3.0]) shoot(coverage, patch, at(87, distance));
    expect(stateOf(coverage, patch)).toBe(0);
  });

  test("a full view from the spot of a grazing one raises that view, and covers the patch with another", () => {
    const { coverage, patch } = measured();
    // From one spot (a degree apart as seen from the patch): just past 78° a graze, just within it a full view.
    shoot(coverage, patch, at(78.6, 1.5));
    shoot(coverage, patch, at(20, 1.5));
    expect(stateOf(coverage, patch)).toBe(1);
    shoot(coverage, patch, at(77.6, 1.5));
    expect(stateOf(coverage, patch)).toBe(2);
    const saved = saveSurfaceCoverage(coverage).cells.find(([, cell]) =>
      cell.center.every((value, k) => value === patch[k]),
    );
    expect(saved?.[1].views.map((view) => view.weight)).toEqual([1, 1]);
  });

  test("a saved coverage keeps its views' weights", () => {
    const { coverage, patch } = measured();
    shoot(coverage, patch, at(82, 1.5));
    const restored = restoreSurfaceCoverage(JSON.parse(JSON.stringify(saveSurfaceCoverage(coverage))));
    const views = [...restored.cells.values()].find((cell) =>
      cell.center.every((value, k) => value === patch[k]),
    )?.views;
    expect(views?.map((view) => view.weight)).toEqual([GRAZING_VIEW_WEIGHT]);
  });
});

/** A box standing on the floor: size (x, y, z) and where its centre stands (x, z). Only the depth sees it: objects get no dots. */
type Box = { size: Vec3; at: [number, number] };

/** A sofa 2 m wide, 0.8 m high, 0.9 m deep, its back against the north wall (z = -2). */
const sofa = (): Box => ({ size: [2, 0.8, 0.9], at: [0, -1.5] });

/** The camera() photo's depth: the distance along its axis to the boxes' fronts or tops, else the room's walls and floor. */
function depthOf(photo: PhotoCamera, boxes: readonly Box[]): DepthView {
  const [width, height] = [192, 144];
  const k = {
    fx: (photo.intrinsics[0] as number) / 10,
    fy: (photo.intrinsics[4] as number) / 10,
    cx: 96,
    cy: 72,
  };
  const m = photo.cameraToWorld;
  const origin: Vec3 = [m[12] as number, m[13] as number, m[14] as number];
  const column = (c: number): Vec3 => [m[c * 4] as number, m[c * 4 + 1] as number, m[c * 4 + 2] as number];
  const [right, up, back] = [column(0), column(1), column(2)];
  const depth = new Float32Array(width * height);
  for (let v = 0; v < height; v += 1) {
    for (let u = 0; u < width; u += 1) {
      const x = (u + 0.5 - k.cx) / k.fx;
      const y = -(v + 0.5 - k.cy) / k.fy;
      // The ray for one unit of depth along the axis.
      const ray: Vec3 = [0, 1, 2].map(
        (i) => x * (right[i] as number) + y * (up[i] as number) - (back[i] as number),
      ) as Vec3;
      let nearest = Infinity;
      const hitPlane = (axis: number, value: number, inside: (point: Vec3) => boolean): void => {
        const t = (value - (origin[axis] as number)) / (ray[axis] as number);
        if (!(t > 0) || t >= nearest) return;
        const point = [0, 1, 2].map((i) => (origin[i] as number) + t * (ray[i] as number)) as Vec3;
        if (inside(point)) nearest = t;
      };
      for (const value of [-2, 2]) hitPlane(2, value, () => true);
      for (const value of [-2, 2]) hitPlane(0, value, () => true);
      hitPlane(1, 0, () => true);
      for (const { size, at } of boxes) {
        const [w, h, d] = size;
        const [cx, cz] = at;
        const within = (p: Vec3): boolean =>
          Math.abs(p[0] - cx) <= w / 2 && p[1] >= 0 && p[1] <= h && Math.abs(p[2] - cz) <= d / 2;
        hitPlane(2, cz + d / 2, within);
        hitPlane(1, h, within);
        for (const side of [-1, 1]) hitPlane(0, cx + (side * w) / 2, within);
      }
      depth[v * width + u] = Number.isFinite(nearest) ? nearest : 0;
    }
  }
  return { width, height, intrinsics: k, cameraToWorld: photo.cameraToWorld, depth };
}

/** The room's patches (SURFACE_CELL_STRIDE: x, y, z, nx, ny, nz, state). */
function cells(
  coverage: ReturnType<typeof createSurfaceCoverage>,
): Array<{ center: Vec3; normal: Vec3; state: number }> {
  const list = surfaceCellList(coverage, "a");
  const out: Array<{ center: Vec3; normal: Vec3; state: number }> = [];
  for (let index = 0; index < list.length; index += SURFACE_CELL_STRIDE) {
    const at = (k: number): number => list[index + k] as number;
    out.push({ center: [at(0), at(1), at(2)], normal: [at(3), at(4), at(5)], state: at(6) });
  }
  return out;
}

describe("the photo's depth", () => {
  test("confirms a point at its distance and refutes one behind something nearer", () => {
    const photo = camera([0, 1.5, 0], 0, 0, 1000);
    const depth: DepthView = {
      width: 192,
      height: 144,
      intrinsics: { fx: 100, fy: 100, cx: 96, cy: 72 },
      cameraToWorld: photo.cameraToWorld,
      depth: new Float32Array(192 * 144).fill(2),
    };
    expect(depthVerdict([0, 1.5, -2.05], depth)).toBe("seen");
    expect(depthVerdict([0.3, 1.2, -3], depth)).toBe("other");
    expect(depthVerdict([0, 1.5, -1.5], depth)).toBe("other");
    expect(depthVerdict([0, 1.5, 2], depth)).toBe("unknown");
    expect(depthVerdict([0, 1.5, -2], { ...depth, depth: new Float32Array(192 * 144) })).toBe("unknown");
  });

  test("keeps the wall behind the sofa unseen", () => {
    const withDepth = createSurfaceCoverage();
    const without = createSurfaceCoverage();
    for (const coverage of [withDepth, without]) updateSurfaces(coverage, "a", room(), [0, 1.5, 0]);
    const photo = camera([0, 0.6, 0.5], 0, -10, 1000);
    const result = recordPhoto(withDepth, "a", { ...photo, depth: depthOf(photo, [sofa()]) });
    recordPhoto(without, "a", photo);
    const behindSofa = (coverage: typeof withDepth): ReturnType<typeof cells> =>
      cells(coverage).filter(
        (cell) => cell.normal[2] === 1 && Math.abs(cell.center[0]) < 0.8 && cell.center[1] < 0.7,
      );
    expect(behindSofa(without).some((cell) => cell.state > 0)).toBe(true);
    expect(behindSofa(withDepth).every((cell) => cell.state === 0)).toBe(true);
    expect(result.rejectedByDepth).toBeGreaterThan(0);
  });
});
