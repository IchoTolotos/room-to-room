import { expect, test } from "vitest";

import { type Quat, rotationDistance, type Similarity, transformCamera, type Vec3 } from "./join";
import type { PosedCamera } from "./point-cloud";
import {
  invertSimilarity,
  LINK_MAX_DISAGREEING_SHARE,
  placeRooms,
  type RoomRun,
  solveRoomLink,
} from "./room-links";

const INTRINSICS = { fx: 500, fy: 500, cx: 320, cy: 240, width: 640, height: 480 };

function yaw(degrees: number): Quat {
  const half = (degrees * Math.PI) / 360;
  return [0, Math.sin(half), 0, Math.cos(half)];
}

/** A camera in the world: photo k of a room centred at `origin`, looking around. */
function worldCamera(origin: Vec3, k: number): PosedCamera {
  return {
    extrinsics: {
      position: [
        origin[0] + Math.cos(k) * 1.5,
        origin[1] + 0.2 * Math.sin(3 * k),
        origin[2] + Math.sin(k * 1.7) * 1.5,
      ],
      quaternion: yaw(k * 37),
      coordinateSystem: "rub",
    },
    intrinsics: INTRINSICS,
  };
}

/** A room's run: its photos' world cameras seen in the run's own frame (world = truth ∘ run). */
function run(roomId: string, truth: Similarity, photos: Map<string, PosedCamera>): RoomRun {
  const toRun = invertSimilarity(truth);
  return {
    roomId,
    cameras: new Map([...photos].map(([id, camera]) => [id, transformCamera(camera, toRun)])),
  };
}

function photosOf(prefix: string, origin: Vec3, count: number): Map<string, PosedCamera> {
  return new Map(
    Array.from({ length: count }, (_, k) => [`${prefix}${k}`, worldCamera(origin, k + prefix.length * 7)]),
  );
}

const TRUTH: Record<string, Similarity> = {
  A: { rotation: [0, 0, 0, 1], scale: 1, translation: [0, 0, 0] },
  B: { rotation: yaw(25), scale: 1.2, translation: [4, 0.1, -1] },
  C: { rotation: yaw(-40), scale: 0.85, translation: [-2, 0, 5] },
};
// Doorway photos: seen by both rooms' runs.
const AB = photosOf("ab", [2, 0, 0], 24),
  BC = photosOf("bcx", [1, 0, 3], 24),
  AC = photosOf("acxyz", [-1, 0, 2], 24);
const rooms = (): { A: RoomRun; B: RoomRun; C: RoomRun } => {
  const A = new Map([...photosOf("a", [0, 0, 0], 40), ...AB, ...AC]);
  const B = new Map([...photosOf("b", [4, 0, 0], 40), ...AB, ...BC]);
  const C = new Map([...photosOf("c", [0, 0, 6], 40), ...BC, ...AC]);
  return {
    A: run("A", TRUTH.A as Similarity, A),
    B: run("B", TRUTH.B as Similarity, B),
    C: run("C", TRUTH.C as Similarity, C),
  };
};

function expectPlacement(actual: Similarity | undefined, truth: Similarity): void {
  expect(actual).toBeDefined();
  expect(rotationDistance((actual as Similarity).rotation, truth.rotation)).toBeLessThan(0.01);
  expect((actual as Similarity).scale).toBeCloseTo(truth.scale, 6);
  (actual as Similarity).translation.forEach((v, k) =>
    expect(v).toBeCloseTo(truth.translation[k] as number, 6),
  );
}

test("links two neighbouring runs from their shared doorway photos", () => {
  const { A, B } = rooms();
  const link = solveRoomLink(A, B);
  expect(link).toMatchObject({ rooms: ["A", "B"], accepted: true, reason: null, disagreeing: [] });
  expect(link.shared).toHaveLength(24);
  // The link carries B's run into A's run, which is the world here.
  expectPlacement(link.fit ?? undefined, TRUTH.B as Similarity);
});

test("refuses a link whose shared photos disagree, even when the bad ones are the majority", () => {
  const { A, B } = rooms();
  // 14 of 24 doorway photos are posed in B's run as if the room were turned 20° (a bent run).
  const bent: Similarity = { rotation: yaw(20), scale: 1, translation: [1.5, 0, 0.5] };
  const ids = [...AB.keys()];
  for (const id of ids.slice(0, 14))
    B.cameras.set(id, transformCamera(B.cameras.get(id) as PosedCamera, bent));
  const link = solveRoomLink(A, B);
  expect(link.accepted).toBe(false);
  expect(link.disagreeing.length).toBeGreaterThan(LINK_MAX_DISAGREEING_SHARE * 24);
  expect(link.reason).toMatch(/of 24 shared photos disagree/);
});

test("places every room through the link graph and closes the loop", () => {
  const { A, B, C } = rooms();
  const links = [solveRoomLink(A, B), solveRoomLink(B, C), solveRoomLink(A, C)];
  const result = placeRooms([A, B, C], links, "A");
  expect(result.unplaced).toEqual([]);
  for (const id of ["A", "B", "C"]) expectPlacement(result.placements.get(id), TRUTH[id] as Similarity);
  expect(result.loops).toHaveLength(1);
  expect(result.loops[0]?.rooms.sort()).toEqual(["A", "B", "C"]);
  expect(result.loops[0]?.position).toBeLessThan(1e-6);
});

test("spreads a loop's error over its links instead of putting it on one room", () => {
  const { A, B, C } = rooms();
  // C's run of the B–C doorway is off by 10 cm: the loop A–B–C does not close.
  for (const id of BC.keys()) {
    const camera = C.cameras.get(id) as PosedCamera;
    C.cameras.set(id, {
      ...camera,
      extrinsics: {
        ...camera.extrinsics,
        position: [
          camera.extrinsics.position[0] + 0.1 / 0.85,
          camera.extrinsics.position[1],
          camera.extrinsics.position[2],
        ],
      },
    });
  }
  const links = [solveRoomLink(A, B), solveRoomLink(B, C), solveRoomLink(A, C)];
  const result = placeRooms([A, B, C], links, "A");
  expect(result.loops[0]?.position).toBeGreaterThan(0.05);
  const worst = Math.max(...result.linkResiduals.map((r) => r.positionMax));
  expect(worst).toBeLessThan(result.loops[0]?.position as number);
});

test("names the doorway of a room that cannot be placed", () => {
  const { A, B, C } = rooms();
  const unlinked: RoomRun = { roomId: "D", cameras: photosOf("d", [9, 0, 9], 30) };
  const tooFew: RoomRun = {
    roomId: "C",
    cameras: new Map(
      [...C.cameras]
        .filter(([id]) => !id.startsWith("bcx") && !id.startsWith("acxyz"))
        .concat([...C.cameras].filter(([id]) => id.startsWith("bcx")).slice(0, 2)),
    ),
  };
  const result = placeRooms([A, B, tooFew, unlinked], [solveRoomLink(A, B), solveRoomLink(B, tooFew)], "A");
  expect(result.placements.has("C")).toBe(false);
  expect(result.unplaced).toEqual([
    {
      roomId: "C",
      reason: expect.stringMatching(/^doorway B–C: refused, 2 shared photos cannot place a run/),
    },
    { roomId: "D", reason: "no doorway to any other room" },
  ]);
});
