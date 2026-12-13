import { expect, test } from "vitest";

import {
  BACKBONE_TARGET,
  type CapturedPhoto,
  DOORWAY_PHOTOS,
  LINK_PHOTOS,
  MIN_BACKBONE_PER_ROOM,
  planLinkedRuns,
  planPosingRuns,
  ROOM_RUN_LIMIT,
} from "./posing-plan";

/** A thumbnail that differs from its neighbours' by `step` grey levels per photo. */
function thumbnail(level: number): Uint8Array {
  return new Uint8Array(32 * 24).fill(level % 256);
}

/** A walk through rooms in capture order: [room, photos] segments, a new view every photo. */
function capture(segments: Array<[string, number]>): CapturedPhoto[] {
  const photos: CapturedPhoto[] = [];
  for (const [roomId, count] of segments) {
    for (let i = 0; i < count; i += 1)
      photos.push({ roomId, blur: 0.35, thumbnail: thumbnail(photos.length * 20) });
  }
  return photos;
}

test("keeps every room run within the limit, spread over the whole room", () => {
  const plan = planPosingRuns(
    capture([
      ["hall", 40],
      ["living", 400],
      ["kitchen", 90],
    ]),
  );
  expect(plan.rooms.get("living")).toHaveLength(ROOM_RUN_LIMIT);
  // The doorway photos on both sides of each switch survive the thinning.
  expect(plan.rooms.get("living")).toEqual(expect.arrayContaining([40, 41, 42, 437, 438, 439]));
  expect(plan.rooms.get("kitchen")).toHaveLength(90);
  const living = plan.rooms.get("living") as number[];
  // Evenly through the room's 400 photos (indices 40..439), not just its start.
  expect(living[0]).toBeLessThan(45);
  expect(living.at(-1)).toBeGreaterThan(435);
  expect(plan.dropped.thinned).toBe(250);
});

test("drops smeared photos and near-duplicates before thinning", () => {
  const photos = capture([["room", 60]]);
  photos[10] = { ...(photos[10] as CapturedPhoto), blur: 0.8 };
  // Photo 21 shows what 20 showed.
  photos[21] = { ...(photos[21] as CapturedPhoto), thumbnail: (photos[20] as CapturedPhoto).thumbnail };
  const plan = planPosingRuns(photos);
  expect(plan.rooms.get("room")).not.toContain(10);
  expect(plan.rooms.get("room")).not.toContain(21);
  expect(plan.dropped).toMatchObject({ blurry: 1, nearDuplicate: 1 });
});

test("puts the photos around every room switch into the backbone, and every room in it", () => {
  // The photographer goes hall -> living -> hall -> kitchen: three switches.
  const photos = capture([
    ["hall", 30],
    ["living", 200],
    ["hall", 20],
    ["kitchen", 120],
  ]);
  const plan = planPosingRuns(photos);
  for (const switchAt of [30, 230, 250]) {
    for (let offset = 1; offset <= DOORWAY_PHOTOS; offset += 1) {
      expect(plan.doorway).toContain(switchAt - offset);
      expect(plan.doorway).toContain(switchAt + offset - 1);
    }
  }
  expect(plan.backbone).toEqual(expect.arrayContaining(plan.doorway));
  for (const [roomId, run] of plan.rooms) {
    const inBackbone = plan.backbone.filter((index) => photos[index]?.roomId === roomId);
    expect(inBackbone.length).toBeGreaterThanOrEqual(MIN_BACKBONE_PER_ROOM);
    // A room run repeats its backbone photos, so it can be joined onto the backbone.
    expect(run).toEqual(expect.arrayContaining(inBackbone));
  }
  expect(plan.backbone.length).toBeLessThanOrEqual(BACKBONE_TARGET + 3 * 2 * DOORWAY_PHOTOS);
});

test("links every pair of rooms the photographer walked between, from both sides of their doorway", () => {
  // hall -> living -> hall -> kitchen: hall neighbours living and kitchen; living and kitchen do not touch.
  const photos = capture([
    ["hall", 30],
    ["living", 200],
    ["hall", 20],
    ["kitchen", 120],
  ]);
  const plan = planLinkedRuns(photos);
  expect(plan.links.map((link) => link.rooms)).toEqual([
    ["hall", "living"],
    ["hall", "kitchen"],
  ]);
  const hallLiving = plan.links[0]?.shared as number[];
  expect(hallLiving).toHaveLength(2 * LINK_PHOTOS);
  // Nearest the two hall/living switches (between 29|30 and 229|230), from both sides.
  expect(hallLiving).toEqual(expect.arrayContaining([29, 30, 229, 230]));
  for (const link of plan.links) {
    for (const roomId of link.rooms)
      expect(plan.rooms.get(roomId)).toEqual(expect.arrayContaining(link.shared));
  }
  for (const run of plan.rooms.values()) expect(run.length).toBeLessThanOrEqual(ROOM_RUN_LIMIT);
  // The hall run poses its own photos plus 12 from living and 12 from kitchen.
  expect(plan.rooms.get("hall")).toHaveLength(50 + 2 * LINK_PHOTOS);
});
