import { describe, expect, test } from "vitest";

import { DESK, SIZE_M, scene, track, scanRoom, type Box, type Scanned } from "../../experiments/desk/room";
import { OUTLINE_MARGIN_M, type RoomShape } from "./grid";
import { ENOUGH_SHARE, type GapTarget, POSTURES, STAND_EYES_M, type StandSpot } from "./model";
import { fitsOneFrame, joinSharedStands, sameStandSpot } from "./shared-stands";
import { buildTarget, targetContext } from "./targets";
import { type CaptureRoundsResult, DONE_STAND_PHOTOS, type GapTracker } from "./tracker";
import { filmFrom, followCard } from "./virtual-camera";

let deskScan: Scanned | null = null;

/** The desk room, scanned once: every test works on its own clone of the tracker. */
function deskRoom(): Scanned & { card: CaptureRoundsResult["cards"][number] } {
  deskScan ??= scanRoom(DESK);
  const card = deskScan.result.cards[0];
  if (!card) throw new Error("The desk room has no card");
  return { ...deskScan, tracker: deskScan.tracker.clone(), card };
}

describe("gap targets", () => {
  test("a desk leaves blind cells under it and yields one card to film crouching", () => {
    const { result, card } = deskRoom();

    expect(result.cards).toHaveLength(1);
    expect(card.under).toBe(true);
    expect(card.stands[0]?.posture).toBe("crouch");
    expect(card.standSees).toBeGreaterThanOrEqual(ENOUGH_SHARE);
    // The place lies under the desk top, between its side panels.
    expect(card.boxMin[0]).toBeGreaterThanOrEqual(1.5);
    expect(card.boxMax[0]).toBeLessThanOrEqual(2.5);
    expect(card.boxMax[1]).toBeLessThanOrEqual(0.65);
    expect(card.boxMax[2]).toBeLessThanOrEqual(0.7);
    // The stand spot is in front of the desk, not behind a panel.
    expect(card.stands[0]?.eye[2]).toBeGreaterThan(0.7);
    expect(card.photo.outline.length).toBeGreaterThanOrEqual(3);
  });

  test("a closed wardrobe and the gap behind a dresser against the wall yield nothing", () => {
    const { result } = scanRoom([
      [0, 0, 1.2, 0.6, 2.0, 2.4],
      // Dresser 0.85 m high, 10 cm off the east wall.
      [3.4, 0, 1.2, 3.9, 0.85, 2.4],
    ]);

    expect(result.cards).toEqual([]);
    expect(result.diagnostics.visibleBlindCells).toBe(0);
  });

  test("the visitor check drops a blind pocket nobody can see into", () => {
    // A 1.9 m cabinet across the whole room, 30 cm off the north wall: the space behind it is
    // never seen and open at the top, but higher than any visitor's eye.
    const { result } = scanRoom([[0, 0, 0.3, SIZE_M, 1.85, 0.8]]);

    expect(result.diagnostics.blindCells).toBeGreaterThan(100);
    expect(result.diagnostics.visibleBlindCells).toBe(0);
    expect(result.cards).toEqual([]);
  });

  test("a virtual photographer following the card ticks it off; the wrong spots do not", () => {
    const { room, tracker, card } = deskRoom();
    const stand = card.stands[0] as (typeof card.stands)[number];

    const followed = filmFrom(tracker.clone(), card, {
      states: room.states,
      eye: stand.eye,
      maxPhotos: DONE_STAND_PHOTOS,
      spot: null,
    });
    expect(followed.state).toMatchObject({ status: "done", doneBy: "cleared" });
    expect(followed.photos).toBeLessThanOrEqual(DONE_STAND_PHOTOS);

    const standing = filmFrom(tracker.clone(), card, {
      states: room.states,
      eye: [stand.eye[0], Math.max(...STAND_EYES_M), stand.eye[2]],
      maxPhotos: DONE_STAND_PHOTOS,
      spot: null,
    });
    expect(standing.state.status).toBe("open");
    expect(standing.state.cleared).toBeLessThan(ENOUGH_SHARE);

    // Crouching beside the desk, behind its side panel.
    const besides = filmFrom(tracker.clone(), card, {
      states: room.states,
      eye: [0.9, stand.eye[1], 0.35],
      maxPhotos: DONE_STAND_PHOTOS,
      spot: null,
    });
    expect(besides.state.status).toBe("open");
    expect(besides.state.doneBy).toBeNull();
  });

  test("the done rule always ends: eight photos from the stand spot finish a place that stays hidden", () => {
    const { tracker, card } = deskRoom();
    const stand = card.stands[0] as (typeof card.stands)[number];
    // Something now stands in the opening (a box pushed under the desk): no photo sees the place.
    const blocked = scene([...DESK, [1.5, 0, 0.6, 2.5, 0.65, 0.7]]);

    const filmed = filmFrom(tracker.clone(), card, {
      states: blocked.states,
      eye: stand.eye,
      maxPhotos: DONE_STAND_PHOTOS,
      spot: null,
    });

    expect(filmed.photos).toBe(DONE_STAND_PHOTOS);
    expect(filmed.state).toMatchObject({
      status: "done",
      doneBy: "stand_photos",
      standPhotos: DONE_STAND_PHOTOS,
    });
  });

  test("a skipped item stays skipped", () => {
    const { room, tracker, card } = deskRoom();

    tracker.skip(card.id);
    const filmed = filmFrom(tracker, card, {
      states: room.states,
      eye: (card.stands[0] as (typeof card.stands)[number]).eye,
      maxPhotos: DONE_STAND_PHOTOS,
      spot: null,
    });

    expect(filmed.photos).toBe(0);
    expect(tracker.items()).toEqual([
      expect.objectContaining({ id: card.id, status: "skipped", doneBy: null }),
    ]);
  });

  test("an outline that grows while the photos come in loses no evidence", () => {
    const { room, photos, result } = deskRoom();
    // RoomPlan's first outline: the half of the room the photographer faced first. It shares the room's
    // corner and the margins differ by whole cells, so both grids lie on the same cells.
    const early: RoomShape = {
      floorY: 0,
      outline: [
        [0, 0],
        [SIZE_M, 0],
        [SIZE_M, SIZE_M / 2],
        [0, SIZE_M / 2],
      ],
    };
    // Positions to the millimetre: the two grids' origins differ, so their sums differ in the last bits.
    const mm = (point: readonly number[]): number[] => point.map((v) => Math.round(v * 1000));
    const where = (cards: CaptureRoundsResult["cards"]): unknown =>
      cards.map((card) => ({
        center: mm(card.center),
        size: card.cells.length,
        stands: card.stands.map((stand) => ({ ...stand, eye: mm(stand.eye) })),
      }));

    const grown = track(room.shape, photos, { shape: early, marginM: 2.5 }).result;

    expect(where(grown.cards)).toEqual(where(result.cards));
    expect(() => track(room.shape, photos, { shape: early, marginM: OUTLINE_MARGIN_M })).toThrow(
      "beyond the grid",
    );
  });

  test("two runs over the same photos give the same list", () => {
    const { room, photos, result: first } = deskRoom();
    const second = track(room.shape, photos).result;
    const list = (result: CaptureRoundsResult): string =>
      JSON.stringify({
        cards: result.cards.map((card) => ({ ...card, cells: [...card.cells] })),
        diagnostics: result.diagnostics,
      });

    expect(list(second)).toBe(list(first));
  });
});

/** The scan moved by (dx, dz): cameras, depth and outline, so the grid's fixed lattice cuts the room elsewhere. */
function moved(
  scanned: Scanned,
  dx: number,
  dz: number,
): { tracker: GapTracker; result: CaptureRoundsResult } {
  const move = (m: readonly number[]): number[] =>
    m.map((value, i) => (i === 12 ? value + dx : i === 14 ? value + dz : value));
  const shape: RoomShape = {
    floorY: scanned.room.shape.floorY,
    outline: scanned.room.shape.outline.map(([x, z]) => [x + dx, z + dz] as const),
  };
  return track(
    shape,
    scanned.photos.map((photo) => ({
      ...photo,
      camera: { ...photo.camera, cameraToWorld: move(photo.camera.cameraToWorld) },
      depth: { ...photo.depth, cameraToWorld: move(photo.depth.cameraToWorld) },
    })),
  );
}

describe("where the grid falls", () => {
  test.each([
    [0.03, 0],
    [0, 0.05],
    [0.07, 0.04],
  ])("the desk moved by %f / %f m against the lattice keeps its one crouching card", (dx, dz) => {
    const { card } = deskRoom();
    const { result } = moved(deskRoom(), dx, dz);

    expect(result.cards).toHaveLength(1);
    const shifted = result.cards[0] as GapTarget;
    expect(shifted.stands.map((stand) => stand.posture)).toEqual(["crouch"]);
    expect(Math.abs(shifted.center[0] - dx - card.center[0])).toBeLessThan(0.1);
    expect(Math.abs(shifted.center[2] - dz - card.center[2])).toBeLessThan(0.1);
  });

  test("a place wider than one frame from its spot stays one card", () => {
    // A long desk, 3 m along the north wall, open underneath.
    const { result } = scanRoom([
      [0.5, 0.65, 0, 3.5, 0.75, 0.7],
      [0.5, 0, 0, 0.6, 0.65, 0.7],
      [3.4, 0, 0, 3.5, 0.65, 0.7],
    ]);

    expect(result.diagnostics.clusters).toBe(1);
    expect(result.cards).toHaveLength(1);
    expect((result.cards[0] as GapTarget).cells.length).toBe(result.diagnostics.visibleBlindCells);
  });
});

describe("one card per stand spot", () => {
  test("two places filmed from one stand spot that fit one frame become one card", () => {
    const { tracker, card } = deskRoom();
    const grid = tracker.grid;
    const context = targetContext(grid);
    // The desk's place cut in two at its middle, as two clusters a gap apart would be.
    const middle = card.center[0];
    const cells = [...card.cells];
    const left = buildTarget(
      context,
      cells.filter((cell) => grid.center(cell)[0] < middle),
    );
    const right = buildTarget(
      context,
      cells.filter((cell) => grid.center(cell)[0] >= middle),
    );
    if (!left || !right) throw new Error("Both halves of the desk are targets");
    const stand = left.stands[0] as StandSpot;
    expect(sameStandSpot(stand, right.stands[0] as StandSpot)).toBe(true);
    expect(fitsOneFrame(grid, cells, stand.eye)).toBe(true);

    const joined = joinSharedStands(grid, [left, right], (group) => buildTarget(context, group));

    expect(joined).toHaveLength(1);
    expect([...(joined[0] as GapTarget).cells]).toEqual(cells.sort((a, b) => a - b));
    // From a spot right at the desk's front, the two halves no longer fit one frame: two cards.
    const close: StandSpot = {
      ...stand,
      eye: [card.center[0], stand.eye[1], card.boxMax[2] + 0.1],
    };
    expect(fitsOneFrame(grid, cells, close.eye)).toBe(false);
  });

  test("every card's stand spot matches its posture", () => {
    const { result } = deskRoom();
    for (const target of result.cards)
      for (const stand of target.stands)
        expect(stand.posture).toBe(POSTURES[(STAND_EYES_M as readonly number[]).indexOf(stand.eyeHeightM)]);
  });
});

// A wardrobe in the room with a low bench along two of its sides, a tall post at their corner: the
// space under the benches is one place, but the post hides each bench from the other's front.
const L_BENCH: Box[] = [
  [1.0, 0, 1.0, 2.4, 1.9, 2.4],
  [1.0, 0.55, 2.4, 2.4, 0.65, 2.9],
  [2.4, 0.55, 1.0, 2.9, 0.65, 2.4],
  [2.3, 0, 2.3, 3.0, 1.9, 3.0],
];

let benchScan: Scanned | null = null;

function benchRoom(): Scanned & { card: CaptureRoundsResult["cards"][number] } {
  benchScan ??= scanRoom(L_BENCH);
  const card = benchScan.result.cards[0];
  if (!card) throw new Error("The bench room has no card");
  return { ...benchScan, tracker: benchScan.tracker.clone(), card };
}

describe("a card with two stand spots", () => {
  test("the place under an L-shaped bench is one card with two stand spots, one per bench", () => {
    const { result, card } = benchRoom();

    expect(result.cards).toHaveLength(1);
    expect(card.stands).toHaveLength(2);
    for (const stand of card.stands) expect(stand.sees).toBeLessThan(ENOUGH_SHARE);
    expect(card.standSees).toBeGreaterThanOrEqual(ENOUGH_SHARE);
  });

  test("the camera guides to the first spot until it has given what it can, then to the second; one tick", () => {
    const { room, tracker, card } = benchRoom();
    const [first, second] = card.stands as [StandSpot, StandSpot];
    const item = (): unknown => tracker.items().find((entry) => entry.id === card.id);

    expect(item()).toMatchObject({ spot: 0, status: "open" });
    const atFirst = filmFrom(tracker, card, {
      states: room.states,
      eye: first.eye,
      maxPhotos: DONE_STAND_PHOTOS,
      spot: 0,
    });
    // The first spot has shown what it sees; the place is not seen enough yet: on to the second.
    expect(atFirst.photos).toBeLessThan(DONE_STAND_PHOTOS);
    expect(atFirst.state).toMatchObject({ spot: 1, status: "open" });
    const atSecond = filmFrom(tracker, card, {
      states: room.states,
      eye: second.eye,
      maxPhotos: DONE_STAND_PHOTOS,
      spot: 1,
    });
    expect(atSecond.state).toMatchObject({ status: "done", doneBy: "cleared" });
    expect(tracker.items()).toHaveLength(1);
  });

  test("a virtual photographer following the phone visits both spots and ticks the card off", () => {
    const { room, tracker, card } = benchRoom();

    const followed = followCard(tracker, card, room.states);

    expect(followed.spots).toEqual([0, 1]);
    expect(followed.state).toMatchObject({ status: "done", doneBy: "cleared" });
  });

  test("photos from one spot alone never tick off a two-spot card", () => {
    for (const spot of [0, 1]) {
      const { room, tracker, card } = benchRoom();
      const filmed = filmFrom(tracker, card, {
        states: room.states,
        eye: (card.stands[spot] as StandSpot).eye,
        maxPhotos: 2 * DONE_STAND_PHOTOS,
        spot: null,
      });

      expect(filmed.state).toMatchObject({ status: "open", spot: 1 - spot });
      expect(filmed.state.cleared).toBeLessThan(ENOUGH_SHARE);
    }
  });

  test("a place that stays hidden is done after eight photos from each spot", () => {
    const { tracker, card } = benchRoom();
    // Boxes pushed under both benches: no photo sees the place.
    const blocked = scene([...L_BENCH, [1.0, 0, 2.4, 2.4, 0.55, 2.9], [2.4, 0, 1.0, 2.9, 0.55, 2.4]]);

    const followed = followCard(tracker, card, blocked.states);

    expect(followed.spots).toEqual([0, 1]);
    expect(followed.photos).toBe(2 * DONE_STAND_PHOTOS);
    expect(followed.state).toMatchObject({ status: "done", doneBy: "stand_photos" });
  });
});
