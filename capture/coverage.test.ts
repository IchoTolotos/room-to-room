import { describe, expect, test } from "vitest";

import {
  type Coverage,
  type CoverageView,
  createCoverage,
  DIM_ROOM_MIN_PHOTOS,
  DONE_MIN_SPAN_MS,
  headingSpreadDeg,
  isDimRoom,
  LEVEL_SECTORS,
  levelSectorStates,
  markStepAsked,
  needsWalkInTip,
  PASS_GAP_MS,
  recordView,
  ringComplete,
  ringSummary,
  STEP_SETTLE_MS,
  WALK_IN_TIP_MIN_PHOTOS,
} from "./coverage";

function view(
  yawDeg: number | null,
  at: number,
  elevationDeg: number | null = 0,
  brightness = 120,
): CoverageView {
  return { yawDeg, elevationDeg, at, brightness };
}

const record = (views: CoverageView[], start: Coverage = createCoverage()): Coverage =>
  views.reduce(recordView, start);

/** One photo per eye-level sector, 600 ms apart, starting at `start`. */
function levelTurn(start: number): CoverageView[] {
  return Array.from({ length: LEVEL_SECTORS }, (_, k) => view(k * 30 + 15, start + k * 600));
}

function tiltedTurn(elevationDeg: number, start: number): CoverageView[] {
  return Array.from({ length: 6 }, (_, k) => view(k * 60 + 30, start + k * 600, elevationDeg));
}

describe("the direction ring", () => {
  test("one turn photographs every direction once and finishes none", () => {
    const states = levelSectorStates(record(levelTurn(0)));
    expect(states.every((state) => state === "started")).toBe(true);
  });

  test("coming back to every direction after a while finishes the ring", () => {
    const coverage = record([...levelTurn(0), ...levelTurn(20_000)]);
    expect(ringSummary(coverage)).toMatchObject({ sectors: 12, seen: 12, done: 12 });
  });

  test("a direction photographed again right away is still one pass", () => {
    const coverage = record([view(15, 0), view(45, 600), view(15, 1_200)]);
    expect(levelSectorStates(coverage)[0]).toBe("started");
    const later = record([view(15, 0), view(45, 600), view(15, 600 + PASS_GAP_MS)]);
    expect(levelSectorStates(later)[0]).toBe("done");
  });

  test("after the step-aside request, photos of the same direction start its second pass", () => {
    let coverage = record([view(15, 0), view(16, 500), view(17, 1_000)]);
    coverage = markStepAsked(coverage, 0, 1_200);
    coverage = recordView(coverage, view(18, 1_200 + STEP_SETTLE_MS - 1));
    expect(levelSectorStates(coverage)[0]).toBe("started");
    coverage = recordView(coverage, view(18, 1_200 + STEP_SETTLE_MS));
    expect(levelSectorStates(coverage)[0]).toBe("done");
  });

  test("a long stretch of photos of one direction finishes it without leaving it", () => {
    const steady = record([0, 1_000, 2_000, DONE_MIN_SPAN_MS].map((at) => view(15, at)));
    expect(levelSectorStates(steady)[0]).toBe("done");
    const short = record([0, 500, 1_000, 1_500].map((at) => view(15, at)));
    expect(levelSectorStates(short)[0]).toBe("started");
  });

  test("tilted photos count up and down, not eye level; the floor counts nowhere", () => {
    const coverage = record([view(0, 0, 40), view(70, 600, 40), view(0, 1_200, -35), view(0, 1_800, -70)]);
    expect(ringSummary(coverage)).toEqual({ sectors: 12, seen: 0, done: 0, upDone: true, downDone: false });
  });

  test("the ring is complete with every direction done and up and down", () => {
    const level = record([...levelTurn(0), ...levelTurn(20_000)]);
    expect(ringComplete(ringSummary(level))).toBe(false);
    const all = record([...tiltedTurn(40, 40_000), ...tiltedTurn(-35, 50_000)], level);
    expect(ringComplete(ringSummary(all))).toBe(true);
  });

  test("wraps headings around north", () => {
    const coverage = record([view(-10, 0), view(350, 600)]);
    expect(levelSectorStates(coverage)[11]).toBe("started");
  });

  test("a photo without a direction only counts as a photo", () => {
    const coverage = recordView(createCoverage(), view(null, 0, null));
    expect(coverage.photos).toBe(1);
    expect(ringSummary(coverage).seen).toBe(0);
  });
});

describe("the walk-in tip", () => {
  test("is due only after many photos that all look one way", () => {
    const oneWay = record(
      Array.from({ length: WALK_IN_TIP_MIN_PHOTOS }, (_, k) => view(100 + k * 2, k * 500)),
    );
    expect(needsWalkInTip(oneWay)).toBe(true);
    const few = record(Array.from({ length: WALK_IN_TIP_MIN_PHOTOS - 1 }, (_, k) => view(100 + k, k * 500)));
    const swept = record(Array.from({ length: 20 }, (_, k) => view((k * 18) % 360, k * 500)));
    const noDirection = record(Array.from({ length: 20 }, (_, k) => view(null, k * 500, null)));
    for (const coverage of [few, swept, noDirection]) expect(needsWalkInTip(coverage)).toBe(false);
  });

  test("measures the heading spread across north", () => {
    expect(headingSpreadDeg(record([view(350, 0), view(10, 1), view(20, 2)]))).toBeLessThanOrEqual(40);
  });
});

describe("the dim room", () => {
  test("is dim once its photos average dark", () => {
    const dim = Array.from({ length: DIM_ROOM_MIN_PHOTOS }, (_, k) => view(k * 40, k * 500, 0, 55));
    expect(isDimRoom(record(dim))).toBe(true);
    expect(isDimRoom(record(dim.map((entry) => ({ ...entry, brightness: 120 }))))).toBe(false);
    expect(isDimRoom(record(dim.slice(1)))).toBe(false);
  });
});
