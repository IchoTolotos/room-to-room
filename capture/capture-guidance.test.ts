import { describe, expect, test } from "vitest";

import {
  canSayGuidance,
  type CaptureGuidance,
  type CaptureGuidanceKind,
  createGuidanceGate,
  GUIDANCE_COOLDOWN_MS,
  GUIDANCE_MIN_SHOW_MS,
  GUIDANCE_REPEAT_MS,
  type GuidanceGate,
  guidanceMayShow,
  type LiveDirection,
  nearestOpenSector,
  nextGuidance,
  STEP_ASK_MIN_PHOTOS,
  stepGuidanceGate,
  turnDeg,
} from "./capture-guidance";
import { type Coverage, type CoverageView, createCoverage, LEVEL_SECTORS, recordView } from "./coverage";
import { MIN_FRAMES_PER_ROOM } from "./limits";

function view(yawDeg: number, at: number, elevationDeg = 0, brightness = 120): CoverageView {
  return { yawDeg, elevationDeg, at, brightness };
}

const record = (views: CoverageView[], start: Coverage = createCoverage()): Coverage =>
  views.reduce(recordView, start);
const level = (yawDeg: number): LiveDirection => ({ yawDeg, elevationDeg: 0 });
const always = (): boolean => true;

/** Every sector photographed in two passes; `skip` sectors left out entirely. */
function doneRing(skip: number[] = []): Coverage {
  const turn = (start: number): CoverageView[] =>
    Array.from({ length: LEVEL_SECTORS }, (_, k) => k)
      .filter((k) => !skip.includes(k))
      .map((k) => view(k * 30 + 15, start + k * 600));
  return record([...turn(0), ...turn(20_000)]);
}

function guide(coverage: Coverage, live: LiveDirection | null, roomPhotos = 40): CaptureGuidance | null {
  return nextGuidance({ coverage, live, roomPhotos, canSay: always });
}

describe("nextGuidance", () => {
  test("asks to step aside once a direction has a few photos from its first pass", () => {
    const few = record(Array.from({ length: STEP_ASK_MIN_PHOTOS - 1 }, (_, k) => view(15 + k, k * 400)));
    expect(guide(few, level(15))).toBeNull();
    const enough = record(Array.from({ length: STEP_ASK_MIN_PHOTOS }, (_, k) => view(15 + k, k * 400)));
    expect(guide(enough, level(15))).toEqual({ kind: "step_aside", sector: 0 });
  });

  test("turns towards the nearest direction still missing, on the side it lies", () => {
    const tilts = [view(30, 60_000, 40), view(90, 60_500, 40), view(30, 61_000, -35), view(90, 61_500, -35)];
    const ring = record(tilts, doneRing([3, 4]));
    expect(guide(ring, level(45))).toEqual({ kind: "turn_right", sector: 3 });
    const left = record(tilts, doneRing([9]));
    expect(guide(left, level(320))).toEqual({ kind: "turn_left", sector: 9 });
  });

  test("says nothing while a new direction is photographed for the first time", () => {
    expect(guide(doneRing([3]), level(100))).toBeNull();
  });

  test("asks for up and down once half the eye-level directions are done", () => {
    const half = doneRing([6, 7, 8, 9, 10, 11]);
    expect(guide(half, level(15))).toEqual({ kind: "look_up", sector: null });
    const withUp = record([view(30, 60_000, 40), view(90, 60_500, 40)], half);
    expect(guide(withUp, level(15))).toEqual({ kind: "look_down", sector: null });
    const thin = doneRing([4, 5, 6, 7, 8, 9, 10, 11]);
    expect(guide(thin, level(15))?.kind).toBe("turn_left");
  });

  test("ends with the room complete once the ring is full and the room has its photos", () => {
    const full = record(
      [view(30, 60_000, 40), view(90, 60_500, 40), view(30, 61_000, -35), view(90, 61_500, -35)],
      doneRing(),
    );
    expect(guide(full, level(15), MIN_FRAMES_PER_ROOM)).toEqual({ kind: "room_complete", sector: null });
    expect(guide(full, level(15), MIN_FRAMES_PER_ROOM - 1)).toBeNull();
  });

  test("says nothing directional without motion data or while tilted", () => {
    const enough = record(Array.from({ length: STEP_ASK_MIN_PHOTOS }, (_, k) => view(15 + k, k * 400)));
    expect(guide(enough, null)).toBeNull();
    expect(guide(enough, { yawDeg: 15, elevationDeg: 45 })).toBeNull();
  });

  test("the walk-in and dim-room tips come first, and only while they may be said", () => {
    const oneWay = record(Array.from({ length: 15 }, (_, k) => view(100 + k, k * 500, 0, 50)));
    expect(guide(oneWay, level(100))?.kind).toBe("walk_in");
    const noWalkIn = (kind: CaptureGuidanceKind): boolean => kind !== "walk_in";
    expect(nextGuidance({ coverage: oneWay, live: level(100), roomPhotos: 15, canSay: noWalkIn })?.kind).toBe(
      "dim_room",
    );
  });
});

describe("turnDeg and nearestOpenSector", () => {
  test("turns the short way round, across north", () => {
    expect(turnDeg(350, 10)).toBe(20);
    expect(turnDeg(10, 350)).toBe(-20);
    expect(
      nearestOpenSector(
        Array.from({ length: 12 }, (_, k) => (k === 11 ? "empty" : "done")),
        10,
      ),
    ).toBe(11);
    expect(
      nearestOpenSector(
        Array.from({ length: 12 }, () => "done"),
        10,
      ),
    ).toBeNull();
  });
});

describe("the guidance gate", () => {
  const stepAside: CaptureGuidance = { kind: "step_aside", sector: 0 };
  const lookUp: CaptureGuidance = { kind: "look_up", sector: null };

  function run(steps: [CaptureGuidance | null, number][]): {
    gate: GuidanceGate;
    shown: (CaptureGuidanceKind | null)[];
  } {
    let gate = createGuidanceGate();
    const shown: (CaptureGuidanceKind | null)[] = [];
    for (const [desired, now] of steps) {
      const step = stepGuidanceGate(gate, desired, now);
      gate = step.gate;
      shown.push(step.shownNow?.kind ?? null);
    }
    return { gate, shown };
  }

  test("shows the first instruction at once and keeps it at least the minimum time", () => {
    const { gate, shown } = run([
      [stepAside, 0],
      [null, GUIDANCE_MIN_SHOW_MS - 1],
    ]);
    expect(shown).toEqual(["step_aside", null]);
    expect(gate.shown).toEqual(stepAside);
  });

  test("leaves quiet time before the next instruction", () => {
    const clearedAt = GUIDANCE_MIN_SHOW_MS;
    const { gate, shown } = run([
      [stepAside, 0],
      [null, clearedAt],
      [lookUp, clearedAt + GUIDANCE_COOLDOWN_MS - 1],
      [lookUp, clearedAt + GUIDANCE_COOLDOWN_MS],
    ]);
    expect(shown).toEqual(["step_aside", null, null, "look_up"]);
    expect(gate.shown).toEqual(lookUp);
  });

  test("a turn changing side or target updates in place", () => {
    const { gate, shown } = run([
      [{ kind: "turn_left", sector: 3 }, 0],
      [{ kind: "turn_right", sector: 4 }, 100],
    ]);
    expect(shown).toEqual(["turn_left", null]);
    expect(gate.shown).toEqual({ kind: "turn_right", sector: 4 });
  });

  test("a tip comes back only after the repeat wait; the dim-room tip never", () => {
    const { gate } = run([
      [lookUp, 0],
      [{ kind: "dim_room", sector: null }, GUIDANCE_MIN_SHOW_MS],
    ]);
    expect(canSayGuidance(gate, "look_up", GUIDANCE_REPEAT_MS - 1)).toBe(false);
    expect(canSayGuidance(gate, "look_up", GUIDANCE_REPEAT_MS)).toBe(true);
    expect(canSayGuidance(gate, "turn_left", 1)).toBe(true);
    const dim = run([[{ kind: "dim_room", sector: null }, 0]]).gate;
    expect(canSayGuidance(dim, "dim_room", 10 * GUIDANCE_REPEAT_MS)).toBe(false);
  });

  test("only the all-clear and the keep-moving nudge give way to an instruction", () => {
    expect(guidanceMayShow("good")).toBe(true);
    expect(guidanceMayShow("keep_moving")).toBe(true);
    expect(guidanceMayShow("too_dark")).toBe(false);
    expect(guidanceMayShow("scan_full")).toBe(false);
  });
});
