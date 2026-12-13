import { describe, expect, test } from "vitest";

import {
  advanceDoorway,
  blockDoorway,
  circularMeanDeg,
  createDoorwayState,
  DOORWAY_BLOCKED_OFFER_MS,
  doorwayActive,
  doorwayBlockedOffered,
  doorwayGuidanceKind,
  doorwayLookBackDeg,
  type DoorwayState,
  doorwayStepOf,
  doorwayStepProgress,
  recordDoorwayPhoto,
} from "./doorway-guidance";

type Vec3 = [number, number, number];

type Walk = {
  photo: (yawDeg: number | null, position?: Vec3) => Walk;
  pose: (position: Vec3, yawDeg?: number | null) => Walk;
  readonly state: DoorwayState;
  readonly at: number;
  completed: Array<{ step: number; photos: number }>;
};

/** A run of the steps: photos and poses fed in order, 500 ms apart, with the steps completed. */
function walk(start: DoorwayState = createDoorwayState(0)): Walk {
  let state = start;
  let at = 0;
  const completed: Array<{ step: number; photos: number }> = [];
  const take = (result: ReturnType<typeof recordDoorwayPhoto>): void => {
    state = result.state;
    if (result.completed) completed.push({ step: result.completed.step, photos: result.completed.photos });
  };
  const run: Walk = {
    photo(yawDeg, position = [0, 1.4, 0]) {
      at += 500;
      take(recordDoorwayPhoto(state, { yawDeg, position, at }));
      return run;
    },
    pose(position, yawDeg = 0) {
      at += 500;
      take(advanceDoorway(state, { yawDeg, position }, at));
      return run;
    },
    get state() {
      return state;
    },
    get at() {
      return at;
    },
    completed,
  };
  return run;
}

/** Steps 1 and 2 done: four photos through the door at `heading`, then the walk 1.3 m along -z. */
function throughTheDoor(heading: number): Walk {
  return walk()
    .photo(heading)
    .photo(heading + 5)
    .photo(heading - 5)
    .photo(heading)
    .pose([0, 1.4, 0])
    .pose([0, 1.4, -0.6])
    .pose([0, 1.4, -1.3]);
}

describe("step 1: aim through the open door", () => {
  test("ends after four kept photos facing one way, and sets the heading through the door", () => {
    const run = walk().photo(90).photo(95).photo(85);
    expect(doorwayStepOf(run.state)).toBe(1);
    expect(doorwayStepProgress(run.state)).toBe(0.75);

    run.photo(92);

    expect(doorwayStepOf(run.state)).toBe(2);
    expect(run.completed).toEqual([{ step: 1, photos: 4 }]);
  });

  test("waits while the photographer still looks around for the door: only the last steady photos count", () => {
    const run = walk().photo(0).photo(60).photo(120).photo(180);
    expect(doorwayStepOf(run.state)).toBe(1);
    expect(doorwayStepProgress(run.state)).toBe(0.25);

    run.photo(182).photo(178).photo(181);

    expect(doorwayStepOf(run.state)).toBe(2);
    expect(run.completed).toEqual([{ step: 1, photos: 7 }]);
  });

  test("agrees on a heading across north (355° and 5° are one way)", () => {
    expect(circularMeanDeg([355, 5])).toBeCloseTo(0, 6);
    const run = walk().photo(350).photo(5).photo(358).photo(10);
    expect(doorwayStepOf(run.state)).toBe(2);
  });

  test("never ends on time alone or on a photo without a heading", () => {
    const run = walk().photo(null).photo(null).photo(null).photo(null).photo(null);
    run.pose([0, 1.4, -3]);
    expect(doorwayStepOf(run.state)).toBe(1);
  });
});

describe("step 2: walk through the door", () => {
  test("ends once the camera moved 1.2 m on the floor from where the step began", () => {
    const run = walk().photo(180).photo(180).photo(180).photo(180, [2, 1.4, 2]);
    expect(doorwayStepOf(run.state)).toBe(2);

    run.pose([2, 1.4, 1.5]);
    expect(doorwayStepOf(run.state)).toBe(2);
    expect(doorwayStepProgress(run.state)).toBeCloseTo(0.5 / 1.2, 6);

    run.pose([2, 1.4, 0.75]);

    expect(doorwayStepOf(run.state)).toBe(3);
    expect(run.completed.map((step) => step.step)).toEqual([1, 2]);
  });

  test("does not count raising or lowering the phone, only the walk on the floor", () => {
    const run = walk().photo(0).photo(0).photo(0).photo(0, [0, 1.4, 0]).pose([0, 0.2, 0.3]);
    expect(doorwayStepOf(run.state)).toBe(2);
  });

  test("photos taken on the way count for the step and can end it", () => {
    const run = walk()
      .photo(0)
      .photo(0)
      .photo(0)
      .photo(0, [0, 1.4, 0])
      .photo(0, [0, 1.4, -0.5])
      .photo(0, [0, 1.4, -1.25]);
    expect(doorwayStepOf(run.state)).toBe(3);
    expect(run.completed).toEqual([
      { step: 1, photos: 4 },
      { step: 2, photos: 2 },
    ]);
  });

  test("waits without a position (tracking lost)", () => {
    const state = walk().photo(0).photo(0).photo(0).photo(0).state;
    expect(advanceDoorway(state, { yawDeg: 0, position: null }, 10_000).state).toBe(state);
  });
});

describe("step 3: turn and look back", () => {
  test("ends after three photos turned at least 120° from the heading through the door", () => {
    const run = throughTheDoor(90);
    expect(doorwayStepOf(run.state)).toBe(3);
    expect(doorwayLookBackDeg(run.state)).toBe(270);

    // Turning: these photos are not looking back yet.
    run.photo(110).photo(160).photo(200);
    expect(doorwayStepOf(run.state)).toBe(3);
    expect(doorwayStepProgress(run.state)).toBe(0);

    run.photo(215).photo(260);
    expect(doorwayStepOf(run.state)).toBe(3);
    run.photo(280);

    expect(doorwayActive(run.state)).toBe(false);
    expect(run.state.phase).toBe("finished");
    expect(run.completed.map((step) => step.step)).toEqual([1, 2, 3]);
    expect(run.completed.at(-1)).toEqual({ step: 3, photos: 6 });
  });

  test("a turn either way counts", () => {
    const run = throughTheDoor(0).photo(-130).photo(-150).photo(-125);
    expect(run.state.phase).toBe("finished");
  });

  test("the camera's pose alone does not end it: the look back needs photos", () => {
    const run = throughTheDoor(0).pose([0, 1.4, -1.3], 180).pose([0, 1.4, -1.3], 180);
    expect(doorwayStepOf(run.state)).toBe(3);
  });
});

describe("the steps as a whole", () => {
  test("say which step the line shows and tag photos until they are over", () => {
    const run = walk();
    expect(doorwayGuidanceKind(run.state)).toBe("doorway_approach");
    run.photo(0).photo(0).photo(0).photo(0);
    expect(doorwayGuidanceKind(run.state)).toBe("doorway_walk_through");
    run.pose([0, 1.4, 0]).pose([0, 1.4, -1.2]);
    expect(doorwayGuidanceKind(run.state)).toBe("doorway_look_back");
    run.photo(180).photo(180).photo(180);
    expect(doorwayGuidanceKind(run.state)).toBeNull();
    expect(doorwayStepOf(run.state)).toBeNull();
    expect(recordDoorwayPhoto(run.state, { yawDeg: 0, position: [0, 0, 0], at: 99_999 }).state).toBe(
      run.state,
    );
  });

  test("a door that does not open is offered only after the step ran a while, and ends the steps in place", () => {
    const run = walk().photo(0).photo(0).photo(0).photo(0);
    const stepStart = run.state.stepStartedAt;
    expect(doorwayBlockedOffered(run.state, stepStart + DOORWAY_BLOCKED_OFFER_MS - 1)).toBe(false);
    expect(doorwayBlockedOffered(run.state, stepStart + DOORWAY_BLOCKED_OFFER_MS)).toBe(true);

    const blocked = blockDoorway(run.state, stepStart + DOORWAY_BLOCKED_OFFER_MS);

    expect(blocked.phase).toBe("blocked");
    expect(blocked.photos).toBe(4);
    expect(doorwayStepOf(blocked)).toBeNull();
    expect(doorwayBlockedOffered(blocked, Number.POSITIVE_INFINITY)).toBe(false);
  });
});
