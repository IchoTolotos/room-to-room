import { describe, expect, test } from "vitest";

import {
  APP_CAPTURE,
  BROWSER_CAPTURE,
  CAPTURE_POLICY,
  decideKeyframe,
  isStillSharp,
  MOTION_GATE,
  motionHold,
} from "./capture-policy";
import type { FrameMetrics, KeyframeDecisionInput, MotionSample } from "./types";

const SIZE = 768;

function thumbnail(level: number): Uint8Array {
  return new Uint8Array(SIZE).fill(level);
}

function metrics(overrides: Partial<FrameMetrics> = {}): FrameMetrics {
  return {
    sharpness: 200,
    brightness: 120,
    clippedHighlights: 0,
    clippedShadows: 0,
    thumbnail: thumbnail(120),
    ...overrides,
  };
}

function motion(rotationRateDegPerSec: number | null): MotionSample {
  return {
    rotationRateDegPerSec,
    speedMPerSec: null,
    accelerationMagnitude: null,
    yawDeg: null,
    elevationDeg: null,
    stepCount: null,
    position: null,
    timestamp: 0,
  };
}

/** An AR pose: the camera at `position` looking along `yawDeg` (level). */
function pose(position: [number, number, number], yawDeg = 0): MotionSample {
  return { ...motion(5), position, yawDeg, elevationDeg: 0 };
}

function input(overrides: Partial<KeyframeDecisionInput> = {}): KeyframeDecisionInput {
  return {
    metrics: metrics(),
    previousKeyframeThumbnail: thumbnail(120),
    msSinceLastKeyframe: 100,
    motion: null,
    previousKeyframeMotion: null,
    scanFramesLeft: 100,
    profile: BROWSER_CAPTURE,
    ...overrides,
  };
}

// A thumbnail whose mean difference from level 120 is `fraction` of the full range.
function changedBy(fraction: number): Uint8Array {
  return thumbnail(120 + Math.round(fraction * 255));
}

describe("decideKeyframe quality gates", () => {
  test("scan_full stops capture once the scan has no photo left, even for a perfect frame", () => {
    expect(decideKeyframe(input({ scanFramesLeft: 0, previousKeyframeThumbnail: null }))).toEqual({
      capture: false,
      coaching: "scan_full",
      heldBy: null,
    });
    expect(decideKeyframe(input({ scanFramesLeft: 1, previousKeyframeThumbnail: null }))).toEqual({
      capture: true,
      coaching: "good",
      heldBy: null,
    });
  });

  test("too_dark for low mean brightness and for crushed shadows", () => {
    expect(decideKeyframe(input({ metrics: metrics({ brightness: 10 }) })).coaching).toBe("too_dark");
    expect(decideKeyframe(input({ metrics: metrics({ clippedShadows: 0.6 }) })).coaching).toBe("too_dark");
  });

  test("too_bright for high mean brightness and for blown highlights", () => {
    expect(decideKeyframe(input({ metrics: metrics({ brightness: 240 }) })).coaching).toBe("too_bright");
    expect(decideKeyframe(input({ metrics: metrics({ clippedHighlights: 0.5 }) })).coaching).toBe(
      "too_bright",
    );
  });

  test("moving_too_fast above the rotation threshold", () => {
    const decision = decideKeyframe(input({ motion: motion(CAPTURE_POLICY.maxRotationRateDegPerSec + 1) }));
    expect(decision).toEqual({ capture: false, coaching: "moving_too_fast", heldBy: null });
  });

  test("a rotation exactly at the threshold is allowed", () => {
    const decision = decideKeyframe(
      input({
        motion: motion(CAPTURE_POLICY.maxRotationRateDegPerSec),
        previousKeyframeThumbnail: null,
        msSinceLastKeyframe: null,
      }),
    );
    expect(decision.capture).toBe(true);
  });

  test("the app (floor coverage) takes a camera looking at the floor", () => {
    const tilted = { ...motion(5), elevationDeg: -80 };
    expect(
      decideKeyframe(
        input({
          motion: tilted,
          profile: APP_CAPTURE,
          previousKeyframeThumbnail: null,
          msSinceLastKeyframe: null,
        }),
      ),
    ).toEqual({
      capture: true,
      coaching: "good",
      heldBy: null,
    });
  });

  test("the app takes a smaller change sooner than the browser", () => {
    const change = {
      metrics: metrics({ thumbnail: changedBy(APP_CAPTURE.minSceneChange * 1.5) }),
      msSinceLastKeyframe: APP_CAPTURE.minIntervalMs,
    };
    expect(decideKeyframe(input({ ...change, profile: APP_CAPTURE })).capture).toBe(true);
    expect(decideKeyframe(input(change)).capture).toBe(false);
  });

  test("tilted_down when the camera looks at the floor, and a level camera captures", () => {
    const tilted = { ...motion(5), elevationDeg: CAPTURE_POLICY.minElevationDeg - 1 };
    expect(decideKeyframe(input({ motion: tilted }))).toEqual({
      capture: false,
      coaching: "tilted_down",
      heldBy: null,
    });
    const level = { ...motion(5), elevationDeg: CAPTURE_POLICY.minElevationDeg };
    expect(
      decideKeyframe(input({ motion: level, previousKeyframeThumbnail: null, msSinceLastKeyframe: null }))
        .capture,
    ).toBe(true);
  });

  test("a still is kept from the calibrated detail sharpness up", () => {
    expect(isStillSharp(CAPTURE_POLICY.minDetailSharpness - 1)).toBe(false);
    expect(isStillSharp(CAPTURE_POLICY.minDetailSharpness)).toBe(true);
  });

  test("too_blurry below the sharpness threshold", () => {
    const decision = decideKeyframe(
      input({ metrics: metrics({ sharpness: CAPTURE_POLICY.minSharpness - 1 }) }),
    );
    expect(decision).toEqual({ capture: false, coaching: "too_blurry", heldBy: null });
  });

  test("the app judges sharpness on the still: a plain wall that reads as flat in the preview is taken", () => {
    const plainWall = metrics({ sharpness: 2 });
    expect(
      decideKeyframe(
        input({
          metrics: plainWall,
          profile: APP_CAPTURE,
          previousKeyframeThumbnail: null,
          msSinceLastKeyframe: null,
        }),
      ),
    ).toEqual({
      capture: true,
      coaching: "good",
      heldBy: null,
    });
  });

  test("fast rotation is reported before blur", () => {
    const decision = decideKeyframe(input({ metrics: metrics({ sharpness: 1 }), motion: motion(300) }));
    expect(decision.coaching).toBe("moving_too_fast");
  });

  test("missing motion data never blocks capture", () => {
    expect(
      decideKeyframe(input({ motion: null, previousKeyframeThumbnail: null, msSinceLastKeyframe: null }))
        .capture,
    ).toBe(true);
    expect(
      decideKeyframe(
        input({ motion: motion(null), previousKeyframeThumbnail: null, msSinceLastKeyframe: null }),
      ).capture,
    ).toBe(true);
  });
});

describe("decideKeyframe capture timing", () => {
  test("the first keyframe of a room captures once quality passes", () => {
    expect(decideKeyframe(input({ previousKeyframeThumbnail: null, msSinceLastKeyframe: null }))).toEqual({
      capture: true,
      coaching: "good",
      heldBy: null,
    });
  });

  test("captures when the scene changed enough after the min interval", () => {
    const decision = decideKeyframe(
      input({
        metrics: metrics({ thumbnail: changedBy(BROWSER_CAPTURE.minSceneChange * 2) }),
        msSinceLastKeyframe: BROWSER_CAPTURE.minIntervalMs,
      }),
    );
    expect(decision).toEqual({ capture: true, coaching: "good", heldBy: null });
  });

  test("does not capture a changed scene before the min interval", () => {
    const decision = decideKeyframe(
      input({
        metrics: metrics({ thumbnail: changedBy(0.3) }),
        msSinceLastKeyframe: BROWSER_CAPTURE.minIntervalMs - 1,
      }),
    );
    expect(decision).toEqual({ capture: false, coaching: "good", heldBy: null });
  });

  test("does not capture a barely changed scene before the max interval", () => {
    const decision = decideKeyframe(
      input({
        metrics: metrics({ thumbnail: changedBy(BROWSER_CAPTURE.minSlowSceneChange * 2) }),
        msSinceLastKeyframe: BROWSER_CAPTURE.maxIntervalMs - 1,
      }),
    );
    expect(decision).toEqual({ capture: false, coaching: "good", heldBy: null });
  });

  test("captures a slightly changed scene once the max interval passed", () => {
    const decision = decideKeyframe(
      input({
        metrics: metrics({ thumbnail: changedBy(BROWSER_CAPTURE.minSlowSceneChange * 2) }),
        msSinceLastKeyframe: BROWSER_CAPTURE.maxIntervalMs,
      }),
    );
    expect(decision).toEqual({ capture: true, coaching: "good", heldBy: null });
  });

  test("does not capture an unchanged scene at the max interval", () => {
    const decision = decideKeyframe(input({ msSinceLastKeyframe: BROWSER_CAPTURE.maxIntervalMs }));
    expect(decision).toEqual({ capture: false, coaching: "good", heldBy: null });
  });

  test("keep_moving when the view stayed the same for a while", () => {
    const decision = decideKeyframe(input({ msSinceLastKeyframe: CAPTURE_POLICY.keepMovingAfterMs }));
    expect(decision).toEqual({ capture: false, coaching: "keep_moving", heldBy: null });
  });

  test("a good unchanged view stays quiet before the keep-moving delay", () => {
    const decision = decideKeyframe(input({ msSinceLastKeyframe: CAPTURE_POLICY.keepMovingAfterMs - 1 }));
    expect(decision).toEqual({ capture: false, coaching: "good", heldBy: null });
  });
});

describe("decideKeyframe: a new view from the AR pose (the app)", () => {
  const unchanged = { msSinceLastKeyframe: APP_CAPTURE.minIntervalMs, profile: APP_CAPTURE };
  const poseChange = APP_CAPTURE.poseChange as { moveM: number; turnDeg: number };

  test("a step aside along a plain wall is a new view though the picture did not change", () => {
    const decision = decideKeyframe(
      input({
        ...unchanged,
        previousKeyframeMotion: pose([0, 1.4, 0]),
        motion: pose([poseChange.moveM + 0.01, 1.4, 0]),
      }),
    );
    expect(decision).toEqual({ capture: true, coaching: "good", heldBy: null });
  });

  test("raising the phone counts like a step", () => {
    const decision = decideKeyframe(
      input({
        ...unchanged,
        previousKeyframeMotion: pose([0, 1.4, 0]),
        motion: pose([0, 1.4 + poseChange.moveM + 0.01, 0]),
      }),
    );
    expect(decision.capture).toBe(true);
  });

  test("turning on the spot is a new view once it turned far enough", () => {
    const kept = pose([0, 1.4, 0], 10);
    expect(
      decideKeyframe(
        input({
          ...unchanged,
          previousKeyframeMotion: kept,
          motion: pose([0, 1.4, 0], 10 + poseChange.turnDeg + 1),
        }),
      ).capture,
    ).toBe(true);
    expect(
      decideKeyframe(
        input({
          ...unchanged,
          previousKeyframeMotion: kept,
          motion: pose([0, 1.4, 0], 10 + poseChange.turnDeg - 1),
        }),
      ).capture,
    ).toBe(false);
  });

  test("a sway smaller than the step, standing still, takes nothing", () => {
    const decision = decideKeyframe(
      input({
        ...unchanged,
        previousKeyframeMotion: pose([0, 1.4, 0]),
        motion: pose([poseChange.moveM / 2, 1.4, 0]),
      }),
    );
    expect(decision.capture).toBe(false);
  });

  test("never before the min interval", () => {
    const decision = decideKeyframe(
      input({
        ...unchanged,
        msSinceLastKeyframe: APP_CAPTURE.minIntervalMs - 1,
        previousKeyframeMotion: pose([0, 1.4, 0]),
        motion: pose([1, 1.4, 0]),
      }),
    );
    expect(decision.capture).toBe(false);
  });

  test("the browser, without a position, keeps judging by the picture alone", () => {
    const decision = decideKeyframe(
      input({
        msSinceLastKeyframe: BROWSER_CAPTURE.minIntervalMs,
        previousKeyframeMotion: pose([0, 1.4, 0]),
        motion: pose([1, 1.4, 0], 90),
      }),
    );
    expect(decision.capture).toBe(false);
  });
});

describe("the app's motion gate", () => {
  const wanted = { previousKeyframeThumbnail: null, msSinceLastKeyframe: null, profile: APP_CAPTURE };
  const at = (rotation: number | null, speed: number | null): MotionSample => ({
    ...motion(rotation),
    speedMPerSec: speed,
  });

  test("holds a wanted photo while the phone turns or walks faster than the gate, turning first", () => {
    expect(
      decideKeyframe(input({ ...wanted, motion: at(MOTION_GATE.maxRotationDegPerSec + 0.5, 0.1) })),
    ).toEqual({ capture: false, coaching: "good", heldBy: "rotation" });
    expect(decideKeyframe(input({ ...wanted, motion: at(3, MOTION_GATE.maxSpeedMPerSec + 0.05) }))).toEqual({
      capture: false,
      coaching: "good",
      heldBy: "speed",
    });
    expect(motionHold(MOTION_GATE, at(30, 1))).toBe("rotation");
  });

  test("takes it at the gate's numbers, with unknown motion, and holds nothing in the browser", () => {
    expect(
      decideKeyframe(
        input({ ...wanted, motion: at(MOTION_GATE.maxRotationDegPerSec, MOTION_GATE.maxSpeedMPerSec) }),
      ).capture,
    ).toBe(true);
    expect(decideKeyframe(input({ ...wanted, motion: at(null, null) })).capture).toBe(true);
    expect(motionHold(BROWSER_CAPTURE.motion, at(30, 1))).toBeNull();
  });

  test("replaces the browser's 40°/s warning: a fast turn holds the photo without a warning", () => {
    expect(
      decideKeyframe(input({ ...wanted, motion: at(CAPTURE_POLICY.maxRotationRateDegPerSec + 10, 0) })),
    ).toEqual({ capture: false, coaching: "good", heldBy: "rotation" });
  });

  test("never holds a view that is not wanted", () => {
    const recent = input({ profile: APP_CAPTURE, msSinceLastKeyframe: 10, motion: at(50, 1) });
    expect(decideKeyframe(recent).heldBy).toBeNull();
  });
});
