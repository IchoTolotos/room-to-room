import { thumbnailDifference } from "./frame-quality";
import type {
  CaptureCoaching,
  KeyframeDecision,
  KeyframeDecisionInput,
  MotionHold,
  MotionSample,
} from "./types";

/**
 * Thresholds for the live keyframe decision, shared with the UI and tests. Values are tuned for
 * ~160x120 analysis frames (see frame-quality.ts) and a photographer walking slowly with a phone.
 */
export const CAPTURE_POLICY = {
  /** Mean luma below this, or mostly crushed shadows, leaves too little texture to reconstruct. */
  minBrightness: 40,
  minShadowClipFraction: 0.5,
  /** Mean luma above this, or mostly blown highlights (windows), loses texture and breaks exposure. */
  maxBrightness: 215,
  maxHighlightClipFraction: 0.4,
  /** Laplacian variance below this is blur from defocus or motion; sharp interiors score far above. */
  minSharpness: 25,
  /** Reject fast sweeps even when a low-resolution preview still looks sharp. */
  maxRotationRateDegPerSec: 40,
  /** Skip steep downward angles when floor coverage is disabled. */
  minElevationDeg: -50,
  /** Minimum sharpness of the second-best 256 px tile. */
  minDetailSharpness: 12,
  /** A view that has barely changed for this long prompts the photographer to keep walking. */
  keepMovingAfterMs: 2500,
} as const;

/** How eagerly a capture takes photos, and whether looking down is wanted. */
export type CaptureProfile = {
  /** The floor is part of the coverage (the app's floor dots): photos looking down are taken. */
  floorCoverage: boolean;
  /**
   * How a photo's sharpness is judged. `preview`: the analysis frame's Laplacian (minSharpness), then
   * the camera's native-resolution detail tiles before the still is taken (minDetailSharpness).
   * `still`: by the kept still's own blur score (blur.ts, also used during frame selection); the
   * source refuses a smeared still. A Laplacian reads a plain wall
   * as blurred however sharp it is, which in a small room (a white wall or tiles filling the picture)
   * held back every photo; the blur score judges a picture against its own edges.
   */
  sharpness: "preview" | "still";
  /**
   * A view also counts as new once the camera moved `moveM` metres or turned `turnDeg` degrees since
   * the last kept photo, whatever the picture shows; null where the camera's position is unknown (the
   * browser). Close to a plain wall a step aside barely changes the picture, yet it is exactly the
   * second angle the patch needs (surface-rule.ts).
   */
  poseChange: { moveM: number; turnDeg: number } | null;
  /** Mean thumbnail difference (0..1; 0.04 ≈ 10 luma levels) that counts as a new view. */
  minSceneChange: number;
  /** Faster captures only duplicate the previous view. */
  minIntervalMs: number;
  /** After this long, a slight change is enough so slow, steady sweeps still add frames. */
  maxIntervalMs: number;
  /** The change that still justifies a max-interval capture. */
  minSlowSceneChange: number;
  /**
   * The app's motion gate (MOTION_GATE): a wanted photo waits while the phone turns or moves faster
   * than this; null where the camera's motion is not measured well enough (the browser, which keeps
   * CAPTURE_POLICY.maxRotationRateDegPerSec).
   */
  motion: MotionGate | null;
};

/** How still the phone must be for a photo (see MOTION_GATE). */
export type MotionGate = {
  maxRotationDegPerSec: number;
  maxSpeedMPerSec: number;
  /** A wanted photo held back this long says why ("Langsamer drehen", "Kurz stillhalten"). */
  cueAfterMs: number;
};

/** At 0.35 m/s and 1/125 s, a camera translates 2.8 mm while the shutter is open. */
export const MOTION_GATE: MotionGate = { maxRotationDegPerSec: 12, maxSpeedMPerSec: 0.35, cueAfterMs: 1000 };

/** The browser profile takes only clearly new views to limit matching work. */
export const BROWSER_CAPTURE: CaptureProfile = {
  floorCoverage: false,
  sharpness: "preview",
  poseChange: null,
  minSceneChange: 0.04,
  minIntervalMs: 350,
  maxIntervalMs: 1500,
  minSlowSceneChange: 0.015,
  motion: null,
};

/** With tracked poses, accept small baselines and keep the floor. */
export const APP_CAPTURE: CaptureProfile = {
  floorCoverage: true,
  sharpness: "still",
  // 10 cm makes a stereo pair (surface-rule.ts) for every patch within a metre, and two such steps
  // for one within two; 10° keeps about 85 % of the landscape picture (about 67° wide, 53° high) in
  // the next photo.
  poseChange: { moveM: 0.1, turnDeg: 10 },
  minSceneChange: 0.02,
  minIntervalMs: 250,
  maxIntervalMs: 700,
  minSlowSceneChange: 0.008,
  motion: MOTION_GATE,
};

/** Whether the frame is too dark or too bright, or null. */
function lightCoaching(metrics: KeyframeDecisionInput["metrics"]): CaptureCoaching | null {
  if (
    metrics.brightness < CAPTURE_POLICY.minBrightness ||
    metrics.clippedShadows > CAPTURE_POLICY.minShadowClipFraction
  ) {
    return "too_dark";
  }
  if (
    metrics.brightness > CAPTURE_POLICY.maxBrightness ||
    metrics.clippedHighlights > CAPTURE_POLICY.maxHighlightClipFraction
  ) {
    return "too_bright";
  }
  return null;
}

/** The first reason a frame is unusable, or null. Fast rotation is checked before blur: it is the cause. */
function qualityCoaching(input: KeyframeDecisionInput): CaptureCoaching | null {
  const { metrics, motion } = input;
  const light = lightCoaching(metrics);
  if (light) return light;
  const rotationRate = motion?.rotationRateDegPerSec;
  // The app's own gate (motionHold) is far tighter and holds a photo without a warning.
  if (
    !input.profile.motion &&
    rotationRate != null &&
    rotationRate > CAPTURE_POLICY.maxRotationRateDegPerSec
  ) {
    return "moving_too_fast";
  }
  const elevation = motion?.elevationDeg;
  if (!input.profile.floorCoverage && elevation != null && elevation < CAPTURE_POLICY.minElevationDeg)
    return "tilted_down";
  if (input.profile.sharpness === "still") return null;
  return metrics.sharpness < CAPTURE_POLICY.minSharpness ? "too_blurry" : null;
}

const DEG = Math.PI / 180;

/** The camera's view direction as a unit vector (any frame where elevation is from the horizon). */
function direction(yawDeg: number, elevationDeg: number): [number, number, number] {
  const flat = Math.cos(elevationDeg * DEG);
  return [Math.sin(yawDeg * DEG) * flat, Math.sin(elevationDeg * DEG), Math.cos(yawDeg * DEG) * flat];
}

/** Whether the camera moved or turned enough since the last kept photo for a new view (CaptureProfile.poseChange). */
function poseChanged(profile: CaptureProfile, now: MotionSample | null, kept: MotionSample | null): boolean {
  const change = profile.poseChange;
  if (!change || !now || !kept) return false;
  if (now.position && kept.position) {
    const moved = Math.hypot(
      now.position[0] - kept.position[0],
      now.position[1] - kept.position[1],
      now.position[2] - kept.position[2],
    );
    if (moved >= change.moveM) return true;
  }
  if (now.yawDeg == null || now.elevationDeg == null || kept.yawDeg == null || kept.elevationDeg == null)
    return false;
  const a = direction(now.yawDeg, now.elevationDeg);
  const b = direction(kept.yawDeg, kept.elevationDeg);
  const cos = Math.max(-1, Math.min(1, a[0] * b[0] + a[1] * b[1] + a[2] * b[2]));
  return Math.acos(cos) / DEG >= change.turnDeg;
}

function timingDecision(input: KeyframeDecisionInput): KeyframeDecision {
  const { previousKeyframeThumbnail, msSinceLastKeyframe, profile } = input;
  if (previousKeyframeThumbnail === null || msSinceLastKeyframe === null) {
    return { capture: true, coaching: "good", heldBy: null };
  }

  const change = thumbnailDifference(input.metrics.thumbnail, previousKeyframeThumbnail);
  const newView =
    msSinceLastKeyframe >= profile.minIntervalMs &&
    (change >= profile.minSceneChange || poseChanged(profile, input.motion, input.previousKeyframeMotion));
  const slowSweep = msSinceLastKeyframe >= profile.maxIntervalMs && change >= profile.minSlowSceneChange;
  if (newView || slowSweep) return { capture: true, coaching: "good", heldBy: null };

  const stale =
    msSinceLastKeyframe >= CAPTURE_POLICY.keepMovingAfterMs && change < profile.minSlowSceneChange;
  return { capture: false, coaching: stale ? "keep_moving" : "good", heldBy: null };
}

/**
 * What holds a wanted photo under the profile's motion gate: the turn (checked first, the main cause
 * of smear), the walk, or nothing. Unknown motion (no poses yet) holds nothing; the native check at
 * the still has the last word.
 */
export function motionHold(gate: MotionGate | null, motion: MotionSample | null): MotionHold | null {
  if (!gate || !motion) return null;
  if (motion.rotationRateDegPerSec != null && motion.rotationRateDegPerSec > gate.maxRotationDegPerSec)
    return "rotation";
  if (motion.speedMPerSec != null && motion.speedMPerSec > gate.maxSpeedMPerSec) return "speed";
  return null;
}

export function decideKeyframe(input: KeyframeDecisionInput): KeyframeDecision {
  if (input.scanFramesLeft <= 0) return { capture: false, coaching: "scan_full", heldBy: null };
  const rejection = qualityCoaching(input);
  if (rejection) return { capture: false, coaching: rejection, heldBy: null };
  const timing = timingDecision(input);
  if (!timing.capture) return timing;
  const heldBy = motionHold(input.profile.motion, input.motion);
  return heldBy ? { capture: false, coaching: "good", heldBy } : timing;
}

/** Whether a full-resolution still is sharp enough to keep (see CAPTURE_POLICY.minDetailSharpness). */
export function isStillSharp(detailSharpnessScore: number): boolean {
  return detailSharpnessScore >= CAPTURE_POLICY.minDetailSharpness;
}
