import type { CaptureGuidanceKind } from "./capture-guidance";
import type { DoorwayGuidanceKind } from "./doorway-guidance";
import type { CaptureProfile } from "./capture-policy";

export type ScanDoorwayStep = 1 | 2 | 3;

export type FrameMetrics = {
  /** Variance of the 3x3 Laplacian over the luma plane; higher is sharper. */
  sharpness: number;
  /** Mean luma, 0..255. */
  brightness: number;
  /** Fraction of pixels at or above the highlight clip level, 0..1. */
  clippedHighlights: number;
  /** Fraction of pixels at or below the shadow clip level, 0..1. */
  clippedShadows: number;
  /** Box-downsampled luma, THUMBNAIL_WIDTH x THUMBNAIL_HEIGHT, row-major. */
  thumbnail: Uint8Array;
};

export type MotionSample = {
  /** How fast the camera turns; the app measures every axis natively. */
  rotationRateDegPerSec: number | null;
  /** How fast the camera moves (metres per second); null without AR tracking (the browser). */
  speedMPerSec: number | null;
  accelerationMagnitude: number | null;
  /** Camera direction relative to the starting orientation, in degrees. */
  yawDeg: number | null;
  elevationDeg: number | null;
  /** Walking steps since the camera opened; null when the phone gives no acceleration. */
  stepCount: number | null;
  /** The camera's position (metres, the AR world's frame); null without AR tracking (the browser). */
  position: readonly [number, number, number] | null;
  timestamp: number;
};

export type CaptureCoaching =
  | "too_dark"
  | "too_bright"
  | "too_blurry"
  | "moving_too_fast"
  /** A wanted photo has waited CaptureProfile.motion.cueAfterMs for the phone to turn more slowly… */
  | "turn_slower"
  /** …or to move more slowly. */
  | "hold_still"
  | "tilted_down"
  | "keep_moving"
  | CaptureGuidanceKind
  | DoorwayGuidanceKind
  | "good"
  | "scan_full";

/** What holds a wanted photo back under the app's motion gate. */
export type MotionHold = "rotation" | "speed";

export type KeyframeDecision = {
  capture: boolean;
  coaching: CaptureCoaching;
  /** A new view is wanted, but the phone turns or moves too fast for it (CaptureProfile.motion); else null. */
  heldBy: MotionHold | null;
};

export type KeyframeDecisionInput = {
  metrics: FrameMetrics;
  previousKeyframeThumbnail: Uint8Array | null;
  msSinceLastKeyframe: number | null;
  motion: MotionSample | null;
  /** The motion when the last photo was kept (CaptureProfile.poseChange); null before the first. */
  previousKeyframeMotion: MotionSample | null;
  /** Photos the whole scan may still take. */
  scanFramesLeft: number;
  /** How eagerly photos are taken (BROWSER_CAPTURE or APP_CAPTURE in capture-policy.ts). */
  profile: CaptureProfile;
};
