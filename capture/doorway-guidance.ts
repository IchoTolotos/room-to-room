// The doorway steps when the photographer walks into the next room: the photos that connect the new room to
// the room the photographer came from, so the camera solve can place both rooms in one frame. Three steps,
// each judged on the AR camera's live pose (heading and position) and the photos it kept, never on
// a timer:
//   1. In the old room, aim through the open door into the new one: DOORWAY_APPROACH_PHOTOS kept
//      photos facing one way (within DOORWAY_HEADING_WINDOW_DEG of their mean).
//   2. Walk slowly through the door: the camera moved DOORWAY_WALK_M on the floor from where the
//      step began.
//   3. Inside the new room, turn and look back into the old one: DOORWAY_LOOK_BACK_PHOTOS kept
//      photos turned at least DOORWAY_LOOK_BACK_TURN_DEG from step 1's heading.
// A door that cannot be opened ends the steps early ("blocked"); the photos taken so far keep their
// step.

import { turnDeg } from "./capture-guidance";
import type { ScanDoorwayStep } from "./types";

/** Step 1's photos that must agree on one heading: about two seconds of a steady view through the door. */
export const DOORWAY_APPROACH_PHOTOS = 4;
/** How far step 1's photos may spread around their mean heading: a hand-held phone pointed at one door. */
export const DOORWAY_HEADING_WINDOW_DEG = 20;
/** Step 2's walk on the floor (metres): through the door frame and a step into the room. */
export const DOORWAY_WALK_M = 1.2;
/** Step 3's turn away from step 1's heading: facing back through the door, give or take its side. */
export const DOORWAY_LOOK_BACK_TURN_DEG = 120;
/** Step 3's photos looking back. */
export const DOORWAY_LOOK_BACK_PHOTOS = 3;
/**
 * A step offers "the door does not open" only after this long: the steps are not skipped by habit,
 * and a closed door still has a way out.
 */
export const DOORWAY_BLOCKED_OFFER_MS = 10_000;

/** What the coaching line says during the steps. */
export type DoorwayGuidanceKind = "doorway_approach" | "doorway_walk_through" | "doorway_look_back";

type Vec3 = readonly [number, number, number];

/** The camera as the steps need it: its heading (null when it points straight up or down) and position. */
export type DoorwayPose = { yawDeg: number | null; position: Vec3 | null };

type Common = {
  readonly startedAt: number;
  readonly stepStartedAt: number;
  /** Photos of the whole sequence. */
  readonly photos: number;
  /** Photos of the current step. */
  readonly stepPhotos: number;
};

export type DoorwayState =
  | (Common & { readonly phase: 1; readonly yaws: readonly number[] })
  | (Common & {
      readonly phase: 2;
      readonly headingDeg: number;
      readonly walkFrom: Vec3 | null;
      readonly walkedM: number;
    })
  | (Common & { readonly phase: 3; readonly headingDeg: number; readonly lookingBack: number })
  | (Common & { readonly phase: "finished" | "blocked" });

export type DoorwayPhase = DoorwayState["phase"];

/** A step was done: how long it took and the photos taken in it. */
export type DoorwayStepCompleted = { step: ScanDoorwayStep; durationMs: number; photos: number };

export type DoorwayTransition = { state: DoorwayState; completed: DoorwayStepCompleted | null };

export function createDoorwayState(now: number): DoorwayState {
  return { phase: 1, startedAt: now, stepStartedAt: now, photos: 0, stepPhotos: 0, yaws: [] };
}

const normalize = (deg: number): number => ((deg % 360) + 360) % 360;

/** Circular mean of headings in degrees, 0..360. */
export function circularMeanDeg(yaws: readonly number[]): number {
  let x = 0;
  let y = 0;
  for (const yaw of yaws) {
    x += Math.cos((yaw * Math.PI) / 180);
    y += Math.sin((yaw * Math.PI) / 180);
  }
  return normalize((Math.atan2(y, x) * 180) / Math.PI);
}

/** The step a photo taken now belongs to, or null once the sequence is over. */
export function doorwayStepOf(state: DoorwayState): ScanDoorwayStep | null {
  return state.phase === 1 || state.phase === 2 || state.phase === 3 ? state.phase : null;
}

export function doorwayActive(state: DoorwayState): boolean {
  return doorwayStepOf(state) !== null;
}

export function doorwayGuidanceKind(state: DoorwayState): DoorwayGuidanceKind | null {
  switch (state.phase) {
    case 1:
      return "doorway_approach";
    case 2:
      return "doorway_walk_through";
    case 3:
      return "doorway_look_back";
    default:
      return null;
  }
}

/** Where the photographer should look in step 3: the reverse of the heading through the door; null outside it. */
export function doorwayLookBackDeg(state: DoorwayState): number | null {
  return state.phase === 3 ? normalize(state.headingDeg + 180) : null;
}

/** Step 1's trailing photos that agree on one heading (all within the window of their mean). */
function steadyRun(yaws: readonly number[]): { count: number; meanDeg: number | null } {
  for (let count = Math.min(yaws.length, DOORWAY_APPROACH_PHOTOS); count > 0; count -= 1) {
    const recent = yaws.slice(-count);
    const mean = circularMeanDeg(recent);
    if (recent.every((yaw) => Math.abs(turnDeg(mean, yaw)) <= DOORWAY_HEADING_WINDOW_DEG))
      return { count, meanDeg: mean };
  }
  return { count: 0, meanDeg: null };
}

/** How far the current step is, 0..1 (for the step card's bar); 1 once the sequence is over. */
export function doorwayStepProgress(state: DoorwayState): number {
  switch (state.phase) {
    case 1:
      return steadyRun(state.yaws).count / DOORWAY_APPROACH_PHOTOS;
    case 2:
      return Math.min(1, state.walkedM / DOORWAY_WALK_M);
    case 3:
      return Math.min(1, state.lookingBack / DOORWAY_LOOK_BACK_PHOTOS);
    default:
      return 1;
  }
}

function completed(state: DoorwayState, now: number): DoorwayStepCompleted {
  const step = doorwayStepOf(state);
  if (step === null) throw new Error(`The doorway sequence has no step to complete in phase ${state.phase}`);
  return { step, durationMs: now - state.stepStartedAt, photos: state.stepPhotos };
}

/** The common fields of the next phase: its step starts now, with no photos yet. */
const next = (state: DoorwayState, now: number): Common => ({
  startedAt: state.startedAt,
  stepStartedAt: now,
  photos: state.photos,
  stepPhotos: 0,
});

function end(state: DoorwayState, phase: "finished" | "blocked", now: number): DoorwayState {
  return { ...next(state, now), phase };
}

const floorDistance = (a: Vec3, b: Vec3): number => Math.hypot(a[0] - b[0], a[2] - b[2]);

/**
 * Step 2 moves on with the camera's position on every pose: the walk is measured from the first
 * position it reports in the step. The other steps wait for photos.
 */
export function advanceDoorway(state: DoorwayState, pose: DoorwayPose, now: number): DoorwayTransition {
  if (state.phase !== 2 || !pose.position) return { state, completed: null };
  if (!state.walkFrom) return { state: { ...state, walkFrom: pose.position }, completed: null };
  const walkedM = floorDistance(state.walkFrom, pose.position);
  if (walkedM >= DOORWAY_WALK_M) {
    return {
      state: { ...next(state, now), phase: 3, headingDeg: state.headingDeg, lookingBack: 0 },
      completed: completed(state, now),
    };
  }
  return { state: walkedM === state.walkedM ? state : { ...state, walkedM }, completed: null };
}

/**
 * A photo was kept in the current step (every kept app photo is sharp), with the camera's pose when
 * it was taken; the step may be done now.
 */
export function recordDoorwayPhoto(
  state: DoorwayState,
  photo: DoorwayPose & { at: number },
): DoorwayTransition {
  if (!doorwayActive(state)) return { state, completed: null };
  const counted = { photos: state.photos + 1, stepPhotos: state.stepPhotos + 1 };
  const yaw = photo.yawDeg === null ? null : normalize(photo.yawDeg);
  switch (state.phase) {
    case 1: {
      const yaws = yaw === null ? state.yaws : [...state.yaws, yaw];
      const after: DoorwayState = { ...state, ...counted, yaws };
      const run = steadyRun(yaws);
      if (run.count < DOORWAY_APPROACH_PHOTOS || run.meanDeg === null)
        return { state: after, completed: null };
      return {
        state: {
          ...next(after, photo.at),
          phase: 2,
          headingDeg: run.meanDeg,
          walkFrom: photo.position,
          walkedM: 0,
        },
        completed: completed(after, photo.at),
      };
    }
    case 2:
      return advanceDoorway({ ...state, ...counted }, photo, photo.at);
    case 3: {
      const turned = yaw !== null && Math.abs(turnDeg(state.headingDeg, yaw)) >= DOORWAY_LOOK_BACK_TURN_DEG;
      const after: DoorwayState = { ...state, ...counted, lookingBack: state.lookingBack + (turned ? 1 : 0) };
      if (after.lookingBack < DOORWAY_LOOK_BACK_PHOTOS) return { state: after, completed: null };
      return { state: end(after, "finished", photo.at), completed: completed(after, photo.at) };
    }
    default:
      return { state, completed: null };
  }
}

/** Whether the current step offers "the door does not open" yet. */
export function doorwayBlockedOffered(state: DoorwayState, now: number): boolean {
  return doorwayActive(state) && now - state.stepStartedAt >= DOORWAY_BLOCKED_OFFER_MS;
}

/** The door cannot be opened: the steps end in the step they reached, and the room's own scan begins. */
export function blockDoorway(state: DoorwayState, now: number): DoorwayState {
  return doorwayActive(state) ? end(state, "blocked", now) : state;
}
