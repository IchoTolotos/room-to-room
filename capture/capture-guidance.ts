// What the photographer should do next while the camera runs, one instruction at a time. Everything is
// derived from where the camera points now, which directions the room's photos show (coverage.ts)
// and how many there are. The phone does not know where the photographer stands, so the guidance only
// ever instructs ("step aside and photograph this again"); it never says the photographer moved or not.

import {
  type Coverage,
  isDimRoom,
  LEVEL_SECTORS,
  levelSectorStates,
  markStepAsked,
  needsWalkInTip,
  ringComplete,
  ringSummary,
  sectorCenterDeg,
  sectorIndex,
  type SectorState,
  viewBand,
} from "./coverage";
import { MIN_FRAMES_PER_ROOM } from "./limits";
import type { CaptureCoaching } from "./types";

export type CaptureGuidanceKind =
  | "walk_in"
  | "dim_room"
  | "step_aside"
  | "turn_left"
  | "turn_right"
  | "look_up"
  | "look_down"
  | "room_complete";

export type CaptureGuidance = {
  kind: CaptureGuidanceKind;
  /** The eye-level sector the instruction is about, highlighted on the ring. */
  sector: number | null;
};

/** Photos of one direction after which the photographer is asked to step aside and take it again. */
export const STEP_ASK_MIN_PHOTOS = 3;
/** Share of eye-level directions done before up and down are asked for. */
export const TILT_HINT_AFTER_LEVEL_SHARE = 0.5;
/** An instruction stays at least this long, so it can be read and does not flicker. */
export const GUIDANCE_MIN_SHOW_MS = 4_000;
/** Quiet time after an instruction before the next one: no nagging. */
export const GUIDANCE_COOLDOWN_MS = 6_000;
/** A tip the photographer did not follow comes back after this long at the earliest. */
export const GUIDANCE_REPEAT_MS = 30_000;
/** Said once per room: the photographer may not be able to change it. */
const ONCE_PER_ROOM: ReadonlySet<CaptureGuidanceKind> = new Set(["dim_room"]);
/** Tied to a direction or the room's end state; they never wait for GUIDANCE_REPEAT_MS. */
const NO_REPEAT_WAIT: ReadonlySet<CaptureGuidanceKind> = new Set([
  "step_aside",
  "turn_left",
  "turn_right",
  "room_complete",
]);

export type LiveDirection = { yawDeg: number; elevationDeg: number };

/** Signed shortest turn from `fromDeg` to `toDeg`: positive turns right (clockwise). */
export function turnDeg(fromDeg: number, toDeg: number): number {
  return ((((toDeg - fromDeg) % 360) + 540) % 360) - 180;
}

/** The not-done eye-level sector nearest to where the camera points, or null when all are done. */
export function nearestOpenSector(states: readonly SectorState[], yawDeg: number): number | null {
  let best: number | null = null;
  let bestDistance = Number.POSITIVE_INFINITY;
  for (const [sector, state] of states.entries()) {
    if (state === "done") continue;
    const distance = Math.abs(turnDeg(yawDeg, sectorCenterDeg(sector)));
    if (distance < bestDistance) {
      best = sector;
      bestDistance = distance;
    }
  }
  return best;
}

/** Looking at a direction still in its first pass: once it has a few photos, ask for a second spot. */
function currentSectorGuidance(
  coverage: Coverage,
  current: number,
  canSay: (kind: CaptureGuidanceKind) => boolean,
): CaptureGuidance | null {
  const sector = coverage.level[current];
  const ask = sector !== undefined && sector.photos >= STEP_ASK_MIN_PHOTOS && sector.stepAskedAt === null;
  return ask && canSay("step_aside") ? { kind: "step_aside", sector: current } : null;
}

/** Up and down, once half the eye-level directions are done. */
function tiltGuidance(
  coverage: Coverage,
  canSay: (kind: CaptureGuidanceKind) => boolean,
): CaptureGuidance | null {
  const summary = ringSummary(coverage);
  if (summary.done / summary.sectors < TILT_HINT_AFTER_LEVEL_SHARE) return null;
  if (!summary.upDone && canSay("look_up")) return { kind: "look_up", sector: null };
  if (!summary.downDone && canSay("look_down")) return { kind: "look_down", sector: null };
  return null;
}

function turnGuidance(
  states: readonly SectorState[],
  yawDeg: number,
  canSay: (kind: CaptureGuidanceKind) => boolean,
): CaptureGuidance | null {
  const target = nearestOpenSector(states, yawDeg);
  if (target === null) return null;
  const kind = turnDeg(yawDeg, sectorCenterDeg(target)) >= 0 ? "turn_right" : "turn_left";
  return canSay(kind) ? { kind, sector: target } : null;
}

function levelGuidance(
  coverage: Coverage,
  live: LiveDirection,
  canSay: (kind: CaptureGuidanceKind) => boolean,
): CaptureGuidance | null {
  const states = levelSectorStates(coverage);
  const current = sectorIndex(LEVEL_SECTORS, live.yawDeg);
  if (states[current] === "started") return currentSectorGuidance(coverage, current, canSay);
  // A direction photographed for the first time right now needs no instruction.
  if (states[current] === "empty") return null;
  return tiltGuidance(coverage, canSay) ?? turnGuidance(states, live.yawDeg, canSay);
}

/**
 * The most useful instruction for the room right now, or null when the photographer should just carry on.
 * `live` is where the camera points now (null without motion data: then nothing directional is
 * said). `roomPhotos` counts every photo of the room, also those from before a resume.
 */
export function nextGuidance(input: {
  coverage: Coverage;
  live: LiveDirection | null;
  roomPhotos: number;
  canSay: (kind: CaptureGuidanceKind) => boolean;
}): CaptureGuidance | null {
  const { coverage, live, canSay } = input;
  if (ringComplete(ringSummary(coverage))) {
    return input.roomPhotos >= MIN_FRAMES_PER_ROOM && canSay("room_complete")
      ? { kind: "room_complete", sector: null }
      : null;
  }
  if (needsWalkInTip(coverage) && canSay("walk_in")) return { kind: "walk_in", sector: null };
  if (isDimRoom(coverage) && canSay("dim_room")) return { kind: "dim_room", sector: null };
  if (!live) return null;
  // Looking up or down: the photographer is doing just that. Filming the floor is warned about elsewhere.
  if (viewBand(live.elevationDeg) !== "level") return null;
  return levelGuidance(coverage, live, canSay);
}

/** Rate-limits instructions: one at a time, shown long enough, with quiet time in between. */
export type GuidanceGate = {
  readonly shown: CaptureGuidance | null;
  readonly shownAt: number;
  readonly clearedAt: number;
  /** When each kind was last shown in this room. */
  readonly saidAt: Readonly<Partial<Record<CaptureGuidanceKind, number>>>;
};

export function createGuidanceGate(): GuidanceGate {
  return { shown: null, shownAt: 0, clearedAt: Number.NEGATIVE_INFINITY, saidAt: {} };
}

/** Whether the gate would show this kind now (once-per-room and repeat rules). */
export function canSayGuidance(gate: GuidanceGate, kind: CaptureGuidanceKind, now: number): boolean {
  const said = gate.saidAt[kind];
  if (said === undefined) return true;
  if (ONCE_PER_ROOM.has(kind)) return false;
  return NO_REPEAT_WAIT.has(kind) || now - said >= GUIDANCE_REPEAT_MS;
}

const isTurn = (kind: CaptureGuidanceKind): boolean => kind === "turn_left" || kind === "turn_right";

function sameGuidance(a: CaptureGuidance, b: CaptureGuidance): boolean {
  return a.kind === b.kind && a.sector === b.sector;
}

/**
 * Advances the gate with what would help now. `shownNow` is set only when an instruction appears
 * (for telemetry and to remember a step-aside request); a turn that only changes side or target
 * updates in place.
 */
export function stepGuidanceGate(
  gate: GuidanceGate,
  desired: CaptureGuidance | null,
  now: number,
): { gate: GuidanceGate; shownNow: CaptureGuidance | null } {
  const { shown } = gate;
  if (shown) {
    if (desired && sameGuidance(desired, shown)) return { gate, shownNow: null };
    if (desired && isTurn(desired.kind) && isTurn(shown.kind)) {
      return { gate: { ...gate, shown: desired }, shownNow: null };
    }
    if (now - gate.shownAt < GUIDANCE_MIN_SHOW_MS) return { gate, shownNow: null };
    return { gate: { ...gate, shown: null, clearedAt: now }, shownNow: null };
  }
  if (!desired || now - gate.clearedAt < GUIDANCE_COOLDOWN_MS) return { gate, shownNow: null };
  return {
    gate: { ...gate, shown: desired, shownAt: now, saidAt: { ...gate.saidAt, [desired.kind]: now } },
    shownNow: desired,
  };
}

/**
 * Whether an instruction may take the coaching line: only the all-clear and the soft keep-moving
 * nudge give way. A quality warning (dark, blurry, too fast) always wins and holds the gate.
 */
export function guidanceMayShow(coaching: CaptureCoaching): boolean {
  return coaching === "good" || coaching === "keep_moving";
}

/**
 * One room's guidance over time: what would help now, through the gate. A step-aside request is
 * noted in the coverage, so the direction's next photos after it start its second pass.
 */
export type GuidanceRunner = {
  step(input: { coverage: Coverage; live: LiveDirection | null; roomPhotos: number; now: number }): {
    coverage: Coverage;
    shown: CaptureGuidance | null;
    shownNow: CaptureGuidance | null;
  };
};

export function createGuidanceRunner(): GuidanceRunner {
  let gate = createGuidanceGate();
  return {
    step({ coverage, live, roomPhotos, now }) {
      const desired = nextGuidance({
        coverage,
        live,
        roomPhotos,
        canSay: (kind) => canSayGuidance(gate, kind, now),
      });
      const result = stepGuidanceGate(gate, desired, now);
      gate = result.gate;
      const asked = result.shownNow?.kind === "step_aside" ? result.shownNow.sector : null;
      return {
        coverage: asked === null ? coverage : markStepAsked(coverage, asked, now),
        shown: gate.shown,
        shownNow: result.shownNow,
      };
    },
  };
}
