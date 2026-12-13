// The shapes and the shared numbers of the blind-spot detector.

import type { Vec3 } from "./grid";

/** 0 unseen, 1 empty, 2 surface. */
export type StateMap = Uint8Array;

/** Blind cells start one layer above the floor's own cells. */
export const FIRST_LAYER = 1;
/** Blind clusters closer than this are one place: one photo frames both. */
export const MERGE_M = 0.5;
/** Heights to stand at, highest first: standing wins whenever it sees as much. */
export const STAND_EYES_M = [1.3, 0.9, 0.5] as const;
/**
 * A place counts as seen when this share of its cells is: most of it, leaving the edge cells only a
 * lucky angle reaches. The stand spots must see this much of a place for it to become a card, and an
 * item is done once new photos have seen this much of it (tracker.ts), so following a card can
 * always finish it.
 */
export const ENOUGH_SHARE = 0.6;

/** How the photographer holds the phone at a stand spot: standing (1.3 m), at hip height (0.9 m), crouching (0.5 m). */
export type Posture = "stand" | "hip" | "crouch";

/** The posture of each stand height, in the order of STAND_EYES_M. */
export const POSTURES: readonly Posture[] = ["stand", "hip", "crouch"];

/**
 * A photo counts as taken from a stand spot within this distance of it (horizontally): an arm's
 * length around the ring the app shows on the floor. Two stand spots this close are one spot.
 */
export const STAND_ZONE_M = 0.6;

/**
 * A photo counts as taken from a stand spot within this of its eye height: half the step between
 * the stand heights (1.3, 0.9, 0.5 m) less a margin, so a standing photo never counts for a crouch.
 */
export const STAND_HEIGHT_M = 0.35;

/** The ring the app shows on the floor around a stand spot: about a person's footprint (radius). */
export const STAND_RING_M = 0.3;

export type StandSpot = {
  /** Eye position in the scan frame. */
  eye: Vec3;
  /** Eye height above the floor. */
  eyeHeightM: number;
  posture: Posture;
  /** Share of the target's cells in clear view from here. */
  sees: number;
};

export type GapTarget = {
  cells: Int32Array;
  center: Vec3;
  boxMin: Vec3;
  boxMax: Vec3;
  /** Height of the target's middle and top above the floor. */
  midHeightM: number;
  topHeightM: number;
  /** Horizontal unit direction the target opens to (towards the visitor), or null when it opens upward only. */
  openDir: [number, number] | null;
  /** Most of the place's cells (ENOUGH_SHARE) have a measured surface at most 1 m above them: it lies under something. */
  under: boolean;
  /** Share of nearby visitor eyes that can see into it. */
  visitorShare: number;
  score: number;
  /** One spot, or two when one alone does not see enough. */
  stands: StandSpot[];
  /** Share of the target's cells the stand spots see together (at least ENOUGH_SHARE). */
  standSees: number;
};

export const FACE_NEIGHBOURS: readonly (readonly [number, number, number])[] = [
  [1, 0, 0],
  [-1, 0, 0],
  [0, 1, 0],
  [0, -1, 0],
  [0, 0, 1],
  [0, 0, -1],
];

/** Up to `count` items of a list, evenly spread: same input, same sample. */
export function sample<T>(items: readonly T[], count: number): T[] {
  if (items.length <= count) return [...items];
  const stride = items.length / count;
  return Array.from({ length: count }, (_, i) => items[Math.floor(i * stride)] as T);
}
