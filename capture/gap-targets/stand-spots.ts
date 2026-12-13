// Where the photographer stands to film a place: on walkable floor, in front of
// the side the place opens to, at the highest eye that sees enough of it.

import { inClearView } from "./blind-cells";
import { type RoomGrid, type Vec3 } from "./grid";
import { ENOUGH_SHARE, POSTURES, sample, STAND_EYES_M, type StandSpot, type StateMap } from "./model";

/** The camera stands this far from the place's centre (horizontally). */
const STAND_MIN_M = 0.6;
const STAND_MAX_M = 1.8;
/** And within this angle of the side the place opens to. */
const STAND_CONE_DEG = 45;
/** At most this many of a place's cells are checked from each stand candidate. */
const STAND_SAMPLE = 48;

export type StandQuery = {
  grid: RoomGrid;
  states: StateMap;
  walkable: Uint8Array;
  cells: readonly number[];
  center: Vec3;
  openDir: [number, number] | null;
};

type Candidate = { eye: Vec3; heightM: number; seen: Set<number>; distance: number };

/** Every walkable spot in reach and in front of the opening, at every stand height, with the probe cells it sees. */
function candidates(query: StandQuery, probe: readonly number[]): Candidate[] {
  const { grid, states, walkable, center, openDir } = query;
  const cone = Math.cos((STAND_CONE_DEG * Math.PI) / 180);
  const out: Candidate[] = [];
  grid.forEachColumn(({ index, x, z }) => {
    if (!walkable[index]) return;
    const dx = x - center[0];
    const dz = z - center[2];
    const distance = Math.hypot(dx, dz);
    if (distance < STAND_MIN_M || distance > STAND_MAX_M) return;
    if (openDir && (dx * openDir[0] + dz * openDir[1]) / distance < cone) return;
    for (const heightM of STAND_EYES_M) {
      const eye: Vec3 = [x, grid.floorY + heightM, z];
      const seen = new Set(probe.filter((cell) => inClearView(grid, states, eye, cell)));
      out.push({ eye, heightM, seen, distance });
    }
  });
  return out;
}

/**
 * Highest eye that sees enough; else the eye that sees the most. Ties: nearer the middle of the
 * allowed distances, then grid order (the sort is stable).
 */
function rankBy(enough: number): (a: Candidate, b: Candidate) => number {
  const middle = (STAND_MIN_M + STAND_MAX_M) / 2;
  return (a, b) => {
    const aEnough = a.seen.size >= enough ? 1 : 0;
    const bEnough = b.seen.size >= enough ? 1 : 0;
    if (aEnough !== bEnough) return bEnough - aEnough;
    if (aEnough && a.heightM !== b.heightM) return b.heightM - a.heightM;
    if (a.seen.size !== b.seen.size) return b.seen.size - a.seen.size;
    if (a.heightM !== b.heightM) return b.heightM - a.heightM;
    return Math.abs(a.distance - middle) - Math.abs(b.distance - middle);
  };
}

/** The spot that adds the most of what `first` cannot see, the higher eye on ties. */
function bestSecond(all: readonly Candidate[], first: Candidate): { second: Candidate | null; gain: number } {
  let second: Candidate | null = null;
  let gain = 0;
  for (const candidate of all) {
    let added = 0;
    for (const cell of candidate.seen) if (!first.seen.has(cell)) added += 1;
    if (added > gain || (added === gain && second && candidate.heightM > second.heightM)) {
      gain = added;
      second = candidate;
    }
  }
  return { second, gain };
}

function toSpot(candidate: Candidate, total: number): StandSpot {
  return {
    eye: candidate.eye,
    eyeHeightM: candidate.heightM,
    posture: POSTURES[
      STAND_EYES_M.indexOf(candidate.heightM as (typeof STAND_EYES_M)[number])
    ] as StandSpot["posture"],
    sees: candidate.seen.size / total,
  };
}

/**
 * Where to stand. The highest eye that sees enough of the place wins (standing beats crouching
 * whenever it sees as much); if no single spot does, a second spot is added for what the first
 * misses. Null when even two spots do not see enough: a card the photographer cannot act on is never shown.
 */
export function standSpots(query: StandQuery): { stands: StandSpot[]; sees: number } | null {
  const probe = sample(query.cells, STAND_SAMPLE);
  const all = candidates(query, probe);
  if (all.length === 0 || probe.length === 0) return null;
  const enough = Math.ceil(ENOUGH_SHARE * probe.length);
  const first = [...all].sort(rankBy(enough))[0] as Candidate;
  if (first.seen.size >= enough)
    return { stands: [toSpot(first, probe.length)], sees: first.seen.size / probe.length };
  const { second, gain } = bestSecond(all, first);
  if (!second || first.seen.size + gain < enough) return null;
  return {
    stands: [toSpot(first, probe.length), toSpot(second, probe.length)],
    sees: (first.seen.size + gain) / probe.length,
  };
}
