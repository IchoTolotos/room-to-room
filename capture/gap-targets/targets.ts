// The blind spots worth a card, best first: blind cells a visitor can
// see (blind-cells.ts), grouped into places (places.ts), each with a spot to film it from
// (stand-spots.ts). A place no walkable spot can see most of is not a target: the photographer could not
// act on its card.

import {
  blindCells,
  type Eye,
  eyesNear,
  inClearView,
  stateMap,
  visibleBlindCells,
  visitorEyes,
  walkableColumns,
} from "./blind-cells";
import { type RoomGrid } from "./grid";
import { type GapTarget, sample, type StateMap } from "./model";
import { clusters, describe, halves, mergeClose, type PlaceShape } from "./places";
import { joinSharedStands } from "./shared-stands";
import { standSpots } from "./stand-spots";

/** A target needs at least this many visible blind cells (0.08 m² of opening at 10 cm cells). */
export const MIN_TARGET_CELLS = 8;
export const MAX_TARGETS = 8;
/** Cells of a place checked against each nearby visitor eye for the ranking. */
const RANK_SAMPLE = 16;

type Scored = { cells: number[]; info: PlaceShape; visitorShare: number; score: number };

/** Size times (0.5 + 0.5 x the share of nearby visitor eyes that see into the place). */
function score(grid: RoomGrid, states: StateMap, eyes: readonly Eye[], cells: number[]): Scored {
  const info = describe(grid, states, cells);
  const probe = sample(cells, RANK_SAMPLE);
  const near = eyesNear(eyes, info.center);
  const seeing = near.filter((eye) =>
    probe.some((cell) => inClearView(grid, states, eye.position, cell)),
  ).length;
  const visitorShare = near.length === 0 ? 0 : seeing / near.length;
  return { cells, info, visitorShare, score: cells.length * (0.5 + 0.5 * visitorShare) };
}

export type TargetDiagnostics = {
  blindCells: number;
  visibleBlindCells: number;
  walkableColumns: number;
  eyes: number;
  clusters: number;
  /** Places that are not cards: too small, or no spot sees enough of them. */
  dropped: { tooSmall: number; noStandSpot: number };
  /** Places joined into another because both are filmed from one stand spot in one frame. */
  joined: number;
};

/** What every target of a room is built from: the cell states, where a person can walk, the visitor eyes. */
export type TargetContext = {
  grid: RoomGrid;
  states: StateMap;
  walkable: Uint8Array;
  eyes: readonly Eye[];
};

export function targetContext(grid: RoomGrid): TargetContext {
  const states = stateMap(grid);
  const walkable = walkableColumns(grid, states);
  return { grid, states, walkable, eyes: visitorEyes(grid, walkable) };
}

/** A place as a target: its shape, its ranking and where to stand; null when no spot sees enough of it. */
export function buildTarget(context: TargetContext, cells: number[]): GapTarget | null {
  const { grid, states, walkable, eyes } = context;
  const entry = score(grid, states, eyes, cells);
  const spots = standSpots({
    grid,
    states,
    walkable,
    cells,
    center: entry.info.center,
    openDir: entry.info.openDir,
  });
  if (!spots) return null;
  return {
    cells: Int32Array.from(cells),
    ...entry.info,
    visitorShare: entry.visitorShare,
    score: entry.score,
    stands: spots.stands,
    standSees: spots.sees,
  };
}

type Parts = { targets: GapTarget[]; tooSmall: number; noStandSpot: number };

/**
 * A place is one card, with the one or two stand spots it needs. It is cut in two (`halves`) only
 * when the whole gets no card at all (no one or two spots see enough of it), so a place is never
 * lost; each half is tried the same way. Cutting a place that has a card made the count flip with
 * where the grid's lattice fell.
 */
function cardsOf(context: TargetContext, cells: number[]): Parts {
  if (cells.length < MIN_TARGET_CELLS) return { targets: [], tooSmall: 1, noStandSpot: 0 };
  const target = buildTarget(context, cells);
  if (target) return { targets: [target], tooSmall: 0, noStandSpot: 0 };
  const cut = cells.length >= 2 * MIN_TARGET_CELLS ? halves(context.grid, cells) : null;
  if (!cut) return { targets: [], tooSmall: 0, noStandSpot: 1 };
  const [a, b] = cut.map((part) => cardsOf(context, part)) as [Parts, Parts];
  return {
    targets: [...a.targets, ...b.targets],
    tooSmall: a.tooSmall + b.tooSmall,
    noStandSpot: a.noStandSpot + b.noStandSpot,
  };
}

/**
 * The blind spots worth a card, best first: one card per place, places sharing a stand spot
 * joined when they fit one frame. Uncapped: the
 * tracker still drops places without a card photo, then keeps MAX_TARGETS.
 */
export function findTargets(grid: RoomGrid): {
  targets: GapTarget[];
  states: StateMap;
  walkable: Uint8Array;
  visible: Int32Array;
  diagnostics: TargetDiagnostics;
} {
  const context = targetContext(grid);
  const { states, walkable, eyes } = context;
  const blind = blindCells(grid, states);
  const visible = visibleBlindCells(grid, states, blind, eyes);
  const places = mergeClose(grid, clusters(grid, visible));
  const parts = places.map((cells) => cardsOf(context, cells));
  const actionable = parts
    .flatMap((part) => part.targets)
    .sort((a, b) => b.score - a.score || (a.cells[0] as number) - (b.cells[0] as number));
  const targets = joinSharedStands(grid, actionable, (cells) => buildTarget(context, cells));
  return {
    targets,
    states,
    walkable,
    visible,
    diagnostics: {
      blindCells: blind.length,
      visibleBlindCells: visible.length,
      walkableColumns: walkable.reduce((sum, column) => sum + column, 0),
      eyes: eyes.length,
      clusters: places.length,
      dropped: {
        tooSmall: parts.reduce((sum, part) => sum + part.tooSmall, 0),
        noStandSpot: parts.reduce((sum, part) => sum + part.noStandSpot, 0),
      },
      joined: actionable.length - targets.length,
    },
  };
}
