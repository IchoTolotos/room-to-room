// Chooses the photos a full scan trains on, from its draft. The draft posed every photo of the
// walk and measured, per photo, how blurred it is, how sure the depth estimate was, how far away
// it looked and which 3D cells it saw. The choice:
// 1. drops only genuinely smeared photos (blur.ts judges a photo against its own edges, so plain
//    walls and hallways stay); every room keeps at least MIN_FRAMES_PER_ROOM photos regardless;
// 2. splits the target over rooms (a floor each, the rest by size) and, within a room, spreads it
//    by farthest-point sampling over camera position and view direction. Position is measured in
//    units of the room's own viewing depth, so the result does not depend on the posing's scale;
// 3. repairs coverage: every cell that two photos saw must be in at least two chosen photos (one,
//    if only one photo saw it), from distinct viewpoints. Where it is not, the unchosen photo that fixes the most such cells
//    comes in and the chosen photo of the same room whose loss hurts coverage least goes out, so
//    the count and every room's share stay as they are.
// Depth confidence is never a cut: unsure depth marks exactly the hard spots (close-ups, dark
// corners, glass). It and blur only break ties, as a quality weight.

import { cameraAxes } from "./coverage";
import type { PosedCamera } from "./point-cloud";
import { coarsenCells, VISIBILITY_CELL } from "./visibility";

/** Default photo budget for comparing selection policies. */
export const SPLAT_FRAME_LIMIT = 512;
/** Every room keeps at least this many photos (or all it has), whatever its size. */
import { MIN_FRAMES_PER_ROOM } from "../capture/limits";
/** A blur score (blur.ts) above this is a smeared photo. Sharp phone photos score about 0.3–0.5. */
import { MAX_BLUR } from "../capture/blur";
export { MIN_FRAMES_PER_ROOM, MAX_BLUR };
/** One unit of pose distance: this share of the room's median viewing depth, or this turn. */
export const POSITION_SHARE_OF_DEPTH = 0.25;
export const DIRECTION_SCALE_DEGREES = 30;
/** Coverage cells are the scan's median viewing depth divided by this, wide. */
export const CELLS_PER_VIEWING_DEPTH = 8;
/** A surface should be in this many chosen photos. */
export const MIN_VIEWS_PER_CELL = 2;
/** At most this share of the choice is swapped for coverage. */
export const MAX_SWAP_SHARE = 0.25;
/** A second view of a surface counts only from at least this far (pose distance) from the first. */
export const MIN_DISTINCT_VIEW = 0.2;

export type SelectionCandidate = {
  camera: PosedCamera;
  roomId: string;
  /** blur.ts score, 0 (sharp) to 1 (smeared). */
  blur: number;
  /** Mean depth confidence for the photo, 0–255. */
  confidence: number;
  /** Median distance from the camera to what it saw, in posing units; 0 if its depth saw nothing. */
  depth: number;
  /** The visibility cells (visibility.ts) the photo saw. */
  cells: ArrayLike<number>;
};

/** How many photos to choose: a total, or so many per room; never above SPLAT_FRAME_LIMIT. */
export type SelectionTarget = { total: number } | { perRoom: number };

export type FrameSelectionStats = {
  candidates: number;
  target: number;
  selected: number;
  dropped_blurry: number;
  rooms: number;
  rooms_represented: number;
  /** How far (pose distance, see above) the worst-served 5 % of all photos are from a chosen one. */
  pose_gap_p95: number;
  pose_gap_max: number;
  /** Coverage cells, and those still in fewer chosen photos than they should be. */
  cells: number;
  cells_short: number;
  coverage_swaps: number;
};

export type CoverageSwap = { added: number; removed: number; cellsFixed: number };

export type FrameSelection = {
  /** Indices into the candidates, in capture order. */
  indices: number[];
  /** The coverage repairs, in the order they were made. */
  swaps: CoverageSwap[];
  stats: FrameSelectionStats;
};

type Pose = { position: [number, number, number]; forward: [number, number, number] };

function poseDistance(a: Pose, b: Pose, positionUnit: number): number {
  const dx = a.position[0] - b.position[0];
  const dy = a.position[1] - b.position[1];
  const dz = a.position[2] - b.position[2];
  const cos = a.forward[0] * b.forward[0] + a.forward[1] * b.forward[1] + a.forward[2] * b.forward[2];
  const degrees = (Math.acos(Math.max(-1, Math.min(1, cos))) * 180) / Math.PI;
  return Math.hypot(Math.hypot(dx, dy, dz) / positionUnit, degrees / DIRECTION_SCALE_DEGREES);
}

function median(values: number[]): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const middle = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 1
    ? (sorted[middle] as number)
    : ((sorted[middle - 1] as number) + (sorted[middle] as number)) / 2;
}

function percentile(values: number[], fraction: number): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * fraction))] as number;
}

/** The median viewing depth of these photos, ignoring photos whose depth saw nothing. */
function viewingDepth(candidates: SelectionCandidate[], indices: number[]): number {
  return median(
    indices.map((index) => (candidates[index] as SelectionCandidate).depth).filter((depth) => depth > 0),
  );
}

/**
 * Splits `limit` over rooms: each keeps min(MIN_FRAMES_PER_ROOM, its photos), the rest goes by
 * photo count (largest remainder), never more than a room has.
 */
export function roomQuotas(counts: Map<string, number>, limit: number): Map<string, number> {
  const rooms = [...counts.entries()];
  const floor = Math.min(MIN_FRAMES_PER_ROOM, Math.floor(limit / Math.max(1, rooms.length)));
  const quotas = new Map(rooms.map(([room, count]) => [room, Math.min(count, floor)]));
  const left = limit - [...quotas.values()].reduce((sum, quota) => sum + quota, 0);
  const spareOf = ([room, count]: [string, number]): number => count - (quotas.get(room) as number);
  const spare = rooms.reduce((sum, room) => sum + spareOf(room), 0);
  if (left <= 0) return quotas;
  if (spare <= left) {
    for (const [room, count] of rooms) quotas.set(room, count);
    return quotas;
  }
  // left < spare, so no share exceeds what its room has.
  const shares = rooms.map((room) => {
    const exact = (left * spareOf(room)) / spare;
    return { room: room[0], whole: Math.floor(exact), rest: exact - Math.floor(exact) };
  });
  let handed = 0;
  for (const share of shares) {
    quotas.set(share.room, (quotas.get(share.room) as number) + share.whole);
    handed += share.whole;
  }
  // The remainders, largest first (a stable sort keeps ties in room order: deterministic).
  for (const share of [...shares].sort((a, b) => b.rest - a.rest)) {
    if (handed >= left) break;
    quotas.set(share.room, (quotas.get(share.room) as number) + 1);
    handed += 1;
  }
  return quotas;
}

/**
 * Farthest-point sampling within one room: starts from its best photo, then repeatedly takes the
 * photo farthest (in pose distance) from every photo taken so far, nudged towards better quality.
 */
function sampleRoom(
  members: number[],
  poses: Pose[],
  quality: number[],
  quota: number,
  unit: number,
): number[] {
  if (members.length <= quota) return members;
  const nearest = new Float64Array(members.length).fill(Number.POSITIVE_INFINITY);
  const taken = new Uint8Array(members.length);
  const picked: number[] = [];
  let next = 0;
  for (let i = 1; i < members.length; i += 1) {
    if ((quality[members[i] as number] as number) > (quality[members[next] as number] as number)) next = i;
  }
  while (picked.length < quota) {
    taken[next] = 1;
    const chosen = members[next] as number;
    picked.push(chosen);
    let best = -1;
    let bestScore = -1;
    for (let i = 0; i < members.length; i += 1) {
      if (taken[i]) continue;
      const distance = poseDistance(poses[members[i] as number] as Pose, poses[chosen] as Pose, unit);
      if (distance < (nearest[i] as number)) nearest[i] = distance;
      const score = (nearest[i] as number) * (0.75 + 0.25 * (quality[members[i] as number] as number));
      if (score > bestScore) {
        bestScore = score;
        best = i;
      }
    }
    if (best < 0) break;
    next = best;
  }
  return picked;
}

/** Coverage bookkeeping over the eligible photos: who sees which cell, and how often it is chosen. */
class Coverage {
  private readonly viewers = new Map<number, number[]>();
  private readonly chosenViews = new Map<number, number>();
  readonly cellsOf: Map<number, number[]>;

  constructor(cellsOf: Map<number, number[]>, chosen: Iterable<number>) {
    this.cellsOf = cellsOf;
    for (const [photo, cells] of cellsOf) {
      for (const cell of cells) {
        const list = this.viewers.get(cell) ?? [];
        list.push(photo);
        this.viewers.set(cell, list);
      }
    }
    for (const photo of chosen) this.change(photo, 1);
  }

  get cellCount(): number {
    return this.viewers.size;
  }

  private need(cell: number): number {
    return Math.min(MIN_VIEWS_PER_CELL, (this.viewers.get(cell) as number[]).length);
  }

  private views(cell: number): number {
    return this.chosenViews.get(cell) ?? 0;
  }

  change(photo: number, delta: 1 | -1): void {
    for (const cell of this.cellsOf.get(photo) ?? []) this.chosenViews.set(cell, this.views(cell) + delta);
  }

  shortCells(): number[] {
    return [...this.viewers.keys()].filter((cell) => this.views(cell) < this.need(cell));
  }

  /**
   * Short cells this photo would fix if it were chosen: those it sees from a viewpoint distinct
   * from every chosen photo already seeing them (`distinct` tells).
   */
  gain(photo: number, chosen: Set<number>, distinct: (a: number, b: number) => boolean): number {
    let gain = 0;
    for (const cell of this.cellsOf.get(photo) ?? []) {
      if (this.views(cell) >= this.need(cell)) continue;
      if (this.viewersOf(cell).every((other) => !chosen.has(other) || distinct(photo, other))) gain += 1;
    }
    return gain;
  }

  /** Cells that would fall short if this chosen photo went. */
  loss(photo: number): number {
    let loss = 0;
    for (const cell of this.cellsOf.get(photo) ?? []) if (this.views(cell) <= this.need(cell)) loss += 1;
    return loss;
  }

  viewersOf(cell: number): number[] {
    return this.viewers.get(cell) ?? [];
  }
}

/** Picks photos of a scan's draft for the splat training (see the top of this file). */
export function selectSplatFrames(
  candidates: SelectionCandidate[],
  target: SelectionTarget = { total: SPLAT_FRAME_LIMIT },
): FrameSelection {
  const rooms = [...new Set(candidates.map((candidate) => candidate.roomId))];
  const requested = "perRoom" in target ? target.perRoom * rooms.length : target.total;
  if (!Number.isInteger(requested) || requested < 2)
    throw new RangeError(`A selection target of ${requested} photos is too small`);
  const limit = Math.min(SPLAT_FRAME_LIMIT, requested);
  const all = candidates.map((_, index) => index);
  const poses: Pose[] = candidates.map((candidate) => ({
    position: candidate.camera.extrinsics.position,
    forward: cameraAxes(candidate.camera).forward,
  }));
  const confidenceMedian = median(candidates.map((candidate) => candidate.confidence));
  /** 0–1: half sharpness (blur against the cut), half depth confidence (capped at the median). */
  const quality = candidates.map(
    (candidate) =>
      (Math.max(0, 1 - candidate.blur / MAX_BLUR) +
        Math.min(1, confidenceMedian > 0 ? candidate.confidence / confidenceMedian : 1)) /
      2,
  );
  const byQuality = (a: number, b: number): number =>
    (quality[b] as number) - (quality[a] as number) || a - b;

  // 1. Smeared photos go, except where a room would fall below its floor.
  const blurry = new Set(all.filter((index) => (candidates[index] as SelectionCandidate).blur > MAX_BLUR));
  const membersOf = (room: string, pool: number[]): number[] =>
    pool.filter((index) => (candidates[index] as SelectionCandidate).roomId === room);
  for (const room of rooms) {
    const inRoom = membersOf(room, all);
    const missing =
      Math.min(MIN_FRAMES_PER_ROOM, inRoom.length) - inRoom.filter((index) => !blurry.has(index)).length;
    if (missing <= 0) continue;
    for (const index of inRoom
      .filter((index) => blurry.has(index))
      .sort(byQuality)
      .slice(0, missing))
      blurry.delete(index);
  }
  const eligible = all.filter((index) => !blurry.has(index));

  const sceneDepth = viewingDepth(candidates, eligible);
  const unitOf = (indices: number[]): number =>
    POSITION_SHARE_OF_DEPTH * (viewingDepth(candidates, indices) || sceneDepth || 1);
  const scanUnit = unitOf(eligible);
  // Coverage cells sized to the scan: about an eighth of the typical viewing distance.
  const factor = Math.max(1, Math.round((sceneDepth || 1) / CELLS_PER_VIEWING_DEPTH / VISIBILITY_CELL));
  const cellsOf = new Map(
    eligible.map((index) => [index, coarsenCells((candidates[index] as SelectionCandidate).cells, factor)]),
  );

  const finish = (indices: number[], swaps: CoverageSwap[], coverage: Coverage): FrameSelection => {
    const chosen = indices.map((index) => poses[index] as Pose);
    const gaps = poses.map((pose) => Math.min(...chosen.map((other) => poseDistance(pose, other, scanUnit))));
    return {
      indices,
      swaps,
      stats: {
        candidates: candidates.length,
        target: limit,
        selected: indices.length,
        dropped_blurry: blurry.size,
        rooms: rooms.length,
        rooms_represented: new Set(indices.map((index) => (candidates[index] as SelectionCandidate).roomId))
          .size,
        pose_gap_p95: Math.round(percentile(gaps, 0.95) * 1000) / 1000,
        pose_gap_max: Math.round(percentile(gaps, 1) * 1000) / 1000,
        cells: coverage.cellCount,
        cells_short: coverage.shortCells().length,
        coverage_swaps: swaps.length,
      },
    };
  };
  if (eligible.length <= limit) return finish(eligible, [], new Coverage(cellsOf, eligible));

  // 2. Spread each room's share over its walk.
  const quotas = roomQuotas(new Map(rooms.map((room) => [room, membersOf(room, eligible).length])), limit);
  const chosen = new Set(
    rooms.flatMap((room) => {
      const members = membersOf(room, eligible);
      return sampleRoom(members, poses, quality, quotas.get(room) as number, unitOf(members));
    }),
  );

  // 3. Coverage repair, one swap within a room at a time, while a swap strictly helps.
  const coverage = new Coverage(cellsOf, chosen);
  const swaps: CoverageSwap[] = [];
  const tried = new Set<number>();
  const roomUnit = new Map(rooms.map((room) => [room, unitOf(membersOf(room, eligible))]));
  const distinct = (a: number, b: number): boolean =>
    poseDistance(
      poses[a] as Pose,
      poses[b] as Pose,
      roomUnit.get((candidates[a] as SelectionCandidate).roomId) as number,
    ) >= MIN_DISTINCT_VIEW;
  while (swaps.length < Math.floor(limit * MAX_SWAP_SHARE)) {
    const short = coverage.shortCells();
    if (short.length === 0) break;
    const contenders = new Set<number>();
    for (const cell of short)
      for (const photo of coverage.viewersOf(cell))
        if (!chosen.has(photo) && !tried.has(photo)) contenders.add(photo);
    let added = -1;
    let bestGain = 0;
    for (const photo of [...contenders].sort((a, b) => a - b)) {
      const gain = coverage.gain(photo, chosen, distinct) * (0.75 + 0.25 * (quality[photo] as number));
      if (gain > bestGain) {
        bestGain = gain;
        added = photo;
      }
    }
    if (added < 0) break;
    tried.add(added);
    const room = (candidates[added] as SelectionCandidate).roomId;
    const gain = coverage.gain(added, chosen, distinct);
    coverage.change(added, 1);
    // The chosen photo of the room whose loss costs least, then the one nearest another choice.
    const unit = roomUnit.get(room) as number;
    let removed = -1;
    let removedLoss = Number.POSITIVE_INFINITY;
    let removedNearest = Number.POSITIVE_INFINITY;
    const roomChosen = [...chosen].filter(
      (index) => (candidates[index] as SelectionCandidate).roomId === room,
    );
    for (const photo of roomChosen.sort((a, b) => a - b)) {
      const loss = coverage.loss(photo);
      const nearest = Math.min(
        poseDistance(poses[photo] as Pose, poses[added] as Pose, unit),
        ...roomChosen
          .filter((other) => other !== photo)
          .map((other) => poseDistance(poses[photo] as Pose, poses[other] as Pose, unit)),
      );
      if (loss < removedLoss || (loss === removedLoss && nearest < removedNearest)) {
        removed = photo;
        removedLoss = loss;
        removedNearest = nearest;
      }
    }
    if (removed < 0 || removedLoss >= gain) {
      coverage.change(added, -1);
      continue;
    }
    coverage.change(removed, -1);
    chosen.delete(removed);
    chosen.add(added);
    swaps.push({ added, removed, cellsFixed: gain - removedLoss });
  }
  return finish(
    [...chosen].sort((a, b) => a - b),
    swaps,
    coverage,
  );
}
