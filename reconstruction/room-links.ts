// Places separately posed room runs of one location in one frame by linking neighbouring rooms to
// each other, not by hanging every room on one global backbone run (one bad doorway in a backbone
// bends the whole frame). Each room run also poses a few photos the neighbouring room took near
// their doorway, so two neighbouring runs share photos:
// - solveRoomLink: the similarity between two neighbouring runs from their shared photos (robust,
//   as join.ts). A link whose shared photos disagree is refused, never followed by a majority.
// - placeRooms: one placement per room so that every accepted link fits as well as possible: a
//   pose graph over similarity transforms, the anchor room fixed, solved by Levenberg–Marquardt
//   with a robust (Huber) loss on each shared photo. Rooms reachable two ways close a loop, whose
//   error is reported. A room with no accepted link to the others is reported, never placed.

import {
  conjugate,
  JoinError,
  mul,
  normalizeQuat,
  type Quat,
  rotate,
  rotationDistance,
  type Similarity,
  type SimilarityFit,
  solveSimilarity,
  type Vec3,
} from "./join";
import type { PosedCamera } from "./point-cloud";

/** A shared photo further than this (run units, about metres) from the link's fit disagrees. */
export const LINK_MAX_POSITION = 0.5;
/** A shared photo turned further than this (degrees) from the link's fit disagrees. */
export const LINK_MAX_ROTATION_DEGREES = 10;
/** A link is refused once more than this share of its shared photos disagree. */
export const LINK_MAX_DISAGREEING_SHARE = 0.2;
/** In the global solve, one radian of rotation mismatch weighs as much as this much position. */
const ROTATION_WEIGHT = 0.5;
/** Huber threshold of a shared photo's mismatch in the global solve (run units). */
const HUBER = 0.1;

export type RoomRun = { roomId: string; cameras: Map<string, PosedCamera> };

export type RoomLink = {
  /** [a, b]: the fit carries room b's run into room a's run. */
  rooms: [string, string];
  shared: string[];
  fit: SimilarityFit | null;
  /** Per shared photo after the fit, in a's units and degrees. */
  residuals: Array<{ photoId: string; position: number; rotation: number }>;
  /** Shared photos beyond LINK_MAX_POSITION or LINK_MAX_ROTATION_DEGREES. */
  disagreeing: string[];
  accepted: boolean;
  reason: string | null;
};

function applySimilarity(t: Similarity, p: Vec3): Vec3 {
  const r = rotate(t.rotation, p);
  return [0, 1, 2].map((k) => t.scale * r[k]! + t.translation[k]!) as Vec3;
}

/** a ∘ b: first b, then a. */
export function composeSimilarity(a: Similarity, b: Similarity): Similarity {
  return {
    rotation: normalizeQuat(mul(a.rotation, b.rotation)),
    scale: a.scale * b.scale,
    translation: applySimilarity(a, b.translation),
  };
}

export function invertSimilarity(t: Similarity): Similarity {
  const rotation = conjugate(t.rotation);
  const back = rotate(rotation, t.translation);
  return { rotation, scale: 1 / t.scale, translation: back.map((v) => -v / t.scale) as Vec3 };
}

const IDENTITY: Similarity = { rotation: [0, 0, 0, 1], scale: 1, translation: [0, 0, 0] };

/** The link between two neighbouring room runs (see the top of this file). */
export function solveRoomLink(a: RoomRun, b: RoomRun): RoomLink {
  const shared = [...b.cameras.keys()].filter((photoId) => a.cameras.has(photoId)).sort();
  const refused = (
    reason: string,
    fit: SimilarityFit | null = null,
    residuals: RoomLink["residuals"] = [],
    disagreeing: string[] = [],
  ): RoomLink => ({
    rooms: [a.roomId, b.roomId],
    shared,
    fit,
    residuals,
    disagreeing,
    accepted: false,
    reason,
  });
  let fit: SimilarityFit;
  try {
    fit = solveSimilarity(
      shared.map((photoId) => ({
        from: b.cameras.get(photoId) as PosedCamera,
        to: a.cameras.get(photoId) as PosedCamera,
      })),
    );
  } catch (error) {
    if (error instanceof JoinError) return refused(error.message);
    throw error;
  }
  const residuals = shared.map((photoId) => {
    const from = (b.cameras.get(photoId) as PosedCamera).extrinsics;
    const to = (a.cameras.get(photoId) as PosedCamera).extrinsics;
    const placed = applySimilarity(fit, from.position);
    return {
      photoId,
      position: Math.hypot(...placed.map((v, k) => v - to.position[k]!)),
      rotation: rotationDistance(normalizeQuat(mul(fit.rotation, from.quaternion)), to.quaternion),
    };
  });
  const disagreeing = residuals
    .filter((r) => r.position > LINK_MAX_POSITION || r.rotation > LINK_MAX_ROTATION_DEGREES)
    .map((r) => r.photoId);
  if (disagreeing.length > LINK_MAX_DISAGREEING_SHARE * shared.length) {
    const worst = residuals.reduce((w, r) => (r.position > w.position ? r : w));
    return refused(
      `${disagreeing.length} of ${shared.length} shared photos disagree (worst ${worst.position.toFixed(3)} units, ${worst.rotation.toFixed(1)}°)`,
      fit,
      residuals,
      disagreeing,
    );
  }
  return { rooms: [a.roomId, b.roomId], shared, fit, residuals, disagreeing, accepted: true, reason: null };
}

function expRotation(w: Vec3): Quat {
  const angle = Math.hypot(...w);
  if (angle < 1e-12) return normalizeQuat([w[0] / 2, w[1] / 2, w[2] / 2, 1]);
  const s = Math.sin(angle / 2) / angle;
  return [w[0] * s, w[1] * s, w[2] * s, Math.cos(angle / 2)];
}

function logRotation(q: Quat): Vec3 {
  const sign = q[3] < 0 ? -1 : 1;
  const [x, y, z, w] = q.map((v) => v * sign) as Quat;
  const v = Math.hypot(x, y, z);
  if (v < 1e-12) return [2 * x, 2 * y, 2 * z];
  const angle = 2 * Math.atan2(v, w);
  return [(x * angle) / v, (y * angle) / v, (z * angle) / v];
}

/** Solves A x = b (A square, dense) by Gaussian elimination with partial pivoting. */
function solveLinear(A: number[][], b: number[]): number[] {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]!]);
  for (let c = 0; c < n; c += 1) {
    let pivot = c;
    for (let r = c + 1; r < n; r += 1) if (Math.abs(M[r]![c]!) > Math.abs(M[pivot]![c]!)) pivot = r;
    [M[c], M[pivot]] = [M[pivot]!, M[c]!];
    const d = M[c]![c]!;
    if (Math.abs(d) < 1e-15) throw new JoinError("The room graph is degenerate");
    for (let r = c + 1; r < n; r += 1) {
      const f = M[r]![c]! / d;
      if (f === 0) continue;
      for (let k = c; k <= n; k += 1) M[r]![k] = M[r]![k]! - f * M[c]![k]!;
    }
  }
  const x = new Array<number>(n).fill(0);
  for (let r = n - 1; r >= 0; r -= 1) {
    let s = M[r]![n]!;
    for (let k = r + 1; k < n; k += 1) s -= M[r]![k]! * x[k]!;
    x[r] = s / M[r]![r]!;
  }
  return x;
}

export type RoomPlacement = {
  /** Per placed room: its run's cameras in the anchor room's frame. */
  placements: Map<string, Similarity>;
  /** Rooms without an accepted link to the anchor's rooms, with the doorways that failed. */
  unplaced: Array<{ roomId: string; reason: string }>;
  /** One per accepted link beyond a spanning tree: the rooms of its loop and how far it fails to close. */
  loops: Array<{ rooms: string[]; position: number; rotation: number }>;
  /** Per accepted link, how well its agreeing shared photos fit after the global solve. */
  linkResiduals: Array<{
    rooms: [string, string];
    photos: number;
    positionP50: number;
    positionMax: number;
    rotationMax: number;
  }>;
};

type Observation = { a: string; b: string; ca: PosedCamera; cb: PosedCamera };

type PlacementTree = {
  initial: Map<string, Similarity>;
  parent: Map<string, string | null>;
  treeLinks: Set<RoomLink>;
};

function spanningTree(accepted: RoomLink[], anchor: string): PlacementTree {
  // Spanning tree from the anchor (breadth first), composing link fits.
  const initial = new Map<string, Similarity>([[anchor, IDENTITY]]);
  const parent = new Map<string, string | null>([[anchor, null]]);
  const treeLinks = new Set<RoomLink>();
  const queue = [anchor];
  while (queue.length) {
    const room = queue.shift() as string;
    for (const link of accepted) {
      const [a, b] = link.rooms;
      const fit = link.fit as SimilarityFit;
      const other = a === room ? b : b === room ? a : null;
      if (!other || initial.has(other)) continue;
      const here = initial.get(room) as Similarity;
      initial.set(
        other,
        a === room ? composeSimilarity(here, fit) : composeSimilarity(here, invertSimilarity(fit)),
      );
      parent.set(other, room);
      treeLinks.add(link);
      queue.push(other);
    }
  }
  return { initial, parent, treeLinks };
}

function unplacedRooms(
  runs: RoomRun[],
  links: RoomLink[],
  initial: Map<string, Similarity>,
): RoomPlacement["unplaced"] {
  return runs
    .filter((run) => !initial.has(run.roomId))
    .map((run) => {
      const own = links.filter((link) => link.rooms.includes(run.roomId));
      const reason = own.length
        ? own
            .map(
              (link) =>
                `doorway ${link.rooms.join("–")}: ${link.accepted ? "accepted, but its neighbour is not placed" : `refused, ${link.reason}`}`,
            )
            .join("; ")
        : "no doorway to any other room";
      return { roomId: run.roomId, reason };
    });
}

function sharedObservations(accepted: RoomLink[], byId: Map<string, RoomRun>): Observation[] {
  const agreeing = (link: RoomLink): string[] =>
    link.shared.filter((photoId) => !link.disagreeing.includes(photoId));
  return accepted.flatMap((link) =>
    agreeing(link).map((photoId) => ({
      a: link.rooms[0],
      b: link.rooms[1],
      ca: (byId.get(link.rooms[0]) as RoomRun).cameras.get(photoId) as PosedCamera,
      cb: (byId.get(link.rooms[1]) as RoomRun).cameras.get(photoId) as PosedCamera,
    })),
  );
}

function mismatch(place: Map<string, Similarity>, o: Observation): number[] {
  const ta = place.get(o.a) as Similarity,
    tb = place.get(o.b) as Similarity;
  const pa = applySimilarity(ta, o.ca.extrinsics.position),
    pb = applySimilarity(tb, o.cb.extrinsics.position);
  const qa = mul(ta.rotation, o.ca.extrinsics.quaternion),
    qb = mul(tb.rotation, o.cb.extrinsics.quaternion);
  const w = logRotation(normalizeQuat(mul(qa, conjugate(qb))));
  return [
    pa[0] - pb[0],
    pa[1] - pb[1],
    pa[2] - pb[2],
    ROTATION_WEIGHT * w[0],
    ROTATION_WEIGHT * w[1],
    ROTATION_WEIGHT * w[2],
  ];
}

function measureLoops(
  accepted: RoomLink[],
  { initial, parent, treeLinks }: PlacementTree,
  observations: Observation[],
): RoomPlacement["loops"] {
  // Loops: an accepted link outside the tree, measured with the tree's placements.
  const pathToAnchor = (room: string): string[] => {
    const path = [room];
    for (let p = parent.get(room); p; p = parent.get(p)) path.push(p);
    return path;
  };
  return accepted
    .filter((link) => !treeLinks.has(link) && initial.has(link.rooms[0]) && initial.has(link.rooms[1]))
    .map((link) => {
      const [a, b] = link.rooms;
      const pa = pathToAnchor(a),
        pb = pathToAnchor(b);
      const meet = pa.find((room) => pb.includes(room)) as string;
      const rooms = [...pa.slice(0, pa.indexOf(meet) + 1), ...pb.slice(0, pb.indexOf(meet)).reverse()];
      const ms = observations.filter((o) => o.a === a && o.b === b).map((o) => mismatch(initial, o));
      const position = ms.reduce((s, m) => s + Math.hypot(m[0]!, m[1]!, m[2]!), 0) / ms.length;
      const rotation =
        ms.reduce((s, m) => s + (Math.hypot(m[3]!, m[4]!, m[5]!) / ROTATION_WEIGHT) * (180 / Math.PI), 0) /
        ms.length;
      return { rooms, position, rotation };
    });
}

type PlacementCost = { residuals: number[][]; total: number };
type EvaluateCost = (vector: number[]) => PlacementCost;

function normalEquations(
  x: number[],
  current: PlacementCost,
  cost: EvaluateCost,
): { H: number[][]; g: number[] } {
  const weights = current.residuals.map((r) => {
    const n = Math.hypot(...r);
    return n <= HUBER ? 1 : HUBER / n;
  });
  const n = x.length;
  const J: number[][][] = [];
  for (let j = 0; j < n; j += 1) {
    const step = 1e-6;
    const shifted = [...x];
    shifted[j] = shifted[j]! + step;
    const r = cost(shifted).residuals;
    J.push(r.map((row, i) => row.map((v, k) => (v - current.residuals[i]![k]!) / step)));
  }
  const H = Array.from({ length: n }, () => new Array<number>(n).fill(0));
  const g = new Array<number>(n).fill(0);
  current.residuals.forEach((row, i) =>
    row.forEach((v, k) => {
      const w = weights[i]!;
      for (let p = 0; p < n; p += 1) {
        const jp = J[p]![i]![k]!;
        if (jp === 0) continue;
        g[p] = g[p]! + w * jp * v;
        for (let q = 0; q < n; q += 1) H[p]![q] = H[p]![q]! + w * jp * J[q]![i]![k]!;
      }
    }),
  );
  return { H, g };
}

function tryDampedStep(
  { H, g }: ReturnType<typeof normalEquations>,
  state: { x: number[]; current: PlacementCost; lambda: number },
  cost: EvaluateCost,
): { x: number[]; current: PlacementCost; lambda: number } | null {
  let { lambda } = state;
  for (let attempt = 0; attempt < 10; attempt += 1) {
    const damped = H.map((row, p) => row.map((v, q) => (p === q ? v * (1 + lambda) + 1e-12 : v)));
    const delta = solveLinear(
      damped,
      g.map((v) => -v),
    );
    const candidate = state.x.map((v, k) => v + delta[k]!);
    const next = cost(candidate);
    if (next.total < state.current.total)
      return { x: candidate, current: next, lambda: Math.max(1e-9, lambda / 3) };
    lambda *= 10;
  }
  return null;
}

function minimizeCost(x: number[], cost: EvaluateCost): number[] {
  let state = { x, current: cost(x), lambda: 1e-3 };
  for (let iteration = 0; iteration < 50; iteration += 1) {
    const next = tryDampedStep(normalEquations(state.x, state.current, cost), state, cost);
    if (!next) break;
    const gain = state.current.total - next.current.total;
    state = next;
    if (gain < 1e-12) break;
  }
  return state.x;
}

function solvePlacements(
  initial: Map<string, Similarity>,
  anchor: string,
  used: Observation[],
): Map<string, Similarity> {
  // Global solve: per free room a correction (rotation vector, translation, log scale) on its
  // initial placement; Levenberg–Marquardt on Huber-weighted mismatches of every agreeing shared photo.
  const free = [...initial.keys()].filter((room) => room !== anchor);
  const placementOf = (x: number[]): Map<string, Similarity> => {
    const out = new Map<string, Similarity>([[anchor, IDENTITY]]);
    free.forEach((room, k) => {
      const t0 = initial.get(room) as Similarity;
      const d = x.slice(7 * k, 7 * k + 7);
      out.set(room, {
        rotation: normalizeQuat(mul(expRotation([d[0]!, d[1]!, d[2]!]), t0.rotation)),
        translation: [t0.translation[0] + d[3]!, t0.translation[1] + d[4]!, t0.translation[2] + d[5]!],
        scale: t0.scale * Math.exp(d[6]!),
      });
    });
    return out;
  };

  const x = new Array<number>(7 * free.length).fill(0);
  const cost = (vector: number[]): PlacementCost => {
    const place = placementOf(vector);
    const residuals = used.map((o) => mismatch(place, o));
    const total = residuals.reduce((s, r) => {
      const n = Math.hypot(...r);
      return s + (n <= HUBER ? n * n : 2 * HUBER * n - HUBER * HUBER);
    }, 0);
    return { residuals, total };
  };
  return placementOf(free.length && used.length ? minimizeCost(x, cost) : x);
}

function measureLinks(
  accepted: RoomLink[],
  placements: Map<string, Similarity>,
  used: Observation[],
): RoomPlacement["linkResiduals"] {
  return accepted
    .filter((link) => placements.has(link.rooms[0]) && placements.has(link.rooms[1]))
    .map((link) => {
      const ms = used
        .filter((o) => o.a === link.rooms[0] && o.b === link.rooms[1])
        .map((o) => mismatch(placements, o));
      const positions = ms.map((m) => Math.hypot(m[0]!, m[1]!, m[2]!)).sort((p, q) => p - q);
      return {
        rooms: link.rooms,
        photos: ms.length,
        positionP50: positions[Math.floor(positions.length / 2)] ?? 0,
        positionMax: positions.at(-1) ?? 0,
        rotationMax: Math.max(
          0,
          ...ms.map((m) => (Math.hypot(m[3]!, m[4]!, m[5]!) / ROTATION_WEIGHT) * (180 / Math.PI)),
        ),
      };
    });
}

export function placeRooms(runs: RoomRun[], links: RoomLink[], anchor: string): RoomPlacement {
  const byId = new Map(runs.map((run) => [run.roomId, run]));
  if (!byId.has(anchor)) throw new JoinError(`The anchor room ${anchor} has no run`);
  const accepted = links.filter((link) => link.accepted && link.fit);
  const tree = spanningTree(accepted, anchor);
  const { initial } = tree;
  const unplaced = unplacedRooms(runs, links, initial);
  const observations = sharedObservations(accepted, byId);
  const loops = measureLoops(accepted, tree, observations);
  const used = observations.filter((o) => initial.has(o.a) && initial.has(o.b));
  const placements = solvePlacements(initial, anchor, used);
  return { placements, unplaced, loops, linkResiduals: measureLinks(accepted, placements, used) };
}
