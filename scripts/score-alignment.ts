import type { PosedCamera } from "../reconstruction/point-cloud";
import { joinRuns, JoinError, solveSimilarity, transformCamera } from "../reconstruction/join";
import { placeRooms, solveRoomLink, type RoomRun } from "../reconstruction/room-links";

type Read = <T>(name: string) => T;
type Cameras = Map<string, PosedCamera>;
type Plan = {
  photos: { id: string; roomId: string }[];
  links: { rooms: [string, string]; shared: string[] }[];
};
type Solve = { cameras: Record<string, PosedCamera>; pairs: number; points: number };

function percentile(values: number[], p: number) {
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.ceil(sorted.length * p) - 1];
}

function errors(cameras: Cameras, reference: Record<string, PosedCamera>, ids: string[]) {
  const fit = solveSimilarity(ids.map((id) => ({ from: cameras.get(id)!, to: reference[id] })));
  return {
    medianPosition: percentile(fit.positionResiduals, 0.5),
    p95Position: percentile(fit.positionResiduals, 0.95),
    medianRotationDegrees: percentile(fit.rotationResiduals, 0.5),
    p95RotationDegrees: percentile(fit.rotationResiduals, 0.95),
    fitInliers: fit.inliers.length,
  };
}

function alignBackbone(backbone: Cameras, rooms: RoomRun[]) {
  const cameras = new Map(backbone);
  const unplaced = [];
  for (const room of rooms) {
    try {
      const { photos } = joinRuns({ backbone, rooms: [room] });
      for (const [id, photo] of photos) cameras.set(id, photo.camera);
    } catch (error) {
      if (!(error instanceof JoinError)) throw error;
      unplaced.push({ roomId: room.roomId, reason: error.message });
    }
  }
  return { cameras, unplaced };
}

function alignLinked(rooms: Map<string, RoomRun>, plan: Plan) {
  const links = plan.links.map(({ rooms: [a, b] }) => solveRoomLink(rooms.get(a)!, rooms.get(b)!));
  const result = placeRooms([...rooms.values()], links, plan.photos[0].roomId);
  const cameras: Cameras = new Map();
  // Each image has one owner. A borrowed copy participates in the fit only.
  for (const { id, roomId } of plan.photos) {
    const pose = rooms.get(roomId)!.cameras.get(id);
    const placement = result.placements.get(roomId);
    if (pose && placement) cameras.set(id, transformCamera(pose, placement));
  }
  const joins = links.map(({ rooms, shared, accepted, reason, disagreeing }) => ({
    rooms,
    shared: shared.length,
    accepted,
    reason,
    disagreeing: disagreeing.length,
  }));
  return { cameras, joins, unplaced: result.unplaced };
}

export function scoreAlignment(read: Read, mapper: string) {
  const plan = read<Plan>("plan");
  const runs = read<Record<string, string[]>>("inputs/runs");
  const rooms = [...new Set(plan.photos.map((s) => s.roomId))];
  const solves = Object.fromEntries(Object.keys(runs).map((key) => [key, read<Solve>(mapper + "/" + key)]));
  const load = (key: string) => new Map(Object.entries(solves[key].cameras));
  const base = alignBackbone(
    load("backbone"),
    rooms.map((roomId) => ({ roomId, cameras: load("base" + roomId) })),
  );
  const linked = alignLinked(
    new Map(rooms.map((roomId) => [roomId, { roomId, cameras: load("link" + roomId) }])),
    plan,
  );

  const reference = read<Record<string, PosedCamera>>("reference");
  const common = [...base.cameras.keys()].filter((id) => linked.cameras.has(id)).sort();
  const unique = (prefix: string) => new Set(rooms.flatMap((name) => runs[prefix + name])).size;
  const trials = Object.entries(solves).map(([name, { cameras, pairs, points }]) => ({
    name,
    requested: runs[name].length,
    registered: Object.keys(cameras).length,
    pairs,
    points,
  }));
  return {
    candidates: plan.photos.length,
    common: common.length,
    backbone: {
      unique: unique("base"),
      registered: base.cameras.size,
      unplaced: base.unplaced,
      commonErrors: errors(base.cameras, reference, common),
      allErrors: errors(base.cameras, reference, [...base.cameras.keys()].sort()),
      ids: [...base.cameras.keys()].sort(),
    },
    linked: {
      unique: unique("link"),
      registered: linked.cameras.size,
      unplaced: linked.unplaced,
      joins: linked.joins,
      commonErrors: errors(linked.cameras, reference, common),
      allErrors: errors(linked.cameras, reference, [...linked.cameras.keys()].sort()),
      ids: [...linked.cameras.keys()].sort(),
    },
    trials,
  };
}
