// Plans the posing of a large location before anything is posed, from what capture gives us: each
// photo's room (the photographer captures room by room), its order, its blur and a tiny thumbnail. No
// positions exist yet. The plan limits the number of views per solve.
// - per room, at most ROOM_RUN_LIMIT photos: smeared photos go, near-duplicates of the photo kept
//   just before go, and the rest is thinned evenly along the capture order;
// - a backbone of about BACKBONE_TARGET photos, posed together, defines the location's frame. Per
//   room it takes the photos around every room switch (the photographer walks through the doorway with the
//   camera running, so these photos see both rooms) and fills up with photos spread over the room.
// Each room run repeats its room's backbone photos, so it can be joined onto the backbone (join.ts).

import { thumbnailDifference } from "../capture/frame-quality";

import { MAX_BLUR, MIN_FRAMES_PER_ROOM } from "./frame-selection";

/** Maximum number of photos in each local solve, including overlap. */
export const ROOM_RUN_LIMIT = 150;
/** Photos in the backbone run. */
export const BACKBONE_TARGET = 100;
/** Photos taken from each side of a room switch into the backbone. */
export const DOORWAY_PHOTOS = 3;
/** Every room gets at least this many backbone photos: three are needed to place its run. */
export const MIN_BACKBONE_PER_ROOM = 6;
/** Thumbnails closer than this (mean luma difference, 0–1) show the same view. */
export const NEAR_DUPLICATE = 0.04;

export type CapturedPhoto = {
  roomId: string;
  /** blur.ts score of the photo. */
  blur: number;
  /** frame-quality's 32 x 24 luma thumbnail. */
  thumbnail: Uint8Array;
};

export type PosingPlan = {
  /** Per room, the photos (indices into the capture, in capture order) its run poses. */
  rooms: Map<string, number[]>;
  /** The backbone run's photos, in capture order; each is also in its room's run. */
  backbone: number[];
  /** The backbone photos that were taken around a room switch. */
  doorway: number[];
  dropped: { blurry: number; nearDuplicate: number; thinned: number };
};

/** Indices `count` evenly spaced through `items` (all of them if there are fewer). */
function spread<T>(items: T[], count: number): T[] {
  if (items.length <= count) return [...items];
  return Array.from({ length: count }, (_, k) => items[Math.floor(((k + 0.5) * items.length) / count)] as T);
}

/** One room's sharp, distinct photos (see the top of this file), in capture order, before thinning. */
function distinctRoomPhotos(
  photos: CapturedPhoto[],
  members: number[],
  dropped: PosingPlan["dropped"],
): number[] {
  let sharp = members.filter((index) => (photos[index] as CapturedPhoto).blur <= MAX_BLUR);
  const floor = Math.min(MIN_FRAMES_PER_ROOM, members.length);
  if (sharp.length < floor) {
    // A room smeared throughout keeps its least smeared photos.
    const least = [...members].sort(
      (a, b) => (photos[a] as CapturedPhoto).blur - (photos[b] as CapturedPhoto).blur || a - b,
    );
    sharp = least.slice(0, floor).sort((a, b) => a - b);
  }
  dropped.blurry += members.length - sharp.length;
  const distinct: number[] = [];
  for (const index of sharp) {
    const last = distinct.at(-1);
    if (
      last !== undefined &&
      thumbnailDifference(
        (photos[index] as CapturedPhoto).thumbnail,
        (photos[last] as CapturedPhoto).thumbnail,
      ) < NEAR_DUPLICATE
    ) {
      dropped.nearDuplicate += 1;
      continue;
    }
    distinct.push(index);
  }
  return distinct;
}

export function planPosingRuns(photos: CapturedPhoto[]): PosingPlan {
  const roomIds = [...new Set(photos.map((photo) => photo.roomId))];
  const dropped = { blurry: 0, nearDuplicate: 0, thinned: 0 };
  const distinct = new Map(
    roomIds.map((roomId) => [
      roomId,
      distinctRoomPhotos(
        photos,
        photos.flatMap((photo, index) => (photo.roomId === roomId ? [index] : [])),
        dropped,
      ),
    ]),
  );
  // Room switches in capture order: the usable photos nearest each side of every switch.
  const doorway = new Set<number>();
  for (let index = 1; index < photos.length; index += 1) {
    const before = (photos[index - 1] as CapturedPhoto).roomId;
    const after = (photos[index] as CapturedPhoto).roomId;
    if (before === after) continue;
    const usableBefore = (distinct.get(before) as number[])
      .filter((usable) => usable < index)
      .slice(-DOORWAY_PHOTOS);
    const usableAfter = (distinct.get(after) as number[])
      .filter((usable) => usable >= index)
      .slice(0, DOORWAY_PHOTOS);
    for (const usable of [...usableBefore, ...usableAfter]) doorway.add(usable);
  }
  // Thinning keeps the doorway photos: they tie the room to the backbone.
  const rooms = new Map(
    roomIds.map((roomId) => {
      const usable = distinct.get(roomId) as number[];
      const atDoors = usable.filter((index) => doorway.has(index));
      const rest = spread(
        usable.filter((index) => !doorway.has(index)),
        Math.max(0, ROOM_RUN_LIMIT - atDoors.length),
      );
      const kept = [...atDoors, ...rest].sort((a, b) => a - b);
      dropped.thinned += usable.length - kept.length;
      return [roomId, kept] as [string, number[]];
    }),
  );
  const perRoom = Math.max(MIN_BACKBONE_PER_ROOM, Math.round(BACKBONE_TARGET / roomIds.length));
  const backbone = new Set<number>();
  for (const roomId of roomIds) {
    const kept = rooms.get(roomId) as number[];
    const roomDoorway = kept.filter((index) => doorway.has(index));
    for (const index of roomDoorway) backbone.add(index);
    const rest = kept.filter((index) => !doorway.has(index));
    for (const index of spread(rest, Math.max(0, perRoom - roomDoorway.length))) backbone.add(index);
  }
  return {
    rooms,
    backbone: [...backbone].sort((a, b) => a - b),
    doorway: [...doorway].sort((a, b) => a - b),
    dropped,
  };
}

/** Photos a room run takes from each neighbouring room, near their doorway. */
export const LINK_PHOTOS = 12;

export type LinkedPosingPlan = {
  /** Per room, the photos its run poses (its own plus its neighbours' doorway photos), in capture order. */
  rooms: Map<string, number[]>;
  /** Per pair of neighbouring rooms (a doorway the photographer walked through), the photos both runs pose. */
  links: Array<{ rooms: [string, string]; shared: number[] }>;
  dropped: { blurry: number; nearDuplicate: number; thinned: number };
};

/**
 * Plans room runs that link to each other instead of to a backbone. Two rooms are neighbours when
 * the capture switches between them. Each side gives the other its LINK_PHOTOS usable photos taken
 * nearest those switches, so both runs pose them. A run stays within ROOM_RUN_LIMIT: its neighbours'
 * photos and its own doorway photos are kept, the rest of its own photos are thinned evenly.
 */
export function planLinkedRuns(photos: CapturedPhoto[]): LinkedPosingPlan {
  const roomIds = [...new Set(photos.map((photo) => photo.roomId))];
  const dropped = { blurry: 0, nearDuplicate: 0, thinned: 0 };
  const distinct = new Map(
    roomIds.map((roomId) => [
      roomId,
      distinctRoomPhotos(
        photos,
        photos.flatMap((photo, index) => (photo.roomId === roomId ? [index] : [])),
        dropped,
      ),
    ]),
  );
  const switches = new Map<string, { rooms: [string, string]; at: number[] }>();
  for (let index = 1; index < photos.length; index += 1) {
    const before = (photos[index - 1] as CapturedPhoto).roomId;
    const after = (photos[index] as CapturedPhoto).roomId;
    if (before === after) continue;
    const rooms = [before, after].sort() as [string, string];
    const key = rooms.join("\u0000");
    const entry = switches.get(key) ?? { rooms, at: [] };
    entry.at.push(index);
    switches.set(key, entry);
  }
  // Capture-order distance from a photo to the nearest switch (the switch sits between at-1 and at).
  const distanceToSwitch = (index: number, at: number[]) =>
    Math.min(...at.map((s) => (index < s ? s - 1 - index : index - s)));
  const links = [...switches.values()].map(({ rooms, at }) => {
    const side = (roomId: string) =>
      [...(distinct.get(roomId) as number[])]
        .sort((p, q) => distanceToSwitch(p, at) - distanceToSwitch(q, at) || p - q)
        .slice(0, LINK_PHOTOS);
    return { rooms, own: new Map(rooms.map((roomId) => [roomId, side(roomId)])) };
  });
  const runs = new Map(
    roomIds.map((roomId) => {
      const mine = links.filter((link) => link.rooms.includes(roomId));
      const given = new Set(mine.flatMap((link) => link.own.get(roomId) as number[]));
      const taken = new Set(
        mine.flatMap(
          (link) => link.own.get(link.rooms[0] === roomId ? link.rooms[1] : link.rooms[0]) as number[],
        ),
      );
      const usable = distinct.get(roomId) as number[];
      const budget = ROOM_RUN_LIMIT - taken.size - given.size;
      if (budget < 0)
        throw new RangeError(
          `Room ${roomId} has too many neighbours for one run of ${ROOM_RUN_LIMIT} photos`,
        );
      const rest = spread(
        usable.filter((index) => !given.has(index)),
        budget,
      );
      dropped.thinned += usable.length - given.size - rest.length;
      return [roomId, [...given, ...taken, ...rest].sort((a, b) => a - b)] as [string, number[]];
    }),
  );
  return {
    rooms: runs,
    links: links.map((link) => ({
      rooms: link.rooms,
      shared: [...link.rooms.flatMap((roomId) => link.own.get(roomId) as number[])].sort((a, b) => a - b),
    })),
    dropped,
  };
}
