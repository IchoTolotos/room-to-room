import { OUTLINE_MARGIN_M, RoomGrid, type RoomShape, type Vec3 } from "../../capture/gap-targets/grid";
import type { StateMap } from "../../capture/gap-targets/model";
import {
  createGapTracker,
  type GapTracker,
  type PhotoInput,
  type CaptureRoundsResult,
} from "../../capture/gap-targets/tracker";
import { lookAt, virtualPhoto } from "../../capture/gap-targets/virtual-camera";

// Rooms built in code: a 4 x 4 m room with a ceiling at 2.1 m and furniture as solid boxes
// (min x, min y, min z, max x, max y, max z). Cell centres sit on whole decimetres in height, so box
// heights end on 5 cm to cover whole cells. A photographer scans it like instructed: three rounds along
// the walls at chest height, looking into the room level, tilted up and tilted down, each photo a
// little off in height and aim, as a person holds a phone.

export type Box = [number, number, number, number, number, number];
type Scene = { shape: RoomShape; truth: RoomGrid; states: StateMap };

export const SIZE_M = 4;
const WALL_INSET_M = 0.45;
const PHOTOS_PER_ROUND = 32;
const ROUNDS = [
  { round: 1, pitchDeg: 0 },
  { round: 2, pitchDeg: 30 },
  { round: 3, pitchDeg: -35 },
] as const;

export function scene(boxes: readonly Box[]): Scene {
  const shape: RoomShape = {
    floorY: 0,
    outline: [
      [0, 0],
      [SIZE_M, 0],
      [SIZE_M, SIZE_M],
      [0, SIZE_M],
    ],
  };
  const truth = new RoomGrid(shape, OUTLINE_MARGIN_M);
  const states = new Uint8Array(truth.hits.length);
  for (let cell = 0; cell < states.length; cell += 1) {
    const [x, y, z] = truth.center(cell);
    const ceiling = truth.coords(cell)[1] === truth.ny - 1;
    if (ceiling || boxes.some((b) => x > b[0] && x < b[3] && y > b[1] && y < b[4] && z > b[2] && z < b[5]))
      states[cell] = 2;
  }
  return { shape, truth, states };
}

/** Where the photographer walks: a loop along the walls, around anything taller than a table. */
function scanPath(boxes: readonly Box[]): [number, number][] {
  const side = SIZE_M - 2 * WALL_INSET_M;
  const blocked = (x: number, z: number): boolean =>
    boxes.some((b) => b[4] > 1 && x > b[0] - 0.25 && x < b[3] + 0.25 && z > b[2] - 0.25 && z < b[5] + 0.25);
  const path: [number, number][] = [];
  for (let i = 0; i < PHOTOS_PER_ROUND; i += 1) {
    const along = (i / PHOTOS_PER_ROUND) * 4 * side;
    const edge = Math.floor(along / side);
    const s = along - edge * side;
    const point: [number, number] =
      edge === 0
        ? [WALL_INSET_M + s, WALL_INSET_M]
        : edge === 1
          ? [SIZE_M - WALL_INSET_M, WALL_INSET_M + s]
          : edge === 2
            ? [SIZE_M - WALL_INSET_M - s, SIZE_M - WALL_INSET_M]
            : [WALL_INSET_M, SIZE_M - WALL_INSET_M - s];
    if (!blocked(...point)) path.push(point);
  }
  return path;
}

/** The photos of the three capture rounds, in capture order. */
function scanPhotos(room: Scene, boxes: readonly Box[]): PhotoInput[] {
  const photos: PhotoInput[] = [];
  let n = 0;
  for (const { round, pitchDeg } of ROUNDS) {
    for (const [x, z] of scanPath(boxes)) {
      const eye: Vec3 = [x, 1.35 + 0.12 * Math.sin(n * 2.4), z];
      const yaw = Math.atan2(SIZE_M / 2 - z, SIZE_M / 2 - x) + ((35 * Math.PI) / 180) * Math.sin(n * 1.3);
      const tilt = Math.tan(((pitchDeg + 6 * Math.sin(n * 1.7)) * Math.PI) / 180);
      const look: Vec3 = [eye[0] + Math.cos(yaw), eye[1] + tilt, eye[2] + Math.sin(yaw)];
      photos.push(
        virtualPhoto({ grid: room.truth, states: room.states }, lookAt(eye, look), `photo-${n}`, round),
      );
      n += 1;
    }
  }
  return photos;
}

export type Scanned = {
  room: Scene;
  photos: PhotoInput[];
  tracker: GapTracker;
  result: CaptureRoundsResult;
};

/** Replay the three passes with an optional initial floor outline. */
export function track(
  shape: RoomShape,
  photos: readonly PhotoInput[],
  start: { shape: RoomShape; marginM: number } = { shape, marginM: OUTLINE_MARGIN_M },
): { tracker: GapTracker; result: CaptureRoundsResult } {
  const tracker = createGapTracker(start.shape, start.marginM);
  for (const photo of photos) tracker.addPhoto(photo);
  return { tracker, result: tracker.endCaptureRounds(shape.outline) };
}

export function scanRoom(boxes: readonly Box[]): Scanned {
  const room = scene(boxes);
  const photos = scanPhotos(room, boxes);
  return { room, photos, ...track(room.shape, photos) };
}

// A desk against the north wall: top 0.65–0.75 m, 1.2 x 0.7 m, closed at both ends by side panels.
// From chest height nobody looks deep under it.
export const DESK: Box[] = [
  [1.4, 0.65, 0, 2.6, 0.75, 0.7],
  [1.4, 0, 0, 1.5, 0.65, 0.7],
  [2.5, 0, 0, 2.6, 0.65, 0.7],
];
