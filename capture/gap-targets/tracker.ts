// Feed the tracker one measured room in capture order.
//   addPhoto(...)        with every kept photo that has LiDAR depth, in capture order
//   endCaptureRounds(outline)  when round 3 ends, with the room's outline then: the list of places
//                        to film, frozen
//   items()              each place's progress; addPhoto keeps updating it
//   skip(id)             the photographer skips a place
// experiments/desk/room.ts exercises these calls with calibrated virtual depth maps.

import { inClearView } from "./blind-cells";
import {
  type CardPhoto,
  chooseCardPhoto,
  type PhotoCamera,
  type SmallDepth,
  type StoredPhoto,
} from "./card-photo";
import { type DepthMap, RoomGrid, type RoomShape, type Vec3 } from "./grid";
import { ENOUGH_SHARE, type GapTarget, STAND_HEIGHT_M, STAND_ZONE_M, type StateMap } from "./model";
import { findTargets, MAX_TARGETS, type TargetDiagnostics } from "./targets";

export type PhotoInput = {
  id: string;
  /** 1–3 the capture rounds, 4 the detail round. */
  round: number;
  /** blur.ts score of the photo. */
  blur: number;
  camera: PhotoCamera;
  /** The photo's LiDAR depth. A photo without depth carries no evidence and is not passed in. */
  depth: DepthMap;
};

/**
 * An item is done once new photos have seen ENOUGH_SHARE of its cells (a cell is seen once the
 * grid no longer calls it never-seen: the same rule that made it blind), or once every stand spot
 * has given what it can, so no item is endless: a blind spot can hold clutter that stays hidden
 * from every angle. A spot has given what it can after this many photos from it looking at the
 * place; a spot before the last one also once ENOUGH_SHARE of the cells it sees are seen (then the
 * camera sends the photographer on to the next spot). A one-spot item is done as before: enough seen, or
 * this many photos from its spot.
 */
export const DONE_STAND_PHOTOS = 8;

export type GapCard = GapTarget & { id: number; photo: CardPhoto };

export type ItemState = {
  id: number;
  /** Share of the place's cells new photos have seen. */
  cleared: number;
  /** Photos taken from any of its stand spots looking at it. */
  standPhotos: number;
  /** The stand spot (index into the card's `stands`) the camera guides the photographer to now. */
  spot: number;
  status: "open" | "done" | "skipped";
  /** Why it is done: enough of it seen, or every stand spot gave what it can. */
  doneBy: "cleared" | "stand_photos" | null;
};

export type CaptureRoundsResult = {
  cards: GapCard[];
  states: StateMap;
  visible: Int32Array;
  walkable: Uint8Array;
  diagnostics: TargetDiagnostics & {
    dropped: TargetDiagnostics["dropped"] & { noPhoto: number; overLimit: number };
  };
};

export type GapTracker = {
  readonly grid: RoomGrid;
  addPhoto(photo: PhotoInput): void;
  /** The room's outline as measured when round 3 ends; the grid must cover it (grid.covers). */
  endCaptureRounds(outline: RoomShape["outline"]): CaptureRoundsResult;
  items(): ItemState[];
  skip(id: number): void;
  /** A deep copy, for trying photos without touching this tracker. */
  clone(): GapTracker;
};

type Item = {
  card: GapCard;
  /** Photos from each stand spot looking at the place. */
  spotPhotos: number[];
  /** The place's cells each stand spot sees (clear view as the list was made). */
  spotCells: number[][];
  status: ItemState["status"];
  doneBy: ItemState["doneBy"];
};

/**
 * Every fourth pixel each way. A small pixel's middle lies between full pixels 4u+1 and 4u+2; it
 * keeps 4u+2, a pixel the grid also reads (even row and column), so all evidence comes from one set.
 */
function smallDepth(depth: DepthMap): SmallDepth {
  const step = 4;
  const width = Math.floor(depth.width / step);
  const height = Math.floor(depth.height / step);
  const small = new Float32Array(width * height);
  for (let v = 0; v < height; v += 1) {
    for (let u = 0; u < width; u += 1)
      small[v * width + u] = depth.depth[(v * step + 2) * depth.width + u * step + 2] as number;
  }
  const k = depth.intrinsics;
  return {
    width,
    height,
    intrinsics: { fx: k.fx / step, fy: k.fy / step, cx: k.cx / step, cy: k.cy / step },
    cameraToWorld: depth.cameraToWorld,
    depth: small,
  };
}

function inView(camera: PhotoCamera, point: Vec3): boolean {
  const m = camera.cameraToWorld;
  const d = [
    point[0] - (m[12] as number),
    point[1] - (m[13] as number),
    point[2] - (m[14] as number),
  ] as const;
  const x = d[0] * (m[0] as number) + d[1] * (m[1] as number) + d[2] * (m[2] as number);
  const y = d[0] * (m[4] as number) + d[1] * (m[5] as number) + d[2] * (m[6] as number);
  const z = -(d[0] * (m[8] as number) + d[1] * (m[9] as number) + d[2] * (m[10] as number));
  if (z <= 0.1) return false;
  const u = (camera.intrinsics.fx * x) / z + camera.intrinsics.cx;
  const v = (camera.intrinsics.fy * -y) / z + camera.intrinsics.cy;
  return u >= 0 && v >= 0 && u <= camera.width && v <= camera.height;
}

/**
 * A tracker for a room. `marginM`: how far the grid reaches past the outline's bounds
 * (grid.ts OUTLINE_MARGIN_M for a final outline; more while RoomPlan still measures the room).
 */
export function createGapTracker(room: RoomShape, marginM: number): GapTracker {
  return makeTracker(new RoomGrid(room, marginM), [], null);
}

function makeTracker(grid: RoomGrid, photos: StoredPhoto[], frozen: Item[] | null): GapTracker {
  let items = frozen;

  function seenShare(cells: ArrayLike<number>): number {
    if (cells.length === 0) return 1;
    let cleared = 0;
    for (let i = 0; i < cells.length; i += 1) if (grid.state(cells[i] as number) !== "unseen") cleared += 1;
    return cleared / cells.length;
  }

  function clearedShare(item: Item): number {
    return seenShare(item.card.cells);
  }

  /** Whether stand spot `i` has given what it can (see DONE_STAND_PHOTOS). */
  function given(item: Item, i: number): boolean {
    if ((item.spotPhotos[i] as number) >= DONE_STAND_PHOTOS) return true;
    const last = i === item.card.stands.length - 1;
    return !last && seenShare(item.spotCells[i] as number[]) >= ENOUGH_SHARE;
  }

  /** The first stand spot that has not given what it can; the last one when all have. */
  function currentSpot(item: Item): number {
    const count = item.card.stands.length;
    for (let i = 0; i < count; i += 1) if (!given(item, i)) return i;
    return count - 1;
  }

  function update(item: Item, photo: PhotoInput): void {
    if (item.status !== "open") return;
    const m = photo.camera.cameraToWorld;
    const position: Vec3 = [m[12] as number, m[13] as number, m[14] as number];
    const spot = item.card.stands.findIndex(
      (stand) =>
        Math.hypot(position[0] - stand.eye[0], position[2] - stand.eye[2]) <= STAND_ZONE_M &&
        Math.abs(position[1] - stand.eye[1]) <= STAND_HEIGHT_M,
    );
    if (spot >= 0 && inView(photo.camera, item.card.center))
      item.spotPhotos[spot] = (item.spotPhotos[spot] as number) + 1;
    if (clearedShare(item) >= ENOUGH_SHARE) {
      item.status = "done";
      item.doneBy = "cleared";
    } else if (item.card.stands.every((_, i) => given(item, i))) {
      item.status = "done";
      item.doneBy = "stand_photos";
    }
  }

  return {
    grid,
    addPhoto(photo) {
      grid.addDepth(photo.depth);
      if (items) {
        for (const item of items) update(item, photo);
      } else {
        // Kept only until the list is made: the card photos come from the capture rounds.
        photos.push({
          id: photo.id,
          round: photo.round,
          blur: photo.blur,
          camera: photo.camera,
          depth: smallDepth(photo.depth),
        });
      }
    },
    endCaptureRounds(outline) {
      if (items) throw new Error("The capture rounds already ended");
      grid.setOutline(outline);
      const found = findTargets(grid);
      const cards: GapCard[] = [];
      let noPhoto = 0;
      for (const target of found.targets) {
        if (cards.length === MAX_TARGETS) break;
        const photo = chooseCardPhoto(grid, target, photos);
        if (!photo) {
          noPhoto += 1;
          continue;
        }
        cards.push({ ...target, id: cards.length + 1, photo });
      }
      const overLimit = found.targets.length - cards.length - noPhoto;
      photos.length = 0;
      items = cards.map((card) => ({
        card,
        spotPhotos: card.stands.map(() => 0),
        spotCells: card.stands.map((stand) =>
          [...card.cells].filter((cell) => inClearView(grid, found.states, stand.eye, cell)),
        ),
        status: "open",
        doneBy: null,
      }));
      return {
        cards,
        states: found.states,
        visible: found.visible,
        walkable: found.walkable,
        diagnostics: {
          ...found.diagnostics,
          dropped: { ...found.diagnostics.dropped, noPhoto, overLimit },
        },
      };
    },
    items() {
      if (!items) return [];
      return items.map((item) => ({
        id: item.card.id,
        cleared: clearedShare(item),
        standPhotos: item.spotPhotos.reduce((sum, photos) => sum + photos, 0),
        spot: currentSpot(item),
        status: item.status,
        doneBy: item.doneBy,
      }));
    },
    skip(id) {
      const item = items?.find((entry) => entry.card.id === id);
      if (!item) throw new Error(`No gap item ${id}`);
      if (item.status === "open") item.status = "skipped";
    },
    clone() {
      return makeTracker(
        grid.clone(),
        [...photos],
        items ? items.map((item) => ({ ...item, spotPhotos: [...item.spotPhotos] })) : null,
      );
    },
  };
}
