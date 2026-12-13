// What a card says, from one source: the place word from the place's
// geometry seen from its stand spot, the posture from the stand spot's eye height, the look from
// the angle between the eye and the place. The app's texts and the card picture's word are chosen
// from these keys only, so the instruction can never contradict the stand spot.

import type { Vec3 } from "./grid";
import type { GapTarget, Posture, StandSpot } from "./model";

/** Where the place is: under something, beside something, low on the floor. */
export type PlaceWord = "under" | "beside" | "floor";
export type Look = "level" | "down";
/** The one word on the card picture: under it, behind something in the picture, beside it, on the floor. */
export type PictureWord = "under" | "behind" | "beside" | "floor";

export type CardWording = { place: PlaceWord; posture: Posture; look: Look };

/**
 * A level phone sees about 28 degrees above and below the horizon (57 degrees across in landscape);
 * a place within this angle of the horizon sits in a level frame with room to spare.
 */
export const LEVEL_LOOK_DEG = 20;
/** A place that ends this low is on the floor. */
const FLOOR_TOP_M = 0.4;

/** Degrees the eye looks down to reach the point (negative: up). */
export function lookDownDeg(eye: Vec3, point: Vec3): number {
  const horizontal = Math.hypot(point[0] - eye[0], point[2] - eye[2]);
  return (Math.atan2(eye[1] - point[1], horizontal) * 180) / Math.PI;
}

/**
 * The words for filming the place from one of its stand spots: "under" when the place lies under
 * something (GapTarget.under, from its cells), else floor or beside by its top; the posture and the
 * look from that stand spot.
 */
export function cardWording(
  target: Pick<GapTarget, "under" | "topHeightM" | "center">,
  stand: StandSpot,
): CardWording {
  const posture = stand.posture;
  const look: Look = lookDownDeg(stand.eye, target.center) > LEVEL_LOOK_DEG ? "down" : "level";
  if (target.under) return { place: "under", posture, look };
  return { place: target.topHeightM <= FLOOR_TOP_M ? "floor" : "beside", posture, look };
}

/** The word on the picture: under, else behind when most of the place is hidden behind something nearer in it, else beside or floor. */
export function pictureWord(wording: CardWording, hidden: boolean): PictureWord {
  if (wording.place === "under") return "under";
  if (hidden) return "behind";
  return wording.place;
}
