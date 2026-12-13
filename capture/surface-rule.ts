// Weigh a surface patch by incidence angle and the parallax between views.

// - A photo views a wall patch fully (weight 1) facing it within MAX_INCIDENCE_DEGREES of its
//   normal, at a graze (GRAZING_VIEW_WEIGHT) up to MAX_GRAZING_DEGREES, and not at all beyond.
//   A floor or ceiling patch is viewed fully from any photo that shows it.
// - A view is where its camera stood relative to the patch (`offset`, camera minus patch centre, in
//   any one frame). A photo from the same spot as a view the patch has (sameSpot) adds no view; it
//   only raises that view's weight when it sees the patch better.
// - A patch is covered once its views weigh MIN_VIEWS together and two of them are a stereo pair
//   (widePair): their rays meet at the patch at MIN_PARALLAX_DEG, or, for a patch further than
//   about 2.9 m, at the smaller angle MIN_BASELINE_M makes there. What positioning and depth need
//   from two views is that angle (the triangulation angle; depth error grows as it shrinks), not a
//   distance on the floor: 0.3 m makes 6° at 2.9 m, the angle a camera 1 m from a bathroom wall
//   gets from 10 cm. So a small room is covered by the movement it allows (a short step, the phone
//   held out while turning, raised or lowered), a far patch still needs its 0.3 m across its ray,
//   and a step straight towards a patch, which never showed it from a second angle, no longer counts.

/** Wall and floor patches are this wide (metres). */
export const SURFACE_CELL = 0.25;
/** A patch is covered once its views weigh this much together... */
export const MIN_VIEWS = 2;
/**
 * ...and two of its views form a stereo pair: their rays meet at the patch at this angle (degrees)...
 * Calibrated on the old rule's 0.3 m at the distance a normal room's walls are photographed from
 * (about 3 m): 6° is what it asked there.
 */
export const MIN_PARALLAX_DEG = 6;
/** ...or at the angle this baseline makes at the patch, when that is less (patches further than about 2.9 m). */
export const MIN_BASELINE_M = 0.3;
/**
 * A stereo pair's cameras stand at least this far apart (metres): below it, the phone's own pose
 * noise (a centimetre or so) is a sizeable part of the baseline. It decides only for patches closer
 * than about 0.5 m.
 */
export const MIN_SEPARATION_M = 0.05;
/** Two views whose rays meet at less than this share of the pair's angle stand on the same spot (photos taken turning on the spot). */
export const SAME_SPOT_SHARE = 1 / 3;
/** A patch further than this from a photo is not judged by it (metres). */
export const MAX_VIEW_DISTANCE = 6;
/** A wall patch seen within this angle (degrees from its normal) is a full view. */
export const MAX_INCIDENCE_DEGREES = 78;
/** A wall patch seen flatter than MAX_INCIDENCE_DEGREES, up to this angle, is a grazing view... */
export const MAX_GRAZING_DEGREES = 85;
/** ...which weighs this much of a full view. */
export const GRAZING_VIEW_WEIGHT = 0.5;

const FULL_COS = Math.cos((MAX_INCIDENCE_DEGREES * Math.PI) / 180);
const GRAZING_COS = Math.cos((MAX_GRAZING_DEGREES * Math.PI) / 180);

/** Where a photo's camera stood relative to a patch: camera minus patch centre (metres, any one frame). */
export type ViewOffset = readonly [number, number, number];

/** One view of a patch: where the photo stood relative to it and what it weighs (GRAZING_VIEW_WEIGHT or 1). */
export type SpotView = { offset: ViewOffset; weight: number };

const DEG = Math.PI / 180;

/**
 * What a photo's view of a patch weighs: `facingCos` is the cosine between the patch's normal and
 * the direction to the camera. 0 is no view.
 */
export function viewWeight(kind: "wall" | "floor" | "ceiling", facingCos: number): number {
  if (facingCos <= 0) return 0;
  if (kind !== "wall" || facingCos >= FULL_COS) return 1;
  return facingCos >= GRAZING_COS ? GRAZING_VIEW_WEIGHT : 0;
}

/** Two views' geometry at their patch: the angle their rays meet at, the angle a stereo pair needs there, and the cameras' distance apart. */
function pairGeometry(
  a: ViewOffset,
  b: ViewOffset,
): { parallaxDeg: number; neededDeg: number; separation: number } {
  const lengthA = Math.hypot(a[0], a[1], a[2]);
  const lengthB = Math.hypot(b[0], b[1], b[2]);
  const separation = Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
  if (lengthA === 0 || lengthB === 0) return { parallaxDeg: 0, neededDeg: MIN_PARALLAX_DEG, separation };
  const cos = (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]) / (lengthA * lengthB);
  const parallaxDeg = Math.acos(Math.max(-1, Math.min(1, cos))) / DEG;
  const distance = (lengthA + lengthB) / 2;
  const neededDeg = Math.min(MIN_PARALLAX_DEG, Math.atan(MIN_BASELINE_M / distance) / DEG);
  return { parallaxDeg, neededDeg, separation };
}

/** Whether two views of a patch stand on the same spot for it: their rays barely differ. */
export function sameSpot(a: ViewOffset, b: ViewOffset): boolean {
  const { parallaxDeg, neededDeg } = pairGeometry(a, b);
  return parallaxDeg < neededDeg * SAME_SPOT_SHARE;
}

/** Whether two views of a patch are a stereo pair (see the rule at the top). */
export function widePair(a: ViewOffset, b: ViewOffset): boolean {
  const { parallaxDeg, neededDeg, separation } = pairGeometry(a, b);
  return parallaxDeg >= neededDeg && separation >= MIN_SEPARATION_M;
}

/**
 * Adds a view to a patch's views, by the same-spot rule: a new position joins; a known one keeps
 * the higher weight. Returns whether the views changed.
 */
export function addView<View extends SpotView>(views: View[], view: View): boolean {
  if (view.weight <= 0) return false;
  const known = views.find(({ offset }) => sameSpot(offset, view.offset));
  if (!known) {
    views.push({ ...view });
    return true;
  }
  if (view.weight <= known.weight) return false;
  known.weight = view.weight;
  return true;
}

/** The views' summed weight. */
export function viewsWeight(views: readonly SpotView[]): number {
  return views.reduce((sum, view) => sum + view.weight, 0);
}

/** Whether two of the views are a stereo pair (widePair). */
export function wideBaseline(views: readonly SpotView[]): boolean {
  for (let a = 0; a < views.length; a += 1) {
    for (let b = a + 1; b < views.length; b += 1) {
      if (widePair((views[a] as SpotView).offset, (views[b] as SpotView).offset)) return true;
    }
  }
  return false;
}

/** Whether the views cover their patch: MIN_VIEWS of weight, two of them a stereo pair. */
export function viewsCover(views: readonly SpotView[]): boolean {
  return viewsWeight(views) >= MIN_VIEWS && wideBaseline(views);
}
