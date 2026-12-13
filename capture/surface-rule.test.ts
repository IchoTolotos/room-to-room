import { describe, expect, test } from "vitest";

import {
  addView,
  GRAZING_VIEW_WEIGHT,
  MIN_BASELINE_M,
  MIN_PARALLAX_DEG,
  MIN_SEPARATION_M,
  type SpotView,
  type ViewOffset,
  viewsCover,
  viewWeight,
  widePair,
} from "./surface-rule";

const facing = (degrees: number): number => Math.cos((degrees * Math.PI) / 180);
const tan = (degrees: number): number => Math.tan((degrees * Math.PI) / 180);

/** A camera `distance` metres in front of the patch (along +z), `across` metres to its side. */
const at = (distance: number, across = 0, up = 0): ViewOffset => [across, up, distance];

/** Views from cameras `distance` in front of the patch, each `step` metres to the side of the last. */
function views(weights: number[], step = MIN_BASELINE_M, distance = 3): SpotView[] {
  const list: SpotView[] = [];
  weights.forEach((weight, index) => addView(list, { offset: at(distance, index * step), weight }));
  return list;
}

describe("a view's weight", () => {
  test("a wall seen within 78° is a full view, up to 85° a grazing one, beyond that none", () => {
    expect(viewWeight("wall", facing(0))).toBe(1);
    expect(viewWeight("wall", facing(77.9))).toBe(1);
    expect(viewWeight("wall", facing(78.5))).toBe(GRAZING_VIEW_WEIGHT);
    expect(viewWeight("wall", facing(84.9))).toBe(GRAZING_VIEW_WEIGHT);
    expect(viewWeight("wall", facing(85.5))).toBe(0);
    expect(viewWeight("wall", facing(95))).toBe(0);
  });

  test("the floor and the ceiling are seen fully at any angle in front of them", () => {
    expect(viewWeight("floor", facing(88))).toBe(1);
    expect(viewWeight("ceiling", facing(88))).toBe(1);
    expect(viewWeight("floor", facing(95))).toBe(0);
  });
});

describe("when a patch is covered", () => {
  test("two full views from two spots", () => {
    expect(viewsCover(views([1, 1]))).toBe(true);
  });

  test("not one full and one grazing view", () => {
    expect(viewsCover(views([1, GRAZING_VIEW_WEIGHT]))).toBe(false);
  });

  test("one full and two grazing views from spread spots", () => {
    expect(viewsCover(views([1, GRAZING_VIEW_WEIGHT, GRAZING_VIEW_WEIGHT]))).toBe(true);
  });

  test("four grazing views, but not three", () => {
    expect(
      viewsCover(
        views([GRAZING_VIEW_WEIGHT, GRAZING_VIEW_WEIGHT, GRAZING_VIEW_WEIGHT, GRAZING_VIEW_WEIGHT], 0.15),
      ),
    ).toBe(true);
    expect(viewsCover(views([GRAZING_VIEW_WEIGHT, GRAZING_VIEW_WEIGHT, GRAZING_VIEW_WEIGHT]))).toBe(false);
  });

  test("never from one spot, whatever the views weigh", () => {
    expect(
      viewsCover([
        { offset: at(3), weight: 1 },
        { offset: at(3, MIN_BASELINE_M - 0.05), weight: 1 },
      ]),
    ).toBe(false);
  });
});

describe("a stereo pair: the angle at the patch, not the metres on the floor", () => {
  test("a far patch keeps needing MIN_BASELINE_M across its ray", () => {
    expect(widePair(at(5), at(5, MIN_BASELINE_M))).toBe(true);
    expect(widePair(at(5), at(5, MIN_BASELINE_M - 0.03))).toBe(false);
  });

  test("a near patch needs only the baseline that makes MIN_PARALLAX_DEG at its distance", () => {
    // A bathroom wall 1 m away: 0.3 m would be 17°; 6° is 10.5 cm.
    const needed = tan(MIN_PARALLAX_DEG);
    expect(widePair(at(1), at(1, needed + 0.005))).toBe(true);
    expect(widePair(at(1), at(1, needed - 0.01))).toBe(false);
    expect(
      viewsCover([
        { offset: at(1), weight: 1 },
        { offset: at(1, 0.12), weight: 1 },
      ]),
    ).toBe(true);
  });

  test("raising or lowering the phone counts like a step aside", () => {
    expect(widePair(at(1.2), at(1.2, 0, 0.15))).toBe(true);
  });

  test("a step straight towards the patch shows it from no second angle", () => {
    expect(widePair(at(3), at(2.5))).toBe(false);
  });

  test("very close, the cameras still stand MIN_SEPARATION_M apart", () => {
    // 0.3 m from the wall, 4 cm is 7.6°: within the phone's own pose noise.
    expect(widePair(at(0.3), at(0.3, MIN_SEPARATION_M - 0.01))).toBe(false);
    expect(widePair(at(0.3), at(0.3, MIN_SEPARATION_M + 0.005))).toBe(true);
  });
});

describe("photos from the same spot", () => {
  test("add no view; a better one raises that spot's weight", () => {
    const list = views([GRAZING_VIEW_WEIGHT, 1]);
    expect(addView(list, { offset: at(3, 0.05), weight: GRAZING_VIEW_WEIGHT })).toBe(false);
    expect(viewsCover(list)).toBe(false);
    expect(addView(list, { offset: at(3, 0.05), weight: 1 })).toBe(true);
    expect(list).toHaveLength(2);
    expect(list[0]?.weight).toBe(1);
    expect(viewsCover(list)).toBe(true);
  });

  test("a worse view from a known spot lowers nothing", () => {
    const list = views([1]);
    expect(addView(list, { offset: at(3), weight: GRAZING_VIEW_WEIGHT })).toBe(false);
    expect(list).toEqual([{ offset: at(3), weight: 1 }]);
  });

  test("near a wall, a few centimetres are a new spot", () => {
    const list = views([1], 0, 0.8);
    expect(addView(list, { offset: at(0.8, 0.04), weight: 1 })).toBe(true);
  });
});
