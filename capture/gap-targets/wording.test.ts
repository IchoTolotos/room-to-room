import { describe, expect, test } from "vitest";

import { type StandSpot } from "./model";
import { cardWording, LEVEL_LOOK_DEG, lookDownDeg, pictureWord } from "./wording";

// The card's words come from one source: the place word from the place's cells, the posture from
// the stand spot's eye height, the look from the angle to the place, the picture word from what the
// card photo shows. They must never disagree.

describe("card words", () => {
  test.each([
    // under, top, posture, eye, place middle -> place word, look
    {
      under: true,
      top: 0.6,
      posture: "crouch",
      eye: [0, 0.5, 1],
      at: [0, 0.3, 0],
      place: "under",
      look: "level",
    },
    {
      under: true,
      top: 0.6,
      posture: "hip",
      eye: [0, 0.9, 0.6],
      at: [0, 0.3, 0],
      place: "under",
      look: "down",
    },
    // The place lies under something even when a standing photographer sees into it from far enough away.
    {
      under: true,
      top: 0.6,
      posture: "stand",
      eye: [0, 1.3, 1],
      at: [0, 0.3, 0],
      place: "under",
      look: "down",
    },
    {
      under: false,
      top: 0.3,
      posture: "stand",
      eye: [0, 1.3, 1.5],
      at: [0, 0.2, 0],
      place: "floor",
      look: "down",
    },
    {
      under: false,
      top: 0.9,
      posture: "hip",
      eye: [0, 0.9, 1],
      at: [0, 0.6, 0],
      place: "beside",
      look: "level",
    },
  ] as const)(
    "the words follow the place and the stand spot: $posture at $eye for a place at $at says $place, $look",
    ({ under, top, posture, eye, at, place, look }) => {
      const stand: StandSpot = { eye: [...eye], eyeHeightM: eye[1], posture, sees: 1 };
      const wording = cardWording({ under, topHeightM: top, center: [...at] }, stand);

      expect(wording).toEqual({ place, posture, look });
      // The look always matches the angle to the place.
      expect(wording.look === "down").toBe(lookDownDeg([...eye], [...at]) > LEVEL_LOOK_DEG);
    },
  );

  test.each([
    // place word, hidden in the picture -> picture word
    { place: "under", hidden: true, word: "under" },
    { place: "under", hidden: false, word: "under" },
    { place: "beside", hidden: true, word: "behind" },
    { place: "floor", hidden: true, word: "behind" },
    { place: "beside", hidden: false, word: "beside" },
    { place: "floor", hidden: false, word: "floor" },
  ] as const)(
    "the picture says $word for a place $place that is hidden: $hidden",
    ({ place, hidden, word }) => {
      expect(pictureWord({ place, posture: "stand", look: "level" }, hidden)).toBe(word);
    },
  );
});
