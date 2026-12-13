// SVG paths for a hidden surface, the suggested camera position and a direction arrow.

import type { CardPhoto } from "./card-photo";

export const CARD_YELLOW = "#ffd34d";
export const CARD_INK = "#1a1a1a";
/** Dim the rest just enough that the outlined place stands out; the room stays readable. */
export const CARD_DIM = 0.3;
/** Points outside the photo (a stand spot below the frame) are drawn this far inside its edge (share of the size). */
const EDGE_INSET = 0.06;

type Box = { x0: number; y0: number; x1: number; y1: number; radius: number };
type Point = readonly [number, number];

export type CardTag = {
  x: number;
  y: number;
  width: number;
  height: number;
  fontSize: number;
  /** Where the word's baseline middle sits. */
  textX: number;
  textY: number;
};

export type CardPicture = {
  width: number;
  height: number;
  stroke: number;
  /** Dash and gap lengths of the outline. */
  dash: [number, number];
  /** The dimmed area: the whole picture less the outline's box (fill rule evenodd). */
  dimPath: string;
  outlinePath: string;
  /** The stand ring, closed; null when the photo does not see that floor. */
  ringPath: string | null;
  /** The arrow's line and its head (filled); null when there is none. */
  arrow: { line: string; head: string } | null;
  tag: CardTag;
};

const f = (value: number): string => value.toFixed(1);

/** The place's padded box: the outline's hull bounds, a little padding, rounded corners. */
function placeBox(photo: CardPhoto, width: number, height: number, inset: number): Box {
  const us = photo.outline.map((p) => p[0] * width);
  const vs = photo.outline.map((p) => p[1] * height);
  const pad = 0.035 * Math.min(width, height);
  const x0 = Math.max(inset, Math.min(...us) - pad);
  const y0 = Math.max(inset, Math.min(...vs) - pad);
  const x1 = Math.min(width - inset, Math.max(...us) + pad);
  const y1 = Math.min(height - inset, Math.max(...vs) + pad);
  return { x0, y0, x1, y1, radius: Math.min(width / 57, (x1 - x0) / 4, (y1 - y0) / 4) };
}

function roundedPath(b: Box): string {
  const r = f(b.radius);
  return `M${f(b.x0 + b.radius)} ${f(b.y0)} H${f(b.x1 - b.radius)} A${r} ${r} 0 0 1 ${f(b.x1)} ${f(b.y0 + b.radius)} V${f(b.y1 - b.radius)} A${r} ${r} 0 0 1 ${f(b.x1 - b.radius)} ${f(b.y1)} H${f(b.x0 + b.radius)} A${r} ${r} 0 0 1 ${f(b.x0)} ${f(b.y1 - b.radius)} V${f(b.y0 + b.radius)} A${r} ${r} 0 0 1 ${f(b.x0 + b.radius)} ${f(b.y0)} Z`;
}

/** A filled head at `tip`, pointing away from `from`. */
function head(from: Point, tip: Point, size: number): string {
  const angle = Math.atan2(tip[1] - from[1], tip[0] - from[0]);
  const corner = (turn: number): string =>
    `${f(tip[0] - size * Math.cos(angle + turn))} ${f(tip[1] - size * Math.sin(angle + turn))}`;
  return `M${f(tip[0])} ${f(tip[1])} L${corner(0.5)} L${corner(-0.5)} Z`;
}

/** The word's tag above the place (below it when there is no room). */
function tagOf(word: string, width: number, height: number, box: Box): CardTag {
  const fontSize = Math.round(width / 34);
  const gap = width / 130;
  const tagWidth = fontSize * (0.62 * word.length + 1.4);
  const tagHeight = fontSize * 1.6;
  const above = box.y0 - tagHeight - gap >= gap;
  const y = above ? box.y0 - tagHeight - gap : Math.min(height - tagHeight - gap, box.y1 + gap);
  const x = Math.min(width - tagWidth - gap, Math.max(gap, (box.x0 + box.x1) / 2 - tagWidth / 2));
  return {
    x,
    y,
    width: tagWidth,
    height: tagHeight,
    fontSize,
    textX: x + tagWidth / 2,
    textY: y + tagHeight * 0.7,
  };
}

/**
 * Where the camera has to go. From the other side: an arc over the place and its tag to the far
 * side. Otherwise the camera's last arm's length into the place, only where the photo sees its tip
 * (card-photo.ts). Ends kept inside the picture.
 */
function arrowOf(
  photo: CardPhoto,
  size: { width: number; height: number; stroke: number },
  box: Box,
  above: number,
): CardPicture["arrow"] {
  const { width, height, stroke } = size;
  if (photo.otherSide) {
    const top = Math.max(stroke, above - 1.5 * (box.y0 - above));
    const start: Point = [box.x0 - 10, box.y0 + 20];
    const end: Point = [box.x1 + 10, box.y0 + 10];
    const line = `M${f(start[0])} ${f(start[1])} C${f(start[0])} ${f(top)}, ${f(end[0])} ${f(top)}, ${f(end[0])} ${f(end[1])}`;
    return { line, head: head([end[0], top], end, stroke * 3) };
  }
  const path = photo.stand.path;
  if (!path) return null;
  const clamp = (value: number, extent: number): number =>
    Math.min((1 - EDGE_INSET) * extent, Math.max(EDGE_INSET * extent, value));
  const from: Point = [clamp(path.from[0] * width, width), clamp(path.from[1] * height, height)];
  const to: Point = [clamp(path.to[0] * width, width), clamp(path.to[1] * height, height)];
  return {
    line: `M${f(from[0])} ${f(from[1])} L${f(to[0])} ${f(to[1])}`,
    head: head(from, to, stroke * 3),
  };
}

/** The card picture at `width` x `height` pixels, with the word on its tag. */
export function cardPicture(photo: CardPhoto, word: string, width: number, height: number): CardPicture {
  const stroke = Math.max(2, width / 220);
  const box = placeBox(photo, width, height, stroke);
  const tag = tagOf(word, width, height, box);
  const ring = photo.stand.ring.map((p) => `${f(p[0] * width)} ${f(p[1] * height)}`);
  return {
    width,
    height,
    stroke,
    dash: [stroke * 3, stroke * 2],
    dimPath: `M0 0 H${f(width)} V${f(height)} H0 Z ${roundedPath(box)}`,
    outlinePath: roundedPath(box),
    ringPath: ring.length > 0 ? `M${ring.join(" L")} Z` : null,
    arrow: arrowOf(photo, { width, height, stroke }, box, Math.min(tag.y, box.y0)),
    tag,
  };
}
