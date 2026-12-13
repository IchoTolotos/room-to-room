// The room shape the gap tracker needs (grid.ts RoomShape), from the room's measured surfaces: the
// floor's polygon (scan frame, x y z per corner) gives the outline and the floor's height. One
// convention for live capture and replay.

import type { RoomShape } from "./grid";

/** A measured surface in the scan coordinate frame: kind and flat x, y, z corners. */
export type MeasuredSurface = { kind: string; polygon: readonly number[] };

/** The room's floor and outline, or null when no floor with at least three corners was measured. */
export function roomShapeOf(surfaces: readonly MeasuredSurface[]): RoomShape | null {
  const floor = surfaces.find((surface) => surface.kind === "floor" && surface.polygon.length >= 9);
  if (!floor) return null;
  const outline: [number, number][] = [];
  let y = 0;
  for (let i = 0; i + 2 < floor.polygon.length; i += 3) {
    outline.push([floor.polygon[i] as number, floor.polygon[i + 2] as number]);
    y += floor.polygon[i + 1] as number;
  }
  return { floorY: y / outline.length, outline };
}
