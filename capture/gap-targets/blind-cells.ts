// Which never-seen cells a visitor could look into. A blind cell is a
// cell no photo ever looked into that borders space photos looked through: a visitor in the room
// can look into it, the photographer never did. The inside of a closed wardrobe or a mattress is never seen
// either, but it borders only surfaces, so it is not a blind spot. Blind cells count only when a
// visitor standing somewhere in the room can actually see them.

import { CELL_M, type RoomGrid, type Vec3, walkCells } from "./grid";
import { FACE_NEIGHBOURS, FIRST_LAYER, type StateMap } from "./model";

/** And end at 2.0 m: higher than that, nobody films a gap. */
const TOP_M = 2.0;
/** A visitor's eye: crouching to standing. */
const EYE_HEIGHTS_M = [0.5, 0.9, 1.3, 1.6] as const;
/** A visitor looks into a blind spot from at most this far away (horizontally). */
export const VISITOR_REACH_M = 2.5;
/** Walkable floor needs this much free space above it (no surface below this height). */
const HEADROOM_M = 1.7;
/** And this much distance to the nearest surface, in cells (20 cm: half a person's width). */
const CLEARANCE_CELLS = 2;
/** Eyes tried per blind cell before it counts as hidden from every visitor. */
const EYES_PER_CELL = 64;

export function stateMap(grid: RoomGrid): StateMap {
  const states = new Uint8Array(grid.hits.length);
  for (let cell = 0; cell < states.length; cell += 1) {
    const state = grid.state(cell);
    states[cell] = state === "surface" ? 2 : state === "empty" ? 1 : 0;
  }
  return states;
}

function touchesEmpty(grid: RoomGrid, states: StateMap, cell: number): boolean {
  return FACE_NEIGHBOURS.some((step) => {
    const next = grid.neighbour(cell, step);
    return next >= 0 && states[next] === 1;
  });
}

/** Never-seen cells inside the room, up to 2.0 m, that border a cell photos looked through. */
export function blindCells(grid: RoomGrid, states: StateMap): Int32Array {
  const out: number[] = [];
  const { start, end } = grid.layerCells(FIRST_LAYER, Math.min(grid.ny - 1, Math.floor(TOP_M / CELL_M)));
  for (let cell = start; cell < end; cell += 1) {
    if (states[cell] !== 0 || !grid.inside[grid.columnOf(cell)]) continue;
    if (touchesEmpty(grid, states, cell)) out.push(cell);
  }
  return Int32Array.from(out);
}

/** Per column: whether a surface stands in it up to head height, and whether photos mostly looked through it. */
function columnHeadroom(
  grid: RoomGrid,
  states: StateMap,
  ix: number,
  iz: number,
): { surface: boolean; open: boolean } {
  const head = Math.min(grid.ny - 1, Math.round(HEADROOM_M / CELL_M));
  let empty = 0;
  let surface = false;
  for (let iy = FIRST_LAYER; iy <= head; iy += 1) {
    const state = states[grid.index(ix, iy, iz)];
    if (state === 2) surface = true;
    else if (state === 1) empty += 1;
  }
  return { surface, open: empty * 2 >= head - FIRST_LAYER + 1 };
}

/** Whether no blocked column lies within the clearance of (ix, iz). */
function clearAround(grid: RoomGrid, blocked: Uint8Array, ix: number, iz: number): boolean {
  const r = CLEARANCE_CELLS;
  for (let dz = -r; dz <= r; dz += 1) {
    for (let dx = -r; dx <= r; dx += 1) {
      if (dx * dx + dz * dz > r * r) continue;
      const x = ix + dx;
      const z = iz + dz;
      if (!grid.contains(x, 0, z) || blocked[grid.column(x, z)]) return false;
    }
  }
  return true;
}

/** Floor columns a visitor can stand on: inside, headroom free of surfaces, mostly looked through, 20 cm from any surface. */
export function walkableColumns(grid: RoomGrid, states: StateMap): Uint8Array {
  const blocked = new Uint8Array(grid.nx * grid.nz);
  const open = new Uint8Array(grid.nx * grid.nz);
  grid.forEachColumn(({ index, ix, iz }) => {
    const headroom = columnHeadroom(grid, states, ix, iz);
    blocked[index] = headroom.surface || !grid.inside[index] ? 1 : 0;
    open[index] = headroom.open ? 1 : 0;
  });
  const walkable = new Uint8Array(grid.nx * grid.nz);
  grid.forEachColumn(({ index, ix, iz }) => {
    if (open[index] && !blocked[index]) walkable[index] = clearAround(grid, blocked, ix, iz) ? 1 : 0;
  });
  return walkable;
}

export type Eye = { position: Vec3; heightM: number; column: number };

/**
 * Visitor eyes: every second walkable column (20 cm apart) at each eye height, counted on the scan
 * frame's fixed lattice, so a grid started elsewhere (the phone's, wider) picks the same columns.
 */
export function visitorEyes(grid: RoomGrid, walkable: Uint8Array): Eye[] {
  const eyes: Eye[] = [];
  grid.forEachColumn(({ index, x, z, ix, iz }) => {
    if (Math.abs(ix + grid.lattice[0]) % 2 !== 0 || Math.abs(iz + grid.lattice[1]) % 2 !== 0) return;
    if (!walkable[index]) return;
    for (const heightM of EYE_HEIGHTS_M)
      eyes.push({ position: [x, grid.floorY + heightM, z], heightM, column: index });
  });
  return eyes;
}

/** Whether nothing measured as a surface lies between the eye and the cell's centre. */
export function inClearView(grid: RoomGrid, states: StateMap, eye: Vec3, cell: number): boolean {
  const target = grid.center(cell);
  return walkCells(
    grid,
    eye,
    [target[0] - eye[0], target[1] - eye[1], target[2] - eye[2]],
    (visited) => visited === cell || states[visited] !== 2,
  );
}

/** A fixed, well-spread order of the eyes near a point: same input, same order, every run. */
export function eyesNear(eyes: readonly Eye[], point: Vec3): Eye[] {
  const near = eyes.filter(
    (eye) => Math.hypot(eye.position[0] - point[0], eye.position[2] - point[2]) <= VISITOR_REACH_M,
  );
  if (near.length <= EYES_PER_CELL) return near;
  // Stride through the list so the tried eyes spread over spots and heights.
  const stride = near.length / EYES_PER_CELL;
  return Array.from({ length: EYES_PER_CELL }, (_, i) => near[Math.floor(i * stride)] as Eye);
}

/** The blind cells some visitor eye within reach can see. */
export function visibleBlindCells(
  grid: RoomGrid,
  states: StateMap,
  blind: Int32Array,
  eyes: readonly Eye[],
): Int32Array {
  const out: number[] = [];
  for (const cell of blind) {
    const seen = eyesNear(eyes, grid.center(cell)).some((eye) =>
      inClearView(grid, states, eye.position, cell),
    );
    if (seen) out.push(cell);
  }
  return Int32Array.from(out);
}
