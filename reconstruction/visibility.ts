// What each photo of a draft saw: the 3D cells its own depth put points in. Measured from depth, so
// a surface hidden behind a fridge is not counted as seen. The full scan's photo choice uses it to
// make sure every surface is in enough chosen photos, from more than one direction.
//
// Cells are VISIBILITY_CELL posing units wide; the choice merges them into coarser cells to suit
// the scan's own scale (the reconstruction's units are only roughly metres). A cell is packed into
// one integer: 10 bits per axis around the origin, so cells within ±512 of it (±102 units) fit.
// Points further out are stray depth (through a window, say) and are not counted.

import { ScanDataError } from "./scan-data-error";

export const VISIBILITY_CELL = 0.2;
/** A photo counts as seeing a cell once this many of its sampled points fall in it. */
export const MIN_POINTS_PER_CELL = 6;
const AXIS_BITS = 10;
const AXIS_OFFSET = 1 << (AXIS_BITS - 1);
const AXIS_MASK = (1 << AXIS_BITS) - 1;

export function packCell(i: number, j: number, k: number): number | null {
  const a = i + AXIS_OFFSET;
  const b = j + AXIS_OFFSET;
  const c = k + AXIS_OFFSET;
  if (a < 0 || b < 0 || c < 0 || a > AXIS_MASK || b > AXIS_MASK || c > AXIS_MASK) return null;
  return a * (1 << (2 * AXIS_BITS)) + b * (1 << AXIS_BITS) + c;
}

export function unpackCell(cell: number): [number, number, number] {
  return [
    Math.floor(cell / (1 << (2 * AXIS_BITS))) - AXIS_OFFSET,
    (Math.floor(cell / (1 << AXIS_BITS)) & AXIS_MASK) - AXIS_OFFSET,
    (cell & AXIS_MASK) - AXIS_OFFSET,
  ];
}

/** The cells merged `factor` to a side (factor 2: eight cells become one). */
export function coarsenCells(cells: ArrayLike<number>, factor: number): number[] {
  if (factor === 1) return Array.from(cells);
  const out = new Set<number>();
  for (let index = 0; index < cells.length; index += 1) {
    const [i, j, k] = unpackCell(cells[index] as number);
    out.add(packCell(Math.floor(i / factor), Math.floor(j / factor), Math.floor(k / factor)) as number);
  }
  return [...out];
}

/** One photo's view, accumulated point by point. */
export class FrameView {
  private counts = new Map<number, number>();
  private distances: number[] = [];

  constructor(private readonly position: [number, number, number]) {}

  addPoint(x: number, y: number, z: number): void {
    this.distances.push(Math.hypot(x - this.position[0], y - this.position[1], z - this.position[2]));
    const cell = packCell(
      Math.floor(x / VISIBILITY_CELL),
      Math.floor(y / VISIBILITY_CELL),
      Math.floor(z / VISIBILITY_CELL),
    );
    if (cell !== null) this.counts.set(cell, (this.counts.get(cell) ?? 0) + 1);
  }

  /** The cells seen (sorted) and the median distance to what the photo saw (0 if it saw nothing). */
  result(): { cells: number[]; depth: number } {
    const cells = [...this.counts].filter(([, count]) => count >= MIN_POINTS_PER_CELL).map(([cell]) => cell);
    const sorted = Float64Array.from(this.distances).sort();
    const depth = sorted.length === 0 ? 0 : (sorted[Math.floor(sorted.length / 2)] as number);
    return { cells: cells.sort((a, b) => a - b), depth: Math.round(depth * 1000) / 1000 };
  }
}

/** Every photo's cells as one object: a photo count, then per photo its cell count and cells. */
export function encodeVisibility(frames: ReadonlyArray<ArrayLike<number>>): Uint8Array {
  const total = frames.reduce((sum, cells) => sum + 1 + cells.length, 1);
  const out = new Uint32Array(total);
  out[0] = frames.length;
  let offset = 1;
  for (const cells of frames) {
    out[offset] = cells.length;
    for (let index = 0; index < cells.length; index += 1) out[offset + 1 + index] = cells[index] as number;
    offset += 1 + cells.length;
  }
  return new Uint8Array(out.buffer);
}

export function decodeVisibility(bytes: Uint8Array): Uint32Array[] {
  if (bytes.byteLength % 4 !== 0 || bytes.byteLength < 4)
    throw new ScanDataError("The visibility object is truncated");
  const words = new Uint32Array(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength));
  const frames: Uint32Array[] = [];
  let offset = 1;
  for (let frame = 0; frame < (words[0] as number); frame += 1) {
    const count = words[offset];
    if (count === undefined || offset + 1 + count > words.length)
      throw new ScanDataError("The visibility object is truncated");
    frames.push(words.subarray(offset + 1, offset + 1 + count));
    offset += 1 + count;
  }
  if (offset !== words.length) throw new ScanDataError("The visibility object holds trailing data");
  return frames;
}
