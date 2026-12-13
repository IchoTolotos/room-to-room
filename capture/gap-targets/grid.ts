// Each 10 cm voxel has hit, free or unknown evidence. End a free-space ray just short of
// its measured depth so small pose errors do not erase the surface itself.

export type Vec3 = [number, number, number];

/** Depth in metres along the camera axis, row-major from the top-left (0 or NaN: none); confidence 0 low, 1 medium, 2 high. */
export type DepthMap = {
  width: number;
  height: number;
  /** Of the depth map, in its pixels; (0, 0) is the first pixel's top-left corner. */
  intrinsics: { fx: number; fy: number; cx: number; cy: number };
  /** Column-major 4x4, the depth's camera (x right, y up, looking along -z) in the scan frame. */
  cameraToWorld: readonly number[];
  depth: Float32Array;
  confidence: Uint8Array;
};

/** The room the phone measured: the floor's height and its outline on the floor, both in the scan frame (y up). */
export type RoomShape = { floorY: number; outline: readonly (readonly [number, number])[] };

export const CELL_M = 0.1;
/** Cells reach this far above the floor; a photographer never films higher than this for a gap. */
export const GRID_TOP_M = 2.1;
/** The outline is widened by this so the walls' own cells are inside the grid. */
export const OUTLINE_MARGIN_M = 0.3;

/** A ray stops this far before the surface it measured: ARKit wanders 2–6 cm, so this never carves a real surface. */
export const RAY_STOP_SHORT_M = 0.12;
const MIN_DEPTH_M = 0.15;
const MAX_DEPTH_M = 5;
/** Every second depth pixel lands as a point (about 12,000 per photo). */
export const POINT_STRIDE = 2;
/** Every fourth depth pixel is traced as a ray (about 3,000 per photo). */
const RAY_STRIDE = 4;

export type CellState = "surface" | "empty" | "unseen";

/** A floor square of the grid: its index, its centre (x, z) and its cell coordinates. */
export type Column = { index: number; x: number; z: number; ix: number; iz: number };

/**
 * The lattice line (in cells) at or below a coordinate. Values within a millionth of a cell above a
 * line count as on it, so float noise in a margin (0.3 / 0.1) never adds a column.
 */
function latticeBelow(value: number): number {
  return Math.floor(value / CELL_M + 1e-6);
}

export class RoomGrid {
  readonly nx: number;
  readonly ny: number;
  readonly nz: number;
  /** World position of cell (0, 0, 0)'s low corner. Cell layer 0 holds the floor itself. */
  readonly origin: Vec3;
  /** Column 0's place on the scan frame's fixed lattice (x and z, in cells): `origin` / CELL_M. */
  readonly lattice: readonly [number, number];
  readonly floorY: number;
  /** The room's outline on the floor (x, z), as RoomPlan measured it (`setOutline` replaces it). */
  outline: readonly (readonly [number, number])[];
  /** Photos whose depth points landed in the cell. */
  readonly hits: Uint16Array;
  /** Photos whose depth rays passed through the cell. */
  readonly passes: Uint16Array;
  /** 1 where the cell's column lies inside the room outline. */
  inside: Uint8Array;
  private readonly hitStamp: Int32Array;
  private readonly passStamp: Int32Array;
  private photoCount = 0;

  /**
   * The grid's cells reach `marginM` beyond the outline's bounds: OUTLINE_MARGIN_M for a room
   * whose outline is final, more for a room still being measured (the scan app), so photos taken
   * before the outline grew keep their evidence (`setOutline`).
   */
  constructor(room: RoomShape, marginM: number) {
    if (!(marginM >= OUTLINE_MARGIN_M)) throw new Error("The grid must reach past the walls' own cells");
    const bounds = outlineBounds(room.outline);
    this.floorY = room.floorY;
    this.outline = room.outline;
    // x and z start on the scan frame's fixed CELL_M lattice, whatever the outline and margin: a
    // grid started at RoomPlan's first outline (the phone) and one at the final outline (the
    // replay) put their cells in the same places. Height stays relative to the floor (layer 0
    // holds it): the rules measure heights above it.
    const lowX = latticeBelow(bounds.minX - marginM);
    const lowZ = latticeBelow(bounds.minZ - marginM);
    this.origin = [lowX * CELL_M, room.floorY - CELL_M / 2, lowZ * CELL_M];
    this.lattice = [lowX, lowZ];
    this.nx = Math.ceil((bounds.maxX + marginM) / CELL_M - lowX);
    this.nz = Math.ceil((bounds.maxZ + marginM) / CELL_M - lowZ);
    this.ny = Math.ceil((GRID_TOP_M + CELL_M / 2) / CELL_M);
    const count = this.nx * this.ny * this.nz;
    this.hits = new Uint16Array(count);
    this.passes = new Uint16Array(count);
    this.hitStamp = new Int32Array(count).fill(-1);
    this.passStamp = new Int32Array(count).fill(-1);
    this.inside = this.insideOf(room.outline);
  }

  private insideOf(outline: readonly (readonly [number, number])[]): Uint8Array {
    if (outline.length < 3) throw new Error("Room outline needs at least three corners");
    const inside = new Uint8Array(this.nx * this.nz);
    this.forEachColumn(({ index, x, z }) => {
      inside[index] = insidePolygon(x, z, outline) ? 1 : 0;
    });
    return inside;
  }

  /** Whether the outline, widened by OUTLINE_MARGIN_M, lies within the grid's cells. */
  covers(outline: readonly (readonly [number, number])[]): boolean {
    const bounds = outlineBounds(outline);
    const maxX = this.origin[0] + this.nx * CELL_M;
    const maxZ = this.origin[2] + this.nz * CELL_M;
    return (
      bounds.minX - OUTLINE_MARGIN_M >= this.origin[0] &&
      bounds.minZ - OUTLINE_MARGIN_M >= this.origin[2] &&
      bounds.maxX + OUTLINE_MARGIN_M <= maxX &&
      bounds.maxZ + OUTLINE_MARGIN_M <= maxZ
    );
  }

  /**
   * The room's final outline (RoomPlan refines it while the photographer scans). An outline the grid does
   * not cover (`covers`) is an error: its edge's evidence was never collected, so the photos must
   * be added again to a grid around it.
   */
  setOutline(outline: readonly (readonly [number, number])[]): void {
    if (!this.covers(outline))
      throw new Error("The room outline reaches beyond the grid the photos were added to");
    this.outline = outline;
    this.inside = this.insideOf(outline);
  }

  /** A deep copy: the replay tool and the virtual photographer branch off a grid without touching it. */
  clone(): RoomGrid {
    const copy = Object.create(RoomGrid.prototype) as RoomGrid;
    Object.assign(copy, this, {
      hits: this.hits.slice(),
      passes: this.passes.slice(),
      hitStamp: this.hitStamp.slice(),
      passStamp: this.passStamp.slice(),
      inside: this.inside,
    });
    return copy;
  }

  get photos(): number {
    return this.photoCount;
  }

  index(ix: number, iy: number, iz: number): number {
    return (iy * this.nz + iz) * this.nx + ix;
  }

  coords(index: number): [number, number, number] {
    const ix = index % this.nx;
    const rest = (index - ix) / this.nx;
    const iz = rest % this.nz;
    return [ix, (rest - iz) / this.nz, iz];
  }

  center(index: number): Vec3 {
    const [ix, iy, iz] = this.coords(index);
    return [
      this.origin[0] + (ix + 0.5) * CELL_M,
      this.origin[1] + (iy + 0.5) * CELL_M,
      this.origin[2] + (iz + 0.5) * CELL_M,
    ];
  }

  /** The column (floor square) of a cell or of (ix, iz). */
  column(ix: number, iz: number): number {
    return iz * this.nx + ix;
  }

  /** The column a cell stands in. */
  columnOf(index: number): number {
    return index % (this.nx * this.nz);
  }

  /** Whether (ix, iy, iz) lies in the grid. */
  contains(ix: number, iy: number, iz: number): boolean {
    return ix >= 0 && iy >= 0 && iz >= 0 && ix < this.nx && iy < this.ny && iz < this.nz;
  }

  /** The cell `step` away from `index`, or -1 outside the grid. */
  neighbour(index: number, step: readonly [number, number, number]): number {
    const [ix, iy, iz] = this.coords(index);
    const x = ix + step[0];
    const y = iy + step[1];
    const z = iz + step[2];
    return this.contains(x, y, z) ? this.index(x, y, z) : -1;
  }

  /** Every column, z outer and x inner, with its centre on the floor. */
  forEachColumn(visit: (column: Column) => void): void {
    for (let iz = 0; iz < this.nz; iz += 1) {
      for (let ix = 0; ix < this.nx; ix += 1) {
        visit({
          index: iz * this.nx + ix,
          x: this.origin[0] + (ix + 0.5) * CELL_M,
          z: this.origin[2] + (iz + 0.5) * CELL_M,
          ix,
          iz,
        });
      }
    }
  }

  /** The cells of layers `from` to `to` (inclusive), in index order. */
  layerCells(from: number, to: number): { start: number; end: number } {
    return { start: this.index(0, from, 0), end: this.index(0, to + 1, 0) };
  }

  cellOf(point: Vec3): number {
    const ix = Math.floor((point[0] - this.origin[0]) / CELL_M);
    const iy = Math.floor((point[1] - this.origin[1]) / CELL_M);
    const iz = Math.floor((point[2] - this.origin[2]) / CELL_M);
    return this.contains(ix, iy, iz) ? this.index(ix, iy, iz) : -1;
  }

  /**
   * Surface: two photos hit it and rays rarely passed through it (a moving thing or noise is not
   * a surface). Empty: two photos' rays passed through it. Unseen: neither.
   */
  state(index: number): CellState {
    const hits = this.hits[index] as number;
    const passes = this.passes[index] as number;
    if (hits >= 2 && hits * 3 >= passes) return "surface";
    if (passes >= 2) return "empty";
    return "unseen";
  }

  /** Adds one photo's depth. About 12,000 points and 3,000 rays from the phone's 256 x 192 map. */
  addDepth(map: DepthMap): void {
    const photo = this.photoCount;
    this.photoCount += 1;
    for (let v = 0; v < map.height; v += POINT_STRIDE) this.addRow(map, v, photo);
  }

  /** One row of the depth map: every second pixel lands as a point, every fourth is traced as a ray. */
  private addRow(map: DepthMap, v: number, photo: number): void {
    const m = map.cameraToWorld;
    const { fx, fy, cx, cy } = map.intrinsics;
    const origin: Vec3 = [m[12] as number, m[13] as number, m[14] as number];
    const traced = v % RAY_STRIDE === 0;
    for (let u = 0; u < map.width; u += POINT_STRIDE) {
      const pixel = v * map.width + u;
      const d = map.depth[pixel] as number;
      if (!(d >= MIN_DEPTH_M && d <= MAX_DEPTH_M)) continue;
      const confidence = map.confidence[pixel] as number;
      const xc = ((u + 0.5 - cx) / fx) * d;
      const yc = (-(v + 0.5 - cy) / fy) * d;
      const zc = -d;
      const point: Vec3 = [
        (m[0] as number) * xc + (m[4] as number) * yc + (m[8] as number) * zc + origin[0],
        (m[1] as number) * xc + (m[5] as number) * yc + (m[9] as number) * zc + origin[1],
        (m[2] as number) * xc + (m[6] as number) * yc + (m[10] as number) * zc + origin[2],
      ];
      // Only high-confidence points mark a surface: low and medium ones scatter off edges and dark things.
      if (confidence >= 2) this.markHit(this.cellOf(point), photo);
      if (traced && confidence >= 1 && u % RAY_STRIDE === 0) this.markRay(origin, point, photo);
    }
  }

  private markHit(cell: number, photo: number): void {
    if (cell < 0 || this.hitStamp[cell] === photo) return;
    this.hitStamp[cell] = photo;
    this.hits[cell] = (this.hits[cell] as number) + 1;
  }

  /** Marks the cells from the camera to the point, stopping RAY_STOP_SHORT_M before it. */
  private markRay(origin: Vec3, point: Vec3, photo: number): void {
    const length = Math.hypot(point[0] - origin[0], point[1] - origin[1], point[2] - origin[2]);
    const stop = (length - RAY_STOP_SHORT_M) / length;
    if (!(stop > 0)) return;
    const delta: Vec3 = [
      (point[0] - origin[0]) * stop,
      (point[1] - origin[1]) * stop,
      (point[2] - origin[2]) * stop,
    ];
    walkCells(this, origin, delta, (cell) => {
      if (this.passStamp[cell] !== photo) {
        this.passStamp[cell] = photo;
        this.passes[cell] = (this.passes[cell] as number) + 1;
      }
      return true;
    });
  }
}

function outlineBounds(outline: readonly (readonly [number, number])[]): {
  minX: number;
  maxX: number;
  minZ: number;
  maxZ: number;
} {
  const xs = outline.map((corner) => corner[0]);
  const zs = outline.map((corner) => corner[1]);
  return {
    minX: Math.min(...xs),
    maxX: Math.max(...xs),
    minZ: Math.min(...zs),
    maxZ: Math.max(...zs),
  };
}

/**
 * The scan-frame point of depth pixel (u, v) at depth d. `addRow` does the same sum inline: it runs
 * 12,000 times per photo, and a call per pixel costs 10 % of the photo's time.
 */
export function unprojectPixel(
  map: Pick<DepthMap, "intrinsics" | "cameraToWorld">,
  u: number,
  v: number,
  d: number,
): Vec3 {
  const m = map.cameraToWorld;
  const { fx, fy, cx, cy } = map.intrinsics;
  const xc = ((u + 0.5 - cx) / fx) * d;
  const yc = (-(v + 0.5 - cy) / fy) * d;
  const zc = -d;
  return [
    (m[0] as number) * xc + (m[4] as number) * yc + (m[8] as number) * zc + (m[12] as number),
    (m[1] as number) * xc + (m[5] as number) * yc + (m[9] as number) * zc + (m[13] as number),
    (m[2] as number) * xc + (m[6] as number) * yc + (m[10] as number) * zc + (m[14] as number),
  ];
}

type Walkable = {
  nx: number;
  ny: number;
  nz: number;
  origin: Vec3;
  index(ix: number, iy: number, iz: number): number;
};

function sizeOf(grid: Walkable, axis: number): number {
  return axis === 0 ? grid.nx : axis === 1 ? grid.ny : grid.nz;
}

/**
 * Visits the cells on the segment from `start` to `start + delta` in order (Amanatides–Woo),
 * clipped to the grid. Stops early when `visit` returns false; returns false then, else true.
 */
export function walkCells(
  grid: Walkable,
  start: Vec3,
  delta: Vec3,
  visit: (cell: number) => boolean,
): boolean {
  const span = clipToGrid(grid, start, delta);
  if (!span) return true;
  // Per axis, five numbers: the current cell, the step (-1, 0, 1), when the walk crosses into the
  // next cell, how long one cell takes, and the grid's size. One array per walk keeps the hot path
  // allocation-light.
  const walk: number[] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
  const segment = { start, delta, t0: span[0] };
  for (let axis = 0; axis < 3; axis += 1) startAxis(grid, segment, axis, walk);
  const t1 = span[1];
  for (;;) {
    if (!visit(grid.index(walk[0] as number, walk[5] as number, walk[10] as number))) return false;
    const o = nextAxis(walk[2] as number, walk[7] as number, walk[12] as number) * 5;
    if ((walk[o + 2] as number) > t1) return true;
    const cell = (walk[o] as number) + (walk[o + 1] as number);
    if (cell < 0 || cell >= (walk[o + 4] as number)) return true;
    walk[o] = cell;
    walk[o + 2] = (walk[o + 2] as number) + (walk[o + 3] as number);
  }
}

/** The part [t0, t1] of the segment inside the grid, or null when it misses the grid. */
function clipToGrid(grid: Walkable, start: Vec3, delta: Vec3): [number, number] | null {
  let t0 = 0;
  let t1 = 1;
  for (let axis = 0; axis < 3; axis += 1) {
    const low = grid.origin[axis] as number;
    const high = low + sizeOf(grid, axis) * CELL_M;
    const s = start[axis] as number;
    const d = delta[axis] as number;
    if (d === 0) {
      if (s < low || s >= high) return null;
      continue;
    }
    const a = (low - s) / d;
    const b = (high - s) / d;
    t0 = Math.max(t0, Math.min(a, b));
    t1 = Math.min(t1, Math.max(a, b));
    if (t0 > t1) return null;
  }
  return [t0, t1];
}

const WALK_EPSILON = 1e-9;

/** Where the walk starts along one axis: its first cell and when it crosses into the next. */
function startAxis(
  grid: Walkable,
  segment: { start: Vec3; delta: Vec3; t0: number },
  axis: number,
  walk: number[],
): void {
  const { t0 } = segment;
  const d = segment.delta[axis] as number;
  const p = (segment.start[axis] as number) + d * (t0 + WALK_EPSILON) - (grid.origin[axis] as number);
  const size = sizeOf(grid, axis);
  const cell = Math.min(size - 1, Math.max(0, Math.floor(p / CELL_M)));
  const o = axis * 5;
  walk[o] = cell;
  walk[o + 1] = Math.sign(d);
  walk[o + 2] = d > 0 ? t0 + ((cell + 1) * CELL_M - p) / d : d < 0 ? t0 + (cell * CELL_M - p) / d : Infinity;
  walk[o + 3] = d > 0 ? CELL_M / d : d < 0 ? -CELL_M / d : Infinity;
  walk[o + 4] = size;
}

function nextAxis(x: number, y: number, z: number): number {
  if (x < y) return x < z ? 0 : 2;
  return y < z ? 1 : 2;
}

export function insidePolygon(
  x: number,
  z: number,
  outline: readonly (readonly [number, number])[],
): boolean {
  let inside = false;
  for (let i = 0, j = outline.length - 1; i < outline.length; j = i, i += 1) {
    const [xi, zi] = outline[i] as readonly [number, number];
    const [xj, zj] = outline[j] as readonly [number, number];
    if (zi > z !== zj > z && x < ((xj - xi) * (z - zi)) / (zj - zi) + xi) inside = !inside;
  }
  return inside;
}
