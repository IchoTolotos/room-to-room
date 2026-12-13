// Operations on a 2D grid of cells (row-major, `columns` × `rows`), as the walkable area needs
// them: growing a set of cells, flooding through open cells, and peeling an area's thin edge.

export type GridShape = { columns: number; rows: number };

/** The 4-way neighbours of `index` that lie on the grid. */
function neighbours(index: number, { columns, rows }: GridShape): number[] {
  const column = index % columns;
  const row = (index - column) / columns;
  const result: number[] = [];
  if (column > 0) result.push(index - 1);
  if (column < columns - 1) result.push(index + 1);
  if (row > 0) result.push(index - columns);
  if (row < rows - 1) result.push(index + columns);
  return result;
}

/** Sets every cell within `radius` of a set cell along one axis (`step` 1: across, `columns`: down). */
function spread(grid: Uint8Array, shape: GridShape, radius: number, alongRows: boolean): Uint8Array {
  const out = new Uint8Array(grid.length);
  const length = alongRows ? shape.rows : shape.columns;
  const step = alongRows ? shape.columns : 1;
  for (let index = 0; index < grid.length; index++) {
    if (!grid[index]) continue;
    const position = alongRows ? Math.floor(index / shape.columns) : index % shape.columns;
    const from = Math.max(0, position - radius);
    const to = Math.min(length - 1, position + radius);
    for (let p = from; p <= to; p++) out[index + (p - position) * step] = 1;
  }
  return out;
}

/** Cells within `radius` (a square) of a set cell. */
export function dilate(grid: Uint8Array, shape: GridShape, radius: number): Uint8Array {
  return spread(spread(grid, shape, radius, false), shape, radius, true);
}

/** Every cell connected (4-way) to `seeds` through cells where `open` is set. */
export function flood(open: Uint8Array, shape: GridShape, seeds: number[]): Uint8Array {
  const reached = new Uint8Array(open.length);
  const queue = new Int32Array(open.length);
  let tail = 0;
  const visit = (index: number): void => {
    if (!open[index] || reached[index]) return;
    reached[index] = 1;
    queue[tail++] = index;
  };
  for (const seed of seeds) visit(seed);
  for (let head = 0; head < tail; head++) {
    for (const next of neighbours(queue[head], shape)) visit(next);
  }
  return reached;
}

/** The cells on the grid's border. */
export function borderCells({ columns, rows }: GridShape): number[] {
  const border: number[] = [];
  for (let column = 0; column < columns; column++) border.push(column, (rows - 1) * columns + column);
  for (let row = 0; row < rows; row++) border.push(row * columns, row * columns + columns - 1);
  return border;
}

export function countSet(grid: Uint8Array): number {
  let total = 0;
  for (const value of grid) total += value;
  return total;
}

/** The median of the non-zero values: a typical cell's count. */
export function medianNonZero(values: Uint16Array): number {
  const nonZero = values.filter((value) => value > 0).sort();
  return nonZero.length === 0 ? 0 : nonZero[Math.floor((nonZero.length - 1) / 2)];
}

/** The cells of the square ring `ring` cells around (column, row), on the grid. */
function ringCells({ columns, rows }: GridShape, column: number, row: number, ring: number): number[] {
  const cells: number[] = [];
  for (let r = Math.max(0, row - ring); r <= Math.min(rows - 1, row + ring); r++) {
    for (let c = Math.max(0, column - ring); c <= Math.min(columns - 1, column + ring); c++) {
      if (Math.max(Math.abs(r - row), Math.abs(c - column)) === ring) cells.push(r * columns + c);
    }
  }
  return cells;
}

/**
 * The connected area of `open` cells nearest to `start` (a cell index, within `radius` cells)
 * that holds at least `minCells`: a small pocket beside the start is skipped.
 */
export function nearestArea(
  open: Uint8Array,
  shape: GridShape,
  search: { start: number; radius: number; minCells: number },
): { seed: number; area: Uint8Array } | null {
  const column = search.start % shape.columns;
  const row = (search.start - column) / shape.columns;
  const tried = new Uint8Array(open.length);
  for (let ring = 0; ring <= search.radius; ring++) {
    for (const index of ringCells(shape, column, row, ring)) {
      if (!open[index] || tried[index]) continue;
      const area = flood(open, shape, [index]);
      if (countSet(area) >= search.minCells) return { seed: index, area };
      area.forEach((value, cell) => {
        if (value) tried[cell] = 1;
      });
    }
  }
  return null;
}

/**
 * Peels thin cells (some hits, fewer than `keepAt`) off an area's outer edge, a layer at a time,
 * up to `layers` deep. Dense cells stop it, and so do empty ones (inside, an open floor).
 */
export function peelThinEdge(
  area: Uint8Array,
  hits: Uint16Array,
  shape: GridShape,
  peel: { keepAt: number; layers: number },
): Uint8Array {
  const trimmed = area.slice();
  const onEdge = (index: number): boolean => {
    const around = neighbours(index, shape);
    return around.length < 4 || around.some((next) => !trimmed[next]);
  };
  for (let layer = 0; layer < peel.layers; layer++) {
    const thin: number[] = [];
    for (let i = 0; i < trimmed.length; i++) {
      if (trimmed[i] && hits[i] > 0 && hits[i] < peel.keepAt && onEdge(i)) thin.push(i);
    }
    if (thin.length === 0) break;
    for (const index of thin) trimmed[index] = 0;
  }
  return trimmed;
}
