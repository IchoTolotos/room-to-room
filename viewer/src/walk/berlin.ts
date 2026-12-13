import { dilate } from "./cell-grid";
import type { WalkableGrid } from "./walkable-area";

// [x, z] in the levelled Berlin reconstruction. These are inset walking limits traced
// against horizontal slices of the Full splat and checked against the capture path.
// Both exports share this frame. Only open doorways overlap adjacent rooms.
type Outline = [number, number][];
const living: Outline = [
  [2.78, -2.07],
  [3.82, -2.01],
  [4.05, -1.89],
  [4.71, -1.87],
  [5.41, -1.69],
  [5.96, -1.52],
  [5.92, -0.45],
  [5.65, -0.31],
  [5.65, 0.21],
  [5.97, 0.28],
  [5.83, 1.94],
  [5.66, 2.48],
  [5.44, 2.8],
  [5.05, 2.84],
  [4.03, 2.81],
  [3.08, 2.86],
  [2.67, 2.42],
  [2.55, 1.2],
  [2.54, 0.21],
];
const hall: Outline = [
  [-2.2, -2.56],
  [-0.65, -2.57],
  [0.52, -2.46],
  [1.27, -2.32],
  [2, -2.12],
  [2.92, -2.01],
  [2.92, -1.63],
  [1.37, -1.49],
  [0.15, -1.69],
  [-0.97, -1.82],
  [-1.28, -1.7],
  [-2.2, -1.75],
];
const bedroom: Outline = [
  [0.69, -1.98],
  [1.31, -1.98],
  [1.24, 1.26],
  [1.56, 1.51],
  [1.56, 2.12],
  [1.37, 2.92],
  [0.64, 3.54],
  [-0.45, 3.74],
  [-0.85, 3.4],
  [-0.54, -1.13],
  [0.69, -1.16],
];
const entry: Outline = [
  [-2.03, -2.21],
  [-1.25, -2.21],
  [-1.2, -0.33],
  [-1.44, -0.16],
  [-1.47, 0.28],
  [-1.75, 0.34],
  [-1.67, 1.37],
  [-2.48, 1.37],
  [-2.44, -0.9],
  [-2.03, -0.95],
];
const bathroom: Outline = [
  [-5.04, -2.75],
  [-4.04, -2.72],
  [-4.04, -2.46],
  [-3.13, -2.46],
  [-3.05, -2.67],
  [-2.34, -2.57],
  [-2.25, -2.39],
  [-2.05, -2.39],
  [-2.05, -1.93],
  [-2.92, -1.9],
  [-3.1, -1.77],
  [-3.97, -1.74],
  [-4.02, -1.69],
  [-4.82, -1.73],
  [-4.83, -2.16],
  [-5.04, -2.21],
];
const kitchen: Outline = [
  [-4.62, -0.69],
  [-4.24, -0.93],
  [-4.05, -0.93],
  [-3.88, -0.84],
  [-2.92, -0.84],
  [-2.88, -0.35],
  [-2.27, -0.35],
  [-2.27, 0.28],
  [-3.14, 0.28],
  [-3.34, 0.46],
  [-4.57, 0.38],
];
const study: Outline = [
  [-4.85, 0.99],
  [-4.16, 1.01],
  [-3.18, 1.11],
  [-2.66, 0.92],
  [-1.65, 0.92],
  [-1.68, 1.54],
  [-2.12, 1.71],
  [-2.15, 3.12],
  [-1.7, 3.35],
  [-1.71, 3.75],
  [-2.3, 3.85],
  [-2.36, 4.23],
  [-3.63, 4.27],
  [-4.91, 4.36],
  [-5.08, 3.09],
  [-4.83, 2.84],
  [-4.77, 1.65],
  [-4.85, 1.52],
];

export function berlinFloor(): WalkableGrid {
  // For Y up, columns run along Z and rows along X. Fill between successive
  // edge crossings at each row centre, keeping the union of the seven outlines.
  const cell = 0.025;
  const columns = 320;
  const rows = 520;
  const originA = -3;
  const originB = -6;
  const clearance = new Uint8Array(columns * rows);
  const column = (z: number) => Math.ceil((z - originA) / cell - 0.5);
  for (const outline of [living, hall, bedroom, entry, bathroom, kitchen, study]) {
    for (let row = 0; row < rows; row++) {
      const x = originB + (row + 0.5) * cell;
      const cuts: number[] = [];
      let [x0, z0] = outline[outline.length - 1];
      for (const [x1, z1] of outline) {
        if (x0 > x !== x1 > x) cuts.push(z0 + ((z1 - z0) * (x - x0)) / (x1 - x0));
        x0 = x1;
        z0 = z1;
      }
      cuts.sort((a, b) => a - b);
      for (let i = 0; i < cuts.length; i += 2) {
        clearance.fill(1, row * columns + column(cuts[i]), row * columns + column(cuts[i + 1]));
      }
    }
  }
  // A few source cameras leaned very close to a wall. Keep those exact poses
  // for inspection. Walking can retreat from the edge but cannot enter the
  // five-cell margin from the room. A wider margin would pinch the doorways.
  let edge: Uint8Array = clearance.map((value) => 1 - value);
  for (let layer = 0; layer < 5; layer++) {
    edge = dilate(edge, { columns, rows }, 1);
    for (let i = 0; i < edge.length; i++) if (!edge[i]) clearance[i]++;
  }
  return {
    kind: "grid",
    up: { axis: 1, sign: 1 },
    cell,
    columns,
    rows,
    originA,
    originB,
    clearance,
    floor: -1.19,
    ceiling: null,
    eye: 0,
    eyeMin: -0.45,
    eyeMax: 0.44,
  };
}
