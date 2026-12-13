import { readFileSync } from "node:fs";
import { expect, test } from "vitest";
import { berlinFloor } from "./berlin";
import { flood } from "./cell-grid";
import { Walk, type Vec3 } from "./walk";

const plan = berlinFloor();
const walk = new Walk(plan);

test("all shortcuts and photo cameras are inside one connected Berlin floor plan", () => {
  const { photos } = JSON.parse(readFileSync("viewer/public/berlin/cameras/index.json", "utf8"));
  const { rooms } = JSON.parse(readFileSync("viewer/public/berlin/index.json", "utf8"));
  const poses: { position: Vec3 }[] = [...photos, ...rooms.map((room: { pose: unknown }) => room.pose)];
  const outside = poses.filter(
    ({ position: [x, y, z] }) => !walk.canStand(z, x) || walk.clampHeight(y) !== y,
  );
  expect(outside).toEqual([]);
  for (const minimum of [1, 6]) {
    const open = plan.clearance.map((level) => (level >= minimum ? 1 : 0));
    const connected = flood(open, plan, [open.indexOf(1)]);
    expect(connected.every((value, i) => value === open[i])).toBe(true);
  }
});

test("a photo by the wall can move back into the hall but a walker stops short of the coat rack", () => {
  const centre: Vec3 = [-0.56, -0.1, -2.25];
  const photo: Vec3 = [-0.56, -0.1, -1.89];
  expect(walk.clamp(photo, centre)[2]).toBeCloseTo(centre[2], 5);
  expect(walk.clamp(centre, [-0.56, -0.1, 0.5])[2]).toBeLessThan(-1.9);
  expect(walk.clamp(photo, [-0.56, -0.1, 0.5])[2]).toBeLessThan(-1.85);
});

type Passage = [name: string, from: Vec3, to: Vec3];
const doors: Passage[] = [
  ["living room", [3.2, 0, -1.84], [1.68, 0, -1.84]],
  ["bedroom", [1, 0, -1.92], [1, 0, 0.3]],
  ["hall", [-1.6, 0, -2.27], [-1.6, 0, -0.52]],
  ["bathroom", [-1.7, 0, -2.2], [-3.72, 0, -2.2]],
  ["kitchen", [-1.8, 0, 0], [-4.25, 0, 0]],
  ["study", [-2.15, 0, -0.6], [-2.15, 0, 1.52]],
];
test.each(doors)("walk and glide through the %s door in either direction", (_, a, b) => {
  for (const [from, to] of [
    [a, b],
    [b, a],
  ]) {
    const heading: Vec3 = [to[0] - from[0], plan.floor - from[1], to[2] - from[2]];
    const destination = walk.target(from, heading);
    expect(destination).not.toBeNull();
    to.forEach((value, i) => expect(destination![i]).toBeCloseTo(value, 6));
    const level = walk.target(from, [heading[0], 0, heading[2]]);
    expect(level).not.toBeNull();
    const axis = from[0] === to[0] ? 2 : 0;
    expect((level![axis] - to[axis]) * Math.sign(heading[axis])).toBeGreaterThanOrEqual(-1e-6);
    walk.clamp(from, to).forEach((value, i) => expect(value).toBeCloseTo(to[i], 6));
  }
});

const partitions: Passage[] = [
  ["living room to bedroom", [3.2, 0, 0], [0.6, 0, 0]],
  ["bedroom to hall", [0, 0, 0], [0, 0, -2.18]],
  ["bathroom to kitchen", [-3.5, 0, -2.2], [-3.5, 0, 0]],
  ["kitchen to study", [-3.75, 0, 0], [-3.75, 0, 1.72]],
  ["entry to bedroom", [-1.93, 0, 0], [0.66, 0, 0]],
  ["study to bedroom", [-2.85, 0, 2.1], [0.5, 0, 2.1]],
];
test.each(partitions)("a direct move or tap stops on the near side from %s", (_, a, b) => {
  for (const [from, to] of [
    [a, b],
    [b, a],
  ]) {
    const axis = from[0] === to[0] ? 2 : 0;
    const sign = Math.sign(to[axis] - from[axis]);
    const end = walk.clamp(from, to);
    const tap = walk.target(from, [to[0] - from[0], plan.floor - from[1], to[2] - from[2]]);
    expect((end[axis] - from[axis]) * sign).toBeGreaterThan(0.2);
    expect((to[axis] - end[axis]) * sign).toBeGreaterThan(0.5);
    // The glide interpolates from the origin and the drag integrates each step.
    // Rounding at an exact cell edge can leave one of them a fraction of a cell back.
    expect(tap).not.toBeNull();
    expect(Math.abs(tap![axis] - end[axis])).toBeLessThan(plan.cell);
    expect(walk.canStand(end[2], end[0])).toBe(true);
    expect(Math.abs(walk.clamp(end, to)[axis] - end[axis])).toBeLessThan(plan.cell);
  }
});

test("walls also stop large drags towards the windows and outside the scan", () => {
  const start: Vec3 = [4, 0, 1];
  expect(walk.clamp(start, [40, 0, 1])[0]).toBeLessThan(6.1);
  expect(walk.clamp(start, [4, 0, 40])[2]).toBeLessThan(3);
  expect(walk.clamp(start, [4, 0, -40])[2]).toBeGreaterThan(-2.1);
  expect(walk.clamp(start, [-40, 0, 1])[0]).toBeGreaterThan(2.5);
});
