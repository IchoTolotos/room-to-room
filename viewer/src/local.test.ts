import { expect, it } from "vitest";
import { camerasFromScene } from "./local";

const frame = {
  height: 480,
  k: [
    [420, 0, 320],
    [0, 420, 240],
    [0, 0, 1],
  ],
  c2w: [
    [0, 0, 1, 1],
    [0, 1, 0, 2],
    [-1, 0, 0, 3],
    [0, 0, 0, 1],
  ],
};
const manifest = (f: unknown) => JSON.stringify({ version: 1, frames: [f] });

it("imports the RDF translation and rotation without transposing the pose", async () => {
  const [view] = await camerasFromScene(manifest(frame));
  expect(view.pose.position).toEqual([1, 2, 3]);
  expect(view.pose.quaternion[1]).toBeCloseTo(Math.SQRT1_2);
  expect(view.pose.quaternion[3]).toBeCloseTo(Math.SQRT1_2);
  expect(view.fov).toBeCloseTo(59.49);
});
it("rejects malformed, reflected and sheared camera matrices", async () => {
  await expect(camerasFromScene(manifest({}))).rejects.toThrow("matrices");
  const mirrored = { ...frame, c2w: [[0, 0, -1, 1], ...frame.c2w.slice(1)] };
  await expect(camerasFromScene(manifest(mirrored))).rejects.toThrow("rigid");
  const sheared = { ...frame, c2w: [[0, 1, 1, 1], ...frame.c2w.slice(1)] };
  await expect(camerasFromScene(manifest(sheared))).rejects.toThrow("skewed");
});
