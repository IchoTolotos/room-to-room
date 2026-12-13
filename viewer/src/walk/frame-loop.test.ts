import { afterEach, expect, it, vi } from "vitest";
import { frameLoop } from "./frame-loop";

afterEach(() => vi.unstubAllGlobals());

it("coalesces requests, rests between interactions and discards time spent paused", () => {
  let next = 0;
  const jobs = new Map<number, FrameRequestCallback>();
  vi.stubGlobal("requestAnimationFrame", (fn: FrameRequestCallback) => {
    jobs.set(++next, fn);
    return next;
  });
  vi.stubGlobal("cancelAnimationFrame", (id: number) => jobs.delete(id));
  function run(t: number) {
    expect(jobs.size).toBe(1);
    const [id, draw] = [...jobs][0];
    jobs.delete(id);
    draw(t);
  }
  const elapsed: number[] = [];
  const loop = frameLoop((seconds) => {
    elapsed.push(seconds);
    return elapsed.length < 2;
  });
  loop.invalidate();
  expect(jobs.size).toBe(0);
  loop.setRunning(true);
  loop.invalidate();
  run(0);
  run(20);
  expect(jobs.size).toBe(0);
  loop.invalidate();
  run(5020);
  loop.invalidate();
  loop.setRunning(false);
  expect(jobs.size).toBe(0);
  loop.setRunning(true);
  run(6020);
  expect(elapsed).toEqual([0, 0.02, 0, 0]);
});
