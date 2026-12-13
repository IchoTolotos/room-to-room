import { expect, test } from "vitest";

import {
  type CameraVector,
  FAST_FACTOR,
  KeyboardMovement,
  targetVelocity,
  TURN_RADIANS_PER_SECOND,
  WALK_SPEED_MPS,
} from "./keyboard";

function held(...codes: string[]): Set<string> {
  return new Set(codes);
}

/** Holds `codes` for `seconds` at `fps` and returns the total movement. */
function walk(movement: KeyboardMovement, seconds: number, fps: number): CameraVector {
  const total: CameraVector = { right: 0, up: 0, forward: 0 };
  for (let frame = 0; frame < Math.round(seconds * fps); frame += 1) {
    const step = movement.step(1 / fps);
    total.right += step.right;
    total.up += step.up;
    total.forward += step.forward;
  }
  return total;
}

test("W A S D and ↑ ↓ move along the view, Q down and E up, at walking pace", () => {
  expect(targetVelocity(held("KeyW"), false)).toEqual({ right: 0, up: 0, forward: WALK_SPEED_MPS });
  expect(targetVelocity(held("ArrowUp"), false)).toEqual({ right: 0, up: 0, forward: WALK_SPEED_MPS });
  expect(targetVelocity(held("KeyS"), false).forward).toBe(-WALK_SPEED_MPS);
  expect(targetVelocity(held("ArrowDown"), false).forward).toBe(-WALK_SPEED_MPS);
  expect(targetVelocity(held("KeyA"), false).right).toBe(-WALK_SPEED_MPS);
  expect(targetVelocity(held("KeyD"), false).right).toBe(WALK_SPEED_MPS);
  expect(targetVelocity(held("KeyQ"), false).up).toBe(-WALK_SPEED_MPS);
  expect(targetVelocity(held("KeyE"), false).up).toBe(WALK_SPEED_MPS);
  expect(targetVelocity(held("KeyX", "Space"), false)).toEqual({ right: 0, up: 0, forward: 0 });
});

test("Shift goes faster, diagonals are no faster and opposite keys cancel out", () => {
  expect(targetVelocity(held("KeyW"), true).forward).toBeCloseTo(WALK_SPEED_MPS * FAST_FACTOR);
  const diagonal = targetVelocity(held("KeyW", "KeyD"), false);
  expect(Math.hypot(diagonal.right, diagonal.forward)).toBeCloseTo(WALK_SPEED_MPS);
  expect(targetVelocity(held("KeyW", "KeyS"), false)).toEqual({ right: 0, up: 0, forward: 0 });
  // W and the up arrow together are still one step forward.
  expect(targetVelocity(held("KeyW", "ArrowUp"), false).forward).toBe(WALK_SPEED_MPS);
});

test("the camera speeds up smoothly, then holds walking pace", () => {
  const movement = new KeyboardMovement();
  movement.press("KeyW", false);
  const first = movement.step(1 / 60).forward;
  expect(first).toBeGreaterThan(0);
  expect(first).toBeLessThan(WALK_SPEED_MPS / 60 / 2);
  walk(movement, 1, 60);
  expect(movement.step(1 / 60).forward).toBeCloseTo(WALK_SPEED_MPS / 60, 5);
});

test("the same keys move equally far at 30, 60 and 144 frames per second", () => {
  const distances = [30, 60, 144].map((fps) => {
    const movement = new KeyboardMovement();
    movement.press("KeyD", false);
    const held = walk(movement, 1, fps).right;
    movement.release("KeyD", false);
    return held + walk(movement, 1, fps).right;
  });
  for (const distance of distances) expect(distance).toBeCloseTo(distances[0], 3);
  expect(distances[0]).toBeCloseTo(WALK_SPEED_MPS, 1);
});

test("released, the camera slows to a stop; a long stalled frame never jumps far", () => {
  const movement = new KeyboardMovement();
  movement.press("KeyW", true);
  walk(movement, 1, 60);
  movement.release("KeyW", true);
  walk(movement, 1, 60);
  expect(movement.active).toBe(false);
  expect(movement.step(1 / 60)).toEqual({ right: 0, up: 0, forward: 0 });

  movement.press("KeyW", false);
  expect(movement.step(5).forward).toBeLessThan(WALK_SPEED_MPS * 0.1);
});

test("Shift pressed or released while walking changes the pace", () => {
  const movement = new KeyboardMovement();
  movement.press("KeyW", false);
  movement.press("ShiftLeft", true);
  walk(movement, 1, 60);
  expect(movement.step(1 / 60).forward).toBeCloseTo((WALK_SPEED_MPS * FAST_FACTOR) / 60, 4);
  movement.release("ShiftLeft", false);
  walk(movement, 1, 60);
  expect(movement.step(1 / 60).forward).toBeCloseTo(WALK_SPEED_MPS / 60, 4);
});

test("← → and Page Up/Down turn the view instead of moving it; opposite keys cancel out", () => {
  const movement = new KeyboardMovement();
  movement.press("ArrowLeft", false);
  expect(movement.turn(0.1)).toEqual({ yaw: -TURN_RADIANS_PER_SECOND * 0.1, pitch: 0 });
  expect(targetVelocity(held("ArrowLeft", "ArrowRight", "PageUp"), false)).toEqual({
    right: 0,
    up: 0,
    forward: 0,
  });
  movement.press("ArrowRight", false);
  movement.press("PageDown", false);
  expect(movement.turn(0.1)).toEqual({ yaw: 0, pitch: -TURN_RADIANS_PER_SECOND * 0.1 });
});
