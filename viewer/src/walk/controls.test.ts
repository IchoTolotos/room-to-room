// @vitest-environment happy-dom
import { afterEach, beforeEach, expect, test } from "vitest";

import { attachViewerControls, type ViewerControls } from "./controls";
import { type CameraVector, TURN_RADIANS_PER_SECOND, type ViewTurn } from "./keyboard";

type Recorded = {
  look: number[][];
  slide: number[][];
  zoom: number[];
  walk: Array<[number, number, string]>;
  move: CameraVector[];
  turn: ViewTurn[];
};

const NOTHING: Recorded = { look: [], slide: [], zoom: [], walk: [], move: [], turn: [] };

let canvas: HTMLElement;
let controls: ViewerControls;
let recorded: Recorded;
let firstKeyboardMoves: number;

beforeEach(() => {
  canvas = document.createElement("canvas");
  canvas.tabIndex = 0;
  document.body.append(canvas);
  // The canvas sits at (0, 0), 200 × 100 pixels: a tap at (150, 25) is at (0.5, 0.5) on screen.
  canvas.getBoundingClientRect = () => new DOMRect(0, 0, 200, 100);
  recorded = { look: [], slide: [], zoom: [], walk: [], move: [], turn: [] };
  firstKeyboardMoves = 0;
  controls = attachViewerControls(
    canvas,
    {
      look: (dx, dy) => recorded.look.push([dx, dy]),
      slide: (dx, dy) => recorded.slide.push([dx, dy]),
      zoom: (factor) => recorded.zoom.push(factor),
      walkTo: (x, y, input) => recorded.walk.push([x, y, input]),
      move: (distance) => recorded.move.push(distance),
      turn: (turn) => recorded.turn.push(turn),
    },
    { onFirstKeyboardMove: () => (firstKeyboardMoves += 1) },
  );
  controls.setEnabled(true);
});

afterEach(() => {
  controls.detach();
  canvas.remove();
});

type PointerInit = {
  id?: number;
  x: number;
  y: number;
  buttons?: number;
  type?: string;
  shift?: boolean;
  at?: number;
};

function pointer(kind: string, init: PointerInit): void {
  const event = new PointerEvent(kind, {
    pointerId: init.id ?? 1,
    pointerType: init.type ?? "mouse",
    clientX: init.x,
    clientY: init.y,
    button: kind === "pointermove" ? -1 : 0,
    buttons: init.buttons ?? (kind === "pointerup" ? 0 : 1),
    shiftKey: init.shift ?? false,
    bubbles: true,
    cancelable: true,
  });
  // A press's time decides between a tap and a long press.
  if (init.at !== undefined) Object.defineProperty(event, "timeStamp", { value: init.at });
  canvas.dispatchEvent(event);
}

test("a mouse drag looks around once it passed the 4 px threshold", () => {
  pointer("pointerdown", { x: 100, y: 100 });
  pointer("pointermove", { x: 102, y: 101 });
  expect(recorded.look).toEqual([]);

  pointer("pointermove", { x: 106, y: 100 });
  pointer("pointermove", { x: 116, y: 95 });
  pointer("pointerup", { x: 116, y: 95 });

  expect(recorded.look).toEqual([
    [2, 0],
    [10, -5],
  ]);
});

test("a click without moving walks to the clicked spot and never turns the view", () => {
  pointer("pointerdown", { x: 150, y: 25, at: 1000 });
  pointer("pointerup", { x: 150, y: 25, at: 1100 });
  expect(recorded).toEqual({ ...NOTHING, walk: [[0.5, 0.5, "mouse"]] });
});

test("a tap still walks when a finger shifts slightly before lifting", () => {
  pointer("pointerdown", { x: 50, y: 75, type: "touch", at: 0 });
  pointer("pointermove", { x: 56, y: 75, type: "touch", at: 50 });
  pointer("pointermove", { x: 55, y: 75, type: "touch", at: 70 });
  pointer("pointerup", { x: 50, y: 75, type: "touch", at: 100 });

  expect(recorded).toEqual({ ...NOTHING, walk: [[-0.5, -0.5, "touch"]] });
});

test("a tap walks there; a drag, a long press or a pinch never does", () => {
  pointer("pointerdown", { x: 50, y: 75, type: "touch", at: 0 });
  pointer("pointerup", { x: 50, y: 75, type: "touch", at: 150 });
  expect(recorded.walk).toEqual([[-0.5, -0.5, "touch"]]);

  pointer("pointerdown", { x: 50, y: 50, type: "touch", at: 1000 });
  pointer("pointermove", { x: 70, y: 50, type: "touch", at: 1050 });
  pointer("pointerup", { x: 70, y: 50, type: "touch", at: 1100 });
  pointer("pointerdown", { x: 50, y: 50, type: "touch", at: 2000 });
  pointer("pointerup", { x: 50, y: 50, type: "touch", at: 2900 });
  pointer("pointerdown", { id: 1, x: 50, y: 50, type: "touch", at: 3000 });
  pointer("pointerdown", { id: 2, x: 90, y: 50, type: "touch", at: 3010 });
  pointer("pointerup", { id: 2, x: 90, y: 50, type: "touch", at: 3050 });
  pointer("pointerup", { id: 1, x: 50, y: 50, type: "touch", at: 3060 });
  expect(recorded.walk).toHaveLength(1);
});

test("moving the mouse without its button pressed never moves the view, even after a lost release", () => {
  pointer("pointermove", { x: 10, y: 10, buttons: 0 });
  pointer("pointermove", { x: 40, y: 10, buttons: 0 });

  // The browser never reported the release: the next move without the button ends the press.
  pointer("pointerdown", { x: 100, y: 100 });
  pointer("pointermove", { x: 110, y: 100 });
  pointer("pointermove", { x: 140, y: 100, buttons: 0 });
  pointer("pointermove", { x: 200, y: 100, buttons: 1 });

  expect(recorded.look).toEqual([[6, 0]]);
});

test("one coalesced motion turns the camera and never triggers a walk", () => {
  pointer("pointerdown", { x: 10, y: 30 });
  pointer("pointermove", { x: 160, y: 30 });
  pointer("pointerup", { x: 160, y: 30 });
  expect(recorded.look).toEqual([[146, 0]]);
  expect(recorded.walk).toEqual([]);
});

test("shift and drag slides the camera instead of turning it", () => {
  pointer("pointerdown", { x: 0, y: 0, shift: true });
  pointer("pointermove", { x: 5, y: 0, shift: true });
  pointer("pointermove", { x: 15, y: 8, shift: true });
  expect(recorded.slide).toEqual([
    [1, 0],
    [10, 8],
  ]);
  expect(recorded.look).toEqual([]);
});

test("a finger drags the scene, so the view turns the other way", () => {
  pointer("pointerdown", { x: 100, y: 100, type: "touch" });
  pointer("pointermove", { x: 110, y: 100, type: "touch" });
  pointer("pointermove", { x: 130, y: 110, type: "touch" });
  const [turn] = recorded.look;
  expect(turn[0]).toBeCloseTo(-20.51317, 4);
  expect(turn[1]).toBeCloseTo(-6.83772, 4);
});

test("two fingers spreading zoom in by their distance's ratio, without moving the camera", () => {
  pointer("pointerdown", { id: 1, x: 100, y: 100, type: "touch" });
  pointer("pointerdown", { id: 2, x: 200, y: 100, type: "touch" });
  pointer("pointermove", { id: 2, x: 220, y: 100, type: "touch" });

  pointer("pointerup", { id: 1, x: 100, y: 100, type: "touch" });
  pointer("pointermove", { id: 2, x: 260, y: 100, type: "touch" });
  expect(recorded).toEqual({ ...NOTHING, zoom: [1.2] });
});

test("a plain wheel scrolls the page until the model has the focus; a trackpad pinch always zooms", () => {
  const passing = new WheelEvent("wheel", { deltaY: -120, cancelable: true });
  canvas.dispatchEvent(passing);
  expect(passing.defaultPrevented).toBe(false);
  expect(recorded.zoom).toEqual([]);

  // A trackpad pinch arrives as a small wheel delta with the control key (happy-dom's WheelEvent
  // drops modifier keys from its init, so the key is set on the event).
  const pinch = new WheelEvent("wheel", { deltaY: -2, cancelable: true });
  Object.defineProperty(pinch, "ctrlKey", { value: true });
  canvas.dispatchEvent(pinch);
  expect(pinch.defaultPrevented).toBe(true);

  canvas.focus();
  const zoomIn = new WheelEvent("wheel", { deltaY: -120, cancelable: true });
  canvas.dispatchEvent(zoomIn);
  canvas.dispatchEvent(
    new WheelEvent("wheel", { deltaY: 3, deltaMode: WheelEvent.DOM_DELTA_LINE, cancelable: true }),
  );
  expect(zoomIn.defaultPrevented).toBe(true);
  const [pinchZoom, wheelIn, wheelOut] = recorded.zoom;
  expect(pinchZoom).toBeGreaterThan(1);
  expect(wheelIn).toBeGreaterThan(1);
  expect(wheelOut).toBeLessThan(1);
});

test("turned off, the viewer leaves every gesture to the page", () => {
  controls.setEnabled(false);
  const scroll = new WheelEvent("wheel", { deltaY: 100, cancelable: true });
  canvas.dispatchEvent(scroll);
  pointer("pointerdown", { x: 0, y: 0 });
  pointer("pointermove", { x: 50, y: 0 });

  expect(scroll.defaultPrevented).toBe(false);
  expect(recorded).toEqual(NOTHING);
});

type KeyInit = { shift?: boolean; meta?: boolean };

/** A key event on whatever element has the focus, as the browser sends it. */
function key(kind: "keydown" | "keyup", code: string, init: KeyInit = {}): KeyboardEvent {
  const event = new KeyboardEvent(kind, { code, bubbles: true, cancelable: true });
  // happy-dom's KeyboardEvent drops modifier keys from its init, so they are set on the event.
  Object.defineProperty(event, "shiftKey", { value: init.shift ?? false });
  Object.defineProperty(event, "metaKey", { value: init.meta ?? false });
  (document.activeElement ?? document.body).dispatchEvent(event);
  return event;
}

/** Runs the frame loop for `seconds` at `fps` and sums the camera's movement. */
function frames(seconds: number, fps = 60): CameraVector {
  for (let frame = 0; frame < Math.round(seconds * fps); frame += 1) controls.tick(1 / fps);
  return recorded.move.reduce(
    (sum, step) => ({
      right: sum.right + step.right,
      up: sum.up + step.up,
      forward: sum.forward + step.forward,
    }),
    { right: 0, up: 0, forward: 0 },
  );
}

test("keys move the camera only while the viewer has the focus, leaving the page its keys", () => {
  const input = document.createElement("input");
  document.body.append(input);
  input.focus();
  const typed = key("keydown", "KeyW");
  const scrolled = key("keydown", "ArrowDown");
  frames(0.5);
  expect(typed.defaultPrevented).toBe(false);
  expect(scrolled.defaultPrevented).toBe(false);
  expect(recorded.move).toEqual([]);
  expect(firstKeyboardMoves).toBe(0);
  input.remove();

  canvas.focus();
  const tab = key("keydown", "Tab");
  const forward = key("keydown", "KeyW");
  expect(tab.defaultPrevented).toBe(false);
  expect(forward.defaultPrevented).toBe(true);
  expect(frames(0.5).forward).toBeGreaterThan(0);
  expect(firstKeyboardMoves).toBe(1);
});

test("a press on the model gives it the focus, so the keys work right after a drag", () => {
  pointer("pointerdown", { x: 10, y: 10 });
  pointer("pointerup", { x: 10, y: 10 });
  expect(document.activeElement).toBe(canvas);
});

test("turned off or with a shortcut modifier, the keys do nothing", () => {
  canvas.focus();
  const shortcut = key("keydown", "KeyW", { meta: true });
  expect(shortcut.defaultPrevented).toBe(false);
  controls.setEnabled(false);
  key("keydown", "KeyD");
  frames(0.5);
  expect(recorded.move).toEqual([]);
  expect(firstKeyboardMoves).toBe(0);
});

test("leaving the viewer lets go of every held key at once", () => {
  canvas.focus();
  key("keydown", "KeyW");
  frames(0.2);
  canvas.blur();
  recorded.move = [];
  frames(0.5);
  expect(recorded.move).toEqual([]);
});

test("the first movement key is reported once per viewer", () => {
  canvas.focus();
  key("keydown", "KeyW");
  key("keyup", "KeyW");
  key("keydown", "KeyE");
  expect(firstKeyboardMoves).toBe(1);
});

test("the arrows turn the view and Page Up/Down look up and down, at a quarter turn a second", () => {
  canvas.focus();
  expect(key("keydown", "ArrowRight").defaultPrevented).toBe(true);
  frames(0.5);
  key("keyup", "ArrowRight");
  const yaw = recorded.turn.reduce((sum, turn) => sum + turn.yaw, 0);
  expect(yaw).toBeCloseTo(TURN_RADIANS_PER_SECOND / 2, 5);
  expect(recorded.move).toEqual([]);

  recorded.turn = [];
  key("keydown", "PageUp");
  frames(0.25);
  key("keyup", "PageUp");
  expect(recorded.turn.reduce((sum, turn) => sum + turn.pitch, 0)).toBeCloseTo(
    TURN_RADIANS_PER_SECOND / 4,
    5,
  );
  expect(firstKeyboardMoves).toBe(1);
});
