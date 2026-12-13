// The scan viewer's own input, as in walkthrough viewers: drag to look around, tap or click the
// floor to glide there, pinch (two fingers, a trackpad, or the wheel while the viewer has the
// focus) to zoom, shift-drag to slide, and the movement keys (see keyboard.ts) while the viewer
// has the focus.
//
// Spark's SparkControls are not used: they follow pointer moves on the whole document without
// checking the pressed buttons (a missed pointerup left every later hover turning the view),
// listen to WASD on the document while the photographer types elsewhere on the page, and never remove
// their document listeners.

import { type CameraVector, KeyboardMovement, type ViewTurn } from "./keyboard";

/** What the input asks of the camera, in screen pixels. */
export type ViewerMotion = {
  /** Turn the view: positive x looks right, positive y looks down. */
  look: (dx: number, dy: number) => void;
  /** Slide the camera with the drag (the scene follows the pointer). */
  slide: (dx: number, dy: number) => void;
  /** Zoom the view in by `factor` (above 1) or out (below 1); the camera stays where it is. */
  zoom: (factor: number) => void;
  /** Glide toward what lies under (x, y), in normalised device coordinates (−1 to 1, y up). */
  walkTo: (x: number, y: number, input: "touch" | "mouse") => void;
  /** Move by a distance in metres along the view's heading, kept level (up is straight up). */
  move: (distance: CameraVector) => void;
  /** Turn the view by radians: positive yaw turns right, positive pitch looks up. */
  turn: (turn: ViewTurn) => void;
};

export type ViewerControls = {
  setEnabled: (enabled: boolean) => void;
  /** Moves the camera for the held keys by one frame of `seconds`. */
  tick: (seconds: number) => void;
  readonly moving: boolean;
  detach: () => void;
};

export type ViewerControlsOptions = {
  /** Called on the first movement key the viewer takes. */
  onFirstKeyboardMove?: () => void;
  onKeyMotion?: () => void;
};

/** A press moves nothing until the pointer travelled this far: a click never nudges the view. */
export const DRAG_THRESHOLD_PX = 4;
/** A finger can shift slightly during a tap. Use CSS pixels, independent of device pixel ratio. */
const TOUCH_DRAG_THRESHOLD_PX = 10;
/** A press released within this long without dragging is a tap: a walk to that spot. */
export const TAP_MAX_MS = 500;
/** One wheel line in pixels, for browsers that report wheel deltas in lines. */
const WHEEL_LINE_PX = 16;
/** A trackpad pinch reports small deltas: it zooms this many times more per delta. */
const TRACKPAD_PINCH_GAIN = 6;
/** Wheel pixels to zoom: each pixel zooms by this fraction. */
const WHEEL_ZOOM_PER_PX = 0.0015;

type Press = {
  x: number;
  y: number;
  startX: number;
  startY: number;
  startedAt: number;
  dragging: boolean;
  touch: boolean;
  slide: boolean;
  /** Another finger joined: a pinch, never a tap. */
  pinched: boolean;
};

/** Safari's trackpad pinch: a non-standard event with the pinch's scale. */
type GestureEvent = Event & { scale: number };

function distance(a: Press, b: Press): number {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

/** Wheel deltas in pixels, whatever unit the browser reports them in. */
function wheelPixels(event: WheelEvent): number {
  if (event.deltaMode === WheelEvent.DOM_DELTA_LINE) return event.deltaY * WHEEL_LINE_PX;
  if (event.deltaMode === WheelEvent.DOM_DELTA_PAGE) return event.deltaY * window.innerHeight;
  return event.deltaY;
}

/** Two fingers: spreading them zooms in, pinching them zooms out; the camera stays put. */
function moveTwoFingers(presses: Press[], moved: Press, event: PointerEvent, motion: ViewerMotion): void {
  const [first, second] = presses;
  const before = distance(first, second);
  moved.x = event.clientX;
  moved.y = event.clientY;
  moved.dragging = true;
  const after = distance(first, second);
  if (before > 0 && after > 0) motion.zoom(after / before);
}

/** One pointer: nothing until it passed the threshold, then look (or slide with shift). */
function moveOnePointer(press: Press, event: PointerEvent, motion: ViewerMotion): void {
  if (!press.dragging) {
    const threshold = event.pointerType === "touch" ? TOUCH_DRAG_THRESHOLD_PX : DRAG_THRESHOLD_PX;
    const x = event.clientX - press.startX;
    const y = event.clientY - press.startY;
    const distance = Math.hypot(x, y);
    if (distance <= threshold) return;
    // Keep motion beyond the dead zone even if the browser coalesced a whole drag.
    press.dragging = true;
    press.x = press.startX + (x * threshold) / distance;
    press.y = press.startY + (y * threshold) / distance;
  }
  const dx = event.clientX - press.x;
  const dy = event.clientY - press.y;
  press.x = event.clientX;
  press.y = event.clientY;
  if (press.slide) motion.slide(dx, dy);
  // A finger drags the scene (look the other way); a mouse turns the view with it.
  else if (press.touch) motion.look(-dx, -dy);
  else motion.look(dx, dy);
}

/**
 * The wheel and Safari's trackpad gestures zoom. Chrome and Firefox report a trackpad pinch as a
 * wheel with the control key: that always zooms the view. A plain wheel scrolls the page past the
 * viewer until the viewer has the focus (a click or tap on it).
 */
function zoomHandlers(
  target: HTMLElement,
  motion: ViewerMotion,
  enabled: () => boolean,
): {
  onWheel: (event: WheelEvent) => void;
  onGestureStart: (event: Event) => void;
  onGestureChange: (event: Event) => void;
} {
  let gestureScale = 1;
  return {
    onWheel: (event) => {
      if (!enabled() || (!event.ctrlKey && document.activeElement !== target)) return;
      event.preventDefault();
      const pixels = wheelPixels(event) * (event.ctrlKey ? TRACKPAD_PINCH_GAIN : 1);
      motion.zoom(Math.exp(-pixels * WHEEL_ZOOM_PER_PX));
    },
    onGestureStart: (event) => {
      if (!enabled()) return;
      event.preventDefault();
      gestureScale = (event as GestureEvent).scale;
    },
    onGestureChange: (event) => {
      if (!enabled()) return;
      event.preventDefault();
      const { scale } = event as GestureEvent;
      if (gestureScale > 0 && scale > 0) motion.zoom(scale / gestureScale);
      gestureScale = scale;
    },
  };
}

/** Where `event` falls on `target`, in normalised device coordinates (−1 to 1, y up), if it has a size. */
function deviceCoordinates(target: HTMLElement, event: PointerEvent): [number, number] | null {
  const rect = target.getBoundingClientRect();
  if (rect.width === 0 || rect.height === 0) return null;
  return [
    ((event.clientX - rect.left) / rect.width) * 2 - 1,
    -(((event.clientY - rect.top) / rect.height) * 2 - 1),
  ];
}

/** A browser or system shortcut (Cmd+W, Ctrl+R, Alt+arrows) is never taken as movement. */
function isShortcut(event: KeyboardEvent): boolean {
  return event.metaKey || event.ctrlKey || event.altKey;
}

/**
 * Listens on `target` only: presses start on it and are captured, so their moves and releases
 * come back to it even outside it. A mouse moves the view only while its main button is down;
 * a move without it (a hover, or a release the browser never reported) ends the press. Keys move
 * the camera only while `target` has the focus (a press on it takes the focus), so the page keeps
 * its scrolling and its inputs their typing.
 */
export function attachViewerControls(
  target: HTMLElement,
  motion: ViewerMotion,
  options: ViewerControlsOptions = {},
): ViewerControls {
  let enabled = false;
  let movedByKeyboard = false;
  const presses = new Map<number, Press>();
  const keys = new KeyboardMovement();

  const onPointerDown = (event: PointerEvent): void => {
    if (!enabled || (event.pointerType === "mouse" && event.button !== 0)) return;
    if (event.pointerType === "mouse") event.preventDefault();
    target.focus({ preventScroll: true });
    target.setPointerCapture(event.pointerId);
    for (const press of presses.values()) press.pinched = true;
    presses.set(event.pointerId, {
      x: event.clientX,
      y: event.clientY,
      startX: event.clientX,
      startY: event.clientY,
      startedAt: event.timeStamp,
      dragging: false,
      touch: event.pointerType !== "mouse",
      slide: event.shiftKey,
      pinched: presses.size > 0,
    });
  };
  const onPointerMove = (event: PointerEvent): void => {
    const press = presses.get(event.pointerId);
    if (!press) return;
    if ((event.buttons & 1) === 0) {
      presses.delete(event.pointerId);
      return;
    }
    if (presses.size >= 2) {
      moveTwoFingers([...presses.values()], press, event, motion);
      return;
    }
    if (!press.pinched) moveOnePointer(press, event, motion);
  };
  const onPointerUp = (event: PointerEvent): void => {
    const press = presses.get(event.pointerId);
    presses.delete(event.pointerId);
    if (!press || press.dragging || press.pinched || press.slide) return;
    if (event.timeStamp - press.startedAt > TAP_MAX_MS) return;
    const at = deviceCoordinates(target, event);
    if (at) motion.walkTo(at[0], at[1], press.touch ? "touch" : "mouse");
  };
  const onPointerEnd = (event: PointerEvent): void => {
    presses.delete(event.pointerId);
  };
  const { onWheel, onGestureStart, onGestureChange } = zoomHandlers(target, motion, () => enabled);
  const onContextMenu = (event: Event): void => {
    if (enabled) event.preventDefault();
  };
  const onKeyDown = (event: KeyboardEvent): void => {
    if (!enabled || isShortcut(event)) return;
    if (!keys.press(event.code, event.shiftKey)) return;
    event.preventDefault();
    options.onKeyMotion?.();
    if (!movedByKeyboard) {
      movedByKeyboard = true;
      options.onFirstKeyboardMove?.();
    }
  };
  const onKeyUp = (event: KeyboardEvent): void => {
    if (keys.release(event.code, event.shiftKey)) event.preventDefault();
  };
  // A key released while the focus was elsewhere never comes back: let go of all of them.
  const onBlur = (): void => keys.stop();

  const listeners: Array<[string, (event: never) => void, AddEventListenerOptions?]> = [
    ["pointerdown", onPointerDown],
    ["pointermove", onPointerMove],
    ["pointerup", onPointerUp],
    ["pointercancel", onPointerEnd],
    ["lostpointercapture", onPointerEnd],
    ["wheel", onWheel, { passive: false }],
    ["gesturestart", onGestureStart, { passive: false }],
    ["gesturechange", onGestureChange, { passive: false }],
    ["contextmenu", onContextMenu],
    ["keydown", onKeyDown],
    ["keyup", onKeyUp],
    ["blur", onBlur],
  ];
  for (const [type, listener, options] of listeners)
    target.addEventListener(type, listener as EventListener, options);

  return {
    setEnabled: (next) => {
      enabled = next;
      if (!next) {
        presses.clear();
        keys.stop();
      }
    },
    get moving() {
      return keys.active;
    },
    tick: (seconds) => {
      if (!keys.active) return;
      const turn = keys.turn(seconds);
      const distance = keys.step(seconds);
      if (turn.yaw !== 0 || turn.pitch !== 0) motion.turn(turn);
      if (distance.right !== 0 || distance.up !== 0 || distance.forward !== 0) motion.move(distance);
    },
    detach: () => {
      for (const [type, listener] of listeners) target.removeEventListener(type, listener as EventListener);
      presses.clear();
      keys.stop();
    },
  };
}
