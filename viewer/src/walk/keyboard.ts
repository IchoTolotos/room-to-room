// Keyboard movement through the scan: W/A/S/D (or ↑/↓) move forward, left, back and right along
// the view, Q and E move down and up, Shift moves faster; ←/→ turn and Page Up/Down look up and
// down, so a keyboard alone can look around. The camera speeds up and slows down smoothly, the
// same at any frame rate.

/** A vector in the camera's own frame, in metres or metres per second. */
export type CameraVector = { right: number; up: number; forward: number };

/** Walking pace indoors, in metres per second. */
export const WALK_SPEED_MPS = 1.2;
/** Shift moves this many times faster. */
export const FAST_FACTOR = 3;
/** The time constant of speeding up and slowing down: about 95 % of the speed after 3×. */
const SMOOTHING_SECONDS = 0.08;
/** A longer frame (a stalled tab, the first frame after a pause) moves as if it were this long. */
export const MAX_STEP_SECONDS = 0.1;
/** Below this speed the camera stands still, so a released key ends in a stop. */
const REST_SPEED_MPS = 0.001;

/** Keys by `KeyboardEvent.code`: the key's place, so QWERTZ and AZERTY layouts move alike. */
const KEY_DIRECTIONS: Readonly<Record<string, Readonly<Partial<CameraVector>>>> = {
  KeyW: { forward: 1 },
  ArrowUp: { forward: 1 },
  KeyS: { forward: -1 },
  ArrowDown: { forward: -1 },
  KeyA: { right: -1 },
  KeyD: { right: 1 },
  KeyQ: { up: -1 },
  KeyE: { up: 1 },
};

/** Keys that turn the view: positive yaw turns right, positive pitch looks up. */
const TURN_KEYS: Readonly<Record<string, Readonly<{ yaw?: number; pitch?: number }>>> = {
  ArrowLeft: { yaw: -1 },
  ArrowRight: { yaw: 1 },
  PageUp: { pitch: 1 },
  PageDown: { pitch: -1 },
};

/** How fast the turning keys turn the view: a quarter turn a second. */
export const TURN_RADIANS_PER_SECOND = Math.PI / 2;

/** A turn of the view in radians: positive yaw turns right, positive pitch looks up. */
export type ViewTurn = { yaw: number; pitch: number };

/** Whether the key moves or turns the camera. */
export function isMovementKey(code: string): boolean {
  return code in KEY_DIRECTIONS || code in TURN_KEYS;
}

/** Where the held keys ask to go, in metres per second; opposite keys cancel out. */
export function targetVelocity(held: ReadonlySet<string>, fast: boolean): CameraVector {
  const direction: CameraVector = { right: 0, up: 0, forward: 0 };
  for (const code of held) {
    const key = KEY_DIRECTIONS[code];
    if (!key) continue;
    direction.right += key.right ?? 0;
    direction.up += key.up ?? 0;
    direction.forward += key.forward ?? 0;
  }
  const clamp = (value: number): number => Math.max(-1, Math.min(1, value));
  const right = clamp(direction.right);
  const up = clamp(direction.up);
  const forward = clamp(direction.forward);
  // Diagonals move no faster than straight lines.
  const length = Math.hypot(right, up, forward);
  if (length === 0) return { right: 0, up: 0, forward: 0 };
  const speed = (WALK_SPEED_MPS * (fast ? FAST_FACTOR : 1)) / length;
  return { right: right * speed, up: up * speed, forward: forward * speed };
}

/**
 * Held keys and the camera's current velocity. Each frame `step` eases the velocity toward the
 * held keys' target by the frame's length and returns how far the camera moves in that frame.
 */
export class KeyboardMovement {
  private readonly held = new Set<string>();
  private fast = false;
  private velocity: CameraVector = { right: 0, up: 0, forward: 0 };

  /** Records a key press; returns whether the key moves the camera. */
  press(code: string, shift: boolean): boolean {
    this.fast = shift;
    if (!isMovementKey(code)) return false;
    this.held.add(code);
    return true;
  }

  /** Records a key release; returns whether the key moves the camera. */
  release(code: string, shift: boolean): boolean {
    this.fast = shift;
    return this.held.delete(code);
  }

  /** Lets go of every key and stops at once (focus left the viewer, or the controls turned off). */
  stop(): void {
    this.held.clear();
    this.fast = false;
    this.velocity = { right: 0, up: 0, forward: 0 };
  }

  /** Whether the camera is moving or about to: the frame loop has work to do. */
  get active(): boolean {
    return this.held.size > 0 || Math.hypot(this.velocity.right, this.velocity.up, this.velocity.forward) > 0;
  }

  /** How far the held turning keys turn the view over `seconds`; opposite keys cancel out. */
  turn(seconds: number): ViewTurn {
    const dt = Math.max(0, Math.min(MAX_STEP_SECONDS, seconds));
    const turn: ViewTurn = { yaw: 0, pitch: 0 };
    for (const code of this.held) {
      turn.yaw += TURN_KEYS[code]?.yaw ?? 0;
      turn.pitch += TURN_KEYS[code]?.pitch ?? 0;
    }
    return { yaw: turn.yaw * TURN_RADIANS_PER_SECOND * dt, pitch: turn.pitch * TURN_RADIANS_PER_SECOND * dt };
  }

  /** Advances by `seconds` and returns the camera's displacement in metres. */
  step(seconds: number): CameraVector {
    const dt = Math.max(0, Math.min(MAX_STEP_SECONDS, seconds));
    const target = targetVelocity(this.held, this.fast);
    const blend = 1 - Math.exp(-dt / SMOOTHING_SECONDS);
    const ease = (from: number, to: number): number => to + (from - to) * (1 - blend);
    let velocity: CameraVector = {
      right: ease(this.velocity.right, target.right),
      up: ease(this.velocity.up, target.up),
      forward: ease(this.velocity.forward, target.forward),
    };
    if (this.held.size === 0 && Math.hypot(velocity.right, velocity.up, velocity.forward) < REST_SPEED_MPS) {
      velocity = { right: 0, up: 0, forward: 0 };
    }
    // The exact distance of the eased speed over the frame: one long frame and many short ones
    // move the camera equally far.
    const travel = (from: number, to: number): number => to * dt + (from - to) * SMOOTHING_SECONDS * blend;
    const moved: CameraVector = {
      right: travel(this.velocity.right, target.right),
      up: travel(this.velocity.up, target.up),
      forward: travel(this.velocity.forward, target.forward),
    };
    this.velocity = velocity;
    return moved;
  }
}
