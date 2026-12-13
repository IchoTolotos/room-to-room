// Walking through a scan: every camera move stays on the walkable area and between the eye
// heights, and a tap or click on the floor picks where to glide to. Plain vector math in model
// coordinates, so the scene, the tests and any model share it.

import type { UpAxis, WalkableGrid } from "./walkable-area";

export type Vec3 = [number, number, number];

/** A move is checked in steps this long, so it never jumps a wall. */
const STEP_METRES = 0.04;
/** A tap's destination snaps to a standable point this close to it, or the tap does nothing. */
const SNAP_METRES = 0.9;
/** A tap closer than this to the camera moves nothing. */
export const MIN_WALK_METRES = 0.2;
/** Gliding speed and the bounds of a glide's length. */
const GLIDE_METRES_PER_SECOND = 1.8;
const MIN_GLIDE_SECONDS = 0.4;
const MAX_GLIDE_SECONDS = 1.4;

type Local = { a: number; b: number; h: number };

function axes(up: UpAxis): [number, number] {
  return [(up.axis + 1) % 3, (up.axis + 2) % 3];
}

/** The camera's way of moving: clamped moves and tap destinations on one walkable area. */
export class Walk {
  readonly area: WalkableGrid;
  private readonly stride: number;
  private readonly axisA: number;
  private readonly axisB: number;

  constructor(area: WalkableGrid) {
    this.area = area;
    // Keep each step within a single cell crossing per axis, even on fine grids.
    this.stride = Math.min(STEP_METRES, area.cell * 0.9);
    [this.axisA, this.axisB] = axes(area.up);
  }

  private local(point: Vec3): Local {
    return { a: point[this.axisA], b: point[this.axisB], h: this.area.up.sign * point[this.area.up.axis] };
  }

  private model(local: Local): Vec3 {
    const point: Vec3 = [0, 0, 0];
    point[this.axisA] = local.a;
    point[this.axisB] = local.b;
    point[this.area.up.axis] = this.area.up.sign * local.h;
    return point;
  }

  private cellOf(a: number, b: number): number {
    const { area } = this;
    const column = Math.floor((a - area.originA) / area.cell);
    const row = Math.floor((b - area.originB) / area.cell);
    return column < 0 || row < 0 || column >= area.columns || row >= area.rows
      ? -1
      : row * area.columns + column;
  }

  private clearance(a: number, b: number): number {
    const cell = this.cellOf(a, b);
    return cell < 0 ? 0 : this.area.clearance[cell];
  }

  canStand(a: number, b: number): boolean {
    return this.clearance(a, b) > 0;
  }

  /** Slide along the free axis when a wall blocks a diagonal move. */
  private step(a: number, b: number, dA: number, dB: number): [number, number] {
    if (this.allowed(a, b, a + dA, b + dB)) return [a + dA, b + dB];
    if (dA !== 0 && this.allowed(a, b, a + dA, b)) return [a + dA, b];
    if (dB !== 0 && this.allowed(a, b, a, b + dB)) return [a, b + dB];
    return [a, b];
  }

  // A diagonal can enter a wall and leave it again within one step. Check both
  // neighbours at the corner so a glide cannot cut across the blocked cell.
  private allowed(a: number, b: number, nextA: number, nextB: number): boolean {
    const min = this.clearance(a, b);
    return (
      this.clearance(nextA, nextB) >= min &&
      (a === nextA || b === nextB || (this.clearance(a, nextB) >= min && this.clearance(nextA, b) >= min))
    );
  }

  /**
   * How far along the straight line from (a, b) to `to` the visitor gets: a glide follows that
   * line, so it ends at the last free step before a wall.
   */
  private reach(a: number, b: number, to: { a: number; b: number }): { a: number; b: number } {
    const steps = Math.max(1, Math.ceil(Math.hypot(to.a - a, to.b - b) / this.stride));
    const dA = (to.a - a) / steps;
    const dB = (to.b - b) / steps;
    let at = { a, b };
    for (let i = 1; i <= steps; i++) {
      const next = i === steps ? to : { a: a + dA * i, b: b + dB * i };
      if (!this.allowed(at.a, at.b, next.a, next.b)) break;
      at = next;
    }
    return at;
  }

  /** The eye height clamped between the area's lowest and highest. */
  clampHeight(height: number): number {
    return Math.min(this.area.eyeMax, Math.max(this.area.eyeMin, height));
  }

  /** Where a camera at `from` asked to move to `to` may go: stepwise along the area. */
  clamp(from: Vec3, to: Vec3): Vec3 {
    const start = this.local(from);
    if (!this.canStand(start.a, start.b)) return from;
    const end = this.local(to);
    const length = Math.hypot(end.a - start.a, end.b - start.b);
    const steps = Math.max(1, Math.ceil(length / this.stride));
    const dA = (end.a - start.a) / steps;
    const dB = (end.b - start.b) / steps;
    let { a, b } = start;
    // Each step goes from where the last one ended: a blocked step never skips over a wall.
    for (let i = 0; i < steps; i++) [a, b] = this.step(a, b, dA, dB);
    return this.model({ a, b, h: this.clampHeight(end.h) });
  }

  /** The standable point nearest to (a, b) within `radius` metres, or null. */
  private nearestStandable(a: number, b: number, radius: number): { a: number; b: number } | null {
    const { area } = this;
    if (this.canStand(a, b)) return { a, b };
    const reach = Math.ceil(radius / area.cell);
    const column = Math.floor((a - area.originA) / area.cell);
    const row = Math.floor((b - area.originB) / area.cell);
    let best: { a: number; b: number } | null = null;
    let bestDistance = radius;
    for (let r = Math.max(0, row - reach); r <= Math.min(area.rows - 1, row + reach); r++) {
      for (let c = Math.max(0, column - reach); c <= Math.min(area.columns - 1, column + reach); c++) {
        if (!area.clearance[r * area.columns + c]) continue;
        const centre = { a: area.originA + (c + 0.5) * area.cell, b: area.originB + (r + 0.5) * area.cell };
        const distance = Math.hypot(centre.a - a, centre.b - b);
        if (distance <= bestDistance) {
          bestDistance = distance;
          best = centre;
        }
      }
    }
    return best;
  }

  /**
   * Where a tap leads at eye height. A surface hit picks the spot under that surface.
   * Without a hit, use the ray's meeting with the floor. The closest standable spot is the goal,
   * and the straight glide stops before walls.
   */
  target(origin: Vec3, direction: Vec3, hit: Vec3 | null): Vec3 | null {
    const start = this.local(origin);
    if (!this.canStand(start.a, start.b)) return null;
    let goal: Local;
    if (hit) {
      goal = this.local(hit);
    } else {
      const toward = this.local(direction);
      if (toward.h >= 0) return null;
      const t = (start.h - this.area.floor) / -toward.h;
      goal = { a: start.a + toward.a * t, b: start.b + toward.b * t, h: this.area.floor };
    }
    const spot = this.nearestStandable(goal.a, goal.b, SNAP_METRES);
    if (!spot) return null;
    const end = this.reach(start.a, start.b, spot);
    if (Math.hypot(end.a - start.a, end.b - start.b) < MIN_WALK_METRES) return null;
    return this.model({ ...end, h: this.area.eye });
  }
}

/**
 * A keyboard step in model coordinates (y up), kept level: forward and right follow only the
 * view's heading (`yaw`, radians about y), never its pitch, and up is straight up. Looking down at
 * the floor and pressing W walks on, it does not sink.
 */
export function levelStep(step: { right: number; up: number; forward: number }, yaw: number): Vec3 {
  const cos = Math.cos(yaw);
  const sin = Math.sin(yaw);
  return [step.right * cos - step.forward * sin, step.up, -step.right * sin - step.forward * cos];
}

/** A glide's length in seconds for a distance in metres. */
export function glideSeconds(metres: number): number {
  return Math.min(MAX_GLIDE_SECONDS, Math.max(MIN_GLIDE_SECONDS, metres / GLIDE_METRES_PER_SECOND));
}

/** Ease in and out: slow start, slow arrival. */
export function easeInOut(progress: number): number {
  const x = Math.min(1, Math.max(0, progress));
  return x < 0.5 ? 4 * x * x * x : 1 - (-2 * x + 2) ** 3 / 2;
}
