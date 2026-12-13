// Which directions of a room the kept photos show, from where the camera pointed. The phone knows
// its direction (gyro) and how many photos it kept and when, not where the photographer stands, so this
// tracks only that: every eye-level direction photographed in two separate passes, and a few
// photos tilted up and down. The guidance (capture-guidance.ts) asks the photographer to step sideways
// between the passes; whether they did, the phone cannot tell, and nothing here claims it.

import { CAPTURE_POLICY } from "./capture-policy";

/** Eye-level directions around the photographer: 12 sectors of 30°. */
export const LEVEL_SECTORS = 12;
/** Tilted views are counted in coarser sectors of 60°. */
export const TILT_SECTORS = 6;
/** Elevation from which a photo looks up (upper wall and ceiling), and below which it looks down. */
export const LOOK_UP_MIN_ELEVATION_DEG = 25;
export const LOOK_DOWN_MAX_ELEVATION_DEG = -20;
/** Tilted sectors with a photo after which up (or down) counts as done. */
export const TILT_SECTORS_FOR_DONE = 2;
/**
 * A photo of a direction starts a new pass when the camera last saw it this long ago and pointed
 * elsewhere in between: the photographer came back to it.
 */
export const PASS_GAP_MS = 3_000;
/** After the step-aside request, photos of the direction from this long on start its second pass. */
export const STEP_SETTLE_MS = 1_500;
/**
 * A direction photographed continuously for this long, with at least DONE_MIN_PHOTOS photos, is
 * done too: a photographer who steps sideways while still pointing at the same wall never leaves it.
 */
export const DONE_MIN_SPAN_MS = 4_000;
export const DONE_MIN_PHOTOS = 4;
/**
 * The walk-in tip, said only when it is clearly true: this many photos of the room, every one
 * within WALK_IN_TIP_MAX_HEADING_DEG of heading.
 */
export const WALK_IN_TIP_MIN_PHOTOS = 15;
export const WALK_IN_TIP_MAX_HEADING_DEG = 60;
/**
 * The room's kept photos average below this luma (0–255): they pass the per-photo check
 * (CAPTURE_POLICY.minBrightness) but a dim room reconstructs poorly and differs from lit neighbours.
 */
export const DIM_ROOM_BRIGHTNESS = 70;
export const DIM_ROOM_MIN_PHOTOS = 5;
const HEADING_BINS = 72;

export type LevelSector = {
  readonly photos: number;
  /** Separate passes over this direction (see PASS_GAP_MS and STEP_SETTLE_MS). */
  readonly passes: number;
  readonly firstAt: number | null;
  readonly lastAt: number | null;
  /** When the current pass began. */
  readonly passStartAt: number | null;
  /** When the photographer was last asked to step aside and photograph this direction again. */
  readonly stepAskedAt: number | null;
};

export type Coverage = {
  readonly level: readonly LevelSector[];
  /** Tilted sectors seen, TILT_SECTORS each. */
  readonly up: readonly boolean[];
  readonly down: readonly boolean[];
  /** The level sector of the previous photo, or null when it was tilted or had no direction. */
  readonly lastSector: number | null;
  /** Kept photos of the room since capture (re)started, with or without a direction. */
  readonly photos: number;
  /** Headings seen, in HEADING_BINS bins of 5°. */
  readonly headings: readonly boolean[];
  readonly brightnessSum: number;
  readonly brightnessCount: number;
};

export type CoverageView = {
  yawDeg: number | null;
  elevationDeg: number | null;
  /** Mean luma of the photo (0–255). */
  brightness?: number | null;
  /** When the photo was kept, in ms on one monotonic clock. */
  at: number;
};

export type SectorState = "empty" | "started" | "done";

const EMPTY_SECTOR: LevelSector = {
  photos: 0,
  passes: 0,
  firstAt: null,
  lastAt: null,
  passStartAt: null,
  stepAskedAt: null,
};

export function createCoverage(): Coverage {
  return {
    level: Array.from({ length: LEVEL_SECTORS }, () => EMPTY_SECTOR),
    up: Array.from({ length: TILT_SECTORS }, () => false),
    down: Array.from({ length: TILT_SECTORS }, () => false),
    lastSector: null,
    photos: 0,
    headings: Array.from({ length: HEADING_BINS }, () => false),
    brightnessSum: 0,
    brightnessCount: 0,
  };
}

export function sectorIndex(sectors: number, yawDeg: number): number {
  const normalized = ((yawDeg % 360) + 360) % 360;
  // Math.min guards the float edge where normalized rounds up to 360.
  return Math.min(sectors - 1, Math.floor((normalized / 360) * sectors));
}

/** The centre of a level sector, in degrees. */
export function sectorCenterDeg(sector: number): number {
  return (sector + 0.5) * (360 / LEVEL_SECTORS);
}

export type ViewBand = "up" | "level" | "down";

/** Which band a direction falls in, or null when it films the floor (refused at capture anyway). */
export function viewBand(elevationDeg: number): ViewBand | null {
  if (elevationDeg < CAPTURE_POLICY.minElevationDeg) return null;
  if (elevationDeg >= LOOK_UP_MIN_ELEVATION_DEG) return "up";
  if (elevationDeg <= LOOK_DOWN_MAX_ELEVATION_DEG) return "down";
  return "level";
}

function startsNewPass(sector: LevelSector, at: number, cameFromElsewhere: boolean): boolean {
  if (sector.photos === 0) return true;
  const returned = cameFromElsewhere && sector.lastAt !== null && at - sector.lastAt >= PASS_GAP_MS;
  const stepped =
    sector.stepAskedAt !== null &&
    at - sector.stepAskedAt >= STEP_SETTLE_MS &&
    (sector.passStartAt === null || sector.passStartAt < sector.stepAskedAt);
  return returned || stepped;
}

function withLevelPhoto(coverage: Coverage, index: number, at: number): readonly LevelSector[] {
  return coverage.level.map((sector, sectorIndexValue) => {
    if (sectorIndexValue !== index) return sector;
    const newPass = startsNewPass(sector, at, coverage.lastSector !== index);
    return {
      ...sector,
      photos: sector.photos + 1,
      passes: sector.passes + (newPass ? 1 : 0),
      firstAt: sector.firstAt ?? at,
      lastAt: at,
      passStartAt: newPass ? at : sector.passStartAt,
    };
  });
}

function withTilt(seen: readonly boolean[], yawDeg: number): readonly boolean[] {
  const index = sectorIndex(TILT_SECTORS, yawDeg);
  return seen[index] ? seen : seen.map((value, k) => value || k === index);
}

/** Adds one kept photo. Without a direction it only counts as a photo (and for brightness). */
export function recordView(coverage: Coverage, view: CoverageView): Coverage {
  const { yawDeg, elevationDeg, brightness } = view;
  const hasDirection =
    yawDeg !== null && Number.isFinite(yawDeg) && elevationDeg !== null && Number.isFinite(elevationDeg);
  const band = hasDirection ? viewBand(elevationDeg) : null;
  const levelIndex = band === "level" ? sectorIndex(LEVEL_SECTORS, yawDeg as number) : null;
  return {
    level: levelIndex === null ? coverage.level : withLevelPhoto(coverage, levelIndex, view.at),
    up: band === "up" ? withTilt(coverage.up, yawDeg as number) : coverage.up,
    down: band === "down" ? withTilt(coverage.down, yawDeg as number) : coverage.down,
    lastSector: levelIndex,
    photos: coverage.photos + 1,
    headings: hasDirection
      ? coverage.headings.map((seen, bin) => seen || bin === sectorIndex(HEADING_BINS, yawDeg as number))
      : coverage.headings,
    brightnessSum: coverage.brightnessSum + (brightness == null ? 0 : brightness),
    brightnessCount: coverage.brightnessCount + (brightness == null ? 0 : 1),
  };
}

/** Notes that the photographer was asked to step aside and photograph this direction again. */
export function markStepAsked(coverage: Coverage, sector: number, at: number): Coverage {
  return {
    ...coverage,
    level: coverage.level.map((entry, index) => (index === sector ? { ...entry, stepAskedAt: at } : entry)),
  };
}

export function sectorState(sector: LevelSector): SectorState {
  if (sector.photos === 0) return "empty";
  const twoPasses = sector.passes >= 2;
  const longPass =
    sector.photos >= DONE_MIN_PHOTOS &&
    sector.firstAt !== null &&
    sector.lastAt !== null &&
    sector.lastAt - sector.firstAt >= DONE_MIN_SPAN_MS;
  return twoPasses || longPass ? "done" : "started";
}

export function levelSectorStates(coverage: Coverage): SectorState[] {
  return coverage.level.map(sectorState);
}

export function tiltDone(seen: readonly boolean[]): boolean {
  return seen.filter(Boolean).length >= TILT_SECTORS_FOR_DONE;
}

/** What the ring shows, in numbers: for the room-finished event and the ring's accessible label. */
export type RingSummary = {
  sectors: number;
  seen: number;
  done: number;
  upDone: boolean;
  downDone: boolean;
};

export function ringSummary(coverage: Coverage): RingSummary {
  const states = levelSectorStates(coverage);
  return {
    sectors: states.length,
    seen: states.filter((state) => state !== "empty").length,
    done: states.filter((state) => state === "done").length,
    upDone: tiltDone(coverage.up),
    downDone: tiltDone(coverage.down),
  };
}

/** Every eye-level direction done, and up and down. */
export function ringComplete(summary: RingSummary): boolean {
  return summary.done === summary.sectors && summary.upDone && summary.downDone;
}

/** The narrowest arc (degrees) holding every heading seen: 360 minus the widest gap between them. */
export function headingSpreadDeg(coverage: Coverage): number {
  const bins = coverage.headings;
  const seen = bins.flatMap((value, bin) => (value ? [bin] : []));
  if (seen.length === 0) return 0;
  let widestGap = 0;
  for (let k = 0; k < seen.length; k += 1) {
    const here = seen[k] as number;
    const next = k + 1 < seen.length ? (seen[k + 1] as number) : (seen[0] as number) + bins.length;
    widestGap = Math.max(widestGap, next - here - 1);
  }
  return ((bins.length - widestGap) * 360) / bins.length;
}

/** Many photos, all looking one way: the room's other side, back towards the door, is missing. */
export function needsWalkInTip(coverage: Coverage): boolean {
  return (
    coverage.photos >= WALK_IN_TIP_MIN_PHOTOS &&
    coverage.headings.some(Boolean) &&
    headingSpreadDeg(coverage) <= WALK_IN_TIP_MAX_HEADING_DEG
  );
}

export function isDimRoom(coverage: Coverage): boolean {
  return (
    coverage.brightnessCount >= DIM_ROOM_MIN_PHOTOS &&
    coverage.brightnessSum / coverage.brightnessCount < DIM_ROOM_BRIGHTNESS
  );
}
