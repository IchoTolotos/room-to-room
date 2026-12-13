export type ScanViewerPose = {
  position: [number, number, number];
  quaternion: [number, number, number, number];
  /** rub: x right, y up, looks along -z (three.js); rdf: x right, y down, looks along +z. */
  coordinate_system: "rub" | "rdf";
};

export type ScanCoverageDirection = "front" | "right" | "back" | "left";

/** A draft's coverage hints (coverage.ts). */
export type ScanCoverage = {
  version: 1;
  cell_size_m: number;
  /** Floor cells with measured surfaces near the walk, and how many of them few photos saw. */
  surface_cells: number;
  thin_cells: number;
  /** World positions of thinly covered cells, for the viewer. */
  markers: Array<[number, number, number]>;
  /** Rooms with hints: directions (from the room's first photo) with thin spots, and camera jumps. */
  rooms: Array<{ room_id: string | null; thin_directions: ScanCoverageDirection[]; gaps: number }>;
};
