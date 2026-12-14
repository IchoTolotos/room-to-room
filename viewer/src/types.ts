import type { ScanViewerPose } from "../../reconstruction/types";

export type Viewpoint = { pose: ScanViewerPose; label: string; fov: number };
export type Room = Viewpoint & { id: string };
export type Model = "full" | "uniform" | "selected";
export type LoadingMode = "nearby" | "all";
export type Region = "living" | "west" | "bedroom";
type Part = Pick<Run, "bytes" | "gaussians" | "sha256"> & { file: string };
type Score = { psnr: number; ssim: number };
type Results = Record<Model, Score>;
type Match = { detail: [number, number]; note: string; id: number; label: string; scores: Results };
type Run = { bytes: number; gaussians: number; training: number; steps: number; sha256: string };
export type Guide = {
  rooms: Room[];
  matches: Match[];
  means: Results;
  models: Record<Model, Run>;
  walk: { core: Part } & Partial<Record<Region, Part>>;
};
