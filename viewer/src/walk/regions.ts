import type { Guide, LoadingMode, Region } from "../types";

// Camera boundaries in the levelled Berlin scene. The core contains the hall
// and splats visible through doorways from other regions.
export function regionAt(x: number): Region {
  return x >= 2 ? "living" : x < -0.8 ? "west" : "bedroom";
}

const regions: Region[] = ["living", "west", "bedroom"];

export function initialRegions(files: Guide["walk"], mode: LoadingMode, x: number) {
  const keys = mode === "all" ? regions : [regionAt(x)];
  return keys.flatMap((key) => {
    const part = files[key];
    return part ? [{ key, part }] : [];
  });
}

export function downloadSize(files: Guide["walk"], mode: LoadingMode, x: number) {
  const bytes = initialRegions(files, mode, x).reduce(
    (total, { part }) => total + part.bytes,
    files.core.bytes,
  );
  return (bytes / 1e6).toFixed(1) + " MB";
}
