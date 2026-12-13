// Back-project registered colour and depth into a voxel-thinned preview cloud.

import type { DepthImage } from "./codecs/exr";
import type { GrayImage } from "./codecs/png";
import type { PointCloud } from "./codecs/spz";
import { ScanDataError } from "./scan-data-error";

export type PosedCamera = {
  extrinsics: {
    position: [number, number, number];
    /** XYZW, camera-to-world. */
    quaternion: [number, number, number, number];
    coordinateSystem: "rub" | "rdf";
  };
  intrinsics: { fx: number; fy: number; cx: number; cy: number; width: number; height: number };
};

export type RgbImage = { width: number; height: number; data: Uint8Array };

export type FrameSamplingOptions = {
  /** Every `pixelStep`-th pixel in both directions is unprojected. */
  pixelStep: number;
  /** Pixels below this confidence (0–255) are dropped. */
  minConfidence: number;
};

function rotationMatrix([x, y, z, w]: [number, number, number, number]): number[] {
  return [
    1 - 2 * (y * y + z * z),
    2 * (x * y - z * w),
    2 * (x * z + y * w),
    2 * (x * y + z * w),
    1 - 2 * (x * x + z * z),
    2 * (y * z - x * w),
    2 * (x * z - y * w),
    2 * (y * z + x * w),
    1 - 2 * (x * x + y * y),
  ];
}

/**
 * Keeps one point per voxel: overlapping frames see the same surfaces, so the first sample of a
 * voxel stands for all of them.
 */
export class VoxelPointCloud {
  private readonly seen = new Set<number>();
  private positions = new Float32Array(3 * 65536);
  private colors = new Uint8Array(3 * 65536);
  private count = 0;

  constructor(private readonly voxelMetres: number) {}

  get size(): number {
    return this.count;
  }

  private grow(): void {
    const positions = new Float32Array(this.positions.length * 2);
    positions.set(this.positions);
    const colors = new Uint8Array(this.colors.length * 2);
    colors.set(this.colors);
    this.positions = positions;
    this.colors = colors;
  }

  add({ x, y, z, r, g, b }: { x: number; y: number; z: number; r: number; g: number; b: number }): void {
    // 17 bits per axis (±1.3 km at 1 cm voxels) packs a voxel into one safe integer.
    const ix = Math.floor(x / this.voxelMetres) + 65536;
    const iy = Math.floor(y / this.voxelMetres) + 65536;
    const iz = Math.floor(z / this.voxelMetres) + 65536;
    if (ix < 0 || iy < 0 || iz < 0 || ix >= 131072 || iy >= 131072 || iz >= 131072) return;
    const key = (ix * 131072 + iy) * 131072 + iz;
    if (this.seen.has(key)) return;
    this.seen.add(key);
    if ((this.count + 1) * 3 > this.positions.length) this.grow();
    const at = this.count * 3;
    this.positions[at] = x;
    this.positions[at + 1] = y;
    this.positions[at + 2] = z;
    this.colors[at] = r;
    this.colors[at + 1] = g;
    this.colors[at + 2] = b;
    this.count += 1;
  }

  addCloud(cloud: PointCloud): void {
    const { positions, colors } = cloud;
    for (let i = 0; i < positions.length; i += 3) {
      this.add({
        x: positions[i] as number,
        y: positions[i + 1] as number,
        z: positions[i + 2] as number,
        r: colors[i] as number,
        g: colors[i + 1] as number,
        b: colors[i + 2] as number,
      });
    }
  }

  /** The kept points; above `maxPoints` an even stride thins them to fit. */
  toCloud(maxPoints = Number.POSITIVE_INFINITY): PointCloud {
    const count = this.size;
    const stride = count > maxPoints ? count / maxPoints : 1;
    const kept = Math.min(count, Math.floor(count / stride));
    const positions = new Float32Array(kept * 3);
    const colors = new Uint8Array(kept * 3);
    for (let k = 0; k < kept; k += 1) {
      const i = Math.floor(k * stride) * 3;
      for (let c = 0; c < 3; c += 1) {
        positions[k * 3 + c] = this.positions[i + c] as number;
        colors[k * 3 + c] = this.colors[i + c] as number;
      }
    }
    return { positions, colors };
  }
}

type PosedFrame = { camera: PosedCamera; depth: DepthImage; confidence: GrayImage; color: RgbImage };

/** A posed frame's depth with its confidence, without the color: what sampling needs. */
export type PosedDepthFrame = { camera: PosedCamera; depth: DepthImage; confidence: GrayImage };

function assertFrameGrids({ camera, depth, confidence }: PosedDepthFrame): void {
  if (depth.width !== camera.intrinsics.width || depth.height !== camera.intrinsics.height) {
    throw new ScanDataError("Depth grid does not match the camera intrinsics");
  }
  if (confidence.width !== depth.width || confidence.height !== depth.height) {
    throw new ScanDataError("Confidence grid does not match the depth grid");
  }
}

/** The pixel's depth when it is measured and confident enough, else null. */
function usableDepth(frame: PosedDepthFrame, index: number, minConfidence: number): number | null {
  const d = frame.depth.data[index] as number;
  if (!Number.isFinite(d) || d <= 0) return null;
  return (frame.confidence.data[index] as number) < minConfidence ? null : d;
}

/** The color pixel under depth pixel (u, v); the color image may be larger than the depth grid. */
function colorIndex({ color, depth }: PosedFrame, u: number, v: number): number {
  const row = Math.min(color.height - 1, Math.floor((v * color.height) / depth.height));
  const column = Math.min(color.width - 1, Math.floor((u * color.width) / depth.width));
  return (row * color.width + column) * 3;
}

/**
 * Unprojects every `pixelStep`-th depth pixel into world space: `onPoint` gets each usable one with
 * its pixel, `onUnusable` each pixel without confident depth (glass, mirrors, too far). The pixel
 * tuple is reused within the frame and is only valid during the callback.
 */
export function samplePosedFrame(
  frame: PosedDepthFrame,
  options: FrameSamplingOptions,
  onPoint: (x: number, y: number, z: number, pixel: readonly [u: number, v: number]) => void,
  onUnusable?: (u: number, v: number) => void,
): void {
  assertFrameGrids(frame);
  const { depth } = frame;
  const { intrinsics, extrinsics } = frame.camera;
  const m = rotationMatrix(extrinsics.quaternion);
  const [px, py, pz] = extrinsics.position;
  // RUB cameras look along -Z with +Y up; RDF cameras look along +Z with +Y down.
  const sign = extrinsics.coordinateSystem === "rub" ? -1 : 1;
  const pixel: [u: number, v: number] = [0, 0];
  for (let v = 0; v < depth.height; v += options.pixelStep) {
    for (let u = 0; u < depth.width; u += options.pixelStep) {
      const d = usableDepth(frame, v * depth.width + u, options.minConfidence);
      if (d === null) {
        onUnusable?.(u, v);
        continue;
      }
      const cx = ((u + 0.5 - intrinsics.cx) / intrinsics.fx) * d;
      const cy = sign * ((v + 0.5 - intrinsics.cy) / intrinsics.fy) * d;
      const cz = sign * d;
      pixel[0] = u;
      pixel[1] = v;
      onPoint(
        (m[0] as number) * cx + (m[1] as number) * cy + (m[2] as number) * cz + px,
        (m[3] as number) * cx + (m[4] as number) * cy + (m[5] as number) * cz + py,
        (m[6] as number) * cx + (m[7] as number) * cy + (m[8] as number) * cz + pz,
        pixel,
      );
    }
  }
}

/**
 * Unprojects one posed frame's depth into world space and adds its colored points; `onPoint` also
 * sees every sampled point, before the voxel thinning (the coverage counts).
 */
export function addPosedFrame(
  cloud: VoxelPointCloud,
  frame: PosedFrame,
  options: FrameSamplingOptions,
  onPoint?: (x: number, y: number, z: number) => void,
): void {
  const { color } = frame;
  samplePosedFrame(frame, options, (x, y, z, [u, v]) => {
    onPoint?.(x, y, z);
    const ci = colorIndex(frame, u, v);
    cloud.add({
      x,
      y,
      z,
      r: color.data[ci] as number,
      g: color.data[ci + 1] as number,
      b: color.data[ci + 2] as number,
    });
  });
}

/** A cloud as bytes for an intermediate object: a point count, positions, then colors. */
export function serializeCloud(cloud: PointCloud): Uint8Array {
  const count = cloud.positions.length / 3;
  const out = new Uint8Array(4 + count * 12 + count * 3);
  new DataView(out.buffer).setUint32(0, count, true);
  out.set(new Uint8Array(cloud.positions.buffer, cloud.positions.byteOffset, count * 12), 4);
  out.set(cloud.colors, 4 + count * 12);
  return out;
}

export function deserializeCloud(bytes: Uint8Array): PointCloud {
  if (bytes.byteLength < 4) throw new ScanDataError("A preview part is truncated");
  const count = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength).getUint32(0, true);
  if (bytes.byteLength !== 4 + count * 15) throw new ScanDataError("A preview part has the wrong size");
  const positions = new Float32Array(count * 3);
  new Uint8Array(positions.buffer).set(bytes.subarray(4, 4 + count * 12));
  const colors = bytes.slice(4 + count * 12, 4 + count * 15);
  return { positions, colors };
}
