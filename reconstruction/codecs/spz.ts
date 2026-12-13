// Writes a point cloud as an SPZ (version 2) Gaussian splat file, the compressed format the scan
// viewer and trained models share: every point becomes a small round splat.

import { gzip } from "./zlib";

/** Points as parallel arrays: positions in metres (x, y, z) and colors as 0–255 RGB. */
export type PointCloud = { positions: Float32Array; colors: Uint8Array };

const MAGIC = 0x5053474e;
const VERSION = 2;
const FRACTIONAL_BITS = 12;
const SH_C0 = 0.28209479177387814;
const COLOR_SCALE = 0.15;

function clampByte(value: number): number {
  return Math.min(255, Math.max(0, Math.round(value)));
}

export async function encodePointCloudSpz(
  cloud: PointCloud,
  options: { pointRadiusMetres: number; opacity: number },
): Promise<Uint8Array> {
  const count = cloud.positions.length / 3;
  const header = 16;
  const bytes = new Uint8Array(header + count * (9 + 1 + 3 + 3 + 3));
  const view = new DataView(bytes.buffer);
  view.setUint32(0, MAGIC, true);
  view.setUint32(4, VERSION, true);
  view.setUint32(8, count, true);
  view.setUint8(12, 0); // spherical harmonics degree
  view.setUint8(13, FRACTIONAL_BITS);
  view.setUint8(14, 0); // flags
  view.setUint8(15, 0);

  let offset = writePositions(bytes, header, cloud.positions);
  const alpha = clampByte(options.opacity * 255);
  bytes.fill(alpha, offset, offset + count);
  offset += count;
  for (let i = 0; i < count * 3; i += 1) {
    const shDc = ((cloud.colors[i] as number) / 255 - 0.5) / SH_C0;
    bytes[offset++] = clampByte((shDc * COLOR_SCALE + 0.5) * 255);
  }
  const logScale = clampByte((Math.log(options.pointRadiusMetres) + 10) * 16);
  bytes.fill(logScale, offset, offset + count * 3);
  offset += count * 3;
  // Identity rotation: x, y and z of the unit quaternion are 0, stored around 127.5.
  bytes.fill(128, offset, offset + count * 3);
  return gzip(bytes);
}

function writePositions(bytes: Uint8Array, start: number, positions: Float32Array): number {
  const count = positions.length / 3;
  let offset = start;
  const scale = 1 << FRACTIONAL_BITS;
  for (let i = 0; i < count * 3; i += 1) {
    const fixed = Math.round((positions[i] as number) * scale) & 0xffffff;
    bytes[offset++] = fixed & 0xff;
    bytes[offset++] = (fixed >> 8) & 0xff;
    bytes[offset++] = (fixed >> 16) & 0xff;
  }
  return offset;
}
