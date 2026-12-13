// The parts of a splat model the walkable area needs: where each splat sits, how opaque it is
// and how large it is. Read straight from the .spz file (the open SPZ format, versions 2 and 3),
// in the splats' file order, which is also the order the renderer holds them in.

/** Splat centres (x, y, z per splat), opacity 0–255, and each splat's largest radius in metres. */
export type SplatCloud = {
  count: number;
  positions: Float32Array;
  opacity: Uint8Array;
  maxScale: Float32Array;
};

/** "NGSP" read as a little-endian 32-bit number: the first four bytes of every SPZ payload. */
const SPZ_MAGIC = 0x5053474e;
const HEADER_BYTES = 16;

/** Reads a gunzipped SPZ payload. Throws on anything else, or on an SPZ version it cannot read. */
export function decodeSpz(raw: Uint8Array): SplatCloud {
  if (raw.byteLength < HEADER_BYTES) throw new Error("SPZ payload is shorter than its header");
  const view = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
  if (view.getUint32(0, true) !== SPZ_MAGIC) throw new Error("Not an SPZ payload");
  const version = view.getUint32(4, true);
  // Version 1 stores float16 positions; versions 2 and 3 differ only after the scales.
  if (version !== 2 && version !== 3) throw new Error(`Unsupported SPZ version ${version}`);
  const count = view.getUint32(8, true);
  const fractionalBits = raw[13];
  const positionsAt = HEADER_BYTES;
  const opacityAt = positionsAt + count * 9;
  const scalesAt = opacityAt + count * 4; // alpha (1 byte), then colour (3 bytes) per splat
  if (raw.byteLength < scalesAt + count * 3) throw new Error("SPZ payload is truncated");

  const positions = new Float32Array(count * 3);
  const unit = 1 / (1 << fractionalBits);
  for (let i = 0; i < count * 3; i++) {
    const at = positionsAt + i * 3;
    let value = raw[at] | (raw[at + 1] << 8) | (raw[at + 2] << 16);
    if (value & 0x800000) value -= 0x1000000;
    positions[i] = value * unit;
  }
  const opacity = raw.slice(opacityAt, opacityAt + count);
  const maxScale = new Float32Array(count);
  for (let i = 0; i < count; i++) {
    const at = scalesAt + i * 3;
    // Scales are log radii, stored as (ln(radius) + 10) * 16.
    const largest = Math.max(raw[at], raw[at + 1], raw[at + 2]);
    maxScale[i] = Math.exp(largest / 16 - 10);
  }
  return { count, positions, opacity, maxScale };
}

/** Gunzips an .spz file (gzip around the SPZ payload) and reads it. */
export async function readSpz(file: ArrayBuffer): Promise<SplatCloud> {
  const stream = new Blob([file]).stream().pipeThrough(new DecompressionStream("gzip"));
  return decodeSpz(new Uint8Array(await new Response(stream).arrayBuffer()));
}
