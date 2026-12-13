// Reads the 8-bit, non-interlaced grayscale PNG confidence maps from an RGB-D reconstruction.
// Other PNG layouts are refused rather than misread.

import { inflateZlib } from "./zlib";

export type GrayImage = { width: number; height: number; data: Uint8Array };

const SIGNATURE = [137, 80, 78, 71, 13, 10, 26, 10];
const CHANNELS_BY_COLOR_TYPE: Record<number, number> = { 0: 1, 2: 3, 4: 2, 6: 4 };

function paeth(a: number, b: number, c: number): number {
  const p = a + b - c;
  const pa = Math.abs(p - a);
  const pb = Math.abs(p - b);
  const pc = Math.abs(p - c);
  if (pa <= pb && pa <= pc) return a;
  return pb <= pc ? b : c;
}

function unfilter(raw: Uint8Array, width: number, height: number, channels: number): Uint8Array {
  const stride = width * channels;
  const out = new Uint8Array(stride * height);
  for (let y = 0; y < height; y += 1) {
    const filter = raw[y * (stride + 1)] as number;
    const src = y * (stride + 1) + 1;
    const row = y * stride;
    for (let x = 0; x < stride; x += 1) {
      const left = x >= channels ? (out[row + x - channels] as number) : 0;
      const up = y > 0 ? (out[row - stride + x] as number) : 0;
      const upLeft = y > 0 && x >= channels ? (out[row - stride + x - channels] as number) : 0;
      const value = raw[src + x] as number;
      let predicted = 0;
      if (filter === 1) predicted = left;
      else if (filter === 2) predicted = up;
      else if (filter === 3) predicted = (left + up) >> 1;
      else if (filter === 4) predicted = paeth(left, up, upLeft);
      else if (filter !== 0) throw new Error(`Unknown PNG filter ${filter}`);
      out[row + x] = (value + predicted) & 0xff;
    }
  }
  return out;
}

type PngChunks = { width: number; height: number; channels: number; parts: Uint8Array[] };

function readChunks(buffer: ArrayBuffer): PngChunks {
  const bytes = new Uint8Array(buffer);
  const view = new DataView(buffer);
  if (!SIGNATURE.every((value, index) => bytes[index] === value)) throw new Error("Not a PNG file");
  let width = 0;
  let height = 0;
  let channels = 0;
  const parts: Uint8Array[] = [];
  for (let offset = 8; offset < bytes.length;) {
    const length = view.getUint32(offset);
    const type = String.fromCharCode(...bytes.subarray(offset + 4, offset + 8));
    const body = bytes.subarray(offset + 8, offset + 8 + length);
    if (type === "IHDR") {
      width = view.getUint32(offset + 8);
      height = view.getUint32(offset + 12);
      const bitDepth = body[8];
      channels = CHANNELS_BY_COLOR_TYPE[body[9] as number] ?? 0;
      if (bitDepth !== 8 || channels === 0 || body[12] !== 0) {
        throw new Error("Only 8-bit non-interlaced PNG files are supported");
      }
    } else if (type === "IDAT") parts.push(body);
    else if (type === "IEND") break;
    offset += 12 + length;
  }
  return { width, height, channels, parts };
}

function concatenate(parts: Uint8Array[]): Uint8Array {
  const packed = new Uint8Array(parts.reduce((sum, part) => sum + part.length, 0));
  let cursor = 0;
  for (const part of parts) {
    packed.set(part, cursor);
    cursor += part.length;
  }
  return packed;
}

/** Decodes the PNG and returns its first channel (the gray value of a confidence map). */
export async function decodeGrayPng(buffer: ArrayBuffer): Promise<GrayImage> {
  const { width, height, channels, parts } = readChunks(buffer);
  const pixels = unfilter(await inflateZlib(concatenate(parts)), width, height, channels);
  if (channels === 1) return { width, height, data: pixels };
  const gray = new Uint8Array(width * height);
  for (let i = 0; i < gray.length; i += 1) gray[i] = pixels[i * channels] as number;
  return { width, height, data: gray };
}
