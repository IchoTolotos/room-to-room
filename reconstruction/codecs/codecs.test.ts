import { deflateSync, gunzipSync } from "node:zlib";

import { describe, expect, it } from "vitest";

import { decodeDepthExr } from "./exr";
import { decodeGrayPng } from "./png";
import { encodePointCloudSpz } from "./spz";

// Fixtures are built here byte by byte, the way OpenEXR and PNG writers lay them out, so the
// decoders are checked against the formats rather than against themselves.

function cString(text: string): number[] {
  return [...Buffer.from(text, "latin1"), 0];
}

function int32(value: number): number[] {
  const bytes = Buffer.alloc(4);
  bytes.writeInt32LE(value);
  return [...bytes];
}

function attribute(name: string, type: string, value: number[]): number[] {
  return [...cString(name), ...cString(type), ...int32(value.length), ...value];
}

/** OpenEXR's ZIP encoding: split even/odd bytes, delta-encode, then zlib. */
function exrZip(raw: Uint8Array): Uint8Array {
  const split = new Uint8Array(raw.length);
  const half = (raw.length + 1) >> 1;
  for (let i = 0, a = 0, b = half; i < raw.length; i += 2) {
    split[a++] = raw[i] as number;
    if (i + 1 < raw.length) split[b++] = raw[i + 1] as number;
  }
  const predicted = new Uint8Array(split.length);
  predicted[0] = split[0] as number;
  for (let i = 1; i < split.length; i += 1) {
    predicted[i] = ((split[i] as number) - (split[i - 1] as number) + 128 + 256) & 0xff;
  }
  return deflateSync(predicted);
}

function buildExr(input: {
  width: number;
  height: number;
  pixelType: 1 | 2;
  compression: 0 | 2 | 3;
  values: number[];
}): ArrayBuffer {
  const { width, height, pixelType, compression } = input;
  const channels = [...cString("Y"), ...int32(pixelType), 0, 0, 0, 0, ...int32(1), ...int32(1), 0];
  const header = [
    ...int32(20000630),
    ...int32(2),
    ...attribute("channels", "chlist", channels),
    ...attribute("compression", "compression", [compression]),
    ...attribute("dataWindow", "box2i", [
      ...int32(0),
      ...int32(0),
      ...int32(width - 1),
      ...int32(height - 1),
    ]),
    ...attribute("displayWindow", "box2i", [
      ...int32(0),
      ...int32(0),
      ...int32(width - 1),
      ...int32(height - 1),
    ]),
    ...attribute("lineOrder", "lineOrder", [0]),
    0,
  ];
  const linesPerChunk = compression === 3 ? 16 : 1;
  const chunks: number[][] = [];
  const bytesPerPixel = pixelType === 1 ? 2 : 4;
  for (let y = 0; y < height; y += linesPerChunk) {
    const lines = Math.min(linesPerChunk, height - y);
    const raw = Buffer.alloc(lines * width * bytesPerPixel);
    for (let i = 0; i < lines * width; i += 1) {
      const value = input.values[y * width + i] as number;
      if (pixelType === 2) raw.writeFloatLE(value, i * 4);
      else raw.writeUInt16LE(toHalf(value), i * 2);
    }
    const data = compression === 0 ? raw : exrZip(raw);
    chunks.push([...int32(y), ...int32(data.length), ...data]);
  }
  const offsetTableSize = chunks.length * 8;
  const offsets: number[] = [];
  let cursor = header.length + offsetTableSize;
  for (const chunk of chunks) {
    const bytes = Buffer.alloc(8);
    bytes.writeBigUInt64LE(BigInt(cursor));
    offsets.push(...bytes);
    cursor += chunk.length;
  }
  return new Uint8Array([...header, ...offsets, ...chunks.flat()]).buffer;
}

function toHalf(value: number): number {
  if (Number.isNaN(value)) return 0x7e00;
  const floatView = new Float32Array([value]);
  const bits = new Uint32Array(floatView.buffer)[0] as number;
  const sign = (bits >>> 16) & 0x8000;
  const exponent = ((bits >>> 23) & 0xff) - 127 + 15;
  const mantissa = (bits >>> 13) & 0x3ff;
  if (exponent <= 0) return sign;
  return sign | (exponent << 10) | mantissa;
}

function crc32(bytes: Uint8Array): number {
  let crc = ~0;
  for (const byte of bytes) {
    crc ^= byte;
    for (let k = 0; k < 8; k += 1) crc = crc & 1 ? (crc >>> 1) ^ 0xedb88320 : crc >>> 1;
  }
  return ~crc >>> 0;
}

function pngChunk(type: string, body: Uint8Array): number[] {
  const length = Buffer.alloc(4);
  length.writeUInt32BE(body.length);
  const typed = new Uint8Array([...Buffer.from(type, "latin1"), ...body]);
  const crc = Buffer.alloc(4);
  crc.writeUInt32BE(crc32(typed));
  return [...length, ...typed, ...crc];
}

/** A grayscale PNG whose rows use the given filters (0 none, 1 sub, 2 up). */
function buildGrayPng(width: number, rows: number[][], filters: number[]): ArrayBuffer {
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(rows.length, 4);
  ihdr[8] = 8;
  ihdr[9] = 0;
  const raw: number[] = [];
  rows.forEach((row, y) => {
    const filter = filters[y] as number;
    raw.push(filter);
    row.forEach((value, x) => {
      const left = x > 0 ? (row[x - 1] as number) : 0;
      const up = y > 0 ? (rows[y - 1]?.[x] as number) : 0;
      const predicted = filter === 1 ? left : filter === 2 ? up : 0;
      raw.push((value - predicted + 256) & 0xff);
    });
  });
  return new Uint8Array([
    137,
    80,
    78,
    71,
    13,
    10,
    26,
    10,
    ...pngChunk("IHDR", ihdr),
    ...pngChunk("IDAT", deflateSync(new Uint8Array(raw))),
    ...pngChunk("IEND", new Uint8Array()),
  ]).buffer;
}

describe("decodeDepthExr", () => {
  const values = Array.from({ length: 5 * 20 }, (_, i) => (i === 7 ? Number.NaN : 0.5 + i * 0.03125));

  it.each([
    ["ZIP (16-line chunks)", 3],
    ["ZIPS (1-line chunks)", 2],
    ["uncompressed", 0],
  ] as const)("reads FLOAT depth stored %s, keeping missing pixels NaN", async (_name, compression) => {
    const depth = await decodeDepthExr(buildExr({ width: 5, height: 20, pixelType: 2, compression, values }));
    expect(depth.width).toBe(5);
    expect(depth.height).toBe(20);
    expect(Number.isNaN(depth.data[7])).toBe(true);
    expect(depth.data[0]).toBeCloseTo(0.5);
    expect(depth.data[99]).toBeCloseTo(0.5 + 99 * 0.03125);
  });

  it("reads HALF depth", async () => {
    const depth = await decodeDepthExr(
      buildExr({ width: 5, height: 20, pixelType: 1, compression: 3, values }),
    );
    expect(depth.data[42]).toBeCloseTo(0.5 + 42 * 0.03125, 2);
  });

  it("refuses files it would misread", async () => {
    await expect(decodeDepthExr(new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8]).buffer)).rejects.toThrow(
      "Not an OpenEXR file",
    );
    const piz = buildExr({ width: 2, height: 1, pixelType: 2, compression: 0, values: [1, 2] });
    // Patch the compression attribute value to PIZ (4).
    const bytes = new Uint8Array(piz);
    const at = Buffer.from(bytes).indexOf(Buffer.from("compression\0compression\0", "latin1")) + 24 + 4;
    bytes[at] = 4;
    await expect(decodeDepthExr(bytes.buffer)).rejects.toThrow("Unsupported OpenEXR compression 4");
  });
});

describe("decodeGrayPng", () => {
  it("undoes row filters", async () => {
    const rows = [
      [0, 10, 20, 255],
      [5, 5, 200, 100],
      [9, 8, 7, 6],
    ];
    const image = await decodeGrayPng(buildGrayPng(4, rows, [0, 1, 2]));
    expect(image.width).toBe(4);
    expect(image.height).toBe(3);
    expect([...image.data]).toEqual(rows.flat());
  });
});

describe("encodePointCloudSpz", () => {
  it("writes an SPZ v2 file whose fields decode back to the points", async () => {
    const spz = await encodePointCloudSpz(
      {
        positions: new Float32Array([1.5, -2.25, 0.125, 0, 0, 0]),
        colors: new Uint8Array([255, 128, 0, 10, 20, 30]),
      },
      { pointRadiusMetres: 0.01, opacity: 0.95 },
    );
    const raw = gunzipSync(spz);
    expect(raw.readUInt32LE(0)).toBe(0x5053474e);
    expect(raw.readUInt32LE(4)).toBe(2);
    expect(raw.readUInt32LE(8)).toBe(2);
    const fractionalBits = raw[13] as number;
    const readFixed = (offset: number): number => {
      const value =
        (raw[offset] as number) | ((raw[offset + 1] as number) << 8) | ((raw[offset + 2] as number) << 16);
      return ((value << 8) >> 8) / 2 ** fractionalBits;
    };
    expect([readFixed(16), readFixed(19), readFixed(22)]).toEqual([1.5, -2.25, 0.125]);
    const alphaOffset = 16 + 2 * 9;
    expect(raw[alphaOffset]).toBe(242);
    const colorOffset = alphaOffset + 2;
    // SPZ colors are SH DC terms scaled by 0.15: white (255) stays brightest, mid gray at 128.
    expect(raw[colorOffset + 1]).toBe(128);
    expect(raw[colorOffset]).toBeGreaterThan(raw[colorOffset + 2] as number);
    const scaleOffset = colorOffset + 6;
    expect(Math.exp((raw[scaleOffset] as number) / 16 - 10)).toBeCloseTo(0.01, 3);
    expect(raw.length).toBe(16 + 2 * (9 + 1 + 3 + 3 + 3));
  });
});
