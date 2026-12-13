// Reads the single-channel linear-depth OpenEXR files from an RGB-D reconstruction: scanline
// images with one HALF or FLOAT channel, stored uncompressed or with ZIP/ZIPS compression. Anything
// else is refused rather than misread.

import { inflateZlib } from "./zlib";

export type DepthImage = {
  width: number;
  height: number;
  /** Row-major from the top row, NaN for unreliable geometry. */
  data: Float32Array;
};

const MAGIC = 20000630;
const PIXEL_TYPE_HALF = 1;
const PIXEL_TYPE_FLOAT = 2;
const COMPRESSION_NONE = 0;
const COMPRESSION_ZIPS = 2;
const COMPRESSION_ZIP = 3;

type Header = {
  pixelType: number;
  compression: number;
  xMin: number;
  yMin: number;
  width: number;
  height: number;
};

class Reader {
  offset = 0;
  constructor(readonly view: DataView) {}
  int32(): number {
    const value = this.view.getInt32(this.offset, true);
    this.offset += 4;
    return value;
  }
  uint8(): number {
    const value = this.view.getUint8(this.offset);
    this.offset += 1;
    return value;
  }
  string(): string {
    let text = "";
    for (;;) {
      const code = this.uint8();
      if (code === 0) return text;
      text += String.fromCharCode(code);
    }
  }
}

function readChannels(reader: Reader, end: number): number[] {
  const pixelTypes: number[] = [];
  while (reader.offset < end) {
    const name = reader.string();
    if (name === "") break;
    pixelTypes.push(reader.int32());
    reader.offset += 4 + 4 + 4; // pLinear + reserved, xSampling, ySampling
  }
  return pixelTypes;
}

function readHeader(reader: Reader): Header {
  if (reader.int32() !== MAGIC) throw new Error("Not an OpenEXR file");
  const flags = reader.int32() >> 8;
  if (flags !== 0) throw new Error("Only single-part scanline OpenEXR files are supported");
  let pixelTypes: number[] = [];
  let compression = -1;
  let window: number[] = [];
  for (;;) {
    const name = reader.string();
    if (name === "") break;
    reader.string(); // attribute type
    const size = reader.int32();
    const end = reader.offset + size;
    if (name === "channels") pixelTypes = readChannels(reader, end);
    else if (name === "compression") compression = reader.uint8();
    else if (name === "dataWindow") window = [reader.int32(), reader.int32(), reader.int32(), reader.int32()];
    reader.offset = end;
  }
  return validateHeader({ pixelTypes, compression, window });
}

function validateHeader({
  pixelTypes,
  compression,
  window,
}: {
  pixelTypes: number[];
  compression: number;
  window: number[];
}): Header {
  const [xMin, yMin, xMax, yMax] = window;
  if (
    pixelTypes.length !== 1 ||
    xMin === undefined ||
    yMin === undefined ||
    xMax === undefined ||
    yMax === undefined
  ) {
    throw new Error("Only single-channel OpenEXR depth files are supported");
  }
  const pixelType = pixelTypes[0] as number;
  if (pixelType !== PIXEL_TYPE_HALF && pixelType !== PIXEL_TYPE_FLOAT) {
    throw new Error(`Unsupported OpenEXR pixel type ${pixelType}`);
  }
  if (![COMPRESSION_NONE, COMPRESSION_ZIPS, COMPRESSION_ZIP].includes(compression)) {
    throw new Error(`Unsupported OpenEXR compression ${compression}`);
  }
  return { pixelType, compression, xMin, yMin, width: xMax - xMin + 1, height: yMax - yMin + 1 };
}

/** Undoes OpenEXR's ZIP byte predictor and its even/odd byte split. */
function unpredict(bytes: Uint8Array): Uint8Array {
  for (let i = 1; i < bytes.length; i += 1) {
    bytes[i] = ((bytes[i - 1] as number) + (bytes[i] as number) - 128) & 0xff;
  }
  const out = new Uint8Array(bytes.length);
  const half = (bytes.length + 1) >> 1;
  for (let i = 0, a = 0, b = half; i < bytes.length; i += 2) {
    out[i] = bytes[a++] as number;
    if (i + 1 < bytes.length) out[i + 1] = bytes[b++] as number;
  }
  return out;
}

function halfToFloat(bits: number): number {
  const sign = bits & 0x8000 ? -1 : 1;
  const exponent = (bits >> 10) & 0x1f;
  const fraction = bits & 0x3ff;
  if (exponent === 0) return sign * 2 ** -14 * (fraction / 1024);
  if (exponent === 31) return fraction ? Number.NaN : sign * Number.POSITIVE_INFINITY;
  return sign * 2 ** (exponent - 15) * (1 + fraction / 1024);
}

export async function decodeDepthExr(buffer: ArrayBuffer): Promise<DepthImage> {
  const view = new DataView(buffer);
  const reader = new Reader(view);
  const header = readHeader(reader);
  const linesPerChunk = header.compression === COMPRESSION_ZIP ? 16 : 1;
  const chunkCount = Math.ceil(header.height / linesPerChunk);
  const offsets: number[] = [];
  for (let i = 0; i < chunkCount; i += 1) {
    offsets.push(Number(view.getBigUint64(reader.offset, true)));
    reader.offset += 8;
  }
  const bytesPerPixel = header.pixelType === PIXEL_TYPE_HALF ? 2 : 4;
  const data = new Float32Array(header.width * header.height);
  for (const offset of offsets) {
    const firstLine = view.getInt32(offset, true) - header.yMin;
    const size = view.getInt32(offset + 4, true);
    const packed = new Uint8Array(buffer, offset + 8, size);
    const lines = Math.min(linesPerChunk, header.height - firstLine);
    const expected = lines * header.width * bytesPerPixel;
    const raw =
      header.compression === COMPRESSION_NONE || size === expected
        ? packed
        : unpredict(await inflateZlib(packed));
    if (raw.length !== expected) throw new Error("Corrupt OpenEXR chunk");
    const chunk = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
    for (let i = 0; i < lines * header.width; i += 1) {
      data[firstLine * header.width + i] =
        bytesPerPixel === 2 ? halfToFloat(chunk.getUint16(i * 2, true)) : chunk.getFloat32(i * 4, true);
    }
  }
  return { width: header.width, height: header.height, data };
}

function encodeDepthHeader(width: number, height: number): Uint8Array {
  const parts: number[] = [];
  const bytes = (...values: number[]): void => {
    parts.push(...values);
  };
  const int32 = (value: number): void =>
    bytes(value & 0xff, (value >> 8) & 0xff, (value >> 16) & 0xff, (value >>> 24) & 0xff);
  const float32 = (value: number): void => {
    const view = new DataView(new ArrayBuffer(4));
    view.setFloat32(0, value, true);
    bytes(view.getUint8(0), view.getUint8(1), view.getUint8(2), view.getUint8(3));
  };
  const text = (value: string): void => bytes(...[...value].map((c) => c.charCodeAt(0)), 0);
  const attribute = (name: string, type: string, size: number, write: () => void): void => {
    text(name);
    text(type);
    int32(size);
    write();
  };
  int32(MAGIC);
  int32(2); // version 2, single-part scanline
  attribute("channels", "chlist", 2 + 16 + 1, () => {
    text("Y");
    int32(PIXEL_TYPE_FLOAT);
    bytes(0, 0, 0, 0); // pLinear + reserved
    int32(1);
    int32(1);
    bytes(0);
  });
  attribute("compression", "compression", 1, () => bytes(COMPRESSION_NONE));
  const box = (): void => {
    int32(0);
    int32(0);
    int32(width - 1);
    int32(height - 1);
  };
  attribute("dataWindow", "box2i", 16, box);
  attribute("displayWindow", "box2i", 16, box);
  attribute("lineOrder", "lineOrder", 1, () => bytes(0));
  attribute("pixelAspectRatio", "float", 4, () => float32(1));
  attribute("screenWindowCenter", "v2f", 8, () => {
    float32(0);
    float32(0);
  });
  attribute("screenWindowWidth", "float", 4, () => float32(1));
  bytes(0); // end of header
  return Uint8Array.from(parts);
}

/**
 * Writes a depth map as one scanline OpenEXR part with a single channel
 * "Y", here FLOAT and uncompressed. Used when depth is rescaled (joined posing runs).
 */
export function encodeDepthExr(depth: DepthImage): Uint8Array {
  const { width, height, data } = depth;
  if (width < 1 || height < 1 || data.length !== width * height)
    throw new Error("Depth size does not match its data");
  const header = encodeDepthHeader(width, height);
  const lineBytes = 8 + width * 4;
  const out = new Uint8Array(header.length + height * 8 + height * lineBytes);
  out.set(header);
  const view = new DataView(out.buffer);
  const firstLine = header.length + height * 8;
  for (let y = 0; y < height; y += 1) {
    const offset = firstLine + y * lineBytes;
    view.setBigUint64(header.length + y * 8, BigInt(offset), true);
    view.setInt32(offset, y, true);
    view.setInt32(offset + 4, width * 4, true);
    for (let x = 0; x < width; x += 1)
      view.setFloat32(offset + 8 + x * 4, data[y * width + x] as number, true);
  }
  return out;
}
