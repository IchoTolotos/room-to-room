import type { PointCloud } from "./codecs/spz";

/** The same voxel packing as VoxelPointCloud: 17 bits per axis in one safe integer. */
function voxelKey(x: number, y: number, z: number, voxelMetres: number): number {
  const ix = Math.floor(x / voxelMetres) + 65536;
  const iy = Math.floor(y / voxelMetres) + 65536;
  const iz = Math.floor(z / voxelMetres) + 65536;
  return (ix * 131072 + iy) * 131072 + iz;
}

/** The index of the first point of each voxel, in point order: one sort, no growing set. */
function firstPerVoxel(keys: Float64Array): Uint32Array {
  const order = new Uint32Array(keys.length);
  for (let i = 0; i < keys.length; i += 1) order[i] = i;
  order.sort((a, b) => (keys[a] as number) - (keys[b] as number) || a - b);
  // Written over the sorted order in place: the kept entries trail the reads.
  let kept = 0;
  let previousKey = Number.NaN;
  for (const index of order) {
    const key = keys[index] as number;
    if (key === previousKey) continue;
    order[kept] = index;
    kept += 1;
    previousKey = key;
  }
  return order.subarray(0, kept).sort();
}

/** At most `budget` points of the cloud, evenly spread over it (an even stride). */
export function thinEvenly(cloud: PointCloud, budget: number): PointCloud {
  const points = cloud.positions.length / 3;
  if (points <= budget) return cloud;
  const take = Math.max(0, budget);
  const stride = points / take;
  const positions = new Float32Array(take * 3);
  const colors = new Uint8Array(take * 3);
  for (let k = 0; k < take; k += 1) {
    const from = Math.floor(k * stride) * 3;
    positions.set(cloud.positions.subarray(from, from + 3), k * 3);
    colors.set(cloud.colors.subarray(from, from + 3), k * 3);
  }
  return { positions, colors };
}

/**
 * Merges the draft's preview parts within a fixed memory budget: each part contributes at most its
 * share of `capacity` points (an even stride thins a larger one), and the voxel thinning across
 * parts runs on sorted keys, without a growing set. It holds about 40 MB at any photo count.
 */
export class BoundedPointMerge {
  private readonly positions: Float32Array;
  private readonly colors: Uint8Array;
  private count = 0;

  constructor(
    readonly capacity: number,
    private readonly voxelMetres: number,
  ) {
    this.positions = new Float32Array(capacity * 3);
    this.colors = new Uint8Array(capacity * 3);
  }

  get size(): number {
    return this.count;
  }

  /** Adds up to `budget` points of the cloud, evenly spread over it. */
  add(cloud: PointCloud, budget: number): void {
    const thinned = thinEvenly(cloud, Math.min(budget, this.capacity - this.count));
    const take = thinned.positions.length / 3;
    if (take <= 0) return;
    this.positions.set(thinned.positions, this.count * 3);
    this.colors.set(thinned.colors, this.count * 3);
    this.count += take;
  }

  /** One point per voxel across all parts, then at most `maxPoints` by an even stride. */
  toCloud(maxPoints: number): PointCloud {
    const keys = new Float64Array(this.count);
    for (let i = 0; i < this.count; i += 1) {
      const at = i * 3;
      keys[i] = voxelKey(
        this.positions[at] as number,
        this.positions[at + 1] as number,
        this.positions[at + 2] as number,
        this.voxelMetres,
      );
    }
    const kept = firstPerVoxel(keys);
    const stride = kept.length > maxPoints ? kept.length / maxPoints : 1;
    const out = Math.min(kept.length, Math.floor(kept.length / stride));
    const positions = new Float32Array(out * 3);
    const colors = new Uint8Array(out * 3);
    for (let k = 0; k < out; k += 1) {
      const from = (kept[Math.floor(k * stride)] as number) * 3;
      positions.set(this.positions.subarray(from, from + 3), k * 3);
      colors.set(this.colors.subarray(from, from + 3), k * 3);
    }
    return { positions, colors };
  }
}
