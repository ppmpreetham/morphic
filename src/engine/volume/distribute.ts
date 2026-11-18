import { applyAffine, voxelSizeOf, type VolumeGrid } from "./grid"

/** std::mt19937. */
export class MersenneTwister {
  private readonly state = new Uint32Array(624)
  private index = 624

  constructor(seed: number) {
    this.state[0] = seed >>> 0
    for (let i = 1; i < 624; i += 1) {
      const prev = this.state[i - 1] ^ (this.state[i - 1] >>> 30)
      this.state[i] = (Math.imul(1812433253, prev) + i) >>> 0
    }
  }

  next(): number {
    if (this.index >= 624) {
      for (let i = 0; i < 624; i += 1) {
        const y = (this.state[i] & 0x80000000) | (this.state[(i + 1) % 624] & 0x7fffffff)
        let v = this.state[(i + 397) % 624] ^ (y >>> 1)
        if (y & 1) v ^= 0x9908b0df
        this.state[i] = v >>> 0
      }
      this.index = 0
    }
    let y = this.state[this.index++]
    y ^= y >>> 11
    y ^= (y << 7) & 0x9d2c5680
    y ^= (y << 15) & 0xefc60000
    y ^= y >>> 18
    return y >>> 0
  }

  /** std::uniform_real_distribution<double>(0, 1) via generate_canonical<double, 53>. */
  nextDouble(): number {
    const lo = this.next()
    const hi = this.next()
    const value = (lo + hi * 4294967296) / 18446744073709551616
    return value >= 1 ? 1 - Number.EPSILON / 2 : value
  }
}

/** openvdb::tools::NonUniformPointScatter with std::mt19937(seed) (Distribute Points, Random). */
export function distributeGridDensityRandom(grid: VolumeGrid, density: number, seed: number): number[] {
  const out: number[] = []
  const pointsPerVolume = Math.fround(density)
  if (pointsPerVolume <= 0) return out
  if (grid.tree.activeVoxelCount() === 0) return out
  const rng = new MersenneTwister(seed >>> 0)
  const dim = voxelSizeOf(grid.transform)
  const pointsPerVoxel = pointsPerVolume * (dim[0] * dim[1] * dim[2])
  const add = (dmin: number[], size: number) => {
    const x = dmin[0] + size * rng.nextDouble()
    const y = dmin[1] + size * rng.nextDouble()
    const z = dmin[2] + size * rng.nextDouble()
    const p = applyAffine(grid.transform, x, y, z)
    out.push(Math.fround(p[0]), Math.fround(p[1]), Math.fround(p[2]))
  }
  grid.tree.forEachActive((x, y, z, dimension, values, index) => {
    const count = dimension * dimension * dimension
    const d = Number(values[index]) * pointsPerVoxel * count
    const n = Math.trunc(d)
    const dmin = [x - 0.5, y - 0.5, z - 0.5]
    for (let i = 0; i < n; i += 1) add(dmin, dimension)
    if (rng.nextDouble() < d - n) add(dmin, dimension)
  })
  return out
}

/** point_scatter_density_grid from Blender's Distribute Points in Volume / Grid nodes. */
export function distributeGridDensityGrid(grid: VolumeGrid, spacing: number[], threshold: number): number[] {
  const out: number[] = []
  const vs = voxelSizeOf(grid.transform)
  const voxelSpacing = [Math.fround(spacing[0]) / vs[0], Math.fround(spacing[1]) / vs[1], Math.fround(spacing[2]) / vs[2]]
  if (Math.abs(Math.min(...voxelSpacing)) < 0.0001) return out
  const t = Math.fround(threshold)
  const abs = voxelSpacing.map(Math.abs)
  grid.tree.forEachActive((x, y, z, dimension, values, index) => {
    if (Number(values[index]) < t) return
    const min = [x - 0.5, y - 0.5, z - 0.5]
    const max = [x + dimension - 1 + 0.5, y + dimension - 1 + 0.5, z + dimension - 1 + 0.5]
    const start = [0, 1, 2].map((a) => Math.ceil(min[a] / abs[a]) * abs[a])
    for (let px = start[0]; px < max[0]; px += abs[0]) {
      for (let py = start[1]; py < max[1]; py += abs[1]) {
        for (let pz = start[2]; pz < max[2]; pz += abs[2]) {
          const p = applyAffine(grid.transform, px, py, pz)
          out.push(Math.fround(p[0]), Math.fround(p[1]), Math.fround(p[2]))
        }
      }
    }
  })
  return out
}

/**
 * Blender's Grid to Points: one point per active voxel and per active internal-node tile
 * (at the tile origin), in OpenVDB NodeManager top-down order (node5 tiles, node4 tiles,
 * leaf voxels). Root tiles are ignored.
 */
export function gridToPoints(grid: VolumeGrid) {
  const positions: number[] = []
  const values: number[] = []
  const x: number[] = []
  const y: number[] = []
  const z: number[] = []
  const isTile: number[] = []
  const extent: number[] = []
  const c = grid.tree.channels
  const m = grid.transform.map(Math.fround)
  const push = (cx: number, cy: number, cz: number, source: ArrayLike<number>, index: number, tile: boolean, dim: number) => {
    const p = applyAffine(m, cx, cy, cz)
    positions.push(Math.fround(p[0]), Math.fround(p[1]), Math.fround(p[2]))
    for (let k = 0; k < c; k += 1) values.push(source[index + k])
    x.push(cx)
    y.push(cy)
    z.push(cz)
    isTile.push(tile ? 1 : 0)
    extent.push(dim)
  }
  for (const n5 of grid.tree.node5s()) {
    for (let i = 0; i < n5.size; i += 1) {
      if (n5.children[i] || !n5.active[i]) continue
      const o = n5.offsetToGlobal(i)
      push(o[0], o[1], o[2], n5.values, i * c, true, 128)
    }
  }
  const node4s = grid.tree.node4s()
  for (const n4 of node4s) {
    for (let i = 0; i < n4.size; i += 1) {
      if (n4.children[i] || !n4.active[i]) continue
      const o = n4.offsetToGlobal(i)
      push(o[0], o[1], o[2], n4.values, i * c, true, 8)
    }
  }
  for (const leaf of grid.tree.leaves()) {
    for (let i = 0; i < 512; i += 1) {
      if (!leaf.mask[i]) continue
      const o = leaf.globalCoord(i)
      push(o[0], o[1], o[2], leaf.values, i * c, false, 1)
    }
  }
  return { positions, values, x, y, z, isTile, extent }
}
