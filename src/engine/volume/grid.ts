import { VdbTree, type Coord } from "./tree"

/**
 * Runtime representation of a Blender volume grid (bke::VolumeGrid / openvdb::Grid).
 * A grid is an OpenVDB-style sparse tree plus an index->world affine transform.
 */

export type VolumeGridType = "FLOAT" | "INT" | "BOOLEAN" | "VECTOR" | "MASK"
export type VolumeGridClass = "LEVEL_SET" | "FOG_VOLUME" | "UNKNOWN"

/** Row-major 3x4 affine map stored as a 4x4 (last row 0 0 0 1), index -> world. */
export type Affine = number[]

export interface VolumeGrid {
  kind: "volume_grid"
  name: string
  type: VolumeGridType
  gridClass: VolumeGridClass
  tree: VdbTree
  transform: Affine
}

export function identityAffine(): Affine {
  return [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
}

export function scaleAffine(scale: number | [number, number, number]): Affine {
  const s = typeof scale === "number" ? [scale, scale, scale] : scale
  return [s[0], 0, 0, 0, 0, s[1], 0, 0, 0, 0, s[2], 0, 0, 0, 0, 1]
}

/** a * b (apply b first). */
export function multiplyAffine(a: Affine, b: Affine): Affine {
  const out = new Array<number>(16).fill(0)
  for (let r = 0; r < 4; r += 1) {
    for (let c = 0; c < 4; c += 1) {
      let sum = 0
      for (let k = 0; k < 4; k += 1) sum += a[r * 4 + k] * b[k * 4 + c]
      out[r * 4 + c] = sum
    }
  }
  return out
}

/** OpenVDB Transform::postScale: world = S * previous. */
export function postScale(transform: Affine, scale: number | [number, number, number]): Affine {
  return multiplyAffine(scaleAffine(scale), transform)
}

/** OpenVDB Transform::preScale: world = previous * S. */
export function preScale(transform: Affine, scale: number | [number, number, number]): Affine {
  return multiplyAffine(transform, scaleAffine(scale))
}

export function postTranslate(transform: Affine, t: [number, number, number]): Affine {
  const out = transform.slice()
  out[3] += t[0]
  out[7] += t[1]
  out[11] += t[2]
  return out
}

export function applyAffine(m: Affine, x: number, y: number, z: number): [number, number, number] {
  return [
    m[0] * x + m[1] * y + m[2] * z + m[3],
    m[4] * x + m[5] * y + m[6] * z + m[7],
    m[8] * x + m[9] * y + m[10] * z + m[11],
  ]
}

export function invertAffine(m: Affine): Affine {
  const a = m[0], b = m[1], c = m[2]
  const d = m[4], e = m[5], f = m[6]
  const g = m[8], h = m[9], i = m[10]
  const det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
  const inv = 1 / det
  const r = [
    (e * i - f * h) * inv, (c * h - b * i) * inv, (b * f - c * e) * inv,
    (f * g - d * i) * inv, (a * i - c * g) * inv, (c * d - a * f) * inv,
    (d * h - e * g) * inv, (b * g - a * h) * inv, (a * e - b * d) * inv,
  ]
  const tx = -(r[0] * m[3] + r[1] * m[7] + r[2] * m[11])
  const ty = -(r[3] * m[3] + r[4] * m[7] + r[5] * m[11])
  const tz = -(r[6] * m[3] + r[7] * m[7] + r[8] * m[11])
  return [r[0], r[1], r[2], tx, r[3], r[4], r[5], ty, r[6], r[7], r[8], tz, 0, 0, 0, 1]
}

/** OpenVDB Transform::voxelSize(): lengths of the mapped unit axes. */
export function voxelSizeOf(m: Affine): [number, number, number] {
  return [
    Math.hypot(m[0], m[4], m[8]),
    Math.hypot(m[1], m[5], m[9]),
    Math.hypot(m[2], m[6], m[10]),
  ]
}

export function affinesEqual(a: Affine, b: Affine, tolerance = 1e-8) {
  for (let i = 0; i < 16; i += 1) if (Math.abs(a[i] - b[i]) > tolerance) return false
  return true
}

/** Blender's BKE_volume_grid_determinant_valid (limit from openvdb/math/Maps.h). */
export function determinantValid(determinant: number) {
  return Math.abs(determinant) >= 3 * 1e-15
}

/** Blender's BKE_volume_voxel_size_valid. */
export function voxelSizeValid(size: [number, number, number]) {
  return determinantValid(Math.fround(Math.fround(size[0] * size[1]) * size[2]))
}

export function affineDeterminant(m: Affine) {
  return (
    m[0] * (m[5] * m[10] - m[6] * m[9]) -
    m[1] * (m[4] * m[10] - m[6] * m[8]) +
    m[2] * (m[4] * m[9] - m[5] * m[8])
  )
}

/** Converts the Blender matrix-socket layout (column-major 4x4) to an Affine. */
export function affineFromColumnMajor(elements: ArrayLike<number>): Affine {
  return [
    elements[0], elements[4], elements[8], elements[12],
    elements[1], elements[5], elements[9], elements[13],
    elements[2], elements[6], elements[10], elements[14],
    0, 0, 0, 1,
  ]
}

export function affineToColumnMajor(m: Affine): number[] {
  return [m[0], m[4], m[8], 0, m[1], m[5], m[9], 0, m[2], m[6], m[10], 0, m[3], m[7], m[11], 1]
}

export function channelsForType(type: VolumeGridType) {
  return type === "VECTOR" ? 3 : 1
}

export function createVolumeGrid(params: {
  name?: string
  type?: VolumeGridType
  gridClass?: VolumeGridClass
  tree: VdbTree
  transform?: Affine
}): VolumeGrid {
  return {
    kind: "volume_grid",
    name: params.name ?? "",
    type: params.type ?? "FLOAT",
    gridClass: params.gridClass ?? "UNKNOWN",
    tree: params.tree,
    transform: params.transform ?? identityAffine(),
  }
}

export function emptyGrid(type: VolumeGridType, background: number[] | number = 0): VolumeGrid {
  return createVolumeGrid({ type, tree: new VdbTree(background, channelsForType(type)) })
}

export function copyGrid(grid: VolumeGrid, overrides: Partial<Omit<VolumeGrid, "kind">> = {}): VolumeGrid {
  return {
    kind: "volume_grid",
    name: overrides.name ?? grid.name,
    type: overrides.type ?? grid.type,
    gridClass: overrides.gridClass ?? grid.gridClass,
    tree: overrides.tree ?? grid.tree.clone(),
    transform: (overrides.transform ?? grid.transform).slice(),
  }
}

export function isVolumeGrid(value: unknown): value is VolumeGrid {
  return typeof value === "object" && value !== null && (value as { kind?: string }).kind === "volume_grid"
}

/** World-space bounds of the active voxel bounding box (voxel centers), as OpenVDB indexToWorld(bbox). */
export function activeWorldBounds(grid: VolumeGrid): { min: [number, number, number]; max: [number, number, number] } | null {
  const bbox = grid.tree.evalActiveVoxelBoundingBox()
  if (!bbox) return null
  return transformBox(grid.transform, bbox.min, bbox.max)
}

export function transformBox(m: Affine, min: Coord | [number, number, number], max: Coord | [number, number, number]) {
  const outMin: [number, number, number] = [Infinity, Infinity, Infinity]
  const outMax: [number, number, number] = [-Infinity, -Infinity, -Infinity]
  for (let i = 0; i < 8; i += 1) {
    const p = applyAffine(m, i & 1 ? max[0] : min[0], i & 2 ? max[1] : min[1], i & 4 ? max[2] : min[2])
    for (let a = 0; a < 3; a += 1) {
      outMin[a] = Math.min(outMin[a], p[a])
      outMax[a] = Math.max(outMax[a], p[a])
    }
  }
  return { min: outMin, max: outMax }
}

type ValueAt = (x: number, y: number, z: number) => number

function channelReader(tree: VdbTree, channel: number): ValueAt {
  if (channel === 0) return (x, y, z) => tree.getValue(x, y, z)
  const tmp: number[] = []
  return (x, y, z) => tree.getVector(x, y, z, tmp)[channel]
}

/** OpenVDB BoxSampler::sample in index space (trilinear, float lerps as in OpenVDB). */
export function boxSample(tree: VdbTree, x: number, y: number, z: number, channel = 0): number {
  const get = channelReader(tree, channel)
  const ix = Math.floor(x)
  const iy = Math.floor(y)
  const iz = Math.floor(z)
  const u = x - ix
  const v = y - iy
  const w = z - iz
  const lerp = (a: number, b: number, t: number) => Math.fround(a + Math.fround(Math.fround(b - a) * t))
  return lerp(
    lerp(lerp(get(ix, iy, iz), get(ix, iy, iz + 1), w), lerp(get(ix, iy + 1, iz), get(ix, iy + 1, iz + 1), w), v),
    lerp(lerp(get(ix + 1, iy, iz), get(ix + 1, iy, iz + 1), w), lerp(get(ix + 1, iy + 1, iz), get(ix + 1, iy + 1, iz + 1), w), v),
    u,
  )
}

/** OpenVDB PointSampler (nearest voxel, std::round). */
export function pointSample(tree: VdbTree, x: number, y: number, z: number, channel = 0): number {
  const round = (v: number) => (v < 0 ? -Math.round(-v) : Math.round(v))
  return channelReader(tree, channel)(round(x), round(y), round(z))
}

/** OpenVDB QuadraticSampler. */
export function quadraticSample(tree: VdbTree, x: number, y: number, z: number, channel = 0): number {
  const get = channelReader(tree, channel)
  const ix = Math.floor(x)
  const iy = Math.floor(y)
  const iz = Math.floor(z)
  const uvw = [x - ix, y - iy, z - iz]
  const f = Math.fround
  const interp = (v0: number, v1: number, v2: number, weight: number) => {
    const a = f(0.5 * f(v0 + v2) - v1)
    const b = f(0.5 * f(v2 - v0))
    const c = v1
    return f(weight * (weight * a + b) + c)
  }
  const vx: number[] = []
  for (let dx = 0; dx < 3; dx += 1) {
    const vy: number[] = []
    for (let dy = 0; dy < 3; dy += 1) {
      const px = ix - 1 + dx
      const py = iy - 1 + dy
      vy.push(interp(get(px, py, iz - 1), get(px, py, iz), get(px, py, iz + 1), uvw[2]))
    }
    vx.push(interp(vy[0], vy[1], vy[2], uvw[1]))
  }
  return interp(vx[0], vx[1], vx[2], uvw[0])
}
