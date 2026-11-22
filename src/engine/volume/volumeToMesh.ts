import { applyAffine, invertAffine, type VolumeGrid } from "./grid"
import { ADAPTABLE, AMBIGUOUS_FACE, EDGE_GROUP_TABLE } from "./meshingTables"
import type { VdbTree } from "./tree"

/**
 * Port of OpenVDB 13 tools::volumeToMesh (as called by Blender: no reference grid,
 * no surface mask, relaxDisorientedTriangles = true).
 * Uniform meshing (adaptivity == 0): one vertex per edge group of every surface cell,
 * one quad per surface-crossing voxel edge. Cell/edge classification, ambiguous-face
 * sign correction, point placement and quad construction follow VolumeToMesh.h.
 * Adaptive meshing (adaptivity > 0) additionally ports MergeVoxelRegions (per-leaf
 * 2x2x2 -> 8x8x8 region merging), merged-region point averaging, AdaptivePrimBuilder
 * (quad / triangle / degenerate decisions) and relaxDisorientedTriangles.
 */

export interface VolumeMeshData {
  /** World-space positions (float32 precision). */
  points: Float32Array
  /** Quads as OpenVDB emits them (Blender reverses them when building the mesh). */
  quads: Uint32Array
  triangles: Uint32Array
}

const INSIDE = 0x100
const XEDGE = 0x200
const YEDGE = 0x400
const ZEDGE = 0x800
const SIGNS = 0xff

const OFF = 1 << 16
const SPAN = 1 << 17

function packKey(x: number, y: number, z: number) {
  return ((x + OFF) * SPAN + (y + OFF)) * SPAN + (z + OFF)
}

function unpackKey(key: number): [number, number, number] {
  const z = (key % SPAN) - OFF
  const rest = Math.floor(key / SPAN)
  const y = (rest % SPAN) - OFF
  const x = Math.floor(rest / SPAN) - OFF
  return [x, y, z]
}

/** Sort key reproducing OpenVDB tree traversal order (root, node5, node4, leaf offsets). */
export function vdbOrderCompare(a: [number, number, number], b: [number, number, number]) {
  const levels = [12, 7, 3, 0]
  const masks = [-1, 31, 15, 7]
  for (let l = 0; l < 4; l += 1) {
    for (let axis = 0; axis < 3; axis += 1) {
      const shift = levels[l]
      const va = l === 0 ? a[axis] >> shift : (a[axis] >> shift) & masks[l]
      const vb = l === 0 ? b[axis] >> shift : (b[axis] >> shift) & masks[l]
      if (va !== vb) return va - vb
    }
  }
  return 0
}

interface Cell {
  key: number
  ijk: [number, number, number]
  flags: number
  pointIndex: number
}

export function volumeToMesh(grid: VolumeGrid, isovalue: number, adaptivity = 0): VolumeMeshData {
  const tree = grid.tree
  const isBool = grid.type === "BOOLEAN" || grid.type === "MASK"
  const iso32 = Math.fround(isovalue)
  const inside = isBool ? (v: number) => v !== 0 : (v: number) => v < iso32
  const invertSurfaceOrientation = !isBool && grid.gridClass !== "LEVEL_SET"

  // 1. Mark cells around voxel edges that cross the surface and touch an active value.
  const marked = new Set<number>()
  const markEdge = (x: number, y: number, z: number, axis: number) => {
    marked.add(packKey(x, y, z))
    if (axis === 0) {
      marked.add(packKey(x, y - 1, z))
      marked.add(packKey(x, y - 1, z - 1))
      marked.add(packKey(x, y, z - 1))
    } else if (axis === 1) {
      marked.add(packKey(x, y, z - 1))
      marked.add(packKey(x - 1, y, z - 1))
      marked.add(packKey(x - 1, y, z))
    } else {
      marked.add(packKey(x, y - 1, z))
      marked.add(packKey(x - 1, y - 1, z))
      marked.add(packKey(x - 1, y, z))
    }
  }
  const visitVoxel = (x: number, y: number, z: number) => {
    const s = inside(tree.getValue(x, y, z))
    if (s !== inside(tree.getValue(x + 1, y, z))) markEdge(x, y, z, 0)
    if (s !== inside(tree.getValue(x - 1, y, z))) markEdge(x - 1, y, z, 0)
    if (s !== inside(tree.getValue(x, y + 1, z))) markEdge(x, y, z, 1)
    if (s !== inside(tree.getValue(x, y - 1, z))) markEdge(x, y - 1, z, 1)
    if (s !== inside(tree.getValue(x, y, z + 1))) markEdge(x, y, z, 2)
    if (s !== inside(tree.getValue(x, y, z - 1))) markEdge(x, y, z - 1, 2)
  }
  tree.forEachActive((x, y, z, dim) => {
    if (dim === 1) {
      visitVoxel(x, y, z)
      return
    }
    // Interior voxels of a tile share one value; only its boundary can cross the surface.
    const last = dim - 1
    for (let i = 0; i < dim; i += 1) {
      for (let j = 0; j < dim; j += 1) {
        const onBoundaryIJ = i === 0 || i === last || j === 0 || j === last
        if (onBoundaryIJ) {
          for (let k = 0; k < dim; k += 1) visitVoxel(x + i, y + j, z + k)
        } else {
          visitVoxel(x + i, y + j, z)
          visitVoxel(x + i, y + j, z + last)
        }
      }
    }
  })

  // 2. Classify cells.
  const values = new Float64Array(8)
  const cells = new Map<number, Cell>()
  for (const key of marked) {
    const ijk = unpackKey(key)
    readCellValues(tree, ijk[0], ijk[1], ijk[2], values)
    let signs = computeSignFlags(values, inside)
    if (signs === 0 || signs === 0xff) continue
    const insideFlag = (signs & 1) !== 0
    let edgeFlags = insideFlag ? INSIDE : 0
    if (insideFlag !== ((signs & 0x02) !== 0)) edgeFlags |= XEDGE
    if (insideFlag !== ((signs & 0x10) !== 0)) edgeFlags |= YEDGE
    if (insideFlag !== ((signs & 0x08) !== 0)) edgeFlags |= ZEDGE
    const ambiguous = AMBIGUOUS_FACE[signs]
    if (ambiguous !== 0) signs = correctCellSigns(signs, ambiguous, tree, ijk, inside)
    cells.set(key, { key, ijk, flags: edgeFlags | signs, pointIndex: 0 })
  }

  if (adaptivity > 1e-7) {
    return adaptiveVolumeToMesh(grid, cells, isovalue, inside, invertSurfaceOrientation, isBool, adaptivity)
  }

  // 3. Points, in OpenVDB leaf order.
  const ordered = Array.from(cells.values()).sort((a, b) => vdbOrderCompare(a.ijk, b.ijk))
  let pointCount = 0
  for (const cell of ordered) {
    cell.pointIndex = pointCount
    pointCount += EDGE_GROUP_TABLE[(cell.flags & SIGNS) * 13]
  }
  const points = new Float32Array(pointCount * 3)
  const point = [0, 0, 0]
  for (const cell of ordered) {
    const signs = cell.flags & SIGNS
    const groups = EDGE_GROUP_TABLE[signs * 13]
    readCellValues(tree, cell.ijk[0], cell.ijk[1], cell.ijk[2], values)
    for (let group = 1; group <= groups; group += 1) {
      computePoint(values, signs, group, isovalue, point)
      const world = applyAffine(grid.transform, point[0] + cell.ijk[0], point[1] + cell.ijk[1], point[2] + cell.ijk[2])
      const index = cell.pointIndex + group - 1
      points[index * 3] = world[0]
      points[index * 3 + 1] = world[1]
      points[index * 3 + 2] = world[2]
    }
  }

  // 4. Quads.
  const quads: number[] = []
  const lookup = (x: number, y: number, z: number, edge: number): number => {
    const cell = cells.get(packKey(x, y, z))
    if (!cell) return -1
    const signs = cell.flags & SIGNS
    const offset = EDGE_GROUP_TABLE[signs * 13] > 1 ? EDGE_GROUP_TABLE[signs * 13 + edge] - 1 : 0
    return cell.pointIndex + offset
  }
  const addQuad = (q0: number, q1: number, q2: number, q3: number, reverse: boolean) => {
    if (reverse) quads.push(q3, q2, q1, q0)
    else quads.push(q0, q1, q2, q3)
  }
  for (const cell of ordered) {
    const flags = cell.flags
    if (!(flags & 0xe00)) continue
    const signs = flags & SIGNS
    const many = EDGE_GROUP_TABLE[signs * 13] > 1
    const off0 = many ? EDGE_GROUP_TABLE[signs * 13 + 1] - 1 : 0
    const off1 = many ? EDGE_GROUP_TABLE[signs * 13 + 9] - 1 : 0
    const off2 = many ? EDGE_GROUP_TABLE[signs * 13 + 4] - 1 : 0
    const isInside = invertSurfaceOrientation ? !(flags & INSIDE) : (flags & INSIDE) !== 0
    const [i, j, k] = cell.ijk
    const v0 = cell.pointIndex
    if (flags & XEDGE) {
      const q1 = lookup(i, j - 1, k, 5)
      const q2 = lookup(i, j - 1, k - 1, 7)
      const q3 = lookup(i, j, k - 1, 3)
      if (q1 >= 0 && q2 >= 0 && q3 >= 0) addQuad(v0 + off0, q1, q2, q3, isInside)
    }
    if (flags & YEDGE) {
      const q1 = lookup(i, j, k - 1, 12)
      const q2 = lookup(i - 1, j, k - 1, 11)
      const q3 = lookup(i - 1, j, k, 10)
      if (q1 >= 0 && q2 >= 0 && q3 >= 0) addQuad(v0 + off1, q1, q2, q3, isInside)
    }
    if (flags & ZEDGE) {
      const q1 = lookup(i, j - 1, k, 8)
      const q2 = lookup(i - 1, j - 1, k, 6)
      const q3 = lookup(i - 1, j, k, 2)
      if (q1 >= 0 && q2 >= 0 && q3 >= 0) addQuad(v0 + off2, q1, q2, q3, !isInside)
    }
  }

  return { points, quads: Uint32Array.from(quads), triangles: new Uint32Array(0) }
}

function readCellValues(tree: VdbTree, i: number, j: number, k: number, out: Float64Array) {
  out[0] = tree.getValue(i, j, k)
  out[1] = tree.getValue(i + 1, j, k)
  out[2] = tree.getValue(i + 1, j, k + 1)
  out[3] = tree.getValue(i, j, k + 1)
  out[4] = tree.getValue(i, j + 1, k)
  out[5] = tree.getValue(i + 1, j + 1, k)
  out[6] = tree.getValue(i + 1, j + 1, k + 1)
  out[7] = tree.getValue(i, j + 1, k + 1)
}

function computeSignFlags(values: Float64Array, inside: (v: number) => boolean) {
  let signs = 0
  for (let n = 0; n < 8; n += 1) if (inside(values[n])) signs |= 1 << n
  return signs
}

function evalCellSigns(tree: VdbTree, i: number, j: number, k: number, inside: (v: number) => boolean) {
  let signs = 0
  if (inside(tree.getValue(i, j, k))) signs |= 1
  if (inside(tree.getValue(i + 1, j, k))) signs |= 2
  if (inside(tree.getValue(i + 1, j, k + 1))) signs |= 4
  if (inside(tree.getValue(i, j, k + 1))) signs |= 8
  if (inside(tree.getValue(i, j + 1, k))) signs |= 16
  if (inside(tree.getValue(i + 1, j + 1, k))) signs |= 32
  if (inside(tree.getValue(i + 1, j + 1, k + 1))) signs |= 64
  if (inside(tree.getValue(i, j + 1, k + 1))) signs |= 128
  return signs
}

function correctCellSigns(
  signs: number,
  face: number,
  tree: VdbTree,
  ijk: [number, number, number],
  inside: (v: number) => boolean,
) {
  const [i, j, k] = ijk
  const flip = (x: number, y: number, z: number, want: number) =>
    AMBIGUOUS_FACE[evalCellSigns(tree, x, y, z, inside)] === want ? ~signs & 0xff : signs
  switch (face) {
    case 1:
      return flip(i, j, k - 1, 3)
    case 2:
      return flip(i + 1, j, k, 4)
    case 3:
      return flip(i, j, k + 1, 1)
    case 4:
      return flip(i - 1, j, k, 2)
    case 5:
      return flip(i, j - 1, k, 6)
    case 6:
      return flip(i, j + 1, k, 5)
    default:
      return signs
  }
}

function crossing(v0: number, v1: number, iso: number) {
  return (iso - v0) / (v1 - v0)
}

function computePoint(values: Float64Array, signs: number, group: number, iso: number, out: number[]) {
  let x = 0
  let y = 0
  let z = 0
  let samples = 0
  const row = signs * 13
  if (EDGE_GROUP_TABLE[row + 1] === group) { x += crossing(values[0], values[1], iso); samples += 1 }
  if (EDGE_GROUP_TABLE[row + 2] === group) { x += 1; z += crossing(values[1], values[2], iso); samples += 1 }
  if (EDGE_GROUP_TABLE[row + 3] === group) { x += crossing(values[3], values[2], iso); z += 1; samples += 1 }
  if (EDGE_GROUP_TABLE[row + 4] === group) { z += crossing(values[0], values[3], iso); samples += 1 }
  if (EDGE_GROUP_TABLE[row + 5] === group) { x += crossing(values[4], values[5], iso); y += 1; samples += 1 }
  if (EDGE_GROUP_TABLE[row + 6] === group) { x += 1; y += 1; z += crossing(values[5], values[6], iso); samples += 1 }
  if (EDGE_GROUP_TABLE[row + 7] === group) { x += crossing(values[7], values[6], iso); y += 1; z += 1; samples += 1 }
  if (EDGE_GROUP_TABLE[row + 8] === group) { y += 1; z += crossing(values[4], values[7], iso); samples += 1 }
  if (EDGE_GROUP_TABLE[row + 9] === group) { y += crossing(values[0], values[4], iso); samples += 1 }
  if (EDGE_GROUP_TABLE[row + 10] === group) { x += 1; y += crossing(values[1], values[5], iso); samples += 1 }
  if (EDGE_GROUP_TABLE[row + 11] === group) { x += 1; y += crossing(values[2], values[6], iso); z += 1; samples += 1 }
  if (EDGE_GROUP_TABLE[row + 12] === group) { y += crossing(values[3], values[7], iso); z += 1; samples += 1 }
  if (samples > 1) {
    const w = 1 / samples
    x *= w
    y *= w
    z *= w
  }
  out[0] = x
  out[1] = y
  out[2] = z
}

// ---------------------------------------------------------------------------
// Adaptive meshing (OpenVDB VolumeToMesh.h, adaptivity > 0)
// ---------------------------------------------------------------------------

const EDGES = 0xe00
const LEAF_DIM = 8
const f32 = Math.fround

interface AdaptiveLeaf {
  origin: [number, number, number]
  /** Surface cells of this leaf in voxel-offset order. */
  cells: Cell[]
  /** Local voxel offset -> surface cell. */
  byOffset: Array<Cell | undefined>
}

interface PolygonPool {
  quads: number[]
  triangles: number[]
}

function localOffset(x: number, y: number, z: number) {
  return ((x & 7) << 6) | ((y & 7) << 3) | (z & 7)
}

/** Vec3s::normalize (eps 1e-7): zero-length vectors are left unchanged. */
function normalizeF32(x: number, y: number, z: number): [number, number, number] {
  const d = f32(Math.sqrt(f32(f32(f32(x * x) + f32(y * y)) + f32(z * z))))
  if (Math.abs(d) <= 1e-7) return [x, y, z]
  const inv = f32(1 / d)
  return [f32(x * inv), f32(y * inv), f32(z * inv)]
}

function dotF32(a: ArrayLike<number>, b: ArrayLike<number>) {
  return f32(f32(f32(a[0] * b[0]) + f32(a[1] * b[1])) + f32(a[2] * b[2]))
}

/** math::ISGradient<CD_2ND> in float precision, normalized and optionally negated. */
function surfaceGradient(tree: VdbTree, i: number, j: number, k: number, invert: boolean): [number, number, number] {
  const gx = f32(f32(tree.getValue(i + 1, j, k) - tree.getValue(i - 1, j, k)) * 0.5)
  const gy = f32(f32(tree.getValue(i, j + 1, k) - tree.getValue(i, j - 1, k)) * 0.5)
  const gz = f32(f32(tree.getValue(i, j, k + 1) - tree.getValue(i, j, k - 1)) * 0.5)
  const dir = normalizeF32(gx, gy, gz)
  if (invert) {
    dir[0] = -dir[0]
    dir[1] = -dir[1]
    dir[2] = -dir[2]
  }
  return dir
}

/** volume_to_mesh_internal::isNonManifold. */
function isNonManifold(tree: VdbTree, i: number, j: number, k: number, inside: (v: number) => boolean, dim: number) {
  const hDim = dim >> 1
  const at = (x: number, y: number, z: number) => inside(tree.getValue(x, y, z))
  const p = [
    at(i, j, k),
    at(i + dim, j, k),
    at(i + dim, j, k + dim),
    at(i, j, k + dim),
    at(i, j + dim, k),
    at(i + dim, j + dim, k),
    at(i + dim, j + dim, k + dim),
    at(i, j + dim, k + dim),
  ]
  let signs = 0
  for (let n = 0; n < 8; n += 1) if (p[n]) signs |= 1 << n
  if (!ADAPTABLE[signs]) return true

  const ip = i + hDim
  const ipp = i + dim
  const jp = j + hDim
  const jpp = j + dim
  const kp = k + hDim
  const kpp = k + dim
  const edge = (x: number, y: number, z: number, a: number, b: number) => {
    const m = at(x, y, z)
    return p[a] !== m && p[b] !== m
  }
  if (edge(ip, j, k, 0, 1)) return true
  if (edge(ipp, j, kp, 1, 2)) return true
  if (edge(ip, j, kpp, 2, 3)) return true
  if (edge(i, j, kp, 0, 3)) return true
  if (edge(ip, jpp, k, 4, 5)) return true
  if (edge(ipp, jpp, kp, 5, 6)) return true
  if (edge(ip, jpp, kpp, 6, 7)) return true
  if (edge(i, jpp, kp, 7, 4)) return true
  if (edge(i, jp, k, 0, 4)) return true
  if (edge(ipp, jp, k, 1, 5)) return true
  if (edge(ipp, jp, kpp, 2, 6)) return true
  if (edge(i, jp, kpp, 3, 7)) return true

  const face = (x: number, y: number, z: number, a: number, b: number, c: number, d: number) => {
    const m = at(x, y, z)
    return p[a] !== m && p[b] !== m && p[c] !== m && p[d] !== m
  }
  if (face(ip, jp, k, 0, 1, 4, 5)) return true
  if (face(ipp, jp, kp, 1, 2, 5, 6)) return true
  if (face(ip, jp, kpp, 2, 3, 6, 7)) return true
  if (face(i, jp, kp, 0, 3, 4, 7)) return true
  if (face(ip, j, kp, 0, 1, 2, 3)) return true
  if (face(ip, jpp, kp, 4, 5, 6, 7)) return true

  const m = at(ip, jp, kp)
  for (let n = 0; n < 8; n += 1) if (p[n] === m) return false
  return true
}

function adaptiveVolumeToMesh(
  grid: VolumeGrid,
  cells: Map<number, Cell>,
  isovalue: number,
  inside: (v: number) => boolean,
  invertSurfaceOrientation: boolean,
  isBool: boolean,
  adaptivityInput: number,
): VolumeMeshData {
  const tree = grid.tree
  const adaptivity = f32(adaptivityInput)

  // Leaf nodes of the sign-flag tree, in tree order.
  const leafMap = new Map<number, AdaptiveLeaf>()
  for (const cell of cells.values()) {
    const origin: [number, number, number] = [cell.ijk[0] & ~7, cell.ijk[1] & ~7, cell.ijk[2] & ~7]
    const key = packKey(origin[0], origin[1], origin[2])
    let leaf = leafMap.get(key)
    if (!leaf) {
      leaf = { origin, cells: [], byOffset: new Array<Cell | undefined>(512) }
      leafMap.set(key, leaf)
    }
    leaf.byOffset[localOffset(cell.ijk[0], cell.ijk[1], cell.ijk[2])] = cell
  }
  const leaves = Array.from(leafMap.values()).sort((a, b) => vdbOrderCompare(a.origin, b.origin))
  for (const leaf of leaves) {
    for (let n = 0; n < 512; n += 1) {
      const cell = leaf.byOffset[n]
      if (cell) leaf.cells.push(cell)
    }
  }
  const isActive = (x: number, y: number, z: number) => cells.has(packKey(x, y, z))

  // MergeVoxelRegions. Cell.pointIndex holds the region id here (0 = not merged).
  const invertGradientDir = invertSurfaceOrientation || isBool
  const useGradients = adaptivity < 1
  const mask = new Uint8Array(512)
  const gradients = new Array<[number, number, number] | undefined>(512)
  for (const leaf of leaves) {
    mask.fill(0)
    const [ox, oy, oz] = leaf.origin

    // Mask off ambiguous voxels.
    for (const cell of leaf.cells) {
      const flags = cell.flags
      const signs = flags & SIGNS
      const [ci, cj, ck] = cell.ijk
      if (!ADAPTABLE[signs] || EDGE_GROUP_TABLE[signs * 13] > 1) {
        mask[localOffset(ci & ~1, cj & ~1, ck & ~1)] = 1
      } else if (flags & EDGES) {
        let maskRegion = !isActive(ci, cj, ck)
        if (!maskRegion && flags & XEDGE) {
          maskRegion = !isActive(ci, cj - 1, ck) || !isActive(ci, cj - 1, ck - 1) || !isActive(ci, cj, ck - 1)
        }
        if (!maskRegion && flags & YEDGE) {
          maskRegion = !isActive(ci, cj, ck - 1) || !isActive(ci - 1, cj, ck - 1) || !isActive(ci - 1, cj, ck)
        }
        if (!maskRegion && flags & ZEDGE) {
          maskRegion = !isActive(ci, cj - 1, ck) || !isActive(ci - 1, cj - 1, ck) || !isActive(ci - 1, cj, ck)
        }
        if (maskRegion) mask[localOffset(ci & ~1, cj & ~1, ck & ~1)] = 1
      }
    }

    // Mask off topologically ambiguous 2x2x2 voxel sub-blocks.
    for (let x = ox; x < ox + LEAF_DIM; x += 2) {
      for (let y = oy; y < oy + LEAF_DIM; y += 2) {
        for (let z = oz; z < oz + LEAF_DIM; z += 2) {
          const offset = localOffset(x, y, z)
          if (!mask[offset] && isNonManifold(tree, x, y, z, inside, 2)) mask[offset] = 1
        }
      }
    }

    // Gradients of the remaining voxels.
    gradients.fill(undefined)
    if (useGradients) {
      for (const cell of leaf.cells) {
        const [ci, cj, ck] = cell.ijk
        if (!mask[localOffset(ci & ~1, cj & ~1, ck & ~1)]) {
          gradients[localOffset(ci, cj, ck)] = surfaceGradient(tree, ci, cj, ck, invertGradientDir)
        }
      }
    }

    const isMergeable = (x: number, y: number, z: number, dim: number) => {
      if (adaptivity < 1e-6) return false
      const norms: Array<[number, number, number]> = []
      for (let a = x; a < x + dim; a += 1) {
        for (let b = y; b < y + dim; b += 1) {
          for (let c = z; c < z + dim; c += 1) {
            const g = gradients[localOffset(a, b, c)]
            if (g) norms.push(g)
          }
        }
      }
      for (let ni = 0; ni < norms.length; ni += 1) {
        for (let nj = 0; nj < norms.length; nj += 1) {
          if (1.0 - dotF32(norms[ni], norms[nj]) > adaptivity) return false
        }
      }
      return true
    }

    // Merge regions, 2^3 blocks up to the whole 8^3 leaf.
    let regionId = 1
    for (let dim = 2; dim <= LEAF_DIM; dim <<= 1) {
      const coordMask = ~((dim << 1) - 1)
      for (let x = ox; x < ox + LEAF_DIM; x += dim) {
        for (let y = oy; y < oy + LEAF_DIM; y += dim) {
          for (let z = oz; z < oz + LEAF_DIM; z += dim) {
            if (
              mask[localOffset(x, y, z)] ||
              isNonManifold(tree, x, y, z, inside, dim) ||
              (useGradients && !isMergeable(x, y, z, dim))
            ) {
              mask[localOffset(x & coordMask, y & coordMask, z & coordMask)] = 1
            } else {
              for (let a = x; a < x + dim; a += 1) {
                for (let b = y; b < y + dim; b += 1) {
                  for (let c = z; c < z + dim; c += 1) {
                    const cell = leaf.byOffset[localOffset(a, b, c)]
                    if (cell) cell.pointIndex = regionId
                  }
                }
              }
              regionId += 1
            }
          }
        }
      }
    }
  }

  // AdaptiveLeafNodePointCount.
  let pointCount = 0
  const leafOffsets = leaves.map((leaf) => {
    const start = pointCount
    const regions = new Set<number>()
    for (const cell of leaf.cells) {
      if (cell.pointIndex === 0) pointCount += EDGE_GROUP_TABLE[(cell.flags & SIGNS) * 13]
      else regions.add(cell.pointIndex)
    }
    pointCount += regions.size
    return start
  })

  // ComputePoints: unmerged cells first (offset order), then merged regions by id.
  const points = new Float32Array(pointCount * 3)
  const values = new Float64Array(8)
  const point = [0, 0, 0]
  const writePoint = (index: number, x: number, y: number, z: number) => {
    const world = applyAffine(grid.transform, x, y, z)
    points[index * 3] = world[0]
    points[index * 3 + 1] = world[1]
    points[index * 3 + 2] = world[2]
  }
  leaves.forEach((leaf, leafIndex) => {
    let pointOffset = leafOffsets[leafIndex]
    const regions = new Map<number, Cell[]>()
    for (const cell of leaf.cells) {
      const id = cell.pointIndex
      if (id !== 0) {
        const list = regions.get(id)
        if (list) list.push(cell)
        else regions.set(id, [cell])
        continue
      }
      cell.pointIndex = pointOffset
      const signs = cell.flags & SIGNS
      const groups = EDGE_GROUP_TABLE[signs * 13]
      readCellValues(tree, cell.ijk[0], cell.ijk[1], cell.ijk[2], values)
      for (let group = 1; group <= groups; group += 1) {
        computePoint(values, signs, group, isovalue, point)
        writePoint(pointOffset, point[0] + cell.ijk[0], point[1] + cell.ijk[1], point[2] + cell.ijk[2])
        pointOffset += 1
      }
    }
    const ids = Array.from(regions.keys()).sort((a, b) => a - b)
    for (const id of ids) {
      const voxels = regions.get(id) as Cell[]
      let ax = 0
      let ay = 0
      let az = 0
      for (const cell of voxels) {
        cell.pointIndex = pointOffset
        readCellValues(tree, cell.ijk[0], cell.ijk[1], cell.ijk[2], values)
        computePoint(values, cell.flags & SIGNS, 1, isovalue, point)
        ax += cell.ijk[0] + point[0]
        ay += cell.ijk[1] + point[1]
        az += cell.ijk[2] + point[2]
      }
      if (voxels.length > 1) {
        const w = 1.0 / voxels.length
        ax *= w
        ay *= w
        az *= w
      }
      writePoint(pointOffset, ax, ay, az)
      pointOffset += 1
    }
  })

  // ComputePolygons with AdaptivePrimBuilder, one polygon pool per leaf.
  const pools: PolygonPool[] = []
  const lookup = (x: number, y: number, z: number, edge: number): number => {
    const cell = cells.get(packKey(x, y, z))
    if (!cell) return -1
    const signs = cell.flags & SIGNS
    const offset = EDGE_GROUP_TABLE[signs * 13] > 1 ? EDGE_GROUP_TABLE[signs * 13 + edge] - 1 : 0
    return cell.pointIndex + offset
  }
  for (const leaf of leaves) {
    const pool: PolygonPool = { quads: [], triangles: [] }
    pools.push(pool)
    const addTriangle = (v0: number, v1: number, v2: number, reverse: boolean) => {
      if (reverse) pool.triangles.push(v2, v1, v0)
      else pool.triangles.push(v0, v1, v2)
    }
    const addPrim = (q0: number, q1: number, q2: number, q3: number, reverse: boolean) => {
      if (q0 !== q1 && q0 !== q2 && q0 !== q3 && q1 !== q2 && q1 !== q3 && q2 !== q3) {
        if (reverse) pool.quads.push(q3, q2, q1, q0)
        else pool.quads.push(q0, q1, q2, q3)
      } else if (q0 === q3 && q1 !== q2 && q1 !== q0 && q2 !== q0) {
        addTriangle(q0, q1, q2, reverse)
      } else if (q1 === q2 && q0 !== q3 && q0 !== q1 && q3 !== q1) {
        addTriangle(q0, q1, q3, reverse)
      } else if (q0 === q1 && q2 !== q3 && q2 !== q0 && q3 !== q0) {
        addTriangle(q0, q2, q3, reverse)
      } else if (q2 === q3 && q0 !== q1 && q0 !== q2 && q1 !== q2) {
        addTriangle(q0, q1, q2, reverse)
      }
    }
    for (const cell of leaf.cells) {
      const flags = cell.flags
      if (!(flags & EDGES)) continue
      const signs = flags & SIGNS
      const many = EDGE_GROUP_TABLE[signs * 13] > 1
      const off0 = many ? EDGE_GROUP_TABLE[signs * 13 + 1] - 1 : 0
      const off1 = many ? EDGE_GROUP_TABLE[signs * 13 + 9] - 1 : 0
      const off2 = many ? EDGE_GROUP_TABLE[signs * 13 + 4] - 1 : 0
      const isInside = invertSurfaceOrientation ? !(flags & INSIDE) : (flags & INSIDE) !== 0
      const [i, j, k] = cell.ijk
      const v0 = cell.pointIndex
      if (flags & XEDGE) {
        const q1 = lookup(i, j - 1, k, 5)
        const q2 = lookup(i, j - 1, k - 1, 7)
        const q3 = lookup(i, j, k - 1, 3)
        if (q1 >= 0 && q2 >= 0 && q3 >= 0) addPrim(v0 + off0, q1, q2, q3, isInside)
      }
      if (flags & YEDGE) {
        const q1 = lookup(i, j, k - 1, 12)
        const q2 = lookup(i - 1, j, k - 1, 11)
        const q3 = lookup(i - 1, j, k, 10)
        if (q1 >= 0 && q2 >= 0 && q3 >= 0) addPrim(v0 + off1, q1, q2, q3, isInside)
      }
      if (flags & ZEDGE) {
        const q1 = lookup(i, j - 1, k, 8)
        const q2 = lookup(i - 1, j - 1, k, 6)
        const q3 = lookup(i - 1, j, k, 2)
        if (q1 >= 0 && q2 >= 0 && q3 >= 0) addPrim(v0 + off2, q1, q2, q3, !isInside)
      }
    }
  }

  relaxDisorientedTriangles(grid, invertGradientDir, pools, points, pointCount)

  const quads: number[] = []
  const triangles: number[] = []
  for (const pool of pools) {
    for (const v of pool.quads) quads.push(v)
    for (const v of pool.triangles) triangles.push(v)
  }
  return { points, quads: Uint32Array.from(quads), triangles: Uint32Array.from(triangles) }
}

/** volume_to_mesh_internal::relaxDisorientedTriangles, in float precision like Vec3s. */
function relaxDisorientedTriangles(
  grid: VolumeGrid,
  invertGradientDir: boolean,
  pools: PolygonPool[],
  points: Float32Array,
  pointCount: number,
) {
  const tree = grid.tree
  const worldToIndex = invertAffine(grid.transform)
  const pointMask = new Uint8Array(pointCount)
  const third = f32(1 / 3)
  const p = (index: number, axis: number) => points[index * 3 + axis]
  for (const pool of pools) {
    const tris = pool.triangles
    for (let t = 0; t < tris.length; t += 3) {
      const a = tris[t]
      const b = tris[t + 1]
      const c = tris[t + 2]
      const e1 = [f32(p(c, 0) - p(a, 0)), f32(p(c, 1) - p(a, 1)), f32(p(c, 2) - p(a, 2))]
      const e2 = [f32(p(b, 0) - p(a, 0)), f32(p(b, 1) - p(a, 1)), f32(p(b, 2) - p(a, 2))]
      const normal = normalizeF32(
        f32(f32(e1[1] * e2[2]) - f32(e1[2] * e2[1])),
        f32(f32(e1[2] * e2[0]) - f32(e1[0] * e2[2])),
        f32(f32(e1[0] * e2[1]) - f32(e1[1] * e2[0])),
      )
      const centroid = [0, 1, 2].map((axis) => f32(f32(f32(p(a, axis) + p(b, axis)) + p(c, axis)) * third))
      const index = applyAffine(worldToIndex, centroid[0], centroid[1], centroid[2])
      const dir = surfaceGradient(
        tree,
        Math.floor(index[0] + 0.5),
        Math.floor(index[1] + 0.5),
        Math.floor(index[2] + 0.5),
        invertGradientDir,
      )
      if (dotF32(dir, normal) < -0.5) {
        pointMask[a] = 1
        pointMask[b] = 1
        pointMask[c] = 1
      }
    }
  }

  const updates = new Uint8Array(pointCount)
  const newPoints = new Float32Array(pointCount * 3)
  const accumulate = (verts: number[], start: number, size: number) => {
    for (let v = 0; v < size; v += 1) {
      const index = verts[start + v]
      if (pointMask[index] !== 1) continue
      for (let axis = 0; axis < 3; axis += 1) {
        let sum = p(verts[start], axis)
        for (let w = 1; w < size; w += 1) sum = f32(sum + p(verts[start + w], axis))
        newPoints[index * 3 + axis] = f32(newPoints[index * 3 + axis] + sum)
      }
      updates[index] = (updates[index] + size) & 0xff
    }
  }
  for (const pool of pools) {
    for (let q = 0; q < pool.quads.length; q += 4) accumulate(pool.quads, q, 4)
    for (let t = 0; t < pool.triangles.length; t += 3) accumulate(pool.triangles, t, 3)
  }
  for (let n = 0; n < pointCount; n += 1) {
    if (updates[n] > 0) {
      const weight = f32(1.0 / updates[n])
      points[n * 3] = f32(newPoints[n * 3] * weight)
      points[n * 3 + 1] = f32(newPoints[n * 3 + 1] * weight)
      points[n * 3 + 2] = f32(newPoints[n * 3 + 2] * weight)
    }
  }
}
