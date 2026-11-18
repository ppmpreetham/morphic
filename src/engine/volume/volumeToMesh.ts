import { applyAffine, type VolumeGrid } from "./grid"
import { AMBIGUOUS_FACE, EDGE_GROUP_TABLE } from "./meshingTables"
import type { VdbTree } from "./tree"

/**
 * Port of OpenVDB 13 tools::volumeToMesh for adaptivity == 0 (uniform meshing):
 * one vertex per edge group of every surface cell, one quad per surface-crossing
 * voxel edge. Cell/edge classification, ambiguous-face sign correction, point
 * placement and quad construction follow VolumeToMesh.h. Adaptive merging is not ported.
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

export function volumeToMesh(grid: VolumeGrid, isovalue: number): VolumeMeshData {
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
