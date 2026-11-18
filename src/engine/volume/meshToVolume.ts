import { LEAF_SIZE, LeafNode, VdbTree, type Coord } from "./tree"

/**
 * Port of OpenVDB 13 tools::meshToVolume (MeshToVolume.h) for triangle meshes, with the
 * default flags (signed distance field, intersecting voxel removal, renormalization and
 * narrow band trimming) and the default exterior-boundary tracing sign classification.
 * Work that OpenVDB distributes over threads runs sequentially; every phase of the
 * original is order independent (or writes through separate buffers) so results match.
 */

const FLT_MAX = 3.4028234663852886e38
const INVALID = -1
const f = Math.fround

const COORD_OFFSETS: Coord[] = [
  [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1],
  [1, 0, -1], [-1, 0, -1], [1, 0, 1], [-1, 0, 1], [1, 1, 0], [-1, 1, 0],
  [1, -1, 0], [-1, -1, 0], [0, -1, 1], [0, -1, -1], [0, 1, 1], [0, 1, -1],
  [-1, -1, -1], [-1, -1, 1], [1, -1, 1], [1, -1, -1], [-1, 1, -1], [-1, 1, 1],
  [1, 1, 1], [1, 1, -1],
]

export interface IndexSpaceMesh {
  /** Index-space vertex positions (float32). */
  points: Float32Array
  /** Triangle vertex indices. */
  triangles: Uint32Array
}

type V3 = [number, number, number]

function approxEqual3(a: V3, b: V3) {
  return Math.abs(a[0] - b[0]) <= 1e-15 && Math.abs(a[1] - b[1]) <= 1e-15 && Math.abs(a[2] - b[2]) <= 1e-15
}

function dot(a: V3, b: V3) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

function sub(a: V3, b: V3): V3 {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

function closestPointOnSegmentToPoint(a: V3, b: V3, p: V3): V3 {
  const ab = sub(b, a)
  let t = dot(sub(p, a), ab)
  if (t <= 0) return a
  const denom = dot(ab, ab)
  if (t >= denom) return b
  t = t / denom
  return [a[0] + ab[0] * t, a[1] + ab[1] * t, a[2] + ab[2] * t]
}

/** openvdb::math::closestPointOnTriangleToPoint. */
export function closestPointOnTriangle(a: V3, b: V3, c: V3, p: V3): V3 {
  if (approxEqual3(a, b) && approxEqual3(a, c)) return a
  const ab = sub(b, a)
  const ac = sub(c, a)
  const ap = sub(p, a)
  const d1 = dot(ab, ap)
  const d2 = dot(ac, ap)
  if (approxEqual3(a, b)) return closestPointOnSegmentToPoint(a, c, p)
  if (approxEqual3(a, c) || approxEqual3(b, c)) return closestPointOnSegmentToPoint(a, b, p)
  if (d1 <= 0 && d2 <= 0) return a
  const bp = sub(p, b)
  const d3 = dot(ab, bp)
  const d4 = dot(ac, bp)
  if (d3 >= 0 && d4 <= d3) return b
  const vc = d1 * d4 - d3 * d2
  if (vc <= 0 && d1 >= 0 && d3 <= 0) {
    const v = d1 / (d1 - d3)
    return [a[0] + v * ab[0], a[1] + v * ab[1], a[2] + v * ab[2]]
  }
  const cp = sub(p, c)
  const d5 = dot(ab, cp)
  const d6 = dot(ac, cp)
  if (d6 >= 0 && d5 <= d6) return c
  const vb = d5 * d2 - d1 * d6
  if (vb <= 0 && d2 >= 0 && d6 <= 0) {
    const w = d2 / (d2 - d6)
    return [a[0] + w * ac[0], a[1] + w * ac[1], a[2] + w * ac[2]]
  }
  const va = d3 * d6 - d5 * d4
  if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) {
    const w = (d4 - d3) / (d4 - d3 + (d5 - d6))
    return [b[0] + w * (c[0] - b[0]), b[1] + w * (c[1] - b[1]), b[2] + w * (c[2] - b[2])]
  }
  const denom = 1 / (va + vb + vc)
  const w = vc * denom
  const v = vb * denom
  return [a[0] + ab[0] * v + ac[0] * w, a[1] + ab[1] * v + ac[1] * w, a[2] + ab[2] * v + ac[2] * w]
}

function lengthSqr(a: V3) {
  return a[0] * a[0] + a[1] * a[1] + a[2] * a[2]
}

function normalize(a: V3): V3 {
  const d = Math.sqrt(lengthSqr(a))
  if (Math.abs(d) <= 1e-7) return a
  const inv = 1 / d
  return [a[0] * inv, a[1] * inv, a[2] * inv]
}

interface Triangle {
  a: V3
  b: V3
  c: V3
  index: number
}

class MeshAdapter {
  readonly points: Float32Array
  readonly triangles: Uint32Array
  constructor(mesh: IndexSpaceMesh) {
    this.points = mesh.points
    this.triangles = mesh.triangles
  }
  get polygonCount() {
    return this.triangles.length / 3
  }
  point(polygon: number, vertex: number): V3 {
    const i = this.triangles[polygon * 3 + vertex] * 3
    return [this.points[i], this.points[i + 1], this.points[i + 2]]
  }
  closestPoint(center: V3, polygon: number): V3 {
    return closestPointOnTriangle(this.point(polygon, 0), this.point(polygon, 2), this.point(polygon, 1), center)
  }
}

// ---------------------------------------------------------------------------
// Voxelization
// ---------------------------------------------------------------------------

function voxelizeTriangle(prim: Triangle, dist: VdbTree, index: VdbTree) {
  const visited = new Set<string>()
  const update = (x: number, y: number, z: number) => {
    const center: V3 = [x, y, z]
    const d = f(lengthSqr(sub(center, closestPointOnTriangle(prim.a, prim.c, prim.b, center))))
    if (Number.isNaN(d)) return false
    const old = dist.getValue(x, y, z)
    if (d < old) {
      dist.setValueOn(x, y, z, d)
      index.setValueOn(x, y, z, prim.index)
    } else if (d === old) {
      index.setValueOnly(x, y, z, Math.min(prim.index, index.getValue(x, y, z)))
    }
    return !(d > 0.75)
  }
  const start: Coord = [Math.floor(prim.a[0]), Math.floor(prim.a[1]), Math.floor(prim.a[2])]
  const list: Coord[] = [start]
  update(start[0], start[1], start[2])
  visited.add(`${start[0]},${start[1]},${start[2]}`)
  while (list.length > 0) {
    const ijk = list.pop()!
    for (let i = 0; i < 26; i += 1) {
      const o = COORD_OFFSETS[i]
      const x = ijk[0] + o[0]
      const y = ijk[1] + o[1]
      const z = ijk[2] + o[2]
      const key = `${x},${y},${z}`
      if (visited.has(key)) continue
      visited.add(key)
      if (update(x, y, z)) list.push([x, y, z])
    }
  }
}

function evalSubdivisionCount(prim: Triangle) {
  let max = 0
  for (let axis = 0; axis < 3; axis += 1) {
    const lo = Math.min(prim.a[axis], prim.b[axis], prim.c[axis])
    const hi = Math.max(prim.a[axis], prim.b[axis], prim.c[axis])
    max = Math.max(max, hi - lo)
  }
  return Math.trunc(max / 16)
}

function mid(a: V3, b: V3): V3 {
  return [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5, (a[2] + b[2]) * 0.5]
}

function spawnTasks(main: Triangle, subdivisionCount: number, polygonCount: number, dist: VdbTree, index: VdbTree) {
  subdivisionCount -= 1
  polygonCount *= 4
  const ac = mid(main.a, main.c)
  const bc = mid(main.b, main.c)
  const ab = mid(main.a, main.b)
  const subs: Triangle[] = [
    { index: main.index, a: main.a, b: ab, c: ac },
    { index: main.index, a: ab, b: bc, c: ac },
    { index: main.index, a: ab, b: main.b, c: bc },
    { index: main.index, a: ac, b: bc, c: main.c },
  ]
  for (const prim of subs) {
    if (subdivisionCount <= 0 || polygonCount >= 1000) voxelizeTriangle(prim, dist, index)
    else spawnTasks(prim, subdivisionCount, polygonCount, dist, index)
  }
}

// ---------------------------------------------------------------------------
// Exterior sign tracing
// ---------------------------------------------------------------------------

function traceExteriorBoundaries(tree: VdbTree) {
  const nodes = tree.leaves()
  const count = nodes.length
  if (count === 0) return
  const bbox = tree.evalLeafBoundingBox()!
  const byOrigin = new Map<string, number>()
  nodes.forEach((node, i) => byOrigin.set(node.origin.join(","), i))
  const NONE = -1
  const neighbour = (origin: Coord, step: Coord) => {
    let x = origin[0] + step[0]
    let y = origin[1] + step[1]
    let z = origin[2] + step[2]
    while (x >= bbox.min[0] && x <= bbox.max[0] && y >= bbox.min[1] && y <= bbox.max[1] && z >= bbox.min[2] && z <= bbox.max[2]) {
      const found = byOrigin.get(`${x},${y},${z}`)
      if (found !== undefined) return found
      x += step[0]
      y += step[1]
      z += step[2]
    }
    return NONE
  }
  const next = [new Int32Array(count), new Int32Array(count), new Int32Array(count)]
  const prev = [new Int32Array(count), new Int32Array(count), new Int32Array(count)]
  for (let n = 0; n < count; n += 1) {
    const o = nodes[n].origin
    next[0][n] = neighbour(o, [8, 0, 0])
    prev[0][n] = neighbour(o, [-8, 0, 0])
    next[1][n] = neighbour(o, [0, 8, 0])
    prev[1][n] = neighbour(o, [0, -8, 0])
    next[2][n] = neighbour(o, [0, 0, 8])
    prev[2][n] = neighbour(o, [0, 0, -8])
  }

  const traceVoxelLine = (node: LeafNode, pos: number, step: number) => {
    const data = node.values
    let isOutside = true
    for (let i = 0; i < 8; i += 1) {
      const d = data[pos]
      if (d < 0) {
        isOutside = true
      } else {
        if (!(d > 0.75)) isOutside = false
        if (isOutside) data[pos] = -d
      }
      pos += step
    }
    return isOutside
  }

  for (const axis of [2, 1, 0]) {
    const step = axis === 2 ? 1 : axis === 1 ? 8 : 64
    const [idxA, idxB] = axis === 2 ? [0, 1] : axis === 1 ? [0, 2] : [1, 2]
    const nextOffsets = next[axis]
    const prevOffsets = prev[axis]
    for (let start = 0; start < count; start += 1) {
      if (prevOffsets[start] !== NONE) continue
      let lastOffset = start
      const ijk = [0, 0, 0]
      for (let a = 0; a < 8; a += 1) {
        for (let b = 0; b < 8; b += 1) {
          ijk[idxA] = a
          ijk[idxB] = b
          ijk[axis] = 0
          let pos = (ijk[0] << 6) | (ijk[1] << 3) | ijk[2]
          let offset = start
          while (offset !== NONE && traceVoxelLine(nodes[offset], pos, step)) {
            lastOffset = offset
            offset = nextOffsets[offset]
          }
          offset = lastOffset
          while (offset !== NONE) {
            lastOffset = offset
            offset = nextOffsets[offset]
          }
          offset = lastOffset
          pos += step * 7
          while (offset !== NONE && traceVoxelLine(nodes[offset], pos, -step)) {
            offset = prevOffsets[offset]
          }
        }
      }
    }
  }

  let changedA = new Uint8Array(count).fill(1)
  let changedB = new Uint8Array(count)
  const voxelMask = new Uint8Array(count * LEAF_SIZE)
  for (;;) {
    for (let n = 0; n < count; n += 1) if (changedA[n]) scanFill(nodes[n])
    for (let n = 0; n < count; n += 1) {
      let changed = false
      for (const axis of [2, 1, 0]) {
        for (const firstFace of [true, false]) {
          const offset = firstFace ? prev[axis][n] : next[axis][n]
          if (offset === NONE || !changedA[offset]) continue
          const lhs = nodes[n].values
          const rhs = nodes[offset].values
          const stride = axis === 2 ? 1 : axis === 1 ? 8 : 64
          const lastOffset = stride * 7
          const lhsOffset = firstFace ? 0 : lastOffset
          const rhsOffset = firstFace ? lastOffset : 0
          for (let u = 0; u < 8; u += 1) {
            for (let v = 0; v < 8; v += 1) {
              let pos: number
              if (axis === 2) pos = (u << 6) + (v << 3)
              else if (axis === 1) pos = (u << 6) + v
              else pos = (u << 3) + v
              if (lhs[pos + lhsOffset] > 0.75 && rhs[pos + rhsOffset] < 0) {
                changed = true
                voxelMask[n * LEAF_SIZE + pos + lhsOffset] = 1
              }
            }
          }
        }
      }
      changedB[n] = changed ? 1 : 0
    }
    const swap = changedA
    changedA = changedB
    changedB = swap
    let updated = false
    for (let n = 0; n < count; n += 1) if (changedA[n]) { updated = true; break }
    if (!updated) break
    for (let n = 0; n < count; n += 1) {
      if (!changedA[n]) continue
      const data = nodes[n].values
      for (let pos = 0; pos < LEAF_SIZE; pos += 1) {
        if (voxelMask[n * LEAF_SIZE + pos]) {
          data[pos] = -data[pos]
          voxelMask[n * LEAF_SIZE + pos] = 0
        }
      }
    }
  }
}

function scanFill(node: LeafNode) {
  const data = node.values
  let updatedSign = true
  while (updatedSign) {
    updatedSign = false
    for (let pos = 0; pos < LEAF_SIZE; pos += 1) {
      const d = data[pos]
      if (!(d < 0) && d > 0.75) {
        const x = pos >> 6
        const y = (pos >> 3) & 7
        const z = pos & 7
        if (
          (z !== 0 && data[pos - 1] < 0) ||
          (z !== 7 && data[pos + 1] < 0) ||
          (y !== 0 && data[pos - 8] < 0) ||
          (y !== 7 && data[pos + 8] < 0) ||
          (x !== 0 && data[pos - 64] < 0) ||
          (x !== 7 && data[pos + 64] < 0)
        ) {
          updatedSign = true
          data[pos] = -d
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Neighbour checks
// ---------------------------------------------------------------------------

function internalNeighbourMask(pos: number, mask: boolean[]) {
  const x = pos >> 6
  const y = (pos >> 3) & 7
  const z = pos & 7
  mask[0] = x !== 7
  mask[1] = x !== 0
  mask[2] = y !== 7
  mask[3] = y !== 0
  mask[4] = z !== 7
  mask[5] = z !== 0
  mask[6] = mask[0] && mask[5]
  mask[7] = mask[1] && mask[5]
  mask[8] = mask[0] && mask[4]
  mask[9] = mask[1] && mask[4]
  mask[10] = mask[0] && mask[2]
  mask[11] = mask[1] && mask[2]
  mask[12] = mask[0] && mask[3]
  mask[13] = mask[1] && mask[3]
  mask[14] = mask[3] && mask[4]
  mask[15] = mask[3] && mask[5]
  mask[16] = mask[2] && mask[4]
  mask[17] = mask[2] && mask[5]
  mask[18] = mask[1] && mask[3] && mask[5]
  mask[19] = mask[1] && mask[3] && mask[4]
  mask[20] = mask[0] && mask[3] && mask[4]
  mask[21] = mask[0] && mask[3] && mask[5]
  mask[22] = mask[1] && mask[2] && mask[5]
  mask[23] = mask[1] && mask[2] && mask[4]
  mask[24] = mask[0] && mask[2] && mask[4]
  mask[25] = mask[0] && mask[2] && mask[5]
}

// Internal offsets as written in OpenVDB (entry 6 reproduces its pos + DIM*DIM).
const INTERNAL_OFFSETS = [
  64, -64, 8, -8, 1, -1, 64, -65, 65, -63, 72, -56, 56, -72, -7, -9, 9, 7, -73, -71, 57, 55, -57, -55, 73, 71,
]
const INTERNAL_ORDER = [5, 4, 3, 2, 1, 0, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25]

function checkNeighbours(
  check: (v: number) => boolean,
  node: LeafNode,
  pos: number,
  tree: VdbTree,
  mask: boolean[],
) {
  const data = node.values
  for (const m of INTERNAL_ORDER) {
    if (mask[m] && check(data[pos + INTERNAL_OFFSETS[m]])) return true
  }
  const ijk = node.globalCoord(pos)
  for (let m = 0; m < 26; m += 1) {
    if (mask[m]) continue
    const o = COORD_OFFSETS[m]
    if (check(tree.getValue(ijk[0] + o[0], ijk[1] + o[1], ijk[2] + o[2]))) return true
  }
  return false
}

// ---------------------------------------------------------------------------
// Main entry
// ---------------------------------------------------------------------------

export interface MeshToVolumeResult {
  tree: VdbTree
  isLevelSet: boolean
}

/**
 * openvdb::tools::meshToVolume. Band widths are in voxel units; the result has values in
 * world units (index distance * voxelSize) and the level-set grid class.
 */
export function meshToVolume(
  mesh: IndexSpaceMesh,
  voxelSizeIn: number,
  exteriorBandWidth: number,
  interiorBandWidth: number,
): VdbTree {
  const adapter = new MeshAdapter(mesh)
  const dist = new VdbTree(FLT_MAX)
  const index = new VdbTree(INVALID)
  const voxelSize = f(voxelSizeIn)
  const exteriorWidth = f(f(exteriorBandWidth) * voxelSize)
  let interiorWidth = f(interiorBandWidth)
  if (interiorWidth < FLT_MAX) interiorWidth = f(interiorWidth * voxelSize)

  // Voxelize.
  const polygonCount = adapter.polygonCount
  for (let n = 0; n < polygonCount; n += 1) {
    const prim: Triangle = { index: n, a: adapter.point(n, 0), b: adapter.point(n, 1), c: adapter.point(n, 2) }
    const subdivisionCount = polygonCount < 1000 ? evalSubdivisionCount(prim) : 0
    if (subdivisionCount <= 0) voxelizeTriangle(prim, dist, index)
    else spawnTasks(prim, subdivisionCount, polygonCount, dist, index)
  }

  // Classify interior / exterior.
  traceExteriorBoundaries(dist)
  const leaves = dist.leaves()
  computeIntersectingVoxelSign(leaves, dist, index, adapter)
  const neighbourMask = new Array<boolean>(26).fill(false)
  const isNegative = (v: number) => v < 0
  const eps = f(0.75 + f(1e-7))
  for (const node of leaves) {
    for (let pos = 0; pos < LEAF_SIZE; pos += 1) {
      if (!node.mask[pos]) continue
      const d = node.values[pos]
      if (d < 0 || d > 0.75) continue
      internalNeighbourMask(pos, neighbourMask)
      if (!checkNeighbours(isNegative, node, pos, dist, neighbourMask)) node.values[pos] = eps
    }
  }
  const boundary = (v: number) => !(v > 0.75)
  for (const node of leaves) {
    const idxNode = index.probeLeaf(node.origin[0], node.origin[1], node.origin[2])!
    for (let pos = 0; pos < LEAF_SIZE; pos += 1) {
      if (!node.mask[pos]) continue
      if (!(node.values[pos] > 0.75)) continue
      internalNeighbourMask(pos, neighbourMask)
      if (!checkNeighbours(boundary, node, pos, dist, neighbourMask)) {
        node.mask[pos] = 0
        idxNode.mask[pos] = 0
      }
    }
  }
  dist.pruneInactive()
  index.pruneInactive()

  if (dist.activeVoxelCount() === 0) {
    const empty = new VdbTree(exteriorWidth)
    return empty
  }

  // Transform values to world-space signed distances.
  for (const node of dist.leaves()) {
    for (let pos = 0; pos < LEAF_SIZE; pos += 1) {
      if (!node.mask[pos]) continue
      const v = node.values[pos]
      const w = v < 0 ? voxelSize : -voxelSize
      node.values[pos] = f(w * f(Math.sqrt(Math.abs(v))))
    }
  }
  dist.background = [exteriorWidth]
  dist.signedFloodFillWithValues(exteriorWidth, -interiorWidth)

  // Expand the narrow band.
  const minBandWidth = f(voxelSize * 2)
  if (interiorWidth > minBandWidth || exteriorWidth > minBandWidth) {
    let maskTree = constructVoxelMask(dist)
    let maxIterations = Number.MAX_SAFE_INTEGER
    const estimated = 2 * Math.ceil((Math.max(interiorWidth, exteriorWidth) - minBandWidth) / voxelSize)
    if (estimated < 4294967295) maxIterations = Math.trunc(estimated)
    let iterations = 0
    for (;;) {
      const maskLeaves = maskTree.leaves()
      if (maskLeaves.length === 0) break
      for (const maskLeaf of maskLeaves) {
        const distLeaf = dist.probeLeaf(maskLeaf.origin[0], maskLeaf.origin[1], maskLeaf.origin[2])
        if (distLeaf) {
          for (let i = 0; i < LEAF_SIZE; i += 1) if (distLeaf.mask[i]) maskLeaf.mask[i] = 0
        }
      }
      maskTree = expandNarrowband(dist, index, maskLeaves, adapter, exteriorWidth, interiorWidth, voxelSize)
      iterations += 1
      if (iterations >= maxIterations) break
    }
  }

  // Renormalize.
  {
    const nodes = dist.leaves()
    const offset = f(0.8 * voxelSize)
    offsetValues(nodes, -offset)
    const buffer = new Float32Array(nodes.length * LEAF_SIZE)
    const dx = voxelSize
    const invDx = f(1 / voxelSize)
    nodes.forEach((node, n) => {
      for (let pos = 0; pos < LEAF_SIZE; pos += 1) {
        if (!node.mask[pos]) continue
        const phi0 = node.values[pos]
        const [x, y, z] = node.globalCoord(pos)
        const up = [f(dist.getValue(x + 1, y, z) - phi0), f(dist.getValue(x, y + 1, z) - phi0), f(dist.getValue(x, y, z + 1) - phi0)]
        const down = [f(phi0 - dist.getValue(x - 1, y, z)), f(phi0 - dist.getValue(x, y - 1, z)), f(phi0 - dist.getValue(x, y, z - 1))]
        const normSq = godunovsNormSqrd(phi0 > 0, down, up)
        const diff = f(f(f(Math.sqrt(normSq)) * invDx) - 1)
        const S = f(phi0 / f(Math.sqrt(f(f(phi0 * phi0) + normSq))))
        buffer[n * LEAF_SIZE + pos] = f(phi0 - f(f(dx * S) * diff))
      }
    })
    nodes.forEach((node, n) => {
      for (let pos = 0; pos < LEAF_SIZE; pos += 1) {
        if (!node.mask[pos]) continue
        node.values[pos] = Math.min(node.values[pos], buffer[n * LEAF_SIZE + pos])
      }
    })
    offsetValues(nodes, f(offset - f(1e-7)))
  }

  // Trim the narrow band.
  if (Math.min(interiorWidth, exteriorWidth) < f(voxelSize * 4)) {
    const inVal = -interiorWidth
    for (const node of dist.leaves()) {
      for (let pos = 0; pos < LEAF_SIZE; pos += 1) {
        if (!node.mask[pos]) continue
        const v = node.values[pos]
        const inside = v < 0
        if (inside && !(v > inVal)) {
          node.values[pos] = inVal
          node.mask[pos] = 0
        } else if (!inside && !(v < exteriorWidth)) {
          node.values[pos] = exteriorWidth
          node.mask[pos] = 0
        }
      }
    }
    dist.pruneLevelSet(exteriorWidth, -interiorWidth)
  }
  return dist
}

function offsetValues(nodes: LeafNode[], offset: number) {
  for (const node of nodes) {
    for (let pos = 0; pos < LEAF_SIZE; pos += 1) if (node.mask[pos]) node.values[pos] = f(node.values[pos] + offset)
  }
}

function godunovsNormSqrd(isOutside: boolean, down: number[], up: number[]) {
  let sum = 0
  for (let a = 0; a < 3; a += 1) {
    const m = down[a]
    const p = up[a]
    const term = isOutside
      ? Math.max(f(Math.max(m, 0) ** 2), f(Math.min(p, 0) ** 2))
      : Math.max(f(Math.min(m, 0) ** 2), f(Math.max(p, 0) ** 2))
    sum = f(sum + term)
  }
  return sum
}

function computeIntersectingVoxelSign(leaves: LeafNode[], dist: VdbTree, index: VdbTree, mesh: MeshAdapter) {
  const points = new Map<number, { point: V3; direction: V3 }>()
  for (const node of leaves) {
    const data = node.values
    const idxNode = index.probeLeaf(node.origin[0], node.origin[1], node.origin[2])!
    const idxData = idxNode.values
    const nodeMin = node.origin
    const nodeMax: Coord = [nodeMin[0] + 7, nodeMin[1] + 7, nodeMin[2] + 7]
    points.clear()
    for (let pos = 0; pos < LEAF_SIZE; pos += 1) {
      if (!node.mask[pos]) continue
      const d = data[pos]
      if (d < 0 || d > 0.75) continue
      const ijk = node.globalCoord(pos)
      const xyz: V3 = [ijk[0], ijk[1], ijk[2]]
      const bmin: Coord = [Math.max(ijk[0] - 1, nodeMin[0]), Math.max(ijk[1] - 1, nodeMin[1]), Math.max(ijk[2] - 1, nodeMin[2])]
      const bmax: Coord = [Math.min(ijk[0] + 1, nodeMax[0]), Math.min(ijk[1] + 1, nodeMax[1]), Math.min(ijk[2] + 1, nodeMax[2])]
      let flipSign = false
      for (let nx = bmin[0]; nx <= bmax[0] && !flipSign; nx += 1) {
        for (let ny = bmin[1]; ny <= bmax[1] && !flipSign; ny += 1) {
          for (let nz = bmin[2]; nz <= bmax[2]; nz += 1) {
            const npos = LeafNode.offset(nx, ny, nz)
            const polyIdx = idxData[npos]
            if (polyIdx === INVALID || !(data[npos] < -0.75)) continue
            let entry = points.get(npos)
            if (!entry) {
              const nxyz: V3 = [nx, ny, nz]
              const point = mesh.closestPoint(nxyz, polyIdx)
              entry = { point, direction: normalize(sub(nxyz, point)) }
              points.set(npos, entry)
            }
            const dir1 = normalize(sub(xyz, entry.point))
            if (dot(entry.direction, dir1) > 0) {
              flipSign = true
              break
            }
          }
        }
      }
      if (flipSign) {
        data[pos] = -d
        continue
      }
      for (let m = 0; m < 26; m += 1) {
        const o = COORD_OFFSETS[m]
        const nx = ijk[0] + o[0]
        const ny = ijk[1] + o[1]
        const nz = ijk[2] + o[2]
        const inside = nx >= bmin[0] && nx <= bmax[0] && ny >= bmin[1] && ny <= bmax[1] && nz >= bmin[2] && nz <= bmax[2]
        if (inside || !dist.isValueOn(nx, ny, nz) || !(dist.getValue(nx, ny, nz) < -0.75)) continue
        const nxyz: V3 = [nx, ny, nz]
        const cp = mesh.closestPoint(nxyz, index.getValue(nx, ny, nz))
        const dir1 = normalize(sub(xyz, cp))
        const dir2 = normalize(sub(nxyz, cp))
        if (dot(dir2, dir1) > 0) {
          data[pos] = -d
          break
        }
      }
    }
  }
}

function constructVoxelMask(dist: VdbTree): VdbTree {
  const mask = new VdbTree(0)
  for (const node of dist.leaves()) {
    const maskNode = mask.touchLeaf(node.origin[0], node.origin[1], node.origin[2])
    for (let pos = 0; pos < LEAF_SIZE; pos += 1) {
      if (!node.mask[pos]) continue
      const [x, y, z] = node.globalCoord(pos)
      const lx = pos >> 6
      const ly = (pos >> 3) & 7
      const lz = pos & 7
      const visit = (inside: boolean, npos: number, nx: number, ny: number, nz: number) => {
        if (inside) {
          if (!node.mask[npos]) maskNode.mask[npos] = 1
        } else if (!dist.isValueOn(nx, ny, nz)) {
          mask.setActiveState(nx, ny, nz, true)
        }
      }
      visit(lz < 7, pos + 1, x, y, z + 1)
      visit(lz > 0, pos - 1, x, y, z - 1)
      visit(ly < 7, pos + 8, x, y + 1, z)
      visit(ly > 0, pos - 8, x, y - 1, z)
      visit(lx < 7, pos + 64, x + 1, y, z)
      visit(lx > 0, pos - 64, x - 1, y, z)
    }
  }
  return mask
}

interface Fragment {
  idx: number
  x: number
  y: number
  z: number
}

function expandNarrowband(
  dist: VdbTree,
  index: VdbTree,
  maskLeaves: LeafNode[],
  mesh: MeshAdapter,
  exteriorWidth: number,
  interiorWidth: number,
  voxelSize: number,
): VdbTree {
  const newMask = new VdbTree(0)
  const newDist: LeafNode[] = []
  const newIndex: LeafNode[] = []
  const updatedDist: LeafNode[] = []
  const updatedIndex: LeafNode[] = []

  const computeDistance = (x: number, y: number, z: number, limit: number, fragments: Fragment[]) => {
    const center: V3 = [x, y, z]
    let best = Number.MAX_VALUE
    let closest = 0
    let lastIdx = INVALID
    for (const fragment of fragments) {
      if (lastIdx === fragment.idx) continue
      const manhattan = Math.abs(fragment.x - x) + Math.abs(fragment.y - y) + Math.abs(fragment.z - z)
      if (manhattan > limit) continue
      lastIdx = fragment.idx
      const d = lengthSqr(sub(center, mesh.closestPoint(center, lastIdx)))
      if (d < best) {
        best = d
        closest = lastIdx
      }
    }
    return { distance: f(f(Math.sqrt(best)) * voxelSize), closest }
  }

  const updateVoxel = (
    x: number, y: number, z: number, limit: number, fragments: Fragment[], distLeaf: LeafNode, idxLeaf: LeafNode, updated?: { value: boolean },
  ) => {
    const { distance, closest } = computeDistance(x, y, z, limit, fragments)
    const pos = LeafNode.offset(x, y, z)
    const inside = distLeaf.values[pos] < 0
    let activate = false
    if (!inside && distance < exteriorWidth) {
      if (updated) updated.value = true
      activate = f(distance + voxelSize) < exteriorWidth
      distLeaf.values[pos] = distance
      idxLeaf.values[pos] = closest
      idxLeaf.mask[pos] = 1
    } else if (inside && distance < interiorWidth) {
      if (updated) updated.value = true
      activate = f(distance + voxelSize) < interiorWidth
      distLeaf.values[pos] = -distance
      idxLeaf.values[pos] = closest
      idxLeaf.mask[pos] = 1
    }
    return activate
  }

  for (const maskNode of maskLeaves) {
    if (maskNode.isInactive()) continue
    const origin = maskNode.origin
    let distLeaf = dist.probeLeaf(origin[0], origin[1], origin[2])
    let idxLeaf = index.probeLeaf(origin[0], origin[1], origin[2])
    let usingNew = false
    if (!distLeaf || !idxLeaf) {
      distLeaf = new LeafNode([origin[0], origin[1], origin[2]], 1, [dist.getValue(origin[0], origin[1], origin[2])], false)
      idxLeaf = new LeafNode([origin[0], origin[1], origin[2]], 1, [index.getValue(origin[0], origin[1], origin[2])], false)
      usingNew = true
    }
    const bmin: Coord = [Infinity, Infinity, Infinity]
    const bmax: Coord = [-Infinity, -Infinity, -Infinity]
    for (let pos = 0; pos < LEAF_SIZE; pos += 1) {
      if (!maskNode.mask[pos]) continue
      const c = maskNode.globalCoord(pos)
      for (let a = 0; a < 3; a += 1) {
        bmin[a] = Math.min(bmin[a], c[a])
        bmax[a] = Math.max(bmax[a], c[a])
      }
    }
    for (let a = 0; a < 3; a += 1) {
      bmin[a] -= 1
      bmax[a] += 1
    }
    const fragments: Fragment[] = []
    const nodeMin = bmin.map((v) => v & ~7)
    const nodeMax = bmax.map((v) => v & ~7)
    for (let lx = nodeMin[0]; lx <= nodeMax[0]; lx += 8) {
      for (let ly = nodeMin[1]; ly <= nodeMax[1]; ly += 8) {
        for (let lz = nodeMin[2]; lz <= nodeMax[2]; lz += 8) {
          const leaf = dist.probeLeaf(lx, ly, lz)
          if (!leaf) continue
          const ileaf = index.probeLeaf(lx, ly, lz)!
          const rmin = [Math.max(bmin[0], lx), Math.max(bmin[1], ly), Math.max(bmin[2], lz)]
          const rmax = [Math.min(bmax[0], lx + 7), Math.min(bmax[1], ly + 7), Math.min(bmax[2], lz + 7)]
          for (let x = rmin[0]; x <= rmax[0]; x += 1) {
            for (let y = rmin[1]; y <= rmax[1]; y += 1) {
              for (let z = rmin[2]; z <= rmax[2]; z += 1) {
                const pos = LeafNode.offset(x, y, z)
                if (leaf.mask[pos]) fragments.push({ idx: ileaf.values[pos], x, y, z })
              }
            }
          }
        }
      }
    }
    fragments.sort((a, b) => a.idx - b.idx)

    const localMask = new Uint8Array(LEAF_SIZE)
    const updated = { value: false }
    const inNode = (x: number, y: number, z: number) =>
      x >= origin[0] && x <= origin[0] + 7 && y >= origin[1] && y <= origin[1] + 7 && z >= origin[2] && z <= origin[2] + 7
    for (let pos = 0; pos < LEAF_SIZE; pos += 1) {
      if (!maskNode.mask[pos]) continue
      const [x, y, z] = maskNode.globalCoord(pos)
      if (updateVoxel(x, y, z, 5, fragments, distLeaf, idxLeaf, updated)) {
        for (let i = 0; i < 26; i += 1) {
          const o = COORD_OFFSETS[i]
          const nx = x + o[0]
          const ny = y + o[1]
          const nz = z + o[2]
          if (inNode(nx, ny, nz)) localMask[LeafNode.offset(nx, ny, nz)] = 1
          else if (i < 6) newMask.setActiveState(nx, ny, nz, true)
        }
      }
    }
    if (updated.value) {
      for (let pos = 0; pos < LEAF_SIZE; pos += 1) {
        if (!localMask[pos] || idxLeaf.mask[pos]) continue
        const [x, y, z] = distLeaf.globalCoord(pos)
        if (updateVoxel(x, y, z, 6, fragments, distLeaf, idxLeaf)) {
          for (let i = 0; i < 6; i += 1) {
            const o = COORD_OFFSETS[i]
            newMask.setActiveState(x + o[0], y + o[1], z + o[2], true)
          }
        }
      }
      if (usingNew) {
        for (let i = 0; i < LEAF_SIZE; i += 1) if (idxLeaf.mask[i]) distLeaf.mask[i] = 1
        newDist.push(distLeaf)
        newIndex.push(idxLeaf)
      } else {
        updatedDist.push(distLeaf)
        updatedIndex.push(idxLeaf)
      }
    }
  }

  updatedDist.forEach((leaf, i) => {
    const idx = updatedIndex[i]
    for (let k = 0; k < LEAF_SIZE; k += 1) if (idx.mask[k]) leaf.mask[k] = 1
  })
  for (const leaf of newDist) dist.addLeaf(leaf)
  for (const leaf of newIndex) index.addLeaf(leaf)
  return newMask
}
