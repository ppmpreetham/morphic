/**
 * Exact port of Blender's k-DOP BVH tree (blenlib/intern/BLI_kdopbvh.cc) as used by the mesh /
 * point cloud BVH caches (blenkernel/intern/bvhutils.cc: tree_type 2, 6 axes (AABB), epsilon 0
 * which is clamped to FLT_EPSILON), plus BLI_bvhtree_find_nearest (depth first) and the nearest
 * callbacks for vertices, edges and corner triangles (closest_to_line_segment_v3 and
 * closest_on_tri_to_point_v3 from blenlib/intern/math_geom.cc), all in float32 arithmetic.
 *
 * The traversal order matters for exact ties (a sample equidistant to several elements): Blender
 * keeps the first leaf that reaches the minimal distance, so the tree layout must match exactly.
 */
const f = Math.fround

const FLT_EPSILON = 1.1920928955078125e-7
const FLT_MAX = 3.4028234663852886e38

/** Only the first three k-DOP axes (x, y, z) are used for `axis == 6` trees. */
const AXES = 3
const BV = AXES * 2

interface BuildHelper {
  treeType: number
  leafsNum: number
  leafsPerChild: Int32Array
  branchesOnLevel: Int32Array
  remainLeafs: number
}

function implicitNeededBranches(treeType: number, leafs: number) {
  return Math.max(1, Math.trunc((leafs + treeType - 3) / (treeType - 1)))
}

function buildImplicitTreeHelper(treeType: number, leafsNum: number): BuildHelper {
  const leafsPerChild = new Int32Array(32)
  const branchesOnLevel = new Int32Array(32)
  for (leafsPerChild[0] = 1; leafsPerChild[0] < leafsNum; leafsPerChild[0] *= treeType) {
    /* pass */
  }
  branchesOnLevel[0] = 1
  for (let depth = 1; depth < 32 && leafsPerChild[depth - 1]; depth += 1) {
    branchesOnLevel[depth] = branchesOnLevel[depth - 1] * treeType
    leafsPerChild[depth] = Math.trunc(leafsPerChild[depth - 1] / treeType)
  }
  const remain = leafsNum - leafsPerChild[1]
  const nnodes = Math.trunc((remain + treeType - 2) / (treeType - 1))
  return { treeType, leafsNum, leafsPerChild, branchesOnLevel, remainLeafs: remain + nnodes }
}

function implicitLeafsIndex(data: BuildHelper, depth: number, childIndex: number) {
  const minLeafIndex = childIndex * data.leafsPerChild[depth - 1]
  if (minLeafIndex <= data.remainLeafs) return minLeafIndex
  if (data.leafsPerChild[depth]) {
    return data.leafsNum - (data.branchesOnLevel[depth - 1] - childIndex) * data.leafsPerChild[depth]
  }
  return data.remainLeafs
}

export interface BVHNearest {
  index: number
  distSq: number
  co: [number, number, number]
}

/** Leaf callback: update `nearest` when the element is strictly closer (Blender semantics). */
export type BVHNearestCallback = (index: number, co: ArrayLike<number>, nearest: BVHNearest) => void

export class BVHTree {
  readonly treeType: number
  readonly epsilon: number
  leafNum = 0
  branchNum = 0
  /** Node bounds, `BV` floats per node (min/max per axis). */
  private bv: Float32Array
  private children: Int32Array
  private nodeNum: Uint8Array
  private mainAxis: Uint8Array
  private elemIndex: Int32Array
  /** `tree->nodes`: the leaf node ids (reordered by balancing). */
  private nodes: Int32Array
  private root = -1

  constructor(maxSize: number, epsilon = 0, treeType = 2) {
    this.treeType = treeType
    this.epsilon = Math.max(FLT_EPSILON, f(epsilon))
    const numNodes = maxSize + implicitNeededBranches(treeType, maxSize) + treeType
    this.bv = new Float32Array(numNodes * BV)
    this.children = new Int32Array(numNodes * treeType).fill(-1)
    this.nodeNum = new Uint8Array(numNodes)
    this.mainAxis = new Uint8Array(numNodes)
    this.elemIndex = new Int32Array(numNodes)
    this.nodes = new Int32Array(numNodes)
  }

  /** BLI_bvhtree_insert: `co` holds `numPoints` xyz triples (create_kdop_hull + inflate). */
  insert(index: number, co: ArrayLike<number>, numPoints: number) {
    const node = this.leafNum
    this.nodes[node] = node
    this.leafNum += 1
    const bv = this.bv
    const o = node * BV
    for (let a = 0; a < AXES; a += 1) {
      bv[o + 2 * a] = FLT_MAX
      bv[o + 2 * a + 1] = -FLT_MAX
    }
    for (let k = 0; k < numPoints; k += 1) {
      for (let a = 0; a < AXES; a += 1) {
        /* dot with a unit axis is the coordinate itself. */
        const v = f(co[k * 3 + a])
        if (v < bv[o + 2 * a]) bv[o + 2 * a] = v
        if (v > bv[o + 2 * a + 1]) bv[o + 2 * a + 1] = v
      }
    }
    this.elemIndex[node] = index
    /* bvhtree_node_inflate (axes 0..2 have length 1). */
    for (let a = 0; a < AXES; a += 1) {
      bv[o + 2 * a] = f(bv[o + 2 * a] - this.epsilon)
      bv[o + 2 * a + 1] = f(bv[o + 2 * a + 1] + this.epsilon)
    }
  }

  private refitKdopHull(node: number, start: number, end: number) {
    const bv = this.bv
    const o = node * BV
    for (let a = 0; a < AXES; a += 1) {
      bv[o + 2 * a] = FLT_MAX
      bv[o + 2 * a + 1] = -FLT_MAX
    }
    for (let j = start; j < end; j += 1) {
      const c = this.nodes[j] * BV
      for (let a = 0; a < AXES; a += 1) {
        const mn = bv[c + 2 * a]
        if (mn < bv[o + 2 * a]) bv[o + 2 * a] = mn
        const mx = bv[c + 2 * a + 1]
        if (mx > bv[o + 2 * a + 1]) bv[o + 2 * a + 1] = mx
      }
    }
  }

  private largestAxis(node: number) {
    const bv = this.bv
    const o = node * BV
    const x = f(bv[o + 1] - bv[o])
    const y = f(bv[o + 3] - bv[o + 2])
    const z = f(bv[o + 5] - bv[o + 4])
    if (x > y) return x > z ? 1 : 5
    return y > z ? 3 : 5
  }

  private key(node: number, axis: number) {
    return this.bv[node * BV + axis]
  }

  private insertionSort(lo: number, hi: number, axis: number) {
    const a = this.nodes
    for (let i = lo; i < hi; i += 1) {
      let j = i
      const t = a[i]
      const tk = this.key(t, axis)
      while (j !== lo && tk < this.key(a[j - 1], axis)) {
        a[j] = a[j - 1]
        j -= 1
      }
      a[j] = t
    }
  }

  private partition(lo: number, hi: number, x: number, axis: number) {
    const a = this.nodes
    const xk = this.key(x, axis)
    let i = lo
    let j = hi
    for (;;) {
      while (this.key(a[i], axis) < xk) i += 1
      j -= 1
      while (xk < this.key(a[j], axis)) j -= 1
      if (!(i < j)) return i
      const t = a[i]
      a[i] = a[j]
      a[j] = t
      i += 1
    }
  }

  private medianOf3(lo: number, mid: number, hi: number, axis: number) {
    const a = this.nodes
    const kl = this.key(a[lo], axis)
    const km = this.key(a[mid], axis)
    const kh = this.key(a[hi], axis)
    if (km < kl) {
      if (kh < km) return a[mid]
      if (kh < kl) return a[hi]
      return a[lo]
    }
    if (kh < km) {
      if (kh < kl) return a[lo]
      return a[hi]
    }
    return a[mid]
  }

  private partitionNthElement(begin: number, end: number, n: number, axis: number) {
    while (end - begin > 3) {
      const cut = this.partition(begin, end, this.medianOf3(begin, Math.trunc((begin + end) / 2), end - 1, axis), axis)
      if (cut <= n) begin = cut
      else end = cut
    }
    this.insertionSort(begin, end, axis)
  }

  /** BLI_bvhtree_balance (non_recursive_bvh_div_nodes). */
  balance() {
    const treeType = this.treeType
    const leafsNum = this.leafNum
    if (leafsNum === 0) return
    /* branches_array = nodearray + (leaf_num - 1): branch j (1-based) is node id leaf_num - 1 + j. */
    const branch = (j: number) => leafsNum - 1 + j
    const rootId = branch(1)
    this.root = rootId
    this.branchNum = implicitNeededBranches(treeType, leafsNum)
    if (leafsNum === 1) {
      this.refitKdopHull(rootId, 0, 1)
      this.mainAxis[rootId] = this.largestAxis(rootId) >> 1
      this.nodeNum[rootId] = 1
      this.children[rootId * treeType] = this.nodes[0]
      return
    }
    const data = buildImplicitTreeHelper(treeType, leafsNum)
    const treeOffset = 2 - treeType
    const branchesNum = this.branchNum
    const nth = new Int32Array(treeType + 1)
    for (let i = 1, depth = 1; i <= branchesNum; i = i * treeType + treeOffset, depth += 1) {
      const firstOfNextLevel = i * treeType + treeOffset
      const iStop = Math.min(firstOfNextLevel, branchesNum + 1)
      for (let j = i; j < iStop; j += 1) {
        const parent = branch(j)
        const parentLevelIndex = j - i
        const leafsBegin = implicitLeafsIndex(data, depth, parentLevelIndex)
        const leafsEnd = implicitLeafsIndex(data, depth, parentLevelIndex + 1)
        this.refitKdopHull(parent, leafsBegin, leafsEnd)
        const splitAxis = this.largestAxis(parent)
        this.mainAxis[parent] = splitAxis >> 1
        nth[0] = leafsBegin
        nth[treeType] = leafsEnd
        for (let k = 1; k < treeType; k += 1) {
          const childIndex = j * treeType + treeOffset + k
          nth[k] = implicitLeafsIndex(data, depth + 1, childIndex - firstOfNextLevel)
        }
        /* split_leafs */
        for (let p = 0; p < treeType - 1; p += 1) {
          if (nth[p] >= nth[treeType]) break
          this.partitionNthElement(nth[p], nth[treeType], nth[p + 1], splitAxis)
        }
        let k = 0
        for (; k < treeType; k += 1) {
          const childIndex = j * treeType + treeOffset + k
          const childLevelIndex = childIndex - firstOfNextLevel
          const cBegin = implicitLeafsIndex(data, depth + 1, childLevelIndex)
          const cEnd = implicitLeafsIndex(data, depth + 1, childLevelIndex + 1)
          if (cEnd - cBegin > 1) this.children[parent * treeType + k] = branch(childIndex)
          else if (cEnd - cBegin === 1) this.children[parent * treeType + k] = this.nodes[cBegin]
          else break
        }
        this.nodeNum[parent] = k
      }
    }
  }

  private nearestBvSq(proj: Float32Array, node: number) {
    const bv = this.bv
    const o = node * BV
    let sum = 0
    for (let i = 0; i < 3; i += 1) {
      let val = proj[i]
      const mn = bv[o + 2 * i]
      const mx = bv[o + 2 * i + 1]
      if (mn > val) val = mn
      if (mx < val) val = mx
      const d = f(proj[i] - val)
      sum = i === 0 ? f(d * d) : f(sum + f(d * d))
    }
    return sum
  }

  /**
   * BLI_bvhtree_find_nearest (depth first). Without a callback the distance to the leaf bounds is
   * used (vertex / point trees). Returns the nearest element index or -1.
   */
  findNearest(co: ArrayLike<number>, nearest: BVHNearest, callback: BVHNearestCallback | null): number {
    const root = this.root
    if (root < 0) return nearest.index
    const proj = new Float32Array([co[0], co[1], co[2]])
    const treeType = this.treeType
    const visit = (node: number) => {
      const num = this.nodeNum[node]
      if (num === 0) {
        if (callback) callback(this.elemIndex[node], proj, nearest)
        else {
          nearest.index = this.elemIndex[node]
          nearest.distSq = this.nearestBvSq(proj, node)
          const o = node * BV
          for (let i = 0; i < 3; i += 1) nearest.co[i] = Math.min(this.bv[o + 2 * i + 1], Math.max(this.bv[o + 2 * i], proj[i]))
        }
        return
      }
      const base = node * treeType
      const axis = this.mainAxis[node]
      if (proj[axis] <= this.bv[this.children[base] * BV + axis * 2 + 1]) {
        for (let i = 0; i < num; i += 1) {
          const child = this.children[base + i]
          if (this.nearestBvSq(proj, child) >= nearest.distSq) continue
          visit(child)
        }
      } else {
        for (let i = num - 1; i >= 0; i -= 1) {
          const child = this.children[base + i]
          if (this.nearestBvSq(proj, child) >= nearest.distSq) continue
          visit(child)
        }
      }
    }
    if (this.nearestBvSq(proj, root) < nearest.distSq) visit(root)
    return nearest.index
  }
}

export function newNearest(): BVHNearest {
  return { index: -1, distSq: FLT_MAX, co: [0, 0, 0] }
}

/* ---- float32 vector helpers (BLI_math_vector) ---- */

type V3 = [number, number, number]
const sub3 = (a: ArrayLike<number>, b: ArrayLike<number>): V3 => [f(a[0] - b[0]), f(a[1] - b[1]), f(a[2] - b[2])]
const dot3 = (a: ArrayLike<number>, b: ArrayLike<number>) => f(f(f(a[0] * b[0]) + f(a[1] * b[1])) + f(a[2] * b[2]))
const madd3 = (a: ArrayLike<number>, b: ArrayLike<number>, s: number): V3 => [
  f(a[0] + f(b[0] * s)),
  f(a[1] + f(b[1] * s)),
  f(a[2] + f(b[2] * s)),
]
const lenSq3 = (a: ArrayLike<number>, b: ArrayLike<number>) => {
  const d = sub3(a, b)
  return dot3(d, d)
}

/** closest_to_line_segment_v3 (via closest_to_line_v3 / closest_to_ray_v3). */
export function closestToLineSegmentV3(p: ArrayLike<number>, l1: V3, l2: V3): V3 {
  const u = sub3(l2, l1)
  let lambda: number
  let cp: V3
  if (u[0] === 0 && u[1] === 0 && u[2] === 0) {
    lambda = 0
    cp = l1
  } else {
    const h = sub3(p, l1)
    lambda = f(dot3(u, h) / dot3(u, u))
    cp = madd3(l1, u, lambda)
  }
  if (lambda <= 0) return [l1[0], l1[1], l1[2]]
  if (lambda >= 1) return [l2[0], l2[1], l2[2]]
  return cp
}

/** closest_on_tri_to_point_v3 (Ericson, "Real-Time Collision Detection"). */
export function closestOnTriToPointV3(p: ArrayLike<number>, v1: V3, v2: V3, v3: V3): V3 {
  const ab = sub3(v2, v1)
  const ac = sub3(v3, v1)
  const ap = sub3(p, v1)
  const d1 = dot3(ab, ap)
  const d2 = dot3(ac, ap)
  if (d1 <= 0 && d2 <= 0) return [v1[0], v1[1], v1[2]]
  const bp = sub3(p, v2)
  const d3 = dot3(ab, bp)
  const d4 = dot3(ac, bp)
  if (d3 >= 0 && d4 <= d3) return [v2[0], v2[1], v2[2]]
  const vc = f(f(d1 * d4) - f(d3 * d2))
  if (vc <= 0 && d1 >= 0 && d3 <= 0) {
    const abSquared = f(d1 - d3)
    if (abSquared === 0) return [v1[0], v1[1], v1[2]]
    return madd3(v1, ab, f(d1 / abSquared))
  }
  const cp = sub3(p, v3)
  const d5 = dot3(ab, cp)
  const d6 = dot3(ac, cp)
  if (d6 >= 0 && d5 <= d6) return [v3[0], v3[1], v3[2]]
  const vb = f(f(d5 * d2) - f(d1 * d6))
  if (vb <= 0 && d2 >= 0 && d6 <= 0) {
    const acSquared = f(d2 - d6)
    if (acSquared === 0) return [v1[0], v1[1], v1[2]]
    return madd3(v1, ac, f(d2 / acSquared))
  }
  const va = f(f(d3 * d6) - f(d5 * d4))
  if (va <= 0 && f(d4 - d3) >= 0 && f(d5 - d6) >= 0) {
    const bcSquared = f(f(d4 - d3) + f(d5 - d6))
    if (bcSquared === 0) return [v2[0], v2[1], v2[2]]
    const s = f(f(d4 - d3) / bcSquared)
    const r = sub3(v3, v2)
    return [f(f(r[0] * s) + v2[0]), f(f(r[1] * s) + v2[1]), f(f(r[2] * s) + v2[2])]
  }
  const denom = f(1 / f(f(va + vb) + vc))
  const v = f(vb * denom)
  const w = f(vc * denom)
  const acw: V3 = [f(ac[0] * w), f(ac[1] * w), f(ac[2] * w)]
  const r = madd3(v1, ab, v)
  return [f(r[0] + acw[0]), f(r[1] + acw[1]), f(r[2] + acw[2])]
}

/* ---- bvhutils.cc trees ---- */

/** Float32 copy of xyz positions (Blender stores positions as float3). */
export function float3Positions(data: ArrayLike<number> | undefined, count: number): Float32Array {
  const out = new Float32Array(count * 3)
  if (data) for (let i = 0; i < count * 3; i += 1) out[i] = Number(data[i] ?? 0)
  return out
}

/** create_tree_from_verts: vertex / point cloud tree (nearest uses the leaf bounds, no callback). */
export function bvhFromVerts(positions: Float32Array, count: number): BVHTree | null {
  if (count === 0) return null
  const tree = new BVHTree(count, 0, 2)
  for (let i = 0; i < count; i += 1) tree.insert(i, positions.subarray(i * 3, i * 3 + 3), 1)
  tree.balance()
  return tree
}

/** create_tree_from_edges. */
export function bvhFromEdges(positions: Float32Array, edgeVerts: ArrayLike<number>, edgeCount: number): BVHTree | null {
  if (edgeCount === 0) return null
  const tree = new BVHTree(edgeCount, 0, 2)
  const co = new Float32Array(6)
  for (let e = 0; e < edgeCount; e += 1) {
    const a = edgeVerts[e * 2] * 3
    const b = edgeVerts[e * 2 + 1] * 3
    co[0] = positions[a]
    co[1] = positions[a + 1]
    co[2] = positions[a + 2]
    co[3] = positions[b]
    co[4] = positions[b + 1]
    co[5] = positions[b + 2]
    tree.insert(e, co, 2)
  }
  tree.balance()
  return tree
}

/** create_tree_from_tris: `triVerts` holds three vertex indices per corner triangle. */
export function bvhFromTris(positions: Float32Array, triVerts: ArrayLike<number>, triCount: number): BVHTree | null {
  if (triCount === 0) return null
  const tree = new BVHTree(triCount, 0, 2)
  const co = new Float32Array(9)
  for (let t = 0; t < triCount; t += 1) {
    for (let k = 0; k < 3; k += 1) {
      const v = triVerts[t * 3 + k] * 3
      co[k * 3] = positions[v]
      co[k * 3 + 1] = positions[v + 1]
      co[k * 3 + 2] = positions[v + 2]
    }
    tree.insert(t, co, 3)
  }
  tree.balance()
  return tree
}

const vec = (positions: Float32Array, v: number): V3 => [positions[v * 3], positions[v * 3 + 1], positions[v * 3 + 2]]

/** mesh_edges_nearest_point. */
export function edgesNearestCallback(positions: Float32Array, edgeVerts: ArrayLike<number>): BVHNearestCallback {
  return (index, co, nearest) => {
    const q = closestToLineSegmentV3(co, vec(positions, edgeVerts[index * 2]), vec(positions, edgeVerts[index * 2 + 1]))
    const distSq = lenSq3(q, co)
    if (distSq < nearest.distSq) {
      nearest.index = index
      nearest.distSq = distSq
      nearest.co = q
    }
  }
}

/** mesh_corner_tris_nearest_point. */
export function trisNearestCallback(positions: Float32Array, triVerts: ArrayLike<number>): BVHNearestCallback {
  return (index, co, nearest) => {
    const q = closestOnTriToPointV3(
      co,
      vec(positions, triVerts[index * 3]),
      vec(positions, triVerts[index * 3 + 1]),
      vec(positions, triVerts[index * 3 + 2]),
    )
    const distSq = lenSq3(co, q)
    if (distSq < nearest.distSq) {
      nearest.index = index
      nearest.distSq = distSq
      nearest.co = q
    }
  }
}
