import { affinesEqual, applyAffine, boxSample, copyGrid, invertAffine, multiplyAffine, preScale, voxelSizeOf, type VolumeGrid } from "./grid"
import { LEAF_SIZE, VdbTree, type Coord } from "./tree"

/**
 * Ports of OpenVDB level-set tools used by Blender's SDF grid nodes:
 * CSG (tools/Merge.h CsgUnionOrIntersectionOp / CsgDifferenceOp, evaluated voxel-wise,
 * which is equivalent for level sets sharing a background), LevelSetFilter and
 * LevelSetTracker (HJWENO5 + TVD_RK1 renormalization, 3 iterations, NN_FACE dilation,
 * trimming), and BoxSampler resampling.
 */

const f = Math.fround

// ---------------------------------------------------------------------------
// CSG
// ---------------------------------------------------------------------------

type CsgMode = "union" | "intersection" | "difference"

function csg(a: VolumeGrid, bIn: VolumeGrid, mode: CsgMode): VolumeGrid {
  const b = affinesEqual(a.transform, bIn.transform) ? bIn : resampleToMatch(bIn, a.transform)
  const result = copyGrid(a)
  const tree = result.tree
  const other = b.tree
  // Make sure every leaf of B exists in A.
  for (const leaf of other.leaves()) tree.touchLeaf(leaf.origin[0], leaf.origin[1], leaf.origin[2])
  const merge = (aValue: number, bValue: number) => {
    if (mode === "union") return bValue < aValue
    if (mode === "intersection") return bValue > aValue
    return aValue < -bValue
  }
  for (const leaf of tree.leaves()) {
    const bLeaf = other.probeLeaf(leaf.origin[0], leaf.origin[1], leaf.origin[2])
    for (let i = 0; i < LEAF_SIZE; i += 1) {
      let bValue: number
      let bActive: boolean
      if (bLeaf) {
        bValue = bLeaf.values[i]
        bActive = bLeaf.mask[i] === 1
      } else {
        const c = leaf.globalCoord(i)
        bValue = other.getValue(c[0], c[1], c[2])
        bActive = other.isValueOn(c[0], c[1], c[2])
      }
      if (merge(leaf.values[i], bValue)) {
        leaf.values[i] = mode === "difference" ? -bValue : bValue
        leaf.mask[i] = bActive ? 1 : 0
      }
    }
  }
  // Tile regions of A (no leaves in either tree).
  const background = tree.background[0]
  const tileRule = (aValue: number, bValue: number) => {
    if (mode === "union") return bValue < 0 && !(aValue < 0) ? -background : aValue
    if (mode === "intersection") return bValue > 0 && !(aValue > 0) ? background : aValue
    return aValue < 0 && bValue < 0 ? background : aValue
  }
  for (const n4 of tree.node4s()) {
    for (let i = 0; i < n4.size; i += 1) {
      if (n4.children[i]) continue
      const c = n4.offsetToGlobal(i)
      n4.values[i] = tileRule(n4.values[i], other.getValue(c[0], c[1], c[2]))
    }
  }
  for (const n5 of tree.node5s()) {
    for (let i = 0; i < n5.size; i += 1) {
      if (n5.children[i]) continue
      const c = n5.offsetToGlobal(i)
      n5.values[i] = tileRule(n5.values[i], other.getValue(c[0], c[1], c[2]))
    }
  }
  if (mode !== "difference") {
    // Root tiles / Node5 children only present in B.
    for (const entry of other.rootEntries()) {
      const key = entry.origin
      if (tree.getValueDepth(key[0], key[1], key[2]) >= 0) continue
      if (mode === "union" && !entry.child && entry.value[0] < 0) tree.addTile(3, key[0], key[1], key[2], -background, entry.active)
    }
  }
  tree.pruneLevelSet()
  return result
}

export const csgUnion = (a: VolumeGrid, b: VolumeGrid) => csg(a, b, "union")
export const csgIntersection = (a: VolumeGrid, b: VolumeGrid) => csg(a, b, "intersection")
export const csgDifference = (a: VolumeGrid, b: VolumeGrid) => csg(a, b, "difference")

// ---------------------------------------------------------------------------
// Resampling
// ---------------------------------------------------------------------------

/**
 * tools::resampleToMatch with a BoxSampler: samples the source at every voxel of the
 * target transform covering the source's active region (level sets are re-pruned).
 */
export function resampleToMatch(source: VolumeGrid, transform: number[]): VolumeGrid {
  const tree = new VdbTree(source.tree.background, source.tree.channels)
  const bbox = source.tree.evalActiveVoxelBoundingBox()
  if (bbox) {
    const toSource = multiplyAffine(invertAffine(source.transform), transform)
    const toTarget = multiplyAffine(invertAffine(transform), source.transform)
    const lo = [Infinity, Infinity, Infinity]
    const hi = [-Infinity, -Infinity, -Infinity]
    for (let i = 0; i < 8; i += 1) {
      const p = applyAffine(toTarget, i & 1 ? bbox.max[0] + 1 : bbox.min[0] - 1, i & 2 ? bbox.max[1] + 1 : bbox.min[1] - 1, i & 4 ? bbox.max[2] + 1 : bbox.min[2] - 1)
      for (let a = 0; a < 3; a += 1) {
        lo[a] = Math.min(lo[a], Math.floor(p[a]))
        hi[a] = Math.max(hi[a], Math.ceil(p[a]))
      }
    }
    const bg = source.tree.background[0]
    for (let x = lo[0]; x <= hi[0]; x += 1) {
      for (let y = lo[1]; y <= hi[1]; y += 1) {
        for (let z = lo[2]; z <= hi[2]; z += 1) {
          const p = applyAffine(toSource, x, y, z)
          const v = f(boxSample(source.tree, p[0], p[1], p[2]))
          if (Math.abs(v - bg) > 0) tree.setValueOn(x, y, z, v)
        }
      }
    }
    if (source.gridClass === "LEVEL_SET") {
      tree.signedFloodFillWithValues(Math.abs(bg), -Math.abs(bg))
      tree.pruneLevelSet()
    }
  }
  return copyGrid(source, { tree, transform: transform.slice() })
}

/** GridTransformer-style uniform rescale used by Volume to Mesh (Amount / Size modes). */
export function resampleGrid(grid: VolumeGrid, factor: number): VolumeGrid {
  return resampleToMatch(grid, preScale(grid.transform, 1 / factor))
}

// ---------------------------------------------------------------------------
// Level set tracker
// ---------------------------------------------------------------------------

function dilateFaces(tree: VdbTree) {
  const coords: Coord[] = []
  for (const leaf of tree.leaves()) {
    for (let i = 0; i < LEAF_SIZE; i += 1) if (leaf.mask[i]) coords.push(leaf.globalCoord(i))
  }
  for (const [x, y, z] of coords) {
    tree.setActiveState(x + 1, y, z)
    tree.setActiveState(x - 1, y, z)
    tree.setActiveState(x, y + 1, z)
    tree.setActiveState(x, y - 1, z)
    tree.setActiveState(x, y, z + 1)
    tree.setActiveState(x, y, z - 1)
  }
}

function weno5(v1: number, v2: number, v3: number, v4: number, v5: number) {
  const C = 13.0 / 12.0
  const eps = 1.0e-6 * f(0.01)
  const A1 = 0.1 / (C * (v1 - 2 * v2 + v3) ** 2 + 0.25 * (v1 - 4 * v2 + 3.0 * v3) ** 2 + eps) ** 2
  const A2 = 0.6 / (C * (v2 - 2 * v3 + v4) ** 2 + 0.25 * (v2 - v4) ** 2 + eps) ** 2
  const A3 = 0.3 / (C * (v3 - 2 * v4 + v5) ** 2 + 0.25 * (3.0 * v3 - 4 * v4 + v5) ** 2 + eps) ** 2
  return f(f(A1 * (2.0 * v1 - 7.0 * v2 + 11.0 * v3) + A2 * (5.0 * v3 - v2 + 2.0 * v4) + A3 * (2.0 * v3 + 5.0 * v4 - v5)) / (6.0 * (A1 + A2 + A3)))
}

function fdWeno(xp3: number, xp2: number, xp1: number, xp0: number, xm1: number, xm2: number) {
  return weno5(f(xp3 - xp2), f(xp2 - xp1), f(xp1 - xp0), f(xp0 - xm1), f(xm1 - xm2))
}

function godunov(isOutside: boolean, down: number[], up: number[]) {
  let sum = 0
  for (let a = 0; a < 3; a += 1) {
    const term = isOutside
      ? Math.max(f(Math.max(down[a], 0) ** 2), f(Math.min(up[a], 0) ** 2))
      : Math.max(f(Math.min(down[a], 0) ** 2), f(Math.max(up[a], 0) ** 2))
    sum = a === 0 ? term : f(sum + term)
  }
  return sum
}

const AXES: Coord[] = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]

function normSqGradHJWeno(tree: VdbTree, x: number, y: number, z: number, phi0: number) {
  const up: number[] = []
  const down: number[] = []
  for (const [dx, dy, dz] of AXES) {
    const v = (k: number) => tree.getValue(x + dx * k, y + dy * k, z + dz * k)
    up.push(fdWeno(v(3), v(2), v(1), v(0), v(-1), v(-2)))
    down.push(-fdWeno(v(-3), v(-2), v(-1), v(0), v(1), v(2)))
  }
  return godunov(phi0 > 0, down, up)
}

function normalize(tree: VdbTree, dx: number) {
  const dt = f(dx * f(0.3))
  const invDx = f(1 / dx)
  for (let iteration = 0; iteration < 3; iteration += 1) {
    const leaves = tree.leaves()
    const results = leaves.map((leaf) => {
      const out = new Float32Array(leaf.values)
      for (let i = 0; i < LEAF_SIZE; i += 1) {
        if (!leaf.mask[i]) continue
        const [x, y, z] = leaf.globalCoord(i)
        const phi0 = leaf.values[i]
        const normSq = normSqGradHJWeno(tree, x, y, z, phi0)
        let v = f(phi0 / f(f(Math.sqrt(f(f(phi0 * phi0) + normSq))) + f(1e-8)))
        v = f(phi0 - f(f(dt * v) * f(f(f(Math.sqrt(normSq)) * invDx) - 1)))
        out[i] = v
      }
      return out
    })
    leaves.forEach((leaf, n) => leaf.values.set(results[n]))
  }
}

/** LevelSetTracker::track(): dilate one voxel, renormalize, trim and prune. */
export function track(tree: VdbTree, dx: number) {
  dilateFaces(tree)
  normalize(tree, dx)
  const gamma = tree.background[0]
  for (const leaf of tree.leaves()) {
    for (let i = 0; i < LEAF_SIZE; i += 1) {
      if (!leaf.mask[i]) continue
      const v = leaf.values[i]
      if (v <= -gamma) {
        leaf.values[i] = -gamma
        leaf.mask[i] = 0
      } else if (v >= gamma) {
        leaf.values[i] = gamma
        leaf.mask[i] = 0
      }
    }
  }
  tree.pruneLevelSet()
}

// ---------------------------------------------------------------------------
// Filters
// ---------------------------------------------------------------------------

function voxelSize(grid: VolumeGrid) {
  return f(voxelSizeOf(grid.transform)[0])
}

/** LevelSetFilter::offset(-distance), as the SDF Grid Offset node calls it. */
export function levelSetOffset(grid: VolumeGrid, distance: number): VolumeGrid {
  const result = copyGrid(grid)
  if (result.gridClass !== "LEVEL_SET") return result
  const tree = result.tree
  const dx = voxelSize(grid)
  const value = f(-distance)
  const CFL = f(0.5 * dx)
  const offset = Math.abs(value)
  let dist = 0
  while (f(offset - dist) > f(f(0.001) * CFL)) {
    const delta = Math.min(f(offset - dist), CFL)
    dist = f(dist + delta)
    const step = value < 0 || Object.is(value, -0) ? -delta : delta
    for (const leaf of tree.leaves()) {
      for (let i = 0; i < LEAF_SIZE; i += 1) if (leaf.mask[i]) leaf.values[i] = f(leaf.values[i] + step)
    }
    track(tree, dx)
  }
  return result
}

type FilterKind = "fillet" | "mean" | "median" | "laplacian" | "meanCurvature"

function applyStencil(tree: VdbTree, fn: (x: number, y: number, z: number, value: number) => number | null) {
  const leaves = tree.leaves()
  const buffers = leaves.map((leaf) => {
    const out = new Float32Array(leaf.values)
    for (let i = 0; i < LEAF_SIZE; i += 1) {
      if (!leaf.mask[i]) continue
      const [x, y, z] = leaf.globalCoord(i)
      const v = fn(x, y, z, leaf.values[i])
      if (v !== null) out[i] = v
    }
    return out
  })
  leaves.forEach((leaf, n) => leaf.values.set(buffers[n]))
}

function curvatureTerms(tree: VdbTree, x: number, y: number, z: number, center: number) {
  const g = (dx: number, dy: number, dz: number) => tree.getValue(x + dx, y + dy, z + dz)
  const v = [center, g(-1, 0, 0), g(1, 0, 0), g(0, -1, 0), g(0, 1, 0), g(0, 0, -1), g(0, 0, 1),
    g(-1, -1, 0), g(1, -1, 0), g(-1, 1, 0), g(1, 1, 0), g(-1, 0, -1), g(1, 0, -1), g(-1, 0, 1), g(1, 0, 1),
    g(0, -1, -1), g(0, 1, -1), g(0, -1, 1), g(0, 1, 1)]
  const Dx = 0.5 * f(v[2] - v[1])
  const Dy = 0.5 * f(v[4] - v[3])
  const Dz = 0.5 * f(v[6] - v[5])
  const Dx2 = Dx * Dx
  const Dy2 = Dy * Dy
  const Dz2 = Dz * Dz
  const normGrad2 = Dx2 + Dy2 + Dz2
  if (normGrad2 <= 1e-15) return null
  const Dxx = f(f(v[2] - f(2 * v[0])) + v[1])
  const Dyy = f(f(v[4] - f(2 * v[0])) + v[3])
  const Dzz = f(f(v[6] - f(2 * v[0])) + v[5])
  const Dxy = 0.25 * f(f(f(v[10] - v[8]) + v[7]) - v[9])
  const Dxz = 0.25 * f(f(f(v[14] - v[12]) + v[11]) - v[13])
  const Dyz = 0.25 * f(f(f(v[18] - v[16]) + v[15]) - v[17])
  const alphaM = Dx2 * (Dyy + Dzz) + Dy2 * (Dxx + Dzz) + Dz2 * (Dxx + Dyy) - 2 * (Dx * (Dy * Dxy + Dz * Dxz) + Dy * Dz * Dyz)
  const alphaG = Dx2 * (Dyy * Dzz - Dyz * Dyz) + Dy2 * (Dxx * Dzz - Dxz * Dxz) + Dz2 * (Dxx * Dyy - Dxy * Dxy) +
    2 * (Dy * Dz * (Dxy * Dxz - Dyz * Dxx) + Dx * Dz * (Dxy * Dyz - Dxz * Dyy) + Dx * Dy * (Dxz * Dyz - Dxy * Dzz))
  return { alphaM, alphaG, normGrad: Math.sqrt(normGrad2) }
}

/** LevelSetFilter mean / median / laplacian / meanCurvature / fillet, one call per iteration. */
export function levelSetFilter(grid: VolumeGrid, kind: FilterKind, iterations: number, width: number): VolumeGrid {
  const result = copyGrid(grid)
  if (iterations <= 0 || ((kind === "mean" || kind === "median") && width <= 0)) return result
  if (result.gridClass !== "LEVEL_SET") return result
  const tree = result.tree
  const dx = voxelSize(grid)
  const w = Math.max(1, width)
  const inv2Dx = f(0.5 / dx)
  const invDx2 = f(4.0 * inv2Dx * inv2Dx)
  for (let it = 0; it < iterations; it += 1) {
    if (kind === "mean") {
      const frac = f(1 / f(2 * w + 1))
      for (const axis of [0, 2, 1]) {
        const o = AXES[axis]
        applyStencil(tree, (x, y, z) => {
          let sum = 0
          for (let k = -w; k <= w; k += 1) sum = f(sum + tree.getValue(x + o[0] * k, y + o[1] * k, z + o[2] * k))
          return f(sum * frac)
        })
      }
    } else if (kind === "median") {
      applyStencil(tree, (x, y, z) => {
        const values: number[] = []
        for (let i = -w; i <= w; i += 1) for (let j = -w; j <= w; j += 1) for (let k = -w; k <= w; k += 1) values.push(tree.getValue(x + i, y + j, z + k))
        values.sort((a, b) => a - b)
        return values[(values.length - 1) >> 1]
      })
    } else if (kind === "laplacian") {
      const dt = f(f(dx * dx) / 6)
      applyStencil(tree, (x, y, z, c) => {
        const g = (a: number, b: number, d: number) => tree.getValue(x + a, y + b, z + d)
        const sum = f(f(f(f(f(f(g(-1, 0, 0) + g(1, 0, 0)) + g(0, -1, 0)) + g(0, 1, 0)) + g(0, 0, -1)) + g(0, 0, 1)) - f(6 * c))
        return f(c + f(dt * f(invDx2 * sum)))
      })
    } else if (kind === "meanCurvature") {
      const dt = f(f(dx * dx) / 3)
      applyStencil(tree, (x, y, z, c) => {
        const terms = curvatureTerms(tree, x, y, z, c)
        const k = terms ? f(terms.alphaM * invDx2 / (2 * terms.normGrad ** 2)) : 0
        return f(c + f(dt * k))
      })
    } else {
      const dt = f(f(dx * dx) / 3)
      applyStencil(tree, (x, y, z, c) => {
        const terms = curvatureTerms(tree, x, y, z, c)
        if (!terms) return null
        const mean = terms.alphaM * inv2Dx / terms.normGrad ** 3
        const tmp = Math.sqrt(mean * mean - terms.alphaG * invDx2 / terms.normGrad ** 4)
        const kappa = f(mean - tmp)
        if (!(kappa < 0)) return null
        return f(c + f(dt * kappa))
      })
    }
    track(tree, dx)
  }
  return result
}

