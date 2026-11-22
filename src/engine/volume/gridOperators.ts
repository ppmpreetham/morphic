import { emptyFieldContext, readBoolField, readFloatField, readInput, readLinkedValue, readVec3Field, type NodeContext } from "../context"
import { boolField } from "../fields"
import type { BlenderNode, Vec3 } from "../types"
import { isMatrixValue, type RuntimeValue } from "../values"
import { affineDeterminant, affineFromColumnMajor, copyGrid, createVolumeGrid, determinantValid, invertAffine, type VolumeGrid } from "./grid"
import { LEAF_SIZE, VdbTree, type Coord } from "./tree"

/**
 * Generic grid nodes: Grid Mean / Median (tools::Filter), Laplacian / Gradient / Curl /
 * Divergence (tools::GridOperators, second-order central differences), Clip, Prune,
 * Voxelize, Dilate & Erode, Set Grid Background, Set Grid Transform.
 */

const f = Math.fround

function scalar(ctx: NodeContext, node: BlenderNode, socket: string) {
  return readFloatField(ctx, node, socket).evaluate(0, emptyFieldContext()) as number
}

function menu(node: BlenderNode, key: string, fallback: string) {
  return String((node as Record<string, unknown>)[key] ?? fallback).toUpperCase()
}

/** Writes per active leaf voxel results computed from the current tree (buffer swap semantics). */
function filterActiveVoxels(tree: VdbTree, fn: (x: number, y: number, z: number, out: number[]) => void) {
  const c = tree.channels
  const leaves = tree.leaves()
  const out: number[] = []
  const buffers = leaves.map((leaf) => {
    const buffer = new Float32Array(leaf.values)
    for (let i = 0; i < LEAF_SIZE; i += 1) {
      if (!leaf.mask[i]) continue
      const [x, y, z] = leaf.globalCoord(i)
      fn(x, y, z, out)
      for (let k = 0; k < c; k += 1) buffer[i * c + k] = out[k]
    }
    return buffer
  })
  leaves.forEach((leaf, n) => leaf.values.set(buffers[n]))
}

function convertValue(type: VolumeGrid["type"], v: number) {
  return type === "INT" ? Math.trunc(v) : f(v)
}

function gridMean(grid: VolumeGrid, width: number, iterations: number): VolumeGrid {
  const result = copyGrid(grid)
  if (width <= 0 || iterations <= 0) return result
  const tree = result.tree
  const w = Math.max(1, width)
  const frac = f(1 / (2 * w + 1))
  const c = tree.channels
  const tmp: number[] = []
  for (let it = 0; it < iterations; it += 1) {
    for (const axis of [0, 2, 1]) {
      filterActiveVoxels(tree, (x, y, z, out) => {
        const sum = new Array<number>(c).fill(0)
        const p: Coord = [x, y, z]
        for (let k = -w; k <= w; k += 1) {
          const q: Coord = [p[0], p[1], p[2]]
          q[axis] += k
          tree.getVector(q[0], q[1], q[2], tmp)
          for (let ch = 0; ch < c; ch += 1) sum[ch] = grid.type === "INT" ? sum[ch] + tmp[ch] : f(sum[ch] + tmp[ch])
        }
        for (let ch = 0; ch < c; ch += 1) out[ch] = convertValue(grid.type, sum[ch] * frac)
      })
    }
  }
  return result
}

function gridMedian(grid: VolumeGrid, width: number, iterations: number): VolumeGrid {
  const result = copyGrid(grid)
  if (width <= 0 || iterations <= 0) return result
  const tree = result.tree
  const w = Math.max(1, width)
  const c = tree.channels
  const tmp: number[] = []
  for (let it = 0; it < iterations; it += 1) {
    filterActiveVoxels(tree, (x, y, z, out) => {
      const values: number[][] = []
      for (let i = -w; i <= w; i += 1) for (let j = -w; j <= w; j += 1) for (let k = -w; k <= w; k += 1) values.push(tree.getVector(x + i, y + j, z + k, tmp).slice())
      // Vec3 values compare lexicographically (std::nth_element with operator<).
      values.sort((a, b) => {
        for (let ch = 0; ch < c; ch += 1) if (a[ch] !== b[ch]) return a[ch] - b[ch]
        return 0
      })
      const m = values[(values.length - 1) >> 1]
      for (let ch = 0; ch < c; ch += 1) out[ch] = m[ch]
    })
  }
  return result
}

/** Index-space -> world-space derivative factors (inverse Jacobian transpose). */
function derivativeMap(grid: VolumeGrid) {
  const inv = invertAffine(grid.transform)
  // d/dworld_j = sum_i d/dindex_i * (inverse)[i][j]
  return (g: number[]): Vec3 => [
    g[0] * inv[0] + g[1] * inv[4] + g[2] * inv[8],
    g[0] * inv[1] + g[1] * inv[5] + g[2] * inv[9],
    g[0] * inv[2] + g[1] * inv[6] + g[2] * inv[10],
  ]
}

function operatorGrid(grid: VolumeGrid, channels: number, type: VolumeGrid["type"], fn: (x: number, y: number, z: number) => number[]): VolumeGrid {
  const source = grid.tree.clone()
  source.voxelizeActiveTiles()
  const background = fn.length >= 0 ? new Array<number>(channels).fill(0) : []
  const tree = new VdbTree(background, channels)
  for (const leaf of source.leaves()) {
    for (let i = 0; i < LEAF_SIZE; i += 1) {
      if (!leaf.mask[i]) continue
      const [x, y, z] = leaf.globalCoord(i)
      tree.setVectorOn(x, y, z, fn(x, y, z).map(f))
    }
  }
  tree.prune(0)
  return createVolumeGrid({ type, gridClass: "UNKNOWN", tree, transform: grid.transform.slice() })
}

function gradientOf(grid: VolumeGrid): VolumeGrid {
  const map = derivativeMap(grid)
  const t = grid.tree
  return operatorGrid(grid, 3, "VECTOR", (x, y, z) => map([
    f(f(t.getValue(x + 1, y, z) - t.getValue(x - 1, y, z)) * 0.5),
    f(f(t.getValue(x, y + 1, z) - t.getValue(x, y - 1, z)) * 0.5),
    f(f(t.getValue(x, y, z + 1) - t.getValue(x, y, z - 1)) * 0.5),
  ]))
}

function laplacianOf(grid: VolumeGrid): VolumeGrid {
  const inv = invertAffine(grid.transform)
  const s = [inv[0] ** 2 + inv[4] ** 2 + inv[8] ** 2, inv[1] ** 2 + inv[5] ** 2 + inv[9] ** 2, inv[2] ** 2 + inv[6] ** 2 + inv[10] ** 2]
  const t = grid.tree
  return operatorGrid(grid, 1, "FLOAT", (x, y, z) => {
    const c = t.getValue(x, y, z)
    const d2 = (a: number, b: number) => f(f(a + b) - f(2 * c))
    return [d2(t.getValue(x + 1, y, z), t.getValue(x - 1, y, z)) * s[0] + d2(t.getValue(x, y + 1, z), t.getValue(x, y - 1, z)) * s[1] + d2(t.getValue(x, y, z + 1), t.getValue(x, y, z - 1)) * s[2]]
  })
}

function jacobian(grid: VolumeGrid, x: number, y: number, z: number) {
  const map = derivativeMap(grid)
  const t = grid.tree
  const a: number[] = []
  const b: number[] = []
  const rows: Vec3[] = []
  // rows[c] = world gradient of component c
  const dIndex: number[][] = [[], [], []]
  for (let axis = 0; axis < 3; axis += 1) {
    const o = [0, 0, 0]
    o[axis] = 1
    t.getVector(x + o[0], y + o[1], z + o[2], a)
    t.getVector(x - o[0], y - o[1], z - o[2], b)
    for (let c = 0; c < 3; c += 1) dIndex[c][axis] = f(f(a[c] - b[c]) * 0.5)
  }
  for (let c = 0; c < 3; c += 1) rows.push(map(dIndex[c]))
  return rows
}

function curlOf(grid: VolumeGrid): VolumeGrid {
  return operatorGrid(grid, 3, "VECTOR", (x, y, z) => {
    const J = jacobian(grid, x, y, z)
    return [J[2][1] - J[1][2], J[0][2] - J[2][0], J[1][0] - J[0][1]]
  })
}

function divergenceOf(grid: VolumeGrid): VolumeGrid {
  return operatorGrid(grid, 1, "FLOAT", (x, y, z) => {
    const J = jacobian(grid, x, y, z)
    return [J[0][0] + J[1][1] + J[2][2]]
  })
}

function clipGrid(grid: VolumeGrid, min: Coord, max: Coord): VolumeGrid {
  const result = copyGrid(grid)
  const bbox = result.tree.evalActiveVoxelBoundingBox()
  if (!bbox) return result
  const lo = [Math.max(bbox.min[0], min[0]), Math.max(bbox.min[1], min[1]), Math.max(bbox.min[2], min[2])]
  const hi = [Math.min(bbox.max[0], max[0]), Math.min(bbox.max[1], max[1]), Math.min(bbox.max[2], max[2])]
  const tree = result.tree
  tree.voxelizeActiveTiles()
  const bg = tree.background
  for (const leaf of tree.leaves()) {
    for (let i = 0; i < LEAF_SIZE; i += 1) {
      const [x, y, z] = leaf.globalCoord(i)
      if (x >= lo[0] && x <= hi[0] && y >= lo[1] && y <= hi[1] && z >= lo[2] && z <= hi[2]) continue
      for (let c = 0; c < tree.channels; c += 1) leaf.values[i * tree.channels + c] = bg[c]
      leaf.mask[i] = 0
    }
  }
  tree.pruneInactive()
  return result
}

const FACE: Coord[] = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]

function neighbourOffsets(connectivity: string): Coord[] {
  const out: Coord[] = []
  for (let i = -1; i <= 1; i += 1) for (let j = -1; j <= 1; j += 1) for (let k = -1; k <= 1; k += 1) {
    const n = Math.abs(i) + Math.abs(j) + Math.abs(k)
    if (n === 0) continue
    if (connectivity === "FACE" && n > 1) continue
    if (connectivity === "FACE_EDGE" && n > 2) continue
    out.push([i, j, k])
  }
  return connectivity === "FACE" ? FACE : out
}

function dilateErode(grid: VolumeGrid, steps: number, connectivity: string, policy: string): VolumeGrid {
  const result = copyGrid(grid)
  const tree = result.tree
  if (policy !== "IGNORE") tree.voxelizeActiveTiles()
  const offsets = neighbourOffsets(connectivity)
  for (let s = 0; s < Math.abs(steps); s += 1) {
    const active: Coord[] = []
    for (const leaf of tree.leaves()) for (let i = 0; i < LEAF_SIZE; i += 1) if (leaf.mask[i]) active.push(leaf.globalCoord(i))
    if (steps > 0) {
      for (const [x, y, z] of active) for (const o of offsets) {
        if (!tree.isValueOn(x + o[0], y + o[1], z + o[2])) tree.setActiveState(x + o[0], y + o[1], z + o[2], true)
      }
    } else {
      const off = active.filter(([x, y, z]) => offsets.some((o) => !tree.isValueOn(x + o[0], y + o[1], z + o[2])))
      for (const [x, y, z] of off) tree.setActiveState(x, y, z, false)
    }
  }
  if (policy === "PRESERVE") tree.prune(0)
  return result
}

function setBackground(grid: VolumeGrid, value: number[], updateInactive: boolean): VolumeGrid {
  const result = copyGrid(grid)
  const tree = result.tree
  const c = tree.channels
  const old = tree.background.slice()
  const replace = (values: Float32Array | number[], index: number) => {
    let eq = true
    let neg = true
    for (let k = 0; k < c; k += 1) {
      if (values[index + k] !== old[k]) eq = false
      if (values[index + k] !== -old[k]) neg = false
    }
    if (updateInactive || eq) for (let k = 0; k < c; k += 1) values[index + k] = value[k]
    else if (neg) for (let k = 0; k < c; k += 1) values[index + k] = -value[k]
  }
  for (const entry of tree.root.values()) {
    if (!entry.child) {
      if (!entry.active) replace(entry.value, 0)
      continue
    }
    const n5 = entry.child
    for (let i = 0; i < n5.size; i += 1) {
      const n4 = n5.children[i]
      if (!n4) {
        if (!n5.active[i]) replace(n5.values, i * c)
        continue
      }
      for (let j = 0; j < n4.size; j += 1) {
        const leaf = n4.children[j]
        if (!leaf) {
          if (!n4.active[j]) replace(n4.values, j * c)
          continue
        }
        for (let k = 0; k < LEAF_SIZE; k += 1) if (!leaf.mask[k]) replace(leaf.values, k * c)
      }
    }
  }
  tree.background = value.slice(0, c)
  return result
}

export function gridOperator(ctx: NodeContext, node: BlenderNode, socketId: string, grid: VolumeGrid): RuntimeValue {
  switch (node.type) {
    case "GRID_MEAN":
      return gridMean(grid, Math.trunc(scalar(ctx, node, "Width")), Math.trunc(scalar(ctx, node, "Iterations")))
    case "GRID_MEDIAN":
      return gridMedian(grid, Math.trunc(scalar(ctx, node, "Width")), Math.trunc(scalar(ctx, node, "Iterations")))
    case "GRID_LAPLACIAN":
      return grid.type === "FLOAT" ? laplacianOf(grid) : grid
    case "GRID_GRADIENT":
      return grid.type === "FLOAT" ? gradientOf(grid) : grid
    case "GRID_CURL":
      return grid.type === "VECTOR" ? curlOf(grid) : grid
    case "GRID_DIVERGENCE":
      return grid.type === "VECTOR" ? divergenceOf(grid) : grid
    case "GRID_CLIP": {
      const v = (s: string) => Math.trunc(scalar(ctx, node, s))
      return clipGrid(grid, [v("Min X"), v("Min Y"), v("Min Z")], [v("Max X"), v("Max Y"), v("Max Z")])
    }
    case "GRID_PRUNE": {
      const result = copyGrid(grid)
      const mode = menu(node, "mode", "THRESHOLD")
      if (mode === "INACTIVE") result.tree.pruneInactive()
      else if (mode === "SDF") result.tree.pruneLevelSet()
      else {
        const threshold = grid.type === "VECTOR" ? (readVec3Field(ctx, node, "Threshold").evaluate(0, emptyFieldContext()) as Vec3)[0] : grid.type === "BOOLEAN" || grid.type === "MASK" ? 0 : scalar(ctx, node, "Threshold")
        result.tree.prune(grid.type === "INT" ? Math.trunc(threshold) : f(threshold))
      }
      return result
    }
    case "GRID_VOXYLIZE": {
      const result = copyGrid(grid)
      result.tree.voxelizeActiveTiles()
      return result
    }
    case "GeometryNodeGridDilateAndErode": {
      const steps = Math.trunc(scalar(ctx, node, "Steps"))
      if (steps === 0) return grid
      return dilateErode(grid, steps, menu(node, "connectivity", "FACE"), menu(node, "tiles", "PRESERVE"))
    }
    case "GeometryNodeSetGridBackground": {
      const value = grid.type === "VECTOR" ? (readVec3Field(ctx, node, "Background").evaluate(0, emptyFieldContext()) as Vec3).map(f) : [convertValue(grid.type, scalar(ctx, node, "Background"))]
      return setBackground(grid, value, readBoolField(ctx, node, "Update Inactive").evaluate(0, emptyFieldContext()) as boolean)
    }
    case "GeometryNodeSetGridTransform": {
      const linked = readLinkedValue(ctx, readInput(node, "Transform"))
      const elements = linked && isMatrixValue(linked) ? linked.elements : [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
      const matrix = affineFromColumnMajor(elements.map(f))
      const valid = determinantValid(affineDeterminant(matrix))
      if (socketId === "Is Valid") return boolField(valid)
      return valid ? copyGrid(grid, { tree: grid.tree, transform: matrix }) : grid
    }
    default:
      // Unknown operator: the grid passes through (Grid Advect lives in volume/advect.ts).
      return grid
  }
}
