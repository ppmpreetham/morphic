import { copyGrid, invertAffine, voxelSizeOf, type Affine, type VolumeGrid } from "./grid"
import { LEAF_SIZE, type LeafNode, type VdbTree } from "./tree"

/**
 * Port of openvdb::tools::VolumeAdvection<Vec3SGrid, /*Staggered*\/ false> (OpenVDB 12,
 * openvdb/tools/VolumeAdvect.h + VelocityFields.h) as used by Blender's Advect Grid node with
 * Sampler<1> (BoxSampler, trilinear) for the advected grid and the velocity grid.
 */

export type AdvectScheme = "SEMI" | "MID" | "RK3" | "RK4" | "MAC" | "BFECC"
export type AdvectLimiter = "NONE" | "CLAMP" | "REVERT"

const f = Math.fround

/** math::Transform index<->world for the maps Blender creates (scale-translate) or a general affine. */
class Xform {
  private readonly m: Affine
  private readonly inv: Affine
  private readonly diagonal: boolean
  private readonly invScale: [number, number, number]

  constructor(m: Affine) {
    this.m = m
    this.inv = invertAffine(m)
    this.diagonal = m[1] === 0 && m[2] === 0 && m[4] === 0 && m[6] === 0 && m[8] === 0 && m[9] === 0
    this.invScale = [1 / m[0], 1 / m[5], 1 / m[10]]
  }

  indexToWorld(x: number, y: number, z: number, out: number[]) {
    const m = this.m
    if (this.diagonal) {
      out[0] = x * m[0] + m[3]
      out[1] = y * m[5] + m[7]
      out[2] = z * m[10] + m[11]
      return
    }
    out[0] = m[0] * x + m[1] * y + m[2] * z + m[3]
    out[1] = m[4] * x + m[5] * y + m[6] * z + m[7]
    out[2] = m[8] * x + m[9] * y + m[10] * z + m[11]
  }

  /** ScaleTranslateMap::applyInverseMap: (in - t) * (1 / s). */
  worldToIndex(x: number, y: number, z: number, out: number[]) {
    if (this.diagonal) {
      const m = this.m
      out[0] = (x - m[3]) * this.invScale[0]
      out[1] = (y - m[7]) * this.invScale[1]
      out[2] = (z - m[11]) * this.invScale[2]
      return
    }
    const m = this.inv
    out[0] = m[0] * x + m[1] * y + m[2] * z + m[3]
    out[1] = m[4] * x + m[5] * y + m[6] * z + m[7]
    out[2] = m[8] * x + m[9] * y + m[10] * z + m[11]
  }
}

/** BoxSampler::getValues: the 8 corner values (all channels) at ijk..ijk+1, data[(i*2+j)*2+k]. */
function getValues(tree: VdbTree, x: number, y: number, z: number, data: number[][]) {
  for (let i = 0; i < 2; i += 1) for (let j = 0; j < 2; j += 1) for (let k = 0; k < 2; k += 1) {
    tree.getVector(x + i, y + j, z + k, data[(i * 2 + j) * 2 + k])
  }
}

function makeData(): number[][] {
  return Array.from({ length: 8 }, () => [] as number[])
}

/** BoxSampler::trilinearInterpolation; `isInt` mirrors ValueT(temp) truncation for Int32 grids. */
function trilinear(data: number[][], u: number, v: number, w: number, channels: number, isInt: boolean, out: number[]) {
  const lerp = isInt
    ? (a: number, b: number, t: number) => (a + Math.trunc((b - a) * t)) | 0
    : (a: number, b: number, t: number) => f(a + f(f(b - a) * t))
  for (let c = 0; c < channels; c += 1) {
    const d = (n: number) => data[n][c]
    out[c] = lerp(
      lerp(lerp(d(0), d(1), w), lerp(d(2), d(3), w), v),
      lerp(lerp(d(4), d(5), w), lerp(d(6), d(7), w), v),
      u,
    )
  }
  out.length = channels
}

/** BoxSampler::sample(tree, indexCoord). */
function boxSampleInto(tree: VdbTree, x: number, y: number, z: number, data: number[][], isInt: boolean, out: number[]) {
  const ix = Math.floor(x)
  const iy = Math.floor(y)
  const iz = Math.floor(z)
  getValues(tree, ix, iy, iz, data)
  trilinear(data, x - ix, y - iy, z - iz, tree.channels, isInt, out)
}

/** Tuple operator< (lexicographic), which also drives math::Min/Max/Clamp for vectors. */
function less(a: ArrayLike<number>, b: ArrayLike<number>, n: number) {
  for (let i = 0; i < n - 1; i += 1) if (a[i] !== b[i]) return a[i] < b[i]
  return a[n - 1] < b[n - 1]
}

/** VelocityIntegrator<Vec3SGrid, false, 1>: float math on Vec3s, BoxSampler on the velocity grid. */
class VelocityIntegrator {
  private readonly tree: VdbTree
  private readonly xform: Xform
  private readonly data = makeData()
  private readonly idx = [0, 0, 0]
  private readonly tmp = [0, 0, 0]

  constructor(velocity: VolumeGrid) {
    this.tree = velocity.tree
    this.xform = new Xform(velocity.transform)
  }

  private sample(p: number[], out: number[]) {
    this.xform.worldToIndex(p[0], p[1], p[2], this.idx)
    boxSampleInto(this.tree, this.idx[0], this.idx[1], this.idx[2], this.data, false, out)
  }

  /** rungeKutta<order>(dt, world): world += displacement (P in float, world in double). */
  rungeKutta(order: number, dt: number, world: number[]) {
    const P = [f(world[0]), f(world[1]), f(world[2])]
    const V0: number[] = []
    const V1: number[] = []
    const V2: number[] = []
    const V3: number[] = []
    const q = this.tmp
    const h = f(0.5 * dt)
    const sixth = f(1 / 6)
    const D = [0, 0, 0]
    if (order === 1) {
      this.sample(P, V0)
      for (let a = 0; a < 3; a += 1) D[a] = f(dt * V0[a])
    } else if (order === 2) {
      this.sample(P, V0)
      for (let a = 0; a < 3; a += 1) q[a] = f(P[a] + f(h * V0[a]))
      this.sample(q, V1)
      for (let a = 0; a < 3; a += 1) D[a] = f(dt * V1[a])
    } else if (order === 3) {
      this.sample(P, V0)
      for (let a = 0; a < 3; a += 1) q[a] = f(P[a] + f(h * V0[a]))
      this.sample(q, V1)
      for (let a = 0; a < 3; a += 1) q[a] = f(P[a] + f(dt * f(f(2 * V1[a]) - V0[a])))
      this.sample(q, V2)
      for (let a = 0; a < 3; a += 1) D[a] = f(f(dt * f(f(V0[a] + f(4 * V1[a])) + V2[a])) * sixth)
    } else {
      this.sample(P, V0)
      for (let a = 0; a < 3; a += 1) q[a] = f(P[a] + f(h * V0[a]))
      this.sample(q, V1)
      for (let a = 0; a < 3; a += 1) q[a] = f(P[a] + f(h * V1[a]))
      this.sample(q, V2)
      for (let a = 0; a < 3; a += 1) q[a] = f(P[a] + f(dt * V2[a]))
      this.sample(q, V3)
      for (let a = 0; a < 3; a += 1) D[a] = f(f(dt * f(f(V0[a] + f(2 * f(V1[a] + V2[a]))) + V3[a])) * sixth)
    }
    world[0] += D[0]
    world[1] += D[1]
    world[2] += D[2]
  }
}

/** Vec3s::length(): float squared length, sqrt in double, cast to float. */
function vecLength(v: ArrayLike<number>, o: number) {
  return f(Math.sqrt(f(f(f(v[o] * v[o]) + f(v[o + 1] * v[o + 1])) + f(v[o + 2] * v[o + 2]))))
}

/** extrema(velGrid.cbeginValueAll()).max() including the background length. */
function maxVelocity(tree: VdbTree): number {
  let max = vecLength(tree.background, 0)
  const visit = (values: ArrayLike<number>, o: number) => {
    const l = vecLength(values, o)
    if (l > max) max = l
  }
  for (const entry of tree.root.values()) {
    if (!entry.child) {
      visit(entry.value, 0)
      continue
    }
    const n5 = entry.child
    for (let i = 0; i < n5.size; i += 1) {
      const n4 = n5.children[i]
      if (!n4) {
        visit(n5.values, i * 3)
        continue
      }
      for (let j = 0; j < n4.size; j += 1) {
        const leaf = n4.children[j]
        if (!leaf) {
          visit(n4.values, j * 3)
          continue
        }
        for (let k = 0; k < LEAF_SIZE; k += 1) visit(leaf.values, k * 3)
      }
    }
  }
  return max
}

/** dilateActiveValues(tree, n, NN_FACE, EXPAND_TILES). */
function dilateFaces(tree: VdbTree, iterations: number) {
  if (iterations <= 0) return
  tree.voxelizeActiveTiles()
  for (let it = 0; it < iterations; it += 1) {
    const coords: number[] = []
    for (const leaf of tree.leaves()) {
      for (let i = 0; i < LEAF_SIZE; i += 1) {
        if (!leaf.mask[i]) continue
        coords.push(leaf.origin[0] + (i >> 6), leaf.origin[1] + ((i >> 3) & 7), leaf.origin[2] + (i & 7))
      }
    }
    for (let n = 0; n < coords.length; n += 3) {
      const x = coords[n], y = coords[n + 1], z = coords[n + 2]
      tree.setActiveState(x + 1, y, z)
      tree.setActiveState(x - 1, y, z)
      tree.setActiveState(x, y + 1, z)
      tree.setActiveState(x, y - 1, z)
      tree.setActiveState(x, y, z + 1)
      tree.setActiveState(x, y, z - 1)
    }
  }
}

interface AdvectOptions {
  timeStep: number
  scheme: AdvectScheme
  limiter: AdvectLimiter
}

const RK_ORDER: Record<AdvectScheme, number> = { SEMI: 1, MID: 2, RK3: 3, RK4: 4, MAC: 1, BFECC: 1 }

/** VolumeAdvection::advect<GridT, Sampler<1>>(inGrid, timeStep) with one sub-step. */
export function advectGrid(inGrid: VolumeGrid, velocity: VolumeGrid, options: AdvectOptions): VolumeGrid {
  const { scheme, limiter } = options
  const channels = inGrid.tree.channels
  const isInt = inGrid.type === "INT"
  const spatialOrder = scheme === "MAC" || scheme === "BFECC" ? 2 : 1
  const order = RK_ORDER[scheme]
  const velInt = new VelocityIntegrator(velocity)
  const xform = new Xform(inGrid.transform)

  const timeStep = f(options.timeStep)
  const dt = timeStep // mSubSteps = 1
  const maxDistance = Math.ceil((maxVelocity(velocity.tree) * Math.abs(dt)) / voxelSizeOf(inGrid.transform)[0])

  const out = copyGrid(inGrid)
  const outTree = out.tree
  dilateFaces(outTree, maxDistance)

  const leaves: LeafNode[] = outTree.leaves()
  // LeafManager buffers: buffer 0 is the leaf's own buffer; buffer 1 an aux copy (spatial order 2).
  const buffers: Float32Array[][] = leaves.map((leaf) => (spatialOrder === 2 ? [leaf.values, new Float32Array(leaf.values)] : [leaf.values]))
  const rdt = f(-dt) // method of characteristics backtracks

  const wPos = [0, 0, 0]
  const iPos = [0, 0, 0]
  const data = makeData()
  const value: number[] = []

  const rk = (stepDt: number, n: number, source: VdbTree) => {
    leaves.forEach((leaf, li) => {
      const phi = buffers[li][n]
      for (let i = 0; i < LEAF_SIZE; i += 1) {
        if (!leaf.mask[i]) continue
        xform.indexToWorld(leaf.origin[0] + (i >> 6), leaf.origin[1] + ((i >> 3) & 7), leaf.origin[2] + (i & 7), wPos)
        velInt.rungeKutta(order, stepDt, wPos)
        xform.worldToIndex(wPos[0], wPos[1], wPos[2], iPos)
        boxSampleInto(source, iPos[0], iPos[1], iPos[2], data, isInt, value)
        for (let c = 0; c < channels; c += 1) phi[i * channels + c] = value[c]
      }
    })
  }

  const inTree = inGrid.tree
  const inValue: number[] = []
  const combine = (fn: (out0: number, in0: number, out1: number) => number) => {
    leaves.forEach((leaf, li) => {
      const [out0, out1] = buffers[li]
      for (let i = 0; i < LEAF_SIZE; i += 1) {
        if (!leaf.mask[i]) continue
        inTree.getVector(leaf.origin[0] + (i >> 6), leaf.origin[1] + ((i >> 3) & 7), leaf.origin[2] + (i & 7), inValue)
        for (let c = 0; c < channels; c += 1) out0[i * channels + c] = fn(out0[i * channels + c], inValue[c], out1[i * channels + c])
      }
    })
  }

  if (scheme === "MAC") {
    rk(rdt, 0, inTree) // out[0] = forward
    rk(-rdt, 1, outTree) // out[1] = backward
    // out[0] += 0.5 * (in[0] - out[1])
    combine(isInt ? (o0, i0, o1) => (o0 + Math.trunc(0.5 * (i0 - o1))) | 0 : (o0, i0, o1) => f(o0 + f(0.5 * f(i0 - o1))))
  } else if (scheme === "BFECC") {
    rk(rdt, 0, inTree) // out[0] = forward
    rk(-rdt, 1, outTree) // out[1] = backward
    // out[0] = 0.5 * (3 * in[0] - out[1])
    combine(isInt ? (_o0, i0, o1) => Math.trunc(0.5 * (3 * i0 - o1)) | 0 : (_o0, i0, o1) => f(0.5 * f(f(3 * i0) - o1)))
    rk(rdt, 1, outTree) // out[1] = forward
    // manager.swapLeafBuffer(1): out[0] = out[1]
    leaves.forEach((leaf, li) => leaf.values.set(buffers[li][1]))
  } else {
    rk(rdt, 0, inTree)
  }

  // Limiter (+ deactivate voxels equal to the background).
  const doLimiter = spatialOrder > 1 && limiter !== "NONE"
  const doClamp = limiter === "CLAMP"
  const bg = inTree.background
  const tol = channels === 1 && !isInt ? f(1e-5) : 0
  const vMin: number[] = []
  const vMax: number[] = []
  leaves.forEach((leaf) => {
    const phi = leaf.values
    for (let i = 0; i < LEAF_SIZE; i += 1) {
      if (!leaf.mask[i]) continue
      for (let c = 0; c < channels; c += 1) value[c] = phi[i * channels + c]
      if (doLimiter) {
        xform.indexToWorld(leaf.origin[0] + (i >> 6), leaf.origin[1] + ((i >> 3) & 7), leaf.origin[2] + (i & 7), wPos)
        velInt.rungeKutta(1, rdt, wPos) // explicit Euler
        xform.worldToIndex(wPos[0], wPos[1], wPos[2], iPos)
        const ix = Math.floor(iPos[0])
        const iy = Math.floor(iPos[1])
        const iz = Math.floor(iPos[2])
        getValues(inTree, ix, iy, iz, data)
        // BoxSampler::extrema: std::min / std::max with Tuple operator<.
        for (let c = 0; c < channels; c += 1) vMin[c] = vMax[c] = data[0][c]
        for (const n of [1, 2, 3, 4, 5, 6, 7]) {
          const d = data[n]
          if (less(d, vMin, channels)) for (let c = 0; c < channels; c += 1) vMin[c] = d[c]
          if (less(vMax, d, channels)) for (let c = 0; c < channels; c += 1) vMax[c] = d[c]
        }
        if (doClamp) {
          // math::Clamp: x > min ? (x < max ? x : max) : min
          const src = less(vMin, value, channels) ? (less(value, vMax, channels) ? null : vMax) : vMin
          if (src) for (let c = 0; c < channels; c += 1) value[c] = src[c]
        } else if (less(value, vMin, channels) || less(vMax, value, channels)) {
          trilinear(data, iPos[0] - ix, iPos[1] - iy, iPos[2] - iz, channels, isInt, value)
        }
        for (let c = 0; c < channels; c += 1) phi[i * channels + c] = value[c]
      }
      let approx = true
      for (let c = 0; c < channels; c += 1) if (Math.abs(f(value[c] - bg[c])) > tol) approx = false
      if (approx) {
        for (let c = 0; c < channels; c += 1) phi[i * channels + c] = bg[c]
        leaf.mask[i] = 0
      }
    }
  })
  outTree.pruneInactive()
  return out
}
