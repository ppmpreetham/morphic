/**
 * Exact port of Blender's Interpolate Curves node
 * (nodes/geometry/nodes/node_geo_interpolate_curves.cc), including the BLI_kdtree
 * balance / find_nearest_n traversal order (blenlib/BLI_kdtree.hh) that decides which
 * neighbors are found and in which order (ties matter for Closest Index).
 *
 * All arithmetic is float32 (Math.fround) like the C++ code.
 */
import { createEmptyGeoState, ensureAttribute } from "./geo"
import type { AttributeBuffer, AttributeKind, CurveSpline, GeoState, Vec3 } from "./types"

const f = Math.fround

// ---------------------------------------------------------------------------
// Small float32 vector helpers
// ---------------------------------------------------------------------------

function sub(a: Vec3, b: Vec3): Vec3 {
  return [f(a[0] - b[0]), f(a[1] - b[1]), f(a[2] - b[2])]
}

function dot(a: Vec3, b: Vec3) {
  return f(f(f(a[0] * b[0]) + f(a[1] * b[1])) + f(a[2] * b[2]))
}

function distanceSquared(a: Vec3, b: Vec3) {
  const d = sub(a, b)
  return dot(d, d)
}

/** math::normalize(float3): divides by the length, zero vector below the threshold. */
export function normalizeF3(v: Vec3): Vec3 {
  const lengthSquared = dot(v, v)
  if (lengthSquared > 1e-35) {
    const length = f(Math.sqrt(lengthSquared))
    return [f(v[0] / length), f(v[1] / length), f(v[2] / length)]
  }
  return [0, 0, 0]
}

/** normalize_v3 (C API): multiplies by the reciprocal; returns the length. */
function normalizeV3(v: Vec3): [Vec3, number] {
  const d = dot(v, v)
  if (d > 1e-35) {
    const length = f(Math.sqrt(d))
    const inv = f(1 / length)
    return [[f(v[0] * inv), f(v[1] * inv), f(v[2] * inv)], length]
  }
  return [[0, 0, 0], 0]
}

function crossV3(a: Vec3, b: Vec3): Vec3 {
  return [
    f(f(a[1] * b[2]) - f(a[2] * b[1])),
    f(f(a[2] * b[0]) - f(a[0] * b[2])),
    f(f(a[0] * b[1]) - f(a[1] * b[0])),
  ]
}

function axisDominantV3Single(v: Vec3) {
  const x = Math.abs(v[0])
  const y = Math.abs(v[1])
  const z = Math.abs(v[2])
  return x > y ? (x > z ? 0 : 2) : y > z ? 1 : 2
}

function orthoV3(v: Vec3): Vec3 {
  switch (axisDominantV3Single(v)) {
    case 0:
      return [f(-v[1] - v[2]), v[0], v[0]]
    case 1:
      return [v[1], f(-v[0] - v[2]), v[1]]
    default:
      return [v[2], v[2], f(-v[0] - v[1])]
  }
}

/** Column-major 3x3 (m[col][row]) like Blender's float m[3][3]. */
type Mat3 = [Vec3, Vec3, Vec3]

function axisAngleNormalizedToMat3Ex(axis: Vec3, sin: number, cos: number): Mat3 {
  const ico = f(1 - cos)
  const nsi: Vec3 = [f(axis[0] * sin), f(axis[1] * sin), f(axis[2] * sin)]
  const n00 = f(f(axis[0] * axis[0]) * ico)
  const n01 = f(f(axis[0] * axis[1]) * ico)
  const n11 = f(f(axis[1] * axis[1]) * ico)
  const n02 = f(f(axis[0] * axis[2]) * ico)
  const n12 = f(f(axis[1] * axis[2]) * ico)
  const n22 = f(f(axis[2] * axis[2]) * ico)
  return [
    [f(n00 + cos), f(n01 + nsi[2]), f(n02 - nsi[1])],
    [f(n01 - nsi[2]), f(n11 + cos), f(n12 + nsi[0])],
    [f(n02 + nsi[1]), f(n12 - nsi[0]), f(n22 + cos)],
  ]
}

const FLT_EPSILON = 1.1920928955078125e-7

/** rotation_between_vecs_to_mat3 (math_rotation_c.cc). */
function rotationBetweenVecsToMat3(v1: Vec3, v2: Vec3): Mat3 {
  const [axis, angleSin] = normalizeV3(crossV3(v1, v2))
  const angleCos = dot(v1, v2)
  if (angleSin > FLT_EPSILON) return axisAngleNormalizedToMat3Ex(axis, angleSin, angleCos)
  if (angleCos > 0) {
    return [
      [1, 0, 0],
      [0, 1, 0],
      [0, 0, 1],
    ]
  }
  const [orthoAxis] = normalizeV3(orthoV3(v1))
  return axisAngleNormalizedToMat3Ex(orthoAxis, 0, -1)
}

function mulMat3Vec(m: Mat3, v: Vec3): Vec3 {
  const out: Vec3 = [0, 0, 0]
  for (let r = 0; r < 3; r += 1) {
    out[r] = f(f(f(m[0][r] * v[0]) + f(m[1][r] * v[1])) + f(m[2][r] * v[2]))
  }
  return out
}

// ---------------------------------------------------------------------------
// BLI_kdtree (3D): balance + find_nearest_n
// ---------------------------------------------------------------------------

const UNSET = -1

interface KdNode {
  index: number
  co: Vec3
  d: number
  left: number
  right: number
}

interface KdTree {
  nodes: KdNode[]
  root: number
}

function kdBalance(nodes: KdNode[], start: number, len: number, axis: number): number {
  if (len <= 0) return UNSET
  if (len === 1) return start
  let left = 0
  let right = len - 1
  const median = Math.floor(len / 2)
  const at = (k: number) => nodes[start + k]
  const swap = (a: number, b: number) => {
    const t = nodes[start + a]
    nodes[start + a] = nodes[start + b]
    nodes[start + b] = t
  }
  while (right > left) {
    const co = at(right).co[axis]
    let i = left - 1
    let j = right
    for (;;) {
      while (at(++i).co[axis] < co) {
        /* pass */
      }
      while (at(--j).co[axis] > co && j > left) {
        /* pass */
      }
      if (i >= j) break
      swap(i, j)
    }
    swap(i, right)
    if (i >= median) right = i - 1
    if (i <= median) left = i + 1
  }
  const node = at(median)
  node.d = axis
  const next = (axis + 1) % 3
  node.left = kdBalance(nodes, start, median, next)
  node.right = kdBalance(nodes, start + median + 1, len - (median + 1), next)
  return start + median
}

function kdBuild(items: Array<{ index: number; co: Vec3 }>): KdTree {
  const nodes: KdNode[] = items.map((item) => ({ index: item.index, co: item.co, d: 0, left: UNSET, right: UNSET }))
  return { nodes, root: kdBalance(nodes, 0, nodes.length, 0) }
}

interface Nearest {
  index: number
  dist: number
}

function nearestOrderedInsert(nearest: Nearest[], capacity: number, index: number, dist: number) {
  if (nearest.length < capacity) nearest.push({ index: 0, dist: 0 })
  let i = nearest.length - 1
  for (; i > 0; i -= 1) {
    if (dist >= nearest[i - 1].dist) break
    nearest[i] = nearest[i - 1]
  }
  nearest[i] = { index, dist }
}

/** kdtree_find_nearest_n: results sorted by distance (stable on insertion order). */
function kdFindNearestN(tree: KdTree, co: Vec3, capacity: number): Nearest[] {
  const nearest: Nearest[] = []
  if (tree.root === UNSET || capacity === 0) return nearest
  const nodes = tree.nodes
  const root = nodes[tree.root]
  nearestOrderedInsert(nearest, capacity, root.index, distanceSquared(co, root.co))
  const stack: number[] = []
  if (co[root.d] < root.co[root.d]) {
    if (root.right !== UNSET) stack.push(root.right)
    if (root.left !== UNSET) stack.push(root.left)
  } else {
    if (root.left !== UNSET) stack.push(root.left)
    if (root.right !== UNSET) stack.push(root.right)
  }
  while (stack.length) {
    const node = nodes[stack.pop() as number]
    let curDist = f(node.co[node.d] - co[node.d])
    if (curDist < 0) {
      curDist = f(-curDist * curDist)
      if (nearest.length < capacity || -curDist < nearest[nearest.length - 1].dist) {
        curDist = distanceSquared(co, node.co)
        if (nearest.length < capacity || curDist < nearest[nearest.length - 1].dist) {
          nearestOrderedInsert(nearest, capacity, node.index, curDist)
        }
        if (node.left !== UNSET) stack.push(node.left)
      }
      if (node.right !== UNSET) stack.push(node.right)
    } else {
      curDist = f(curDist * curDist)
      if (nearest.length < capacity || curDist < nearest[nearest.length - 1].dist) {
        curDist = distanceSquared(co, node.co)
        if (nearest.length < capacity || curDist < nearest[nearest.length - 1].dist) {
          nearestOrderedInsert(nearest, capacity, node.index, curDist)
        }
        if (node.right !== UNSET) stack.push(node.right)
      }
      if (node.left !== UNSET) stack.push(node.left)
    }
  }
  for (const item of nearest) item.dist = f(Math.sqrt(item.dist))
  return nearest
}

// ---------------------------------------------------------------------------
// length_parameterize
// ---------------------------------------------------------------------------

function accumulateLengths(positions: Vec3[]): number[] {
  const lengths: number[] = []
  let length = 0
  for (let i = 0; i + 1 < positions.length; i += 1) {
    length = f(length + f(Math.sqrt(distanceSquared(positions[i], positions[i + 1]))))
    lengths.push(length)
  }
  return lengths
}

function sampleAtLength(lengths: number[], sampleLength: number): [number, number] {
  const total = lengths[lengths.length - 1]
  if (sampleLength >= total) return [lengths.length - 1, 1]
  let lo = 0
  let hi = lengths.length
  while (lo < hi) {
    const mid = (lo + hi) >> 1
    if (lengths[mid] <= sampleLength) lo = mid + 1
    else hi = mid
  }
  const segmentStart = lo === 0 ? 0 : lengths[lo - 1]
  const segmentLength = f(lengths[lo] - segmentStart)
  const inv = segmentLength === 0 ? 0 : f(1 / segmentLength)
  return [lo, f(f(sampleLength - segmentStart) * inv)]
}

function sampleSegments(lengths: number[], count: number): Array<[number, number]> {
  const total = lengths[lengths.length - 1]
  const divisor = f(count - 1)
  const factor = divisor === 0 ? 0 : f(total / divisor)
  const out: Array<[number, number]> = []
  for (let i = 0; i < count; i += 1) out.push(sampleAtLength(lengths, f(i * factor)))
  return out
}

// ---------------------------------------------------------------------------
// Node algorithm
// ---------------------------------------------------------------------------

export interface InterpolateCurvesInput {
  label: string
  guides: GeoState
  /** Normalized Guide Up per guide curve. */
  guidesUp: Vec3[]
  guideGroups: number[]
  /** Point cloud or mesh component supplying the child roots. */
  points: GeoState
  /** Normalized Point Up per point. */
  pointsUp: Vec3[]
  pointGroups: number[]
  maxNeighbors: number
  indexAttribute?: string
  weightAttribute?: string
}

/** Builtin curve point attributes; only radius and tilt are interpolated from guides. */
const CURVE_BUILTINS = new Set([
  "position",
  "radius",
  "tilt",
  "id",
  "handle_left",
  "handle_right",
  "handle_type_left",
  "handle_type_right",
  "nurbs_weight",
  "normal",
  "custom_normal",
])
const POINT_BUILTINS = new Set(["position", "radius", "id"])

function readVec3(attribute: AttributeBuffer, index: number): Vec3 {
  const d = attribute.data
  return [Number(d[index * 3]), Number(d[index * 3 + 1]), Number(d[index * 3 + 2])]
}

export function interpolateCurves(input: InterpolateCurvesInput): GeoState {
  const { guides, points, maxNeighbors } = input
  const guideSplines = guides.curves ?? []
  const guidePositionAttr = guides.domains.point.attributes.position
  const guidePositions: Vec3[] = []
  for (let i = 0; i < guides.domains.point.count; i += 1) guidePositions.push(readVec3(guidePositionAttr, i))
  const guidePoints = (curve: number) => guidePositions.slice(guideSplines[curve].start, guideSplines[curve].start + guideSplines[curve].count)

  // separate_guides_by_group
  const guidesByGroup = new Map<number, number[]>()
  input.guideGroups.forEach((group, curve) => {
    const list = guidesByGroup.get(group)
    if (list) list.push(curve)
    else guidesByGroup.set(group, [curve])
  })

  // compute_points_per_curve_by_group
  const pointsPerCurveByGroup = new Map<number, number>()
  for (const [group, curves] of guidesByGroup) {
    let count = guideSplines[curves[0]].count
    for (const curve of curves.slice(1)) {
      if (guideSplines[curve].count !== count) {
        count = -1
        break
      }
    }
    if (count !== -1) pointsPerCurveByGroup.set(group, count)
  }

  // build_kdtrees_for_root_positions
  const kdtrees = new Map<number, KdTree>()
  for (const [group, curves] of guidesByGroup) {
    kdtrees.set(group, kdBuild(curves.map((curve) => ({ index: curve, co: guidePositions[guideSplines[curve].start] }))))
  }

  const pointPositionAttr = points.domains.point.attributes.position
  const childCount = points.domains.point.count
  const pointPositions: Vec3[] = []
  for (let i = 0; i < childCount; i += 1) pointPositions.push(readVec3(pointPositionAttr, i).map(f) as Vec3)

  // find_neighbor_guides
  const neighborIndices: number[][] = []
  const neighborWeights: number[][] = []
  for (let child = 0; child < childCount; child += 1) {
    const indices: number[] = []
    const weights: number[] = []
    neighborIndices.push(indices)
    neighborWeights.push(weights)
    const group = input.pointGroups[child]
    const kdtree = kdtrees.get(group)
    if (!kdtree) continue
    const guidesInGroup = (guidesByGroup.get(group) ?? []).length
    const useExtraNeighbor = guidesInGroup > maxNeighbors
    const nearest = kdFindNearestN(kdtree, pointPositions[child], maxNeighbors + (useExtraNeighbor ? 1 : 0))
    if (nearest.length === 0) continue
    let totWeight = 0
    if (useExtraNeighbor) {
      let maxDistance = nearest[0].dist
      for (const item of nearest) if (maxDistance < item.dist) maxDistance = item.dist
      if (maxDistance === 0) {
        indices.push(nearest[0].index)
        weights.push(1)
        continue
      }
      for (const item of nearest) {
        const weight = f(f(maxDistance - item.dist) / Math.max(item.dist, f(0.000001)))
        if (weight > 0) {
          totWeight = f(totWeight + weight)
          indices.push(item.index)
          weights.push(weight)
        }
      }
    } else {
      for (const item of nearest) {
        const weight = f(1 / Math.max(item.dist, f(0.000001)))
        if (weight > 0) {
          totWeight = f(totWeight + weight)
          indices.push(item.index)
          weights.push(weight)
        }
      }
    }
    if (totWeight > 0) {
      const factor = f(1 / totWeight)
      for (let k = 0; k < weights.length; k += 1) weights[k] = f(weights[k] * factor)
    }
  }

  // compute_point_counts_per_child
  const pointsPerChild: number[] = []
  const useDirect: boolean[] = []
  for (let child = 0; child < childCount; child += 1) {
    const count = neighborIndices[child].length
    if (count === 0) {
      pointsPerChild.push(1)
      useDirect.push(false)
      continue
    }
    const perGroup = pointsPerCurveByGroup.get(input.pointGroups[child])
    if (perGroup !== undefined) {
      pointsPerChild.push(perGroup)
      useDirect.push(true)
      continue
    }
    let sum = 0
    for (let k = 0; k < count; k += 1) {
      sum = f(sum + f(neighborWeights[child][k] * guideSplines[neighborIndices[child][k]].count))
    }
    pointsPerChild.push(Math.max(1, Math.round(sum)))
    useDirect.push(false)
  }

  // parameterize_guide_curves
  const guideLengths = guideSplines.map((_, curve) => accumulateLengths(guidePoints(curve)))

  // Child curve layout.
  const result = createEmptyGeoState(input.label)
  result.kind = "curve"
  let start = 0
  const childSplines: CurveSpline[] = pointsPerChild.map((count) => {
    const spline: CurveSpline = { start, count, cyclic: false, type: "CATMULL_ROM" }
    start += count
    return spline
  })
  result.curves = childSplines
  result.domains.point.count = start
  const outPositions = ensureAttribute(result, "point", "position", "vec3")

  /** Per child and neighbor: guide samples (segment, factor) or null for direct interpolation. */
  const samplesFor = (child: number, guide: number): Array<[number, number]> | null => {
    if (useDirect[child]) return null
    const lengths = guideLengths[guide]
    if (lengths.length === 0) return []
    return sampleSegments(lengths, pointsPerChild[child])
  }

  // interpolate_curve_shapes
  for (let child = 0; child < childCount; child += 1) {
    const spline = childSplines[child]
    const root = pointPositions[child]
    const positions: Vec3[] = Array.from({ length: spline.count }, () => [root[0], root[1], root[2]] as Vec3)
    const childUp = input.pointsUp[child]
    neighborIndices[child].forEach((guide, k) => {
      const weight = neighborWeights[child][k]
      const neighbor = guidePoints(guide)
      const neighborRoot = neighbor[0]
      const guideUp = input.guidesUp[guide]
      const sameUp = guideUp[0] === childUp[0] && guideUp[1] === childUp[1] && guideUp[2] === childUp[2]
      const rotation = sameUp ? null : rotationBetweenVecsToMat3(guideUp, childUp)
      const rotate = (v: Vec3) => (rotation ? mulMat3Vec(rotation, v) : v)
      const addWeighted = (i: number, v: Vec3) => {
        const p = positions[i]
        positions[i] = [f(p[0] + f(weight * v[0])), f(p[1] + f(weight * v[1])), f(p[2] + f(weight * v[2]))]
      }
      const samples = samplesFor(child, guide)
      if (samples === null) {
        for (let i = 0; i < spline.count; i += 1) addWeighted(i, rotate(sub(neighbor[i], neighborRoot)))
      } else if (samples.length === 0) {
        // Single point guide: Blender adds the (rotated) absolute root position.
        const offset = rotate(neighborRoot)
        for (let i = 0; i < spline.count; i += 1) addWeighted(i, offset)
      } else {
        samples.forEach(([segment, factor], i) => {
          const a = neighbor[segment]
          const b = neighbor[segment + 1]
          const t = f(1 - factor)
          const sample: Vec3 = [
            f(f(a[0] * t) + f(b[0] * factor)),
            f(f(a[1] * t) + f(b[1] * factor)),
            f(f(a[2] * t) + f(b[2] * factor)),
          ]
          addWeighted(i, rotate(sub(sample, neighborRoot)))
        })
      }
    })
    positions.forEach((p, i) => {
      outPositions.data[(spline.start + i) * 3] = p[0]
      outPositions.data[(spline.start + i) * 3 + 1] = p[1]
      outPositions.data[(spline.start + i) * 3 + 2] = p[2]
    })
  }

  // interpolate_curve_attributes: guide curve-domain settings (stored on the splines here).
  if (guideSplines.some((s) => s.cyclic)) {
    childSplines.forEach((spline, child) => {
      spline.cyclic = neighborIndices[child].some((guide, k) => guideSplines[guide].cyclic && neighborWeights[child][k] > 0)
    })
  }
  if (guideSplines.some((s) => s.resolution !== undefined)) {
    childSplines.forEach((spline, child) => {
      let accum = 0
      let weightAccum = 0
      neighborIndices[child].forEach((guide, k) => {
        accum += (guideSplines[guide].resolution ?? 12) * neighborWeights[child][k]
        weightAccum = f(weightAccum + neighborWeights[child][k])
      })
      spline.resolution = Math.round(weightAccum === 0 ? 0 : accum * (1 / weightAccum))
    })
  }

  // Guide point attributes (non-builtin, radius, tilt) mixed with the DefaultMixer.
  for (const [name, source] of Object.entries(guides.domains.point.attributes)) {
    if (CURVE_BUILTINS.has(name) && name !== "radius" && name !== "tilt") continue
    const size = source.itemSize
    const target = ensureAttribute(result, "point", name, source.kind)
    if (source.dataType) target.dataType = source.dataType
    const value = (point: number, c: number) => Number(source.data[point * size + c])
    for (let child = 0; child < childCount; child += 1) {
      const spline = childSplines[child]
      const accum = new Float64Array(spline.count * size)
      const totals = new Float64Array(spline.count)
      neighborIndices[child].forEach((guide, k) => {
        const weight = neighborWeights[child][k]
        const g = guideSplines[guide]
        const mixIn = (i: number, read: (c: number) => number) => {
          for (let c = 0; c < size; c += 1) accum[i * size + c] = mixAdd(source.kind, accum[i * size + c], f(read(c) * weight))
          totals[i] = mixAdd(source.kind, totals[i], weight)
        }
        const samples = samplesFor(child, guide)
        if (samples === null) {
          for (let i = 0; i < spline.count; i += 1) mixIn(i, (c) => value(g.start + i, c))
        } else if (samples.length === 0) {
          for (let i = 0; i < spline.count; i += 1) mixIn(i, (c) => value(g.start, c))
        } else {
          samples.forEach(([segment, factor], i) => {
            const t = f(1 - factor)
            mixIn(i, (c) => {
              const mixed = f(f(value(g.start + segment, c) * t) + f(value(g.start + segment + 1, c) * factor))
              return source.kind === "int" ? Math.round(mixed) : mixed
            })
          })
        }
      })
      for (let i = 0; i < spline.count; i += 1) {
        for (let c = 0; c < size; c += 1) {
          const total = totals[i]
          let v = total > 0 ? accum[i * size + c] * (1 / total) : 0
          if (source.kind === "int") v = Math.round(v)
          else if (source.kind === "bool") v = v >= 0.5 ? 1 : 0
          target.data[(spline.start + i) * size + c] = v
        }
      }
    }
  }

  // Point attributes become curve attributes (stored per point of each child curve).
  const guideNames = new Set(Object.values(guides.domains).flatMap((d) => Object.keys(d.attributes)))
  for (const [name, source] of Object.entries(points.domains.point.attributes)) {
    if (POINT_BUILTINS.has(name) || guideNames.has(name)) continue
    writeCurveAttribute(result, name, source.kind, source.itemSize, (child, c) => Number(source.data[child * source.itemSize + c]), source.dataType)
  }

  // store_output_attributes
  const closest = neighborIndices.map((indices, child) => {
    if (indices.length === 0) return [0, 0]
    const weights = neighborWeights[child]
    let best = 0
    for (let k = 1; k < weights.length; k += 1) if (weights[best] < weights[k]) best = k
    return [indices[best], weights[best]]
  })
  if (input.indexAttribute) writeCurveAttribute(result, input.indexAttribute, "int", 1, (child) => closest[child][0])
  if (input.weightAttribute) writeCurveAttribute(result, input.weightAttribute, "float", 1, (child) => closest[child][1])

  if (guides.metadata.materials) result.metadata.materials = [...guides.metadata.materials]
  if (guides.metadata.materialName) result.metadata.materialName = guides.metadata.materialName
  if (guides.metadata.name !== undefined) result.metadata.name = guides.metadata.name
  return result
}

function mixAdd(kind: AttributeKind, a: number, b: number) {
  // Float attributes accumulate in float32; ints in double (DefaultMixer).
  return kind === "int" ? a + b : f(a + b)
}

/** The runtime has no curve domain store: curve attributes are replicated on each curve's points. */
function writeCurveAttribute(
  state: GeoState,
  name: string,
  kind: AttributeKind,
  size: number,
  read: (curve: number, component: number) => number,
  dataType?: string,
) {
  const target = ensureAttribute(state, "point", name, kind)
  if (dataType) target.dataType = dataType
  ;(state.curves ?? []).forEach((spline, curve) => {
    for (let i = 0; i < spline.count; i += 1) {
      for (let c = 0; c < size; c += 1) target.data[(spline.start + i) * size + c] = read(curve, c)
    }
  })
}
