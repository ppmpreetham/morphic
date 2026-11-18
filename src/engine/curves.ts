/**
 * Curves core, ported from Blender 5.1:
 *   blenkernel/intern/curve_{poly,bezier,catmull_rom,nurbs}.cc, curves_geometry.cc,
 *   curve_to_mesh_convert.cc, geometry/intern/{resample,trim,fillet,subdivide}_curves.cc,
 *   mesh_to_curve_convert.cc and the curve primitive / fill nodes.
 *
 * Data model: GeoState kind "curve" with `curves` (start/count/cyclic + optional type,
 * resolution, normalMode, nurbsOrder, knotsMode) and point attributes position, radius,
 * tilt, handle_left/right (vec3), handle_type_left/right (int: 0 free, 1 auto, 2 vector,
 * 3 align), nurbs_weight. Absent attributes take Blender's defaults (radius 0.01, tilt 0,
 * resolution 12, type POLY, handle types FREE).
 */
import { ShapeUtils, Vector2 } from "three"
import { attributeItemSize, createEmptyGeoState } from "./geo"
import { buildMesh, componentShell, geometryComponents } from "./mesh"
import type {
  AttributeBuffer,
  AttributeKind,
  CurveSpline,
  CurveType,
  GeoState,
  NumericArray,
  Vec3,
} from "./types"

// ---------------------------------------------------------------------------
// Vector math
// ---------------------------------------------------------------------------

export const v3 = {
  add: (a: Vec3, b: Vec3): Vec3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]],
  sub: (a: Vec3, b: Vec3): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]],
  scale: (a: Vec3, s: number): Vec3 => [a[0] * s, a[1] * s, a[2] * s],
  dot: (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2],
  cross: (a: Vec3, b: Vec3): Vec3 => [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ],
  len: (a: Vec3) => Math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]),
  dist: (a: Vec3, b: Vec3) => Math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2),
  normalize: (a: Vec3): Vec3 => {
    const l = Math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])
    return l > 1e-35 ? [a[0] / l, a[1] / l, a[2] / l] : [0, 0, 0]
  },
  mix: (a: Vec3, b: Vec3, t: number): Vec3 => [
    a[0] + (b[0] - a[0]) * t,
    a[1] + (b[1] - a[1]) * t,
    a[2] + (b[2] - a[2]) * t,
  ],
  isZero: (a: Vec3) => a[0] === 0 && a[1] === 0 && a[2] === 0,
  neg: (a: Vec3): Vec3 => [-a[0], -a[1], -a[2]],
}
const { add, sub, scale, dot, cross, len, dist, normalize, mix } = v3

/** Blender's math::rotate_direction_around_axis (axis must be unit length). */
export function rotateAroundAxis(direction: Vec3, axis: Vec3, angle: number): Vec3 {
  const axisScaled = scale(axis, dot(direction, axis))
  const diff = sub(direction, axisScaled)
  const c = cross(axis, diff)
  return add(add(axisScaled, scale(diff, Math.cos(angle))), scale(c, Math.sin(angle)))
}

function angleNormalized(a: Vec3, b: Vec3) {
  if (dot(a, b) >= 0) {
    return 2 * Math.asin(Math.min(1, dist(a, b) / 2))
  }
  return Math.PI - 2 * Math.asin(Math.min(1, dist(scale(b, -1), a) / 2))
}

export function angleBetween(a: Vec3, b: Vec3) {
  return angleNormalized(normalize(a), normalize(b))
}

function projectPlane(v: Vec3, n: Vec3): Vec3 {
  const nn = dot(n, n)
  if (nn === 0) return v
  return sub(v, scale(n, dot(v, n) / nn))
}

/** BLI angle_signed_on_axis_v3v3_v3. */
function angleSignedOnAxis(v1: Vec3, v2: Vec3, axis: Vec3) {
  const p1 = projectPlane(v1, axis)
  const p2 = projectPlane(v2, axis)
  let angle = angleBetween(p1, p2)
  if (dot(cross(p2, p1), axis) < 0) {
    angle = Math.PI * 2 - angle
  }
  return angle
}

/** Blender mat3_normalized_to_eul (XYZ) from matrix columns. */
export function matrixColumnsToEuler(x: Vec3, y: Vec3, z: Vec3): Vec3 {
  const cy = Math.hypot(x[0], x[1])
  if (cy > 16 * 1.1920929e-7) {
    const e1: Vec3 = [Math.atan2(y[2], z[2]), Math.atan2(-x[2], cy), Math.atan2(x[1], x[0])]
    const e2: Vec3 = [Math.atan2(-y[2], -z[2]), Math.atan2(-x[2], -cy), Math.atan2(-x[1], -x[0])]
    const s1 = Math.abs(e1[0]) + Math.abs(e1[1]) + Math.abs(e1[2])
    const s2 = Math.abs(e2[0]) + Math.abs(e2[1]) + Math.abs(e2[2])
    return s1 > s2 ? e2 : e1
  }
  return [Math.atan2(-z[1], y[1]), Math.atan2(-x[2], cy), 0]
}

// ---------------------------------------------------------------------------
// Curve access
// ---------------------------------------------------------------------------

/**
 * Positions the stored bezier handles were computed for. Blender only recalculates
 * auto/vector handles when positions change (e.g. Set Position); operations such as
 * Trim keep the inserted handles even for AUTO types. Curves whose positions still
 * match this snapshot use their stored handles verbatim.
 */
export const HANDLE_BASIS = ".handle_basis_position"

/** Records that the current handles are authoritative for the current positions. */
export function markHandlesBaked(state: GeoState) {
  const position = state.domains.point.attributes.position
  if (!position) return
  state.domains.point.attributes[HANDLE_BASIS] = { name: HANDLE_BASIS, kind: "vec3", itemSize: 3, data: position.data.slice() }
}

export const HANDLE_FREE = 0
export const HANDLE_AUTO = 1
export const HANDLE_VECTOR = 2
export const HANDLE_ALIGN = 3

/** Curve-level built-in names (never propagated as generic point data). */
export const CURVE_BUILTIN_POINT_ATTRIBUTES = new Set([
  "position",
  "radius",
  "tilt",
  "handle_left",
  "handle_right",
  "handle_type_left",
  "handle_type_right",
  "nurbs_weight",
  "custom_normal",
  // legacy runtime bookkeeping
  "cyclic",
  "resolution",
  "__handle_type",
  "__normal_mode",
  "__nurbs_order",
  "__nurbs_weight",
  HANDLE_BASIS,
])

export function curveType(spline: CurveSpline): CurveType {
  return spline.type ?? "POLY"
}

export function curveResolution(spline: CurveSpline) {
  return spline.resolution ?? 12
}

export function hasCurveType(state: GeoState, type: CurveType) {
  return (state.curves ?? []).some((spline) => curveType(spline) === type)
}

function readVec3(attribute: AttributeBuffer | undefined, index: number, fallback: Vec3 = [0, 0, 0]): Vec3 {
  if (!attribute) return fallback
  const o = index * attribute.itemSize
  return [attribute.data[o], attribute.data[o + 1] ?? 0, attribute.data[o + 2] ?? 0]
}

/** One curve extracted into plain arrays. */
export interface SplineData {
  index: number
  type: CurveType
  cyclic: boolean
  resolution: number
  normalMode: number
  order: number
  knotsMode: number
  positions: Vec3[]
  handlesLeft: Vec3[]
  handlesRight: Vec3[]
  typesLeft: number[]
  typesRight: number[]
  weights: number[] | null
  tilt: number[] | null
  customNormals: Vec3[] | null
}

export function splineData(state: GeoState, splineIndex: number): SplineData {
  const spline = (state.curves ?? [])[splineIndex]
  const attributes = state.domains.point.attributes
  const range = Array.from({ length: spline.count }, (_, i) => spline.start + i)
  const type = curveType(spline)
  const positions = range.map((i) => readVec3(attributes.position, i))
  const isBezier = type === "BEZIER"
  const typeL = attributes.handle_type_left
  const typeR = attributes.handle_type_right
  const data: SplineData = {
    index: splineIndex,
    type,
    cyclic: spline.cyclic,
    resolution: curveResolution(spline),
    normalMode: spline.normalMode ?? 0,
    order: spline.nurbsOrder ?? 4,
    knotsMode: spline.knotsMode ?? 0,
    positions,
    handlesLeft: isBezier ? range.map((i) => readVec3(attributes.handle_left, i)) : [],
    handlesRight: isBezier ? range.map((i) => readVec3(attributes.handle_right, i)) : [],
    typesLeft: isBezier ? range.map((i) => (typeL ? Number(typeL.data[i]) : 0)) : [],
    typesRight: isBezier ? range.map((i) => (typeR ? Number(typeR.data[i]) : 0)) : [],
    weights:
      type === "NURBS" && attributes.nurbs_weight
        ? range.map((i) => Number(attributes.nurbs_weight.data[i]))
        : null,
    tilt: attributes.tilt ? range.map((i) => Number(attributes.tilt.data[i])) : null,
    customNormals: attributes.custom_normal ? range.map((i) => readVec3(attributes.custom_normal, i)) : null,
  }
  if (isBezier) {
    const basis = attributes[HANDLE_BASIS]
    let baked = Boolean(basis)
    if (basis) {
      for (let i = 0; i < spline.count * 3 && baked; i += 1) {
        if (basis.data[spline.start * 3 + i] !== attributes.position.data[spline.start * 3 + i]) baked = false
      }
    }
    if (!baked) {
      calculateAutoHandles(data.cyclic, data.typesLeft, data.typesRight, positions, data.handlesLeft, data.handlesRight)
    }
  }
  return data
}

// ---------------------------------------------------------------------------
// Bezier
// ---------------------------------------------------------------------------

export function segmentIsVector(left: number, right: number) {
  return left === HANDLE_VECTOR && right === HANDLE_VECTOR
}

export function calculateVectorHandle(point: Vec3, next: Vec3): Vec3 {
  return mix(point, next, 1 / 3)
}

function calculateAlignedHandle(position: Vec3, other: Vec3, aligned: Vec3): Vec3 {
  const length = dist(aligned, position)
  const dir = normalize(sub(other, position))
  return sub(position, scale(dir, length))
}

function calculatePointHandles(
  typeLeft: number,
  typeRight: number,
  position: Vec3,
  prev: Vec3,
  next: Vec3,
  out: { left: Vec3; right: Vec3 },
) {
  if (typeLeft === HANDLE_AUTO || typeRight === HANDLE_AUTO) {
    const prevDiff = sub(position, prev)
    const nextDiff = sub(next, position)
    let prevLen = len(prevDiff)
    let nextLen = len(nextDiff)
    if (prevLen === 0) prevLen = 1
    if (nextLen === 0) nextLen = 1
    const dir = add(scale(nextDiff, 1 / nextLen), scale(prevDiff, 1 / prevLen))
    const length = len(dir) * 2.5614
    if (length !== 0) {
      if (typeLeft === HANDLE_AUTO) {
        const clamped = Math.min(prevLen, nextLen * 5)
        out.left = add(position, scale(dir, -(clamped / length)))
      }
      if (typeRight === HANDLE_AUTO) {
        const clamped = Math.min(nextLen, prevLen * 5)
        out.right = add(position, scale(dir, clamped / length))
      }
    }
  }
  if (typeLeft === HANDLE_VECTOR) out.left = calculateVectorHandle(position, prev)
  if (typeRight === HANDLE_VECTOR) out.right = calculateVectorHandle(position, next)
  if (typeLeft === HANDLE_ALIGN && typeRight !== HANDLE_ALIGN) {
    out.left = calculateAlignedHandle(position, out.right, out.left)
  } else if (typeLeft !== HANDLE_ALIGN && typeRight === HANDLE_ALIGN) {
    out.right = calculateAlignedHandle(position, out.left, out.right)
  }
}

export function calculateAutoHandles(
  cyclic: boolean,
  typesLeft: number[],
  typesRight: number[],
  positions: Vec3[],
  left: Vec3[],
  right: Vec3[],
) {
  const n = positions.length
  if (n <= 1) return
  const run = (i: number, prev: Vec3, next: Vec3) => {
    const out = { left: left[i], right: right[i] }
    calculatePointHandles(typesLeft[i], typesRight[i], positions[i], prev, next, out)
    left[i] = out.left
    right[i] = out.right
  }
  run(0, cyclic ? positions[n - 1] : sub(scale(positions[0], 2), positions[1]), positions[1])
  for (let i = 1; i < n - 1; i += 1) run(i, positions[i - 1], positions[i + 1])
  run(n - 1, positions[n - 2], cyclic ? positions[0] : sub(scale(positions[n - 1], 2), positions[n - 2]))
}

export interface BezierInsertion {
  handlePrev: Vec3
  leftHandle: Vec3
  position: Vec3
  rightHandle: Vec3
  handleNext: Vec3
}

export function bezierInsert(pointPrev: Vec3, handlePrev: Vec3, handleNext: Vec3, pointNext: Vec3, t: number): BezierInsertion {
  const center = mix(handlePrev, handleNext, t)
  const hp = mix(pointPrev, handlePrev, t)
  const hn = mix(handleNext, pointNext, t)
  const lh = mix(hp, center, t)
  const rh = mix(center, hn, t)
  return { handlePrev: hp, handleNext: hn, leftHandle: lh, rightHandle: rh, position: mix(lh, rh, t) }
}

function bezierOffsets(data: SplineData): number[] {
  const size = data.positions.length
  const offsets = new Array<number>(size + 1).fill(0)
  if (size === 1) {
    offsets[1] = 1
    return offsets
  }
  const perSegment = Math.max(1, data.resolution)
  let offset = 0
  for (let i = 0; i < size - 1; i += 1) {
    offsets[i] = offset
    offset += segmentIsVector(data.typesRight[i], data.typesLeft[i + 1]) ? 1 : perSegment
  }
  offsets[size - 1] = offset
  if (data.cyclic) {
    offset += segmentIsVector(data.typesRight[size - 1], data.typesLeft[0]) ? 1 : perSegment
  } else {
    offset += 1
  }
  offsets[size] = offset
  return offsets
}

function evaluateBezierSegment(p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3, count: number, out: Vec3[]) {
  const inv = 1 / count
  const inv2 = inv * inv
  const inv3 = inv2 * inv
  const rt1 = scale(scale(sub(p1, p0), 3), inv)
  const rt2 = scale(scale(add(sub(p0, scale(p1, 2)), p2), 3), inv2)
  const rt3 = scale(add(sub(p3, p0), scale(sub(p1, p2), 3)), inv3)
  let q0 = p0
  let q1 = add(add(rt1, rt2), rt3)
  let q2 = add(scale(rt2, 2), scale(rt3, 6))
  const q3 = scale(rt3, 6)
  for (let i = 0; i < count; i += 1) {
    out.push(q0)
    q0 = add(q0, q1)
    q1 = add(q1, q2)
    q2 = add(q2, q3)
  }
}

// ---------------------------------------------------------------------------
// Catmull-Rom
// ---------------------------------------------------------------------------

function catmullBasis(t: number): [number, number, number, number] {
  const s = 1 - t
  return [-t * s * s, 2 + t * t * (3 * t - 5), 2 + s * s * (3 * s - 5), -s * t * t]
}

function catmullInterpolate(a: number[], b: number[], c: number[], d: number[], t: number): number[] {
  const w = catmullBasis(t)
  return a.map((_, k) => 0.5 * (w[0] * a[k] + w[1] * b[k] + w[2] * c[k] + w[3] * d[k]))
}

function segmentsNum(points: number, cyclic: boolean) {
  return cyclic && points > 1 ? points : points - 1
}

function catmullEvaluatedNum(points: number, cyclic: boolean, resolution: number) {
  const eval_ = Math.max(1, resolution) * segmentsNum(points, cyclic)
  return cyclic ? Math.max(eval_, 1) : eval_ + 1
}

/** Catmull-Rom interpolation of generic per-point vectors; `rangeOf(i)` gives [start, size]. */
function catmullRomToEvaluated(
  src: number[][],
  cyclic: boolean,
  rangeOf: (segment: number) => [number, number],
  dst: number[][],
) {
  const n = src.length
  const evalSegment = (a: number[], b: number[], c: number[], d: number[], range: [number, number]) => {
    const [start, size] = range
    const step = 1 / size
    dst[start] = b.slice()
    for (let i = 1; i < size; i += 1) dst[start + i] = catmullInterpolate(a, b, c, d, i * step)
  }
  if (n === 1) {
    dst[0] = src[0].slice()
    return
  }
  const first = rangeOf(0)
  if (n === 2) {
    evalSegment(src[0], src[0], src[1], src[1], first)
    if (cyclic) evalSegment(src[1], src[1], src[0], src[0], rangeOf(1))
    else dst[dst.length - 1] = src[1].slice()
    return
  }
  const secondToLast = rangeOf(n - 2)
  const last = rangeOf(n - 1)
  if (cyclic) {
    evalSegment(src[n - 1], src[0], src[1], src[2], first)
    evalSegment(src[n - 3], src[n - 2], src[n - 1], src[0], secondToLast)
    evalSegment(src[n - 2], src[n - 1], src[0], src[1], last)
  } else {
    evalSegment(src[0], src[0], src[1], src[2], first)
    evalSegment(src[n - 3], src[n - 2], src[n - 1], src[n - 1], secondToLast)
    dst[dst.length - 1] = src[n - 1].slice()
  }
  for (let i = 1; i < n - 2; i += 1) evalSegment(src[i - 1], src[i], src[i + 1], src[i + 2], rangeOf(i))
}

// ---------------------------------------------------------------------------
// NURBS
// ---------------------------------------------------------------------------

function nurbsValid(points: number, order: number, cyclic: boolean, mode: number, resolution: number) {
  if (points < order || order < 2 || resolution < 1) return false
  if (mode === 2 || mode === 3) {
    if (mode === 2 && points <= order) return false
    return !cyclic || points % (order - 1) === 0
  }
  return true
}

function knotsNum(points: number, order: number, cyclic: boolean) {
  return points + order + (cyclic ? order - 1 : 0)
}

function nurbsNonzeroSpans(points: number, mode: number, order: number, cyclic: boolean) {
  const isBezier = mode === 2 || mode === 3
  const isEndPoint = mode === 1 || mode === 3
  const repeatInner = isBezier ? order - 1 : 1
  const before = order + (isBezier && !isEndPoint && order > 2 ? 1 : 0)
  const after = order - 1 + (cyclic && mode === 1 ? order - 2 : 0)
  const geometryKnots = knotsNum(points, order, cyclic) - before - after
  return Math.floor((geometryKnots + repeatInner - 1) / repeatInner)
}

function nurbsKnots(points: number, mode: number, order: number, cyclic: boolean) {
  const knots = new Array<number>(knotsNum(points, order, cyclic)).fill(0)
  const isBezier = mode === 2 || mode === 3
  const isEndPoint = mode === 1 || mode === 3
  const repeatInner = isBezier ? order - 1 : 1
  const head = isEndPoint ? order - (cyclic ? 1 : 0) : isBezier ? Math.min(2, repeatInner) : 1
  const tail = cyclic ? 2 * order - 1 : isEndPoint ? order : 0
  let r = head
  let current = 0
  const offset = isEndPoint && cyclic ? 1 : 0
  if (offset) {
    knots[0] = current
    current += 1
  }
  for (let i = offset; i < knots.length - tail; i += 1) {
    knots[i] = current
    r -= 1
    if (r === 0) {
      current += 1
      r = repeatInner
    }
  }
  const tailIndex = knots.length - tail
  for (let i = 0; i < tail; i += 1) knots[tailIndex + i] = current + (knots[i] - knots[0])
  return knots
}

function nurbsBasisForPoint(knots: number[], degree: number, parameter: number, span: number) {
  const order = degree + 1
  const weights = new Array<number>(order).fill(0)
  const left = new Array<number>(order).fill(0)
  const right = new Array<number>(order).fill(0)
  weights[0] = 1
  for (let j = 1; j <= degree; j += 1) {
    left[j] = parameter - knots[span + 1 - j]
    right[j] = knots[span + j] - parameter
    let saved = 0
    for (let r = 0; r < j; r += 1) {
      const temp = weights[r] / (right[r + 1] + left[j - r])
      weights[r] = saved + right[r + 1] * temp
      saved = left[j - r] * temp
    }
    weights[j] = saved
  }
  return { start: span - degree, weights }
}

interface NurbsBasis {
  starts: number[]
  weights: number[][]
}

function nurbsBasisCache(data: SplineData, evaluatedNum: number): NurbsBasis | null {
  const points = data.positions.length
  const { order, cyclic, resolution, knotsMode } = data
  if (!nurbsValid(points, order, cyclic, knotsMode, resolution)) return null
  const degree = order - 1
  const wrapped = points + (cyclic ? order - 1 : 0)
  const knots = nurbsKnots(points, knotsMode, order, cyclic)
  const spans: number[] = []
  for (let span = degree; span < wrapped; span += 1) {
    if (knots[span + 1] - knots[span] > 0) spans.push(span)
  }
  const starts: number[] = []
  const weights: number[][] = []
  for (const span of spans) {
    const step = (knots[span + 1] - knots[span]) / resolution
    for (let s = 0; s < resolution; s += 1) {
      const b = nurbsBasisForPoint(knots, degree, knots[span] + s * step, span)
      starts.push(b.start)
      weights.push(b.weights)
    }
  }
  if (!cyclic) {
    const b = nurbsBasisForPoint(knots, degree, knots[wrapped], spans[spans.length - 1])
    starts.push(b.start)
    weights.push(b.weights)
  }
  void evaluatedNum
  return { starts, weights }
}

function nurbsEvaluatedNum(data: SplineData) {
  const points = data.positions.length
  if (!nurbsValid(points, data.order, data.cyclic, data.knotsMode, data.resolution)) return points
  return data.resolution * nurbsNonzeroSpans(points, data.knotsMode, data.order, data.cyclic) + (data.cyclic ? 0 : 1)
}

// ---------------------------------------------------------------------------
// Evaluation (per spline)
// ---------------------------------------------------------------------------

export interface EvaluatedSpline {
  data: SplineData
  positions: Vec3[]
  bezierOffsets: number[] | null
  nurbs: NurbsBasis | null
  tangents?: Vec3[]
  normals?: Vec3[]
  lengths?: number[]
}

export function evaluateSpline(data: SplineData): EvaluatedSpline {
  const n = data.positions.length
  const result: EvaluatedSpline = { data, positions: [], bezierOffsets: null, nurbs: null }
  if (n === 0) return result
  switch (data.type) {
    case "POLY":
      result.positions = data.positions.map((p) => p.slice() as Vec3)
      break
    case "BEZIER": {
      const offsets = bezierOffsets(data)
      result.bezierOffsets = offsets
      const out: Vec3[] = []
      if (offsets[n] === 1) {
        out.push(data.positions[0])
      } else {
        for (let i = 0; i < n - 1; i += 1) {
          const size = offsets[i + 1] - offsets[i]
          if (size === 1 && i > 0) out.push(data.positions[i])
          else evaluateBezierSegment(data.positions[i], data.handlesRight[i], data.handlesLeft[i + 1], data.positions[i + 1], size, out)
        }
        const lastSize = offsets[n] - offsets[n - 1]
        if (lastSize === 1) out.push(data.positions[n - 1])
        else evaluateBezierSegment(data.positions[n - 1], data.handlesRight[n - 1], data.handlesLeft[0], data.positions[0], lastSize, out)
      }
      result.positions = out
      break
    }
    case "CATMULL_ROM": {
      const count = catmullEvaluatedNum(n, data.cyclic, data.resolution)
      const dst: number[][] = new Array(count)
      const res = Math.max(1, data.resolution)
      catmullRomToEvaluated(data.positions as number[][], data.cyclic, (i) => [i * res, res], dst)
      result.positions = dst.map((p) => [p[0], p[1], p[2]] as Vec3)
      break
    }
    case "NURBS": {
      const count = nurbsEvaluatedNum(data)
      const basis = nurbsBasisCache(data, count)
      result.nurbs = basis
      if (!basis) {
        result.positions = data.positions.map((p) => p.slice() as Vec3)
      } else {
        result.positions = nurbsInterpolate(basis, data, data.positions as number[][]).map(
          (p) => [p[0], p[1], p[2]] as Vec3,
        )
      }
      break
    }
  }
  return result
}

function nurbsInterpolate(basis: NurbsBasis, data: SplineData, src: number[][]): number[][] {
  const n = src.length
  const dim = src[0]?.length ?? 0
  return basis.starts.map((start, i) => {
    const out = new Array<number>(dim).fill(0)
    let total = 0
    basis.weights[i].forEach((w, j) => {
      const pi = (start + j) % n
      const weight = data.weights ? w * data.weights[pi] : w
      total += weight
      for (let k = 0; k < dim; k += 1) out[k] += src[pi][k] * weight
    })
    if (data.weights && total !== 0) for (let k = 0; k < dim; k += 1) out[k] /= total
    return out
  })
}

/** CurvesGeometry::interpolate_to_evaluated for one curve; values are per-point vectors. */
export function interpolateToEvaluated(ev: EvaluatedSpline, src: number[][]): number[][] {
  const data = ev.data
  const n = src.length
  if (n === 0) return []
  switch (data.type) {
    case "POLY":
      return src.map((v) => v.slice())
    case "BEZIER": {
      const offsets = ev.bezierOffsets!
      if (n === 1) return [src[0].slice()]
      const dst: number[][] = []
      const linear = (a: number[], b: number[], size: number) => {
        dst.push(a.slice())
        const step = 1 / size
        for (let i = 1; i < size; i += 1) dst.push(a.map((x, k) => x + (b[k] - x) * i * step))
      }
      for (let i = 0; i < n - 1; i += 1) linear(src[i], src[i + 1], offsets[i + 1] - offsets[i])
      linear(src[n - 1], src[0], offsets[n] - offsets[n - 1])
      return dst
    }
    case "CATMULL_ROM": {
      const dst: number[][] = new Array(ev.positions.length)
      const res = Math.max(1, data.resolution)
      catmullRomToEvaluated(src, data.cyclic, (i) => [i * res, res], dst)
      return dst
    }
    case "NURBS":
      return ev.nurbs ? nurbsInterpolate(ev.nurbs, data, src) : src.map((v) => v.slice())
  }
}

// --- tangents / normals / lengths (curves::poly) ---

function directionBisect(pos: Vec3, next: Vec3, state: { other: Vec3; isEqual: boolean }): Vec3 {
  const prevEqual = state.isEqual
  const nextDelta = sub(next, pos)
  const nextNorm = len(nextDelta)
  state.isEqual = nextNorm < 1e-9
  if (state.isEqual) return state.other
  const prevDir = state.other
  state.other = scale(nextDelta, 1 / nextNorm)
  if (prevEqual) return state.other
  const tangent = add(prevDir, state.other)
  const norm = len(tangent)
  if (norm < 0.6627619) {
    if (norm < 2e-7) return state.other
    const binormal = cross(state.other, prevDir)
    const normal = sub(state.other, prevDir)
    return normalize(cross(binormal, normal))
  }
  return scale(tangent, 1 / norm)
}

export function polyTangents(positions: Vec3[], cyclic: boolean): Vec3[] {
  const n = positions.length
  if (n === 0) return []
  if (n === 1) return [[0, 0, 1]]
  const tangents: Vec3[] = new Array(n)
  let firstValid = -1
  for (let i = 0; i < n - 1; i += 1) {
    const d = sub(positions[i + 1], positions[i])
    const l = len(d)
    if (l >= 1e-9) {
      tangents[i] = scale(d, 1 / l)
      firstValid = i
      break
    }
  }
  if (firstValid === -1) return positions.map(() => [0, 0, 1] as Vec3)
  for (let i = 0; i < firstValid; i += 1) tangents[i] = tangents[firstValid]
  const state = { other: tangents[firstValid], isEqual: false }
  for (let i = firstValid + 1; i < n - 1; i += 1) tangents[i] = directionBisect(positions[i], positions[i + 1], state)
  if (cyclic) {
    tangents[n - 1] = directionBisect(positions[n - 1], positions[0], state)
    tangents[0] = directionBisect(positions[0], positions[1], state)
  } else {
    const d = sub(positions[n - 1], positions[n - 2])
    const l = len(d)
    tangents[n - 1] = l >= 1e-9 ? scale(d, 1 / l) : state.other
  }
  return tangents
}

export function normalsZUp(tangents: Vec3[]): Vec3[] {
  return tangents.map((t) =>
    Math.abs(t[0]) + Math.abs(t[1]) < 1e-4 ? ([1, 0, 0] as Vec3) : normalize([t[1], -t[0], 0]),
  )
}

function nextNormal(lastNormal: Vec3, lastTangent: Vec3, currentTangent: Vec3): Vec3 {
  if (v3.isZero(lastTangent) || v3.isZero(currentTangent)) return lastNormal
  const angle = angleNormalized(lastTangent, currentTangent)
  if (angle !== 0) {
    const axis = normalize(cross(lastTangent, currentTangent))
    if (!v3.isZero(axis)) return normalize(rotateAroundAxis(lastNormal, axis, angle))
  }
  return lastNormal
}

export function normalsMinimumTwist(tangents: Vec3[], cyclic: boolean): Vec3[] {
  const n = tangents.length
  if (n === 0) return []
  const normals: Vec3[] = new Array(n)
  const ft = tangents[0]
  normals[0] = Math.abs(ft[0]) + Math.abs(ft[1]) < 1e-4 ? [1, 0, 0] : normalize([ft[1], -ft[0], 0])
  for (let i = 1; i < n; i += 1) normals[i] = nextNormal(normals[i - 1], tangents[i - 1], tangents[i])
  if (!cyclic) return normals
  const uncorrected = nextNormal(normals[n - 1], tangents[n - 1], tangents[0])
  let correction = angleSignedOnAxis(normals[0], uncorrected, tangents[0])
  if (correction > Math.PI) correction -= 2 * Math.PI
  const step = correction / n
  for (let i = 0; i < n; i += 1) {
    if (v3.isZero(tangents[i])) continue
    normals[i] = rotateAroundAxis(normals[i], tangents[i], step * i)
  }
  return normals
}

export function evaluatedTangents(ev: EvaluatedSpline): Vec3[] {
  if (ev.tangents) return ev.tangents
  const tangents = polyTangents(ev.positions, ev.data.cyclic)
  const data = ev.data
  if (data.type === "BEZIER" && !data.cyclic && tangents.length > 0) {
    const n = data.positions.length
    const almostEqual = (a: Vec3, b: Vec3) => {
      for (let k = 0; k < 3; k += 1) {
        const diff = Math.abs(a[k] - b[k])
        const m = Math.max(Math.abs(a[k]), Math.abs(b[k]))
        if (diff > m * 1e-6 && diff > 0) return false
      }
      return true
    }
    if (!almostEqual(data.handlesRight[0], data.positions[0])) {
      tangents[0] = normalize(sub(data.handlesRight[0], data.positions[0]))
    }
    if (!almostEqual(data.handlesLeft[n - 1], data.positions[n - 1])) {
      tangents[tangents.length - 1] = normalize(sub(data.positions[n - 1], data.handlesLeft[n - 1]))
    }
  }
  ev.tangents = tangents
  return tangents
}

export function evaluatedNormals(ev: EvaluatedSpline): Vec3[] {
  if (ev.normals) return ev.normals
  const tangents = evaluatedTangents(ev)
  const data = ev.data
  let normals: Vec3[]
  if (data.normalMode === 1) {
    normals = normalsZUp(tangents)
  } else if (data.normalMode === 2) {
    if (data.customNormals) {
      normals = interpolateToEvaluated(ev, data.customNormals as number[][]).map((n) => normalize(n as Vec3))
    } else {
      normals = normalsZUp(tangents)
    }
  } else {
    normals = normalsMinimumTwist(tangents, data.cyclic)
  }
  if (data.tilt && data.tilt.some((t) => t !== 0)) {
    const tilts =
      data.type === "POLY" ? data.tilt : interpolateToEvaluated(ev, data.tilt.map((t) => [t])).map((v) => v[0])
    normals = normals.map((normal, i) =>
      v3.isZero(tangents[i]) ? normal : rotateAroundAxis(normal, tangents[i], tilts[i]),
    )
  }
  ev.normals = normals
  return normals
}

/** Accumulated lengths, one per segment (Blender's evaluated_lengths_for_curve). */
export function evaluatedLengths(ev: EvaluatedSpline): number[] {
  if (ev.lengths) return ev.lengths
  const p = ev.positions
  const lengths: number[] = []
  let total = 0
  for (let i = 0; i < p.length - 1; i += 1) {
    total += dist(p[i], p[i + 1])
    lengths.push(total)
  }
  if (ev.data.cyclic && p.length > 1) lengths.push(total + dist(p[p.length - 1], p[0]))
  ev.lengths = lengths
  return lengths
}

export function totalLength(ev: EvaluatedSpline) {
  const lengths = evaluatedLengths(ev)
  return lengths.length ? lengths[lengths.length - 1] : 0
}

// --- cache per geometry ---

const evalCache = new WeakMap<GeoState, { key: unknown; curves: unknown; splines: EvaluatedSpline[] }>()

export function evaluateCurves(state: GeoState): EvaluatedSpline[] {
  const key = state.domains.point.attributes.position?.data
  const cached = evalCache.get(state)
  if (cached && cached.key === key && cached.curves === state.curves) {
    return cached.splines
  }
  const splines = (state.curves ?? []).map((_, i) => evaluateSpline(splineData(state, i)))
  evalCache.set(state, { key, curves: state.curves, splines })
  return splines
}

/** Maps a point index to its spline. */
export function pointToCurveMap(state: GeoState): Int32Array {
  const map = new Int32Array(state.domains.point.count)
  ;(state.curves ?? []).forEach((spline, i) => map.fill(i, spline.start, spline.start + spline.count))
  return map
}

// ---------------------------------------------------------------------------
// Generic point-attribute helpers
// ---------------------------------------------------------------------------

function newArray(kind: AttributeKind, length: number): NumericArray {
  if (kind === "int") return new Int32Array(length)
  if (kind === "bool") return new Uint32Array(length)
  return new Float32Array(length)
}

export function readItem(attribute: AttributeBuffer, index: number): number[] {
  const o = index * attribute.itemSize
  return Array.from(attribute.data.subarray(o, o + attribute.itemSize))
}

/** Converts mixed float values back to the attribute's storage semantics. */
function finalizeItem(kind: AttributeKind, value: number[]): number[] {
  if (kind === "int") return value.map((x) => Math.round(x))
  if (kind === "bool") return value.map((x) => (x >= 0.5 ? 1 : 0))
  return value
}

export class AttributeWriter {
  readonly data: NumericArray
  readonly name: string
  readonly kind: AttributeKind
  constructor(name: string, kind: AttributeKind, count: number) {
    this.name = name
    this.kind = kind
    this.data = newArray(kind, count * attributeItemSize(kind))
  }
  get itemSize() {
    return attributeItemSize(this.kind)
  }
  set(index: number, value: ArrayLike<number>) {
    const size = this.itemSize
    for (let k = 0; k < size; k += 1) this.data[index * size + k] = value[k] ?? 0
  }
  buffer(): AttributeBuffer {
    return { name: this.name, kind: this.kind, itemSize: this.itemSize, data: this.data }
  }
}

/** Spline description used to build a new curves geometry. */
export interface NewSpline {
  count: number
  cyclic: boolean
  type?: CurveType
  resolution?: number
  normalMode?: number
  nurbsOrder?: number
  knotsMode?: number
}

export function createCurves(label: string, splines: NewSpline[], positions: ArrayLike<number>): GeoState {
  const state = createEmptyGeoState(label)
  state.kind = "curve"
  let start = 0
  state.curves = splines.map((spline) => {
    const result: CurveSpline = { start, count: spline.count, cyclic: spline.cyclic }
    if (spline.type && spline.type !== "POLY") result.type = spline.type
    if (spline.resolution !== undefined) result.resolution = spline.resolution
    if (spline.normalMode !== undefined) result.normalMode = spline.normalMode
    if (spline.nurbsOrder !== undefined) result.nurbsOrder = spline.nurbsOrder
    if (spline.knotsMode !== undefined) result.knotsMode = spline.knotsMode
    start += spline.count
    return result
  })
  state.domains.point.count = start
  state.domains.point.attributes.position = {
    name: "position",
    kind: "vec3",
    itemSize: 3,
    data: Float32Array.from(positions),
  }
  state.metadata.sourceNodes.push(label)
  return state
}

/** Copies the curve-domain settings of `spline` into a NewSpline. */
export function splineSettings(spline: CurveSpline, count: number, overrides: Partial<NewSpline> = {}): NewSpline {
  return {
    count,
    cyclic: spline.cyclic,
    type: spline.type,
    resolution: spline.resolution,
    normalMode: spline.normalMode,
    nurbsOrder: spline.nurbsOrder,
    knotsMode: spline.knotsMode,
    ...overrides,
  }
}

function copyMetadata(target: GeoState, source: GeoState) {
  target.metadata = {
    ...source.metadata,
    captured: source.metadata.captured.slice(),
    sourceNodes: source.metadata.sourceNodes.slice(),
  }
}

// ---------------------------------------------------------------------------
// Real-geometry iteration (geometry::foreach_real_geometry)
// ---------------------------------------------------------------------------

/**
 * Applies `fn` to the components of every real geometry, recursing into instance
 * references. `fn` receives the component list (mesh/points/curve/...) and returns
 * the new list.
 */
export function mapRealGeometry(state: GeoState, fn: (components: GeoState[]) => GeoState[]): GeoState {
  const components = geometryComponents(state)
  const instances = components.filter((c) => c.kind === "instances")
  const real = components.filter((c) => c.kind !== "instances")
  const mappedInstances = instances.map((inst) => ({
    ...inst,
    references: inst.references.map((ref) => ({ ...ref, geometry: mapRealGeometry(ref.geometry, fn) })),
  }))
  const result = [...fn(real).filter((c) => c.kind !== "empty"), ...mappedInstances]
  if (result.length === 0) return createEmptyGeoState(state.label)
  if (result.length === 1) return result[0]
  return componentShell(state.label, result)
}

// ---------------------------------------------------------------------------
// Primitives
// ---------------------------------------------------------------------------

function flat(points: Vec3[]) {
  const out = new Float32Array(points.length * 3)
  points.forEach((p, i) => out.set(p, i * 3))
  return out
}

export function polyCurve(label: string, points: Vec3[], cyclic: boolean) {
  return createCurves(label, [{ count: points.length, cyclic }], flat(points))
}

export function circumcenter(a: Vec3, b: Vec3, c: Vec3): Vec3 | null {
  const ab = sub(b, a)
  const ac = sub(c, a)
  const n = cross(ab, ac)
  const denom = 2 * dot(n, n)
  if (denom < 1e-30) return null
  const term1 = scale(cross(n, ab), dot(ac, ac))
  const term2 = scale(cross(ac, n), dot(ab, ab))
  return add(a, scale(add(term1, term2), 1 / denom))
}

function colinear(p1: Vec3, p2: Vec3, p3: Vec3) {
  const a = normalize(sub(p2, p1))
  const b = normalize(sub(p3, p1))
  const eq = (x: Vec3, y: Vec3) => x[0] === y[0] && x[1] === y[1] && x[2] === y[2]
  return eq(a, b) || eq(a, scale(b, -1))
}

export function curveCircleRadius(label: string, resolution: number, radius: number) {
  const res = Math.max(3, resolution)
  const step = Math.fround((2 * Math.PI) / res)
  const points: Vec3[] = []
  for (let i = 0; i < res; i += 1) {
    const theta = Math.fround(step * i)
    points.push([radius * Math.cos(theta), radius * Math.sin(theta), 0])
  }
  return polyCurve(label, points, true)
}

export function curveCirclePoints(label: string, resolution: number, p1: Vec3, p2: Vec3, p3: Vec3) {
  if (colinear(p1, p2, p3)) return { curve: null, center: [0, 0, 0] as Vec3 }
  const center = circumcenter(p1, p2, p3)
  if (!center) return { curve: null, center: [0, 0, 0] as Vec3 }
  const v1 = normalize(sub(p2, p1))
  const v2 = normalize(sub(p3, p2))
  const v3n = normalize(cross(v1, v2))
  const v4 = normalize(cross(v3n, v1))
  const r = dist(p1, center)
  const res = Math.max(3, resolution)
  const step = (2 * Math.PI) / res
  const points: Vec3[] = []
  for (let i = 0; i < res; i += 1) {
    const theta = step * i
    points.push(add(center, add(scale(v1, r * Math.sin(theta)), scale(v4, r * Math.cos(theta)))))
  }
  return { curve: polyCurve(label, points, true), center }
}

export function curveQuadrilateral(
  label: string,
  mode: string,
  p: {
    width: number
    height: number
    bottom: number
    top: number
    offset: number
    bottomHeight: number
    topHeight: number
    points: Vec3[]
  },
) {
  const w = Math.max(p.width, 0)
  const h = Math.max(p.height, 0)
  let points: Vec3[]
  switch (mode) {
    case "PARALLELOGRAM":
      points = [
        [w / 2 + p.offset / 2, h / 2, 0],
        [-w / 2 + p.offset / 2, h / 2, 0],
        [-w / 2 - p.offset / 2, -h / 2, 0],
        [w / 2 - p.offset / 2, -h / 2, 0],
      ]
      break
    case "TRAPEZOID": {
      const bottom = Math.max(p.bottom, 0)
      const top = Math.max(p.top, 0)
      points = [
        [top / 2 + p.offset, h / 2, 0],
        [-top / 2 + p.offset, h / 2, 0],
        [-bottom / 2, -h / 2, 0],
        [bottom / 2, -h / 2, 0],
      ]
      break
    }
    case "KITE":
      points = [
        [0, -Math.max(p.bottomHeight, 0), 0],
        [w / 2, 0, 0],
        [0, p.topHeight, 0],
        [-w / 2, 0, 0],
      ]
      break
    case "POINTS":
      points = p.points
      break
    default:
      points = [
        [w / 2, h / 2, 0],
        [-w / 2, h / 2, 0],
        [-w / 2, -h / 2, 0],
        [w / 2, -h / 2, 0],
      ]
  }
  return polyCurve(label, points, true)
}

export function curveStar(label: string, points: number, inner: number, outer: number, twist: number) {
  const n = Math.max(points, 3)
  const ri = Math.max(inner, 0)
  const ro = Math.max(outer, 0)
  const step = (2 * Math.PI) / n
  const out: Vec3[] = []
  for (let i = 0; i < n; i += 1) {
    out.push([ro * Math.cos(step * i), ro * Math.sin(step * i), 0])
    const a = step * i + step * 0.5 + twist
    out.push([ri * Math.cos(a), ri * Math.sin(a), 0])
  }
  return polyCurve(label, out, true)
}

export function curveSpiral(
  label: string,
  resolution: number,
  rotations: number,
  startRadius: number,
  endRadius: number,
  height: number,
  reverse: boolean,
) {
  const rot = Math.max(rotations, 0)
  if (rot === 0) return null
  const res = Math.max(resolution, 1)
  const total = Math.max(Math.trunc(Math.fround(res * rot)), 1)
  const dr = (endRadius - startRadius) / total
  const dh = height / total
  const dt = ((Math.PI * 2 * rot) / total) * (reverse ? 1 : -1)
  const out: Vec3[] = []
  for (let i = 0; i <= total; i += 1) {
    const theta = i * dt
    const r = startRadius + i * dr
    out.push([r * Math.cos(theta), r * Math.sin(theta), dh * i])
  }
  return polyCurve(label, out, false)
}

export function curveQuadraticBezier(label: string, p1: Vec3, p2: Vec3, p3: Vec3, resolution: number) {
  const res = Math.max(resolution, 3)
  const step = 1 / res
  const out: Vec3[] = []
  for (let i = 0; i <= res; i += 1) {
    const f = step * i
    out.push(mix(mix(p1, p2, f), mix(p2, p3, f), f))
  }
  return polyCurve(label, out, false)
}

export function curveBezierSegment(
  label: string,
  start: Vec3,
  startHandle: Vec3,
  endHandle: Vec3,
  end: Vec3,
  resolution: number,
  offsetMode: boolean,
) {
  const state = createCurves(label, [{ count: 2, cyclic: false, type: "BEZIER", resolution: Math.max(resolution, 1) }], flat([start, end]))
  let left: Vec3[]
  let right: Vec3[]
  if (!offsetMode) {
    left = [sub(scale(start, 2), startHandle), endHandle]
    right = [startHandle, sub(scale(end, 2), endHandle)]
  } else {
    left = [sub(start, startHandle), add(end, endHandle)]
    right = [add(start, startHandle), sub(end, endHandle)]
  }
  const attributes = state.domains.point.attributes
  attributes.handle_left = { name: "handle_left", kind: "vec3", itemSize: 3, data: flat(left) }
  attributes.handle_right = { name: "handle_right", kind: "vec3", itemSize: 3, data: flat(right) }
  attributes.handle_type_left = { name: "handle_type_left", kind: "int", itemSize: 1, data: Int32Array.from([3, 3]) }
  attributes.handle_type_right = { name: "handle_type_right", kind: "int", itemSize: 1, data: Int32Array.from([3, 3]) }
  markHandlesBaked(state)
  return state
}

function rotateAxisAngle(v: Vec3, axis: Vec3, angle: number) {
  return rotateAroundAxis(v, normalize(axis), angle)
}

export function curveArcPoints(
  label: string,
  resolution: number,
  a: Vec3,
  b: Vec3,
  c: Vec3,
  offsetAngle: number,
  connectCenter: boolean,
  invertArc: boolean,
) {
  const res = Math.max(resolution, 2)
  const stepCount = res - 1
  const midAC = mix(a, c, 0.5)
  let normal = normalize(cross(sub(a, c), sub(c, b)))
  const positions: Vec3[] = []
  let center: Vec3
  let radius: number
  const eq = (x: Vec3, y: Vec3) => x[0] === y[0] && x[1] === y[1] && x[2] === y[2]
  if (colinear(a, b, c) || eq(a, c) || eq(a, b) || eq(b, c) || res === 2) {
    const ab = dot(sub(a, b), sub(a, b))
    const ac = dot(sub(a, c), sub(a, c))
    const bc = dot(sub(b, c), sub(b, c))
    let p1 = a
    let p2 = c
    if (ab > ac && ab > bc) {
      p1 = a
      p2 = b
    } else if (bc > ab && bc > ac) {
      p1 = b
      p2 = c
    }
    const step = 1 / stepCount
    for (let i = 0; i < res; i += 1) positions.push(mix(p1, p2, step * i))
    center = midAC
    radius = 0
  } else {
    const cc = circumcenter(a, b, c)
    if (!cc) {
      return { curve: null, center: midAC, normal, radius: 0 }
    }
    center = cc
    const radA = normalize(sub(a, center))
    const radB = normalize(sub(b, center))
    const radC = normalize(sub(c, center))
    radius = dist(center, b)
    const angleAB = angleSignedOnAxis(radA, radB, normal) + 2 * Math.PI
    const angleAC = angleSignedOnAxis(radA, radC, normal) + 2 * Math.PI
    let angle = angleAC > angleAB ? angleAC : angleAB
    angle -= 2 * Math.PI
    if (invertArc) angle = -(2 * Math.PI - angle)
    const step = angle / stepCount
    for (let i = 0; i < res; i += 1) {
      const factor = step * i + offsetAngle
      positions.push(add(scale(rotateAxisAngle(radA, scale(normal, -1), factor), radius), center))
    }
  }
  if (connectCenter) positions.push(center)
  if (normal[2] < 0) normal = scale(normal, -1)
  return { curve: polyCurve(label, positions, connectCenter), center, normal, radius }
}

export function curveArcRadius(
  label: string,
  resolution: number,
  radius: number,
  startAngle: number,
  sweepAngle: number,
  connectCenter: boolean,
  invertArc: boolean,
) {
  const res = Math.max(resolution, 2)
  const sweep = invertArc ? -(2 * Math.PI - sweepAngle) : sweepAngle
  const step = sweep / (res - 1)
  const out: Vec3[] = []
  for (let i = 0; i < res; i += 1) {
    const t = step * i + startAngle
    out.push([radius * Math.cos(t), radius * Math.sin(t), 0])
  }
  if (connectCenter) out.push([0, 0, 0])
  return polyCurve(label, out, connectCenter)
}

// ---------------------------------------------------------------------------
// length_parameterize
// ---------------------------------------------------------------------------

export function sampleAtLength(lengths: number[], sampleLength: number): [number, number] {
  const total = lengths[lengths.length - 1]
  if (sampleLength >= total) return [lengths.length - 1, 1]
  // upper_bound
  let lo = 0
  let hi = lengths.length
  while (lo < hi) {
    const mid = (lo + hi) >> 1
    if (lengths[mid] <= sampleLength) lo = mid + 1
    else hi = mid
  }
  const index = lo
  const segStart = index === 0 ? 0 : lengths[index - 1]
  const segLength = lengths[index] - segStart
  const inv = segLength === 0 ? 0 : 1 / segLength
  return [index, (sampleLength - segStart) * inv]
}

function sampleUniform(lengths: number[], includeLast: boolean, count: number): Array<[number, number]> {
  if (count === 1) return [[0, 0]]
  const total = lengths[lengths.length - 1]
  const step = total / (count - (includeLast ? 1 : 0))
  const out: Array<[number, number]> = []
  for (let i = 0; i < count; i += 1) out.push(sampleAtLength(lengths, Math.min(total, i * step)))
  return out
}

function interpolateSamples(src: number[][], samples: Array<[number, number]>): number[][] {
  const last = src.length - 1
  return samples.map(([index, factor]) => {
    const a = src[index]
    const b = index === last ? src[0] : src[index + 1]
    return a.map((x, k) => x + (b[k] - x) * factor)
  })
}

// ---------------------------------------------------------------------------
// Resample (geometry/intern/resample_curves.cc)
// ---------------------------------------------------------------------------

const NO_POLY_INTERPOLATION = new Set(["handle_type_left", "handle_type_right", "handle_left", "handle_right", "nurbs_weight"])
const LEGACY_DROP = new Set(["cyclic", "resolution", "__handle_type", "__normal_mode", "__nurbs_order", "__nurbs_weight", HANDLE_BASIS])

function pointItems(_state: GeoState, attribute: AttributeBuffer, spline: CurveSpline): number[][] {
  const out: number[][] = []
  for (let i = 0; i < spline.count; i += 1) out.push(readItem(attribute, spline.start + i))
  return out
}

export interface ResampleOptions {
  /** Per-curve target count; null for "evaluated" mode. */
  counts: number[] | null
  selection: boolean[]
  /** Output names for evaluated tangents / normals (curve to points). */
  tangentName?: string
  normalName?: string
}

export function resampleCurves(state: GeoState, options: ResampleOptions): GeoState {
  const splines = state.curves ?? []
  const evals = evaluateCurves(state)
  const { selection } = options
  const counts = splines.map((spline, i) => {
    if (!selection[i]) return spline.count
    if (options.counts) return Math.max(1, options.counts[i])
    return evals[i].positions.length
  })
  const newSplines = splines.map((spline, i) =>
    selection[i] ? splineSettings(spline, counts[i], { type: "POLY" }) : splineSettings(spline, counts[i]),
  )
  const total = counts.reduce((a, b) => a + b, 0)
  const positions = new Float32Array(total * 3)
  const result = createCurves(`${state.label} Resampled`, newSplines, positions)
  copyMetadata(result, state)
  const resultPositions = result.domains.point.attributes.position.data

  const remainingTypes = new Set(splines.filter((_, i) => !selection[i]).map(curveType))
  const writers: Array<{ src: AttributeBuffer; dst: AttributeWriter; interpolate: boolean }> = []
  for (const [name, attribute] of Object.entries(state.domains.point.attributes)) {
    if (name === "position" || LEGACY_DROP.has(name)) continue
    if (name.startsWith("handle_") && !remainingTypes.has("BEZIER")) continue
    if (name === "nurbs_weight" && !remainingTypes.has("NURBS")) continue
    writers.push({ src: attribute, dst: new AttributeWriter(name, attribute.kind, total), interpolate: !NO_POLY_INTERPOLATION.has(name) })
  }
  const tangentWriter = options.tangentName ? new AttributeWriter(options.tangentName, "vec3", total) : null
  const normalWriter = options.normalName ? new AttributeWriter(options.normalName, "vec3", total) : null

  let dstStart = 0
  splines.forEach((spline, i) => {
    const count = counts[i]
    if (!selection[i]) {
      for (let p = 0; p < count; p += 1) {
        resultPositions.set(state.domains.point.attributes.position.data.subarray((spline.start + p) * 3, (spline.start + p) * 3 + 3), (dstStart + p) * 3)
        for (const w of writers) w.dst.set(dstStart + p, readItem(w.src, spline.start + p))
      }
      dstStart += count
      return
    }
    const ev = evals[i]
    const lengths = evaluatedLengths(ev)
    let samples: Array<[number, number]> | null = null
    if (options.counts) {
      samples = lengths.length === 0 ? new Array(count).fill([0, 0]) : sampleUniform(lengths, !spline.cyclic, count)
    }
    const take = (values: number[][]) => (samples ? interpolateSamples(values, samples) : values)
    const pos = take(ev.positions as number[][])
    pos.forEach((p, k) => resultPositions.set(p, (dstStart + k) * 3))
    for (const w of writers) {
      if (!w.interpolate) continue // value-initialized (zero)
      const src = pointItems(state, w.src, spline)
      const evaluated = curveType(spline) === "POLY" ? src : interpolateToEvaluated(ev, src)
      take(evaluated).forEach((v, k) => w.dst.set(dstStart + k, finalizeItem(w.src.kind, v)))
    }
    if (tangentWriter) take(evaluatedTangents(ev) as number[][]).forEach((v, k) => tangentWriter.set(dstStart + k, normalize(v as Vec3)))
    if (normalWriter) take(evaluatedNormals(ev) as number[][]).forEach((v, k) => normalWriter.set(dstStart + k, normalize(v as Vec3)))
    dstStart += count
  })
  for (const w of [...writers.map((w) => w.dst), tangentWriter, normalWriter]) {
    if (w) result.domains.point.attributes[w.name] = w.buffer()
  }
  return result
}

export function countFromLength(curveLength: number, sampleLength: number, keepLast: boolean) {
  if (sampleLength === 0) return 1
  const count = Math.trunc(curveLength / sampleLength) + 1
  return Math.max(keepLast ? 2 : 1, count)
}

// ---------------------------------------------------------------------------
// Curve to mesh (blenkernel/intern/curve_to_mesh_convert.cc)
// ---------------------------------------------------------------------------

function segmentsNoDuplicate(points: number, cyclic: boolean) {
  if (points === 0) return 0
  if (points <= 2) return points - 1
  return segmentsNum(points, cyclic)
}

function hasCaps(mainCyclic: boolean, profileCyclic: boolean, profileSegments: number) {
  return !mainCyclic && profileCyclic && profileSegments > 2
}

const MESH_SKIP_FROM_CURVES = new Set([...CURVE_BUILTIN_POINT_ATTRIBUTES])

export function curveToMesh(main: GeoState, profile: GeoState | null, scales: number[] | null, fillCaps: boolean): GeoState {
  const mainEvals = evaluateCurves(main)
  const wire = !profile || profile.kind !== "curve" || (profile.curves ?? []).length === 0
  const profileEvals = wire ? null : evaluateCurves(profile!)
  const profilePositions: Vec3[][] = profileEvals ? profileEvals.map((e) => e.positions) : [[[0, 0, 0]]]
  const profileCyclic: boolean[] = profileEvals ? profileEvals.map((e) => e.data.cyclic) : [false]
  const ignoreProfilePosition =
    profilePositions.length === 1 &&
    profilePositions[0].length === 1 &&
    v3.isZero(profilePositions[0][0])
  const fill = wire ? false : fillCaps

  const vertPositions: number[] = []
  const edges: number[] = []
  const faceOffsets: number[] = []
  const cornerVerts: number[] = []
  const cornerEdges: number[] = []
  const sharpFaces: number[] = []
  const sharpEdges: number[] = []
  // per-vertex source bookkeeping for attribute propagation
  const vertMain: number[] = [] // evaluated main point (global eval index)
  const vertProfile: number[] = [] // evaluated profile point (global eval index)
  const mainEvalOffsets: number[] = []
  let acc = 0
  for (const e of mainEvals) {
    mainEvalOffsets.push(acc)
    acc += e.positions.length
  }
  const profileEvalOffsets: number[] = []
  acc = 0
  for (const p of profilePositions) {
    profileEvalOffsets.push(acc)
    acc += p.length
  }

  const evalScales: number[][] | null =
    scales && !scales.every((s) => s === 1)
      ? mainEvals.map((ev, i) => {
          const spline = main.curves![i]
          const src = scales.slice(spline.start, spline.start + spline.count).map((s) => [s])
          return interpolateToEvaluated(ev, src).map((v) => v[0])
        }) as unknown as number[][]
      : null

  mainEvals.forEach((mainEv, iMain) => {
    const mainPoints = mainEv.positions
    const mainNum = mainPoints.length
    const mainCyclic = mainEv.data.cyclic
    const tangents = ignoreProfilePosition ? [] : evaluatedTangents(mainEv)
    const normals = ignoreProfilePosition ? [] : evaluatedNormals(mainEv)
    profilePositions.forEach((profilePoints, iProfile) => {
      const profileNum = profilePoints.length
      if (mainNum === 0 || profileNum === 0) return
      const pCyclic = profileCyclic[iProfile]
      const vertOffset = vertPositions.length / 3
      const edgeOffset = edges.length / 2
      const faceOffset = faceOffsets.length
      const loopOffset = cornerVerts.length
      const mainSeg = segmentsNoDuplicate(mainNum, mainCyclic)
      const profileSeg = segmentsNum(profileNum, pCyclic)

      // positions
      for (let r = 0; r < mainNum; r += 1) {
        const location = mainPoints[r]
        for (let p = 0; p < profileNum; p += 1) {
          if (ignoreProfilePosition) {
            vertPositions.push(location[0], location[1], location[2])
          } else {
            const s = evalScales ? (evalScales[iMain] as unknown as number[])[r] : 1
            const xAxis = normals[r]
            const yAxis = normalize(cross(tangents[r], normals[r]))
            const zAxis = tangents[r]
            const pp = profilePoints[p]
            const out = add(
              location,
              scale(add(add(scale(xAxis, pp[0]), scale(yAxis, pp[1])), scale(zAxis, pp[2])), s),
            )
            vertPositions.push(out[0], out[1], out[2])
          }
          vertMain.push(mainEvalOffsets[iMain] + r)
          vertProfile.push(profileEvalOffsets[iProfile] + p)
        }
      }

      const caps = fill && hasCaps(mainCyclic, pCyclic, profileSeg)
      const edgeCount = mainNum * profileSeg + mainSeg * profileNum
      const edgeArr = new Array<number>(edgeCount * 2).fill(0)
      if (profileNum === 1) {
        for (let i = 0; i < mainNum - 1; i += 1) {
          edgeArr[i * 2] = vertOffset + i
          edgeArr[i * 2 + 1] = vertOffset + i + 1
        }
        if (mainCyclic && mainSeg > 2) {
          edgeArr[(mainSeg - 1) * 2] = vertOffset + mainNum - 1
          edgeArr[(mainSeg - 1) * 2 + 1] = vertOffset
        }
        edges.push(...edgeArr)
        return
      }
      const mainEdgesStart = 0
      for (let ip = 0; ip < profileNum; ip += 1) {
        const pe = mainEdgesStart + ip * mainSeg
        for (let ir = 0; ir < mainSeg; ir += 1) {
          const next = ir === mainNum - 1 ? 0 : ir + 1
          edgeArr[(pe + ir) * 2] = vertOffset + profileNum * ir + ip
          edgeArr[(pe + ir) * 2 + 1] = vertOffset + profileNum * next + ip
        }
      }
      const profileEdgesStart = mainEdgesStart + profileNum * mainSeg
      for (let ir = 0; ir < mainNum; ir += 1) {
        const re = profileEdgesStart + ir * profileSeg
        for (let ip = 0; ip < profileSeg; ip += 1) {
          const nextP = ip === profileNum - 1 ? 0 : ip + 1
          edgeArr[(re + ip) * 2] = vertOffset + profileNum * ir + ip
          edgeArr[(re + ip) * 2 + 1] = vertOffset + profileNum * ir + nextP
        }
      }
      edges.push(...edgeArr)
      for (let ir = 0; ir < mainSeg; ir += 1) {
        const nextR = ir === mainNum - 1 ? 0 : ir + 1
        const ringV = vertOffset + profileNum * ir
        const nextRingV = vertOffset + profileNum * nextR
        const ringEdge = edgeOffset + profileEdgesStart + profileSeg * ir
        const nextRingEdge = edgeOffset + profileEdgesStart + profileSeg * nextR
        for (let ip = 0; ip < profileSeg; ip += 1) {
          const nextP = ip === profileNum - 1 ? 0 : ip + 1
          const mainEdge = edgeOffset + mainEdgesStart + mainSeg * ip
          const nextMainEdge = edgeOffset + mainEdgesStart + mainSeg * nextP
          faceOffsets.push(cornerVerts.length)
          sharpFaces.push(0)
          cornerVerts.push(ringV + ip, ringV + nextP, nextRingV + nextP, nextRingV + ip)
          cornerEdges.push(ringEdge + ip, nextMainEdge + ir, nextRingEdge + ip, mainEdge + ir)
        }
      }
      for (let k = 0; k < edgeCount; k += 1) sharpEdges.push(0)
      if (caps) {
        const lastRing = mainNum - 1
        const lastRingV = vertOffset + profileNum * lastRing
        const lastRingEdge = edgeOffset + profileEdgesStart + profileSeg * lastRing
        faceOffsets.push(cornerVerts.length)
        for (let i = 0; i < profileSeg; i += 1) {
          const inv = profileSeg - i - 1
          cornerVerts.push(vertOffset + inv)
          cornerEdges.push(edgeOffset + profileEdgesStart + (i === profileSeg - 1 ? profileSeg - 1 : inv - 1))
        }
        faceOffsets.push(cornerVerts.length)
        for (let i = 0; i < profileSeg; i += 1) {
          cornerVerts.push(lastRingV + i)
          cornerEdges.push(lastRingEdge + i)
        }
        sharpFaces.push(1, 1)
        for (let i = 0; i < profileSeg; i += 1) {
          sharpEdges[edgeOffset + profileEdgesStart + i] = 1
          sharpEdges[lastRingEdge + i] = 1
        }
      }
      void loopOffset
      void faceOffset
    })
  })

  if (vertPositions.length === 0) return createEmptyGeoState(`${main.label} Mesh`)
  const mesh = buildMesh(`${main.label} Mesh`, {
    positions: vertPositions,
    edges,
    faceOffsets,
    cornerVerts,
    cornerEdges,
  })
  copyMetadata(mesh, main)
  mesh.metadata.sourceNodes.push(`${main.label} Mesh`)
  if (fill) {
    mesh.domains.face.attributes.sharp_face = { name: "sharp_face", kind: "bool", itemSize: 1, data: Uint32Array.from(sharpFaces) }
    if (sharpEdges.length === mesh.domains.edge.count) {
      mesh.domains.edge.attributes.sharp_edge = { name: "sharp_edge", kind: "bool", itemSize: 1, data: Uint32Array.from(sharpEdges) }
    }
  }

  // Point attribute propagation (main first, then profile ones not on main).
  const vertCount = vertMain.length
  const propagate = (source: GeoState, evals: EvaluatedSpline[], vertSource: number[], skip: Set<string>) => {
    for (const [name, attribute] of Object.entries(source.domains.point.attributes)) {
      if (MESH_SKIP_FROM_CURVES.has(name) || skip.has(name)) continue
      const evaluated: number[][] = []
      evals.forEach((ev, i) => {
        const spline = source.curves![i]
        evaluated.push(...interpolateToEvaluated(ev, pointItems(source, attribute, spline)))
      })
      const writer = new AttributeWriter(name, attribute.kind, vertCount)
      for (let v = 0; v < vertCount; v += 1) writer.set(v, finalizeItem(attribute.kind, evaluated[vertSource[v]] ?? []))
      mesh.domains.point.attributes[name] = writer.buffer()
    }
  }
  propagate(main, mainEvals, vertMain, new Set())
  if (profile && profileEvals) {
    propagate(profile, profileEvals, vertProfile, new Set(Object.keys(main.domains.point.attributes)))
  }
  return mesh
}

// ---------------------------------------------------------------------------
// Fill curve (CDT approximation: identical element counts for simple polygons)
// ---------------------------------------------------------------------------

function polygonArea(points: Array<[number, number]>) {
  let area = 0
  for (let i = 0; i < points.length; i += 1) {
    const a = points[i]
    const b = points[(i + 1) % points.length]
    area += a[0] * b[1] - b[0] * a[1]
  }
  return area / 2
}

function pointInPolygon(point: [number, number], polygon: Array<[number, number]>) {
  let inside = false
  for (let i = 0, j = polygon.length - 1; i < polygon.length; j = i, i += 1) {
    const [xi, yi] = polygon[i]
    const [xj, yj] = polygon[j]
    if (yi > point[1] !== yj > point[1] && point[0] < ((xj - xi) * (point[1] - yi)) / (yj - yi) + xi) {
      inside = !inside
    }
  }
  return inside
}

/**
 * Greedily merges CCW triangles across shared edges while every face stays a simple
 * polygon (no repeated vertex), approximating CDT_CONSTRAINTS_VALID_BMESH_WITH_HOLES:
 * a region with h holes ends up as h + 1 faces.
 */
function mergeToValidFaces(input: number[][]): number[][] {
  let faces = input.map((f) => f.slice())
  let changed = true
  while (changed) {
    changed = false
    outer: for (let i = 0; i < faces.length; i += 1) {
      const a = faces[i]
      for (let j = i + 1; j < faces.length; j += 1) {
        const b = faces[j]
        const shared: Array<[number, number]> = []
        for (let k = 0; k < a.length; k += 1) {
          const u = a[k]
          const v = a[(k + 1) % a.length]
          const bi = b.indexOf(v)
          if (bi >= 0 && b[(bi + 1) % b.length] === u) shared.push([k, bi])
        }
        if (shared.length !== 1) continue
        const [k, bi] = shared[0]
        // a: ... u(k) -> v(k+1) ...; b: ... v(bi) -> u(bi+1) ...
        const merged: number[] = []
        for (let s = 1; s <= a.length; s += 1) merged.push(a[(k + s) % a.length]) // v ... u
        for (let s = 2; s < b.length; s += 1) merged.push(b[(bi + s) % b.length]) // after u ... before v
        if (new Set(merged).size !== merged.length) continue
        faces[i] = merged
        faces = faces.filter((_, index) => index !== j)
        changed = true
        break outer
      }
    }
  }
  return faces
}

/** Triangulates (or n-gon fills) a set of closed 2D polygons with even-odd nesting. */
export function fillPolygons2D(polygons: Array<Array<[number, number]>>, ngons: boolean) {
  // Merge duplicate vertices like the CDT does.
  const verts: Array<[number, number]> = []
  const keyToIndex = new Map<string, number>()
  const indexPolys: number[][] = polygons.map((poly) => {
    const out: number[] = []
    for (const p of poly) {
      const key = `${p[0]},${p[1]}`
      let index = keyToIndex.get(key)
      if (index === undefined) {
        index = verts.length
        verts.push(p)
        keyToIndex.set(key, index)
      }
      if (out[out.length - 1] !== index) out.push(index)
    }
    if (out.length > 1 && out[0] === out[out.length - 1]) out.pop()
    return out
  })
  const valid = indexPolys.map((poly) => poly.length >= 3 && Math.abs(polygonArea(poly.map((i) => verts[i]))) > 0)
  const depth = indexPolys.map((poly, i) => {
    if (!valid[i]) return -1
    const sample = verts[poly[0]]
    let d = 0
    indexPolys.forEach((other, j) => {
      if (j !== i && valid[j] && !other.includes(poly[0]) && pointInPolygon(sample, other.map((k) => verts[k]))) d += 1
    })
    return d
  })
  const faces: number[][] = []
  indexPolys.forEach((outer, i) => {
    if (depth[i] < 0 || depth[i] % 2 === 1) return
    const outerPts = outer.map((k) => verts[k])
    const holes = indexPolys.filter((hole, j) => {
      if (depth[j] !== depth[i] + 1) return false
      return pointInPolygon(verts[hole[0]], outerPts)
    })
    let contour = outer.slice()
    if (polygonArea(outerPts) < 0) contour = contour.reverse()
    if (ngons && holes.length === 0) {
      faces.push(contour)
      return
    }
    const holeLists = holes.map((h) => {
      const pts = h.map((k) => verts[k])
      return polygonArea(pts) > 0 ? h.slice().reverse() : h.slice()
    })
    const tris = ShapeUtils.triangulateShape(
      contour.map((k) => new Vector2(verts[k][0], verts[k][1])),
      holeLists.map((h) => h.map((k) => new Vector2(verts[k][0], verts[k][1]))),
    )
    const all = [...contour, ...holeLists.flat()]
    const triangles: number[][] = []
    for (const tri of tris) {
      const face = [all[tri[0]], all[tri[1]], all[tri[2]]]
      const area = polygonArea(face.map((k) => verts[k]))
      triangles.push(area < 0 ? [face[0], face[2], face[1]] : face)
    }
    faces.push(...(ngons ? mergeToValidFaces(triangles) : triangles))
  })
  return { verts, faces }
}

export function fillCurves(state: GeoState, ngons: boolean, groups: number[] | null): GeoState {
  const evals = evaluateCurves(state)
  const groupIds = groups ?? evals.map(() => 0)
  const order: number[] = []
  for (const g of groupIds) if (!order.includes(g)) order.push(g)
  const positions: number[] = []
  const faceSizes: number[] = []
  const cornerVerts: number[] = []
  for (const group of groups && new Set(groupIds).size > 1 ? order : [groupIds[0]]) {
    const polys = evals
      .filter((_, i) => !groups || new Set(groupIds).size <= 1 || groupIds[i] === group)
      .map((ev) => ev.positions.map((p) => [p[0], p[1]] as [number, number]))
    const { verts, faces } = fillPolygons2D(polys, ngons)
    const base = positions.length / 3
    for (const v of verts) positions.push(v[0], v[1], 0)
    for (const face of faces) {
      faceSizes.push(face.length)
      for (const k of face) cornerVerts.push(base + k)
    }
  }
  const mesh = buildMesh(`${state.label} Fill`, { positions, faceSizes, cornerVerts })
  return mesh
}

// ---------------------------------------------------------------------------
// Mesh to curve (geometry/intern/mesh_to_curve_convert.cc)
// ---------------------------------------------------------------------------

function gatherPointAttributes(target: GeoState, source: GeoState, vertIndices: number[], skip: Set<string>) {
  for (const [name, attribute] of Object.entries(source.domains.point.attributes)) {
    if (name === "position" || skip.has(name)) continue
    const writer = new AttributeWriter(name, attribute.kind, vertIndices.length)
    vertIndices.forEach((v, i) => writer.set(i, readItem(attribute, v)))
    target.domains.point.attributes[name] = writer.buffer()
  }
}

export function meshEdgesToCurves(mesh: GeoState, edgeSelection: boolean[]): GeoState {
  const vertsNum = mesh.domains.point.count
  const allEdges = mesh.topology?.edgePointIndices ?? new Uint32Array()
  const edges: Array<[number, number]> = []
  for (let e = 0; e < allEdges.length / 2; e += 1) {
    if (edgeSelection[e]) edges.push([allEdges[e * 2], allEdges[e * 2 + 1]])
  }
  const counts = new Array<number>(vertsNum).fill(0)
  for (const [a, b] of edges) {
    counts[a] += 1
    counts[b] += 1
  }
  const offsets = new Array<number>(vertsNum + 1).fill(0)
  for (let i = 0; i < vertsNum; i += 1) offsets[i + 1] = offsets[i] + counts[i]
  const used = new Array<number>(vertsNum).fill(0)
  const neighbors = new Array<number>(edges.length * 2).fill(0)
  for (const [a, b] of edges) {
    neighbors[offsets[a] + used[a]] = b
    neighbors[offsets[b] + used[b]] = a
    used[a] += 1
    used[b] += 1
  }
  const size = (v: number) => offsets[v + 1] - offsets[v]
  const vertIndices: number[] = []
  const curveOffsets: number[] = []
  const unused = used
  for (let start = 0; start < vertsNum; start += 1) {
    if (size(start) === 2 || unused[start] === 0) continue
    for (let k = offsets[start]; k < offsets[start + 1]; k += 1) {
      let current = start
      let next = neighbors[k]
      if (unused[next] === 0) continue
      curveOffsets.push(vertIndices.length)
      vertIndices.push(current)
      for (;;) {
        const last = current
        current = next
        vertIndices.push(current)
        unused[current] -= 1
        unused[last] -= 1
        if (size(current) !== 2) break
        const a = neighbors[offsets[current]]
        const b = neighbors[offsets[current] + 1]
        next = last === a ? b : a
      }
    }
  }
  const cyclicStart = curveOffsets.length
  for (let start = 0; start < vertsNum; start += 1) {
    if (unused[start] !== 2) continue
    let current = start
    let next = neighbors[offsets[current]]
    curveOffsets.push(vertIndices.length)
    vertIndices.push(current)
    while (next !== start) {
      const last = current
      current = next
      vertIndices.push(current)
      unused[current] -= 1
      unused[last] -= 1
      const a = neighbors[offsets[current]]
      const b = neighbors[offsets[current] + 1]
      next = last === a ? b : a
    }
  }
  const splines: NewSpline[] = curveOffsets.map((start, i) => ({
    count: (i + 1 < curveOffsets.length ? curveOffsets[i + 1] : vertIndices.length) - start,
    cyclic: i >= cyclicStart,
  }))
  const positions = mesh.domains.point.attributes.position
  const flatPositions = new Float32Array(vertIndices.length * 3)
  vertIndices.forEach((v, i) => flatPositions.set(readItem(positions, v), i * 3))
  const result = createCurves(`${mesh.label} Curve`, splines, flatPositions)
  gatherPointAttributes(result, mesh, vertIndices, new Set(["normal"]))
  return result
}

export function meshFacesToCurves(mesh: GeoState, faceSelection: boolean[]): GeoState {
  const topology = mesh.topology
  const faceOffsets = topology?.faceOffsets ?? new Uint32Array()
  const cornerVerts = topology?.cornerPointIndices ?? new Uint32Array()
  const corners: number[] = []
  const splines: NewSpline[] = []
  for (let f = 0; f < faceOffsets.length; f += 1) {
    if (!faceSelection[f]) continue
    const start = faceOffsets[f]
    const end = f + 1 < faceOffsets.length ? faceOffsets[f + 1] : cornerVerts.length
    for (let c = start; c < end; c += 1) corners.push(c)
    splines.push({ count: end - start, cyclic: true })
  }
  const vertIndices = corners.map((c) => cornerVerts[c])
  const positions = mesh.domains.point.attributes.position
  const flatPositions = new Float32Array(vertIndices.length * 3)
  vertIndices.forEach((v, i) => flatPositions.set(readItem(positions, v), i * 3))
  const result = createCurves(`${mesh.label} Curve`, splines, flatPositions)
  gatherPointAttributes(result, mesh, vertIndices, new Set(["normal"]))
  for (const [name, attribute] of Object.entries(mesh.domains.corner.attributes)) {
    if (name === "point_index" || name === "face_index") continue
    const writer = new AttributeWriter(name, attribute.kind, corners.length)
    corners.forEach((c, i) => writer.set(i, readItem(attribute, c)))
    result.domains.point.attributes[name] = writer.buffer()
  }
  return result
}

// ---------------------------------------------------------------------------
// Generic point-domain rebuild used by subdivide / fillet / trim / reverse
// ---------------------------------------------------------------------------

/** Attributes copied generically (positions and bezier data are handled by the caller). */
function genericPointAttributes(state: GeoState, extraSkip: string[] = []) {
  const skip = new Set(["position", "handle_left", "handle_right", "handle_type_left", "handle_type_right", ...extraSkip, ...LEGACY_DROP])
  return Object.entries(state.domains.point.attributes).filter(([name]) => !skip.has(name))
}

interface RebuiltSpline {
  settings: NewSpline
  positions: Vec3[]
  handlesLeft?: Vec3[]
  handlesRight?: Vec3[]
  typesLeft?: number[]
  typesRight?: number[]
  /** For every generic attribute: produce values from the source item list. */
  generic: (src: number[][], kind: AttributeKind) => number[][]
}

function rebuildCurves(state: GeoState, label: string, rebuilt: RebuiltSpline[], skip: string[] = []): GeoState {
  const total = rebuilt.reduce((sum, r) => sum + r.positions.length, 0)
  const positions = new Float32Array(total * 3)
  let offset = 0
  for (const r of rebuilt) {
    r.positions.forEach((p, i) => positions.set(p, (offset + i) * 3))
    offset += r.positions.length
  }
  const result = createCurves(label, rebuilt.map((r) => ({ ...r.settings, count: r.positions.length })), positions)
  copyMetadata(result, state)
  const anyBezier = rebuilt.some((r) => r.settings.type === "BEZIER")
  if (anyBezier) {
    const hl = new AttributeWriter("handle_left", "vec3", total)
    const hr = new AttributeWriter("handle_right", "vec3", total)
    const tl = new AttributeWriter("handle_type_left", "int", total)
    const tr = new AttributeWriter("handle_type_right", "int", total)
    offset = 0
    for (const r of rebuilt) {
      for (let i = 0; i < r.positions.length; i += 1) {
        if (r.handlesLeft) hl.set(offset + i, r.handlesLeft[i])
        if (r.handlesRight) hr.set(offset + i, r.handlesRight[i])
        if (r.typesLeft) tl.set(offset + i, [r.typesLeft[i]])
        if (r.typesRight) tr.set(offset + i, [r.typesRight[i]])
      }
      offset += r.positions.length
    }
    for (const w of [hl, hr, tl, tr]) result.domains.point.attributes[w.name] = w.buffer()
    markHandlesBaked(result)
  }
  for (const [name, attribute] of genericPointAttributes(state, skip)) {
    const writer = new AttributeWriter(name, attribute.kind, total)
    offset = 0
    rebuilt.forEach((r, i) => {
      const spline = state.curves![i]
      const values = r.generic(pointItems(state, attribute, spline), attribute.kind)
      values.forEach((v, k) => writer.set(offset + k, finalizeItem(attribute.kind, v)))
      offset += r.positions.length
    })
    result.domains.point.attributes[name] = writer.buffer()
  }
  return result
}

function unchanged(state: GeoState, i: number): RebuiltSpline {
  const spline = state.curves![i]
  const data = splineData(state, i)
  const isBezier = data.type === "BEZIER"
  const attrs = state.domains.point.attributes
  const range = Array.from({ length: spline.count }, (_, k) => spline.start + k)
  return {
    settings: splineSettings(spline, spline.count),
    positions: data.positions,
    handlesLeft: isBezier ? range.map((p) => readVec3(attrs.handle_left, p)) : undefined,
    handlesRight: isBezier ? range.map((p) => readVec3(attrs.handle_right, p)) : undefined,
    typesLeft: isBezier ? data.typesLeft : undefined,
    typesRight: isBezier ? data.typesRight : undefined,
    generic: (src) => src,
  }
}

function linearSegment(a: number[], b: number[], size: number, out: number[][]) {
  out.push(a.slice())
  const step = 1 / size
  for (let i = 1; i < size; i += 1) out.push(a.map((x, k) => x + (b[k] - x) * i * step))
}

// --- Subdivide ---

function alignedOrFree(type: number) {
  if (type === HANDLE_AUTO) return HANDLE_ALIGN
  if (type === HANDLE_VECTOR) return HANDLE_FREE
  return type
}

export function subdivideCurves(state: GeoState, cuts: number[], selection: boolean[]): GeoState {
  const rebuilt = (state.curves ?? []).map((spline, i): RebuiltSpline => {
    if (!selection[i]) return unchanged(state, i)
    const data = splineData(state, i)
    const n = spline.count
    const counts = new Array<number>(n).fill(1)
    if (n > 1) {
      for (let k = 0; k < n; k += 1) counts[k] = Math.max(Math.round(cuts[spline.start + k] ?? 0), 0) + 1
      if (!spline.cyclic) counts[n - 1] = 1
    }
    const offsets = [0]
    for (const c of counts) offsets.push(offsets[offsets.length - 1] + c)
    const linear = (src: number[][]) => {
      const out: number[][] = []
      for (let k = 0; k < n - 1; k += 1) linearSegment(src[k], src[k + 1], counts[k], out)
      linearSegment(src[n - 1], src[0], counts[n - 1], out)
      return out
    }
    if (data.type === "CATMULL_ROM") {
      const generic = (src: number[][]) => {
        const dst: number[][] = new Array(offsets[n])
        catmullRomToEvaluated(src, spline.cyclic, (seg) => [offsets[seg], counts[seg]], dst)
        return dst
      }
      return { settings: splineSettings(spline, offsets[n]), positions: generic(data.positions as number[][]) as Vec3[], generic }
    }
    if (data.type !== "BEZIER") {
      return { settings: splineSettings(spline, offsets[n]), positions: linear(data.positions as number[][]) as Vec3[], generic: linear }
    }
    const total = offsets[n]
    const pos: Vec3[] = new Array(total)
    const hl: Vec3[] = new Array(total).fill([0, 0, 0])
    const hr: Vec3[] = new Array(total).fill([0, 0, 0])
    const tl: number[] = new Array(total).fill(0)
    const tr: number[] = new Array(total).fill(0)
    const segment = (k: number, next: number, nextStart: number) => {
      const start = offsets[k]
      const size = counts[k]
      const typePrev = data.typesRight[k]
      const typeNext = data.typesLeft[next]
      if (segmentIsVector(typePrev, typeNext)) {
        const tmp: number[][] = []
        linearSegment(data.positions[k], data.positions[next], size, tmp)
        tmp.forEach((p, j) => (pos[start + j] = p as Vec3))
        tr[start] = HANDLE_VECTOR
        tl[nextStart] = HANDLE_VECTOR
        for (let j = 1; j < size; j += 1) {
          tl[start + j] = HANDLE_VECTOR
          tr[start + j] = HANDLE_VECTOR
        }
        return
      }
      pos[start] = data.positions[k]
      let segStart = data.positions[k]
      let hPrev = data.handlesRight[k]
      let hNext = data.handlesLeft[next]
      const segEnd = data.positions[next]
      for (let j = 0; j < size - 1; j += 1) {
        const ins = bezierInsert(segStart, hPrev, hNext, segEnd, 1 / (size - j))
        hr[start + j] = ins.handlePrev
        hl[start + j + 1] = ins.leftHandle
        pos[start + j + 1] = ins.position
        segStart = ins.position
        hPrev = ins.rightHandle
        hNext = ins.handleNext
      }
      hr[start + size - 1] = hPrev
      hl[nextStart] = hNext
      tr[start] = alignedOrFree(typePrev)
      tl[nextStart] = alignedOrFree(typeNext)
      for (let j = 1; j < size; j += 1) {
        tl[start + j] = HANDLE_ALIGN
        tr[start + j] = HANDLE_ALIGN
      }
    }
    for (let k = 0; k < n - 1; k += 1) segment(k, k + 1, offsets[k + 1])
    if (spline.cyclic) {
      segment(n - 1, 0, 0)
    } else {
      pos[total - 1] = data.positions[n - 1]
      tl[0] = data.typesLeft[0]
      tr[total - 1] = data.typesRight[n - 1]
      hl[0] = data.handlesLeft[0]
      hr[total - 1] = data.handlesRight[n - 1]
    }
    calculateAutoHandles(spline.cyclic, tl, tr, pos, hl, hr)
    return { settings: splineSettings(spline, total), positions: pos, handlesLeft: hl, handlesRight: hr, typesLeft: tl, typesRight: tr, generic: linear }
  })
  return rebuildCurves(state, `${state.label} Subdivided`, rebuilt, ["nurbs_weight"].filter(() => false))
}

// --- Fillet ---

function limitRadius(
  posPrev: Vec3, pos: Vec3, posNext: Vec3,
  anglePrev: number, angle: number, angleNext: number,
  rPrev: number, r: number, rNext: number,
) {
  const displacement = r * Math.tan(angle / 2)
  const dPrev = rPrev * Math.tan(anglePrev / 2)
  const segPrev = dist(pos, posPrev)
  const totalPrev = dPrev + displacement
  const fPrev = Math.min(1, Math.max(0, totalPrev === 0 ? 0 : segPrev / totalPrev))
  const dNext = rNext * Math.tan(angleNext / 2)
  const segNext = dist(pos, posNext)
  const totalNext = dNext + displacement
  const fNext = Math.min(1, Math.max(0, totalNext === 0 ? 0 : segNext / totalNext))
  return r * Math.min(fPrev, fNext)
}

export function filletCurves(
  state: GeoState,
  radiusInput: number[],
  countInput: number[] | null,
  limit: boolean,
  bezierMode: boolean,
): GeoState {
  const anyBezier = hasCurveType(state, "BEZIER")
  const rebuilt = (state.curves ?? []).map((spline, ci): RebuiltSpline => {
    const data = splineData(state, ci)
    const n = spline.count
    const src = data.positions
    const counts = new Array<number>(n).fill(0).map((_, k) => Math.max(countInput ? Math.round(countInput[spline.start + k]) : 1, 0) + 1)
    if (!spline.cyclic) {
      counts[0] = 1
      counts[n - 1] = 1
    }
    for (let k = 0; k < n; k += 1) if (radiusInput[spline.start + k] === 0) counts[k] = 1
    const offsets = [0]
    for (const c of counts) offsets.push(offsets[offsets.length - 1] + c)
    const directions: Vec3[] = []
    for (let k = 0; k < n - 1; k += 1) directions.push(normalize(sub(src[k + 1], src[k])))
    directions.push(normalize(sub(src[0], src[n - 1])))
    const angles: number[] = new Array(n)
    angles[0] = Math.PI - angleBetween(scale(directions[n - 1], -1), directions[0])
    for (let k = 1; k < n; k += 1) angles[k] = Math.PI - angleBetween(scale(directions[k - 1], -1), directions[k])
    const input = radiusInput.slice(spline.start, spline.start + n)
    let radii = input
    if (limit) {
      radii = new Array(n).fill(0)
      if (spline.cyclic) {
        for (let k = 0; k < n; k += 1) {
          const p = (k - 1 + n) % n
          const q = (k + 1) % n
          radii[k] = limitRadius(src[p], src[k], src[q], angles[p], angles[k], angles[q], input[p], input[k], input[q])
        }
      } else {
        for (let k = 1; k < n - 1; k += 1) {
          radii[k] = limitRadius(
            src[k - 1], src[k], src[k + 1], angles[k - 1], angles[k], angles[k + 1],
            k - 1 === 0 ? 0 : input[k - 1], input[k], k + 1 === n - 1 ? 0 : input[k + 1],
          )
        }
      }
    }
    const total = offsets[n]
    const pos: Vec3[] = new Array(total)
    for (let k = 0; k < n; k += 1) {
      const start = offsets[k]
      const size = counts[k]
      if (size === 1) {
        pos[start] = src[k]
        continue
      }
      const prevK = k === 0 ? n - 1 : k - 1
      const angle = angles[k]
      const radius = radii[k]
      const displacement = radius * Math.tan(angle / 2)
      const prevDir = scale(directions[prevK], -1)
      const nextDir = directions[k]
      const arcStart = add(src[k], scale(prevDir, displacement))
      const arcEnd = add(src[k], scale(nextDir, displacement))
      pos[start] = arcStart
      pos[start + size - 1] = arcEnd
      if (size <= 2) continue
      const axis = scale(normalize(cross(prevDir, nextDir)), -1)
      const centerDir = normalize(mix(nextDir, prevDir, 0.5))
      const centerDist = Math.sqrt(radius * radius + displacement * displacement)
      const center = add(src[k], scale(centerDir, centerDist))
      const segAngle = angle / (size - 1)
      for (let j = 1; j < size - 1; j += 1) {
        pos[start + j] = add(center, rotateAroundAxis(sub(arcStart, center), axis, segAngle * j))
      }
    }
    const generic = (values: number[][]) => {
      const out: number[][] = []
      values.forEach((v, k) => {
        for (let j = 0; j < counts[k]; j += 1) out.push(v.slice())
      })
      return out
    }
    const result: RebuiltSpline = { settings: splineSettings(spline, total), positions: pos, generic }
    if (anyBezier) {
      const attrs = state.domains.point.attributes
      const range = Array.from({ length: n }, (_, k) => spline.start + k)
      const srcL = range.map((p) => readVec3(attrs.handle_left, p))
      const srcR = range.map((p) => readVec3(attrs.handle_right, p))
      const srcTL = range.map((p) => Number(attrs.handle_type_left?.data[p] ?? 0))
      const srcTR = range.map((p) => Number(attrs.handle_type_right?.data[p] ?? 0))
      const hl: Vec3[] = new Array(total).fill([0, 0, 0])
      const hr: Vec3[] = new Array(total).fill([0, 0, 0])
      const tl: number[] = new Array(total).fill(0)
      const tr: number[] = new Array(total).fill(0)
      const last = total - 1
      for (let k = 0; k < n; k += 1) {
        const start = offsets[k]
        const size = counts[k]
        if (size === 1) {
          hl[start] = srcL[k]
          hr[start] = srcR[k]
          tl[start] = srcTL[k]
          tr[start] = srcTR[k]
          continue
        }
        const a = start
        const b = start + size - 1
        const iPrev = a === 0 ? last : a - 1
        const iNext = b === last ? 0 : b + 1
        if (bezierMode) {
          const prevK = k === 0 ? n - 1 : k - 1
          hl[a] = calculateVectorHandle(pos[a], pos[iPrev])
          hr[b] = calculateVectorHandle(pos[b], pos[iNext])
          tl[a] = HANDLE_VECTOR
          tr[b] = HANDLE_VECTOR
          const handleLength = (4 / 3) * radii[k] * Math.tan(angles[k] / 4)
          hr[a] = sub(pos[a], scale(scale(directions[prevK], -1), handleLength))
          hl[b] = sub(pos[b], scale(directions[k], handleLength))
          tr[a] = HANDLE_ALIGN
          tl[b] = HANDLE_ALIGN
        } else {
          for (let j = a; j <= b; j += 1) {
            tl[j] = HANDLE_VECTOR
            tr[j] = HANDLE_VECTOR
          }
          hl[a] = calculateVectorHandle(pos[a], pos[iPrev])
          hr[b] = calculateVectorHandle(pos[b], pos[iNext])
          for (let j = a + 1; j < b; j += 1) {
            hr[j] = calculateVectorHandle(pos[j], pos[j - 1])
            hl[j] = calculateVectorHandle(pos[j], pos[j + 1])
          }
        }
      }
      result.handlesLeft = hl
      result.handlesRight = hr
      result.typesLeft = tl
      result.typesRight = tr
    }
    return result
  })
  return rebuildCurves(state, `${state.label} Filleted`, rebuilt)
}

// --- Reverse ---

export function reverseCurves(state: GeoState, selection: boolean[]): GeoState {
  const rebuilt = (state.curves ?? []).map((_spline, i): RebuiltSpline => {
    const base = unchanged(state, i)
    if (!selection[i]) return base
    const rev = <T>(a: T[] | undefined) => (a ? a.slice().reverse() : undefined)
    return {
      settings: base.settings,
      positions: rev(base.positions)!,
      handlesLeft: rev(base.handlesRight),
      handlesRight: rev(base.handlesLeft),
      typesLeft: rev(base.typesRight),
      typesRight: rev(base.typesLeft),
      generic: (src) => src.slice().reverse(),
    }
  })
  return rebuildCurves(state, `${state.label} Reversed`, rebuilt)
}

// --- Trim (geometry/intern/trim_curves.cc) ---

interface CurvePoint {
  index: number
  next: number
  parameter: number
}

const isControlPoint = (p: CurvePoint) => p.parameter === 0 || p.parameter === 1

function curvePointLess(a: CurvePoint, b: CurvePoint) {
  if (a.index === b.index) return a.parameter < b.parameter
  return a.next < b.next && !(a.next === b.index && a.parameter === 1 && b.parameter === 0)
}

interface CyclicRange {
  start: number
  end: number
  size: number
  cycles: number
}

function rangeBetween(start: CurvePoint, end: CurvePoint, size: number): CyclicRange {
  const startIndex = start.parameter === 0 ? start.index : start.next
  let endIndex = end.parameter === 0 ? end.index : end.next
  let cycles: number
  if (isControlPoint(end)) {
    endIndex += 1
    if (endIndex === size) endIndex = 0
    cycles = endIndex <= startIndex ? 1 : 0
  } else {
    cycles = curvePointLess(end, start) || endIndex < startIndex ? 1 : 0
  }
  return { start: startIndex, end: endIndex, size, cycles }
}

function rangeFromSize(start: number, count: number, size: number): CyclicRange {
  const untilLoop = size - start
  if (count < untilLoop) return { start, end: start + count, size, cycles: 0 }
  const remaining = count - untilLoop
  const full = Math.floor(remaining / size)
  return { start, end: remaining - full * size, size, cycles: full + 1 }
}

function rangeCount(r: CyclicRange) {
  if (r.cycles > 0) return r.size - r.start + r.end + (r.cycles - 1) * r.size
  return r.end - r.start
}

function rangeIndices(r: CyclicRange): number[] {
  const out: number[] = []
  if (r.cycles > 0) {
    for (let i = r.start; i < r.size; i += 1) out.push(i)
    for (let i = 0; i < r.end; i += 1) out.push(i)
  } else {
    for (let i = r.start; i < r.end; i += 1) out.push(i)
  }
  return out
}

function lookupUniform(lengths: number[], sample: number, cyclic: boolean, resolution: number, num: number): CurvePoint {
  const last = num - 1
  if (sample <= 0) return { index: 0, next: 1, parameter: 0 }
  if (sample >= lengths[lengths.length - 1]) {
    return cyclic ? { index: last, next: 0, parameter: 1 } : { index: last - 1, next: last, parameter: 1 }
  }
  const [ei, ef] = sampleAtLength(lengths, sample)
  const index = Math.floor(ei / resolution)
  const next = index === last ? 0 : index + 1
  return { index, next, parameter: (ef + ei) / resolution - index }
}

function lookupPolygonal(lengths: number[], sample: number, cyclic: boolean, size: number): CurvePoint {
  const last = size - 1
  if (sample <= 0) return { index: 0, next: 1, parameter: 0 }
  if (sample >= lengths[lengths.length - 1]) {
    return cyclic ? { index: last, next: 0, parameter: 1 } : { index: last - 1, next: last, parameter: 1 }
  }
  const [ei, ef] = sampleAtLength(lengths, sample)
  return { index: ei, next: ei === last ? 0 : ei + 1, parameter: ef }
}

function lookupBezier(offsets: number[], lengths: number[], sample: number, cyclic: boolean, num: number): CurvePoint {
  const last = num - 1
  if (sample <= 0) return { index: 0, next: 1, parameter: 0 }
  if (sample >= lengths[lengths.length - 1]) {
    return cyclic ? { index: last, next: 0, parameter: 1 } : { index: last - 1, next: last, parameter: 1 }
  }
  const [ei, ef] = sampleAtLength(lengths, sample)
  let left = 0
  while (left + 1 < offsets.length && offsets[left + 1] <= ei) left += 1
  const right = left === last ? 0 : left + 1
  const inSeg = ef + (ei - offsets[left])
  const segRes = offsets[left + 1] - offsets[left]
  return { index: left, next: right, parameter: Math.min(1, Math.max(0, inSeg / segRes)) }
}

export function trimCurves(state: GeoState, starts: number[], ends: number[], lengthMode: boolean, selection: boolean[]): GeoState {
  const evals = evaluateCurves(state)
  const rebuilt = (state.curves ?? []).map((spline, ci): RebuiltSpline => {
    if (!selection[ci]) return unchanged(state, ci)
    const ev = evals[ci]
    const data = ev.data
    const type = data.type
    const evaluatedMode = type === "NURBS"
    const pointCount = evaluatedMode ? ev.positions.length : spline.count
    const settings = splineSettings(spline, 0, { cyclic: false, ...(evaluatedMode ? { type: "POLY" as CurveType } : {}) })
    if (pointCount === 1) {
      const base = unchanged(state, ci)
      return { ...base, settings, positions: [ev.positions[0] ?? data.positions[0]], generic: (src) => [src[0]] }
    }
    const cyclic = spline.cyclic
    const lengths = evaluatedLengths(ev)
    const total = lengths[lengths.length - 1]
    const clampLen = (v: number) => Math.min(total, Math.max(0, lengthMode ? v : v * total))
    const startLength = clampLen(starts[ci])
    let endLength: number
    let equal: boolean
    if (cyclic) {
      endLength = clampLen(ends[ci])
      const cs = startLength === total ? 0 : startLength
      const ce = endLength === total ? 0 : endLength
      equal = cs === ce
    } else {
      endLength = ends[ci] <= starts[ci] ? startLength : clampLen(ends[ci])
      equal = startLength === endLength
    }
    const lookup = (sample: number): CurvePoint => {
      if (type === "CATMULL_ROM") return lookupUniform(lengths, sample, cyclic, data.resolution, pointCount)
      if (type === "BEZIER") {
        const offsets = ev.bezierOffsets!
        const hasVector = ev.positions.length - (cyclic ? 0 : 1) !== segmentsNum(pointCount, cyclic) * data.resolution
        return hasVector
          ? lookupBezier(offsets, lengths, sample, cyclic, pointCount)
          : lookupUniform(lengths, sample, cyclic, data.resolution, pointCount)
      }
      return lookupPolygonal(lengths, sample, cyclic, pointCount)
    }
    const startPoint = lookup(startLength)
    let endPoint: CurvePoint
    let range: CyclicRange
    let count: number
    if (equal) {
      endPoint = startPoint
      if (endLength <= startLength) {
        count = 1
        if (isControlPoint(startPoint)) {
          range = rangeFromSize(startPoint.parameter === 1 ? startPoint.next : startPoint.index, 1, pointCount)
        } else {
          range = { start: 0, end: 0, size: pointCount, cycles: 0 }
        }
      } else {
        const r = rangeBetween(startPoint, endPoint, pointCount)
        range = { ...r, cycles: r.cycles + 1 }
        count = 1 + (isControlPoint(startPoint) ? 0 : 1) + pointCount
      }
    } else {
      endPoint = lookup(endLength)
      range = rangeBetween(startPoint, endPoint, pointCount)
      count = rangeCount(range) + (isControlPoint(startPoint) ? 0 : 1) + (isControlPoint(endPoint) ? 0 : 1)
    }

    const sampleLinear = (src: number[][]): number[][] => {
      const out: number[][] = []
      const lerp = (p: CurvePoint) => src[p.index].map((x, k) => x + (src[p.next][k] - x) * p.parameter)
      if (!isControlPoint(startPoint)) out.push(lerp(startPoint))
      for (const i of rangeIndices(range)) out.push(src[i].slice())
      if (count === 1) return out.slice(0, 1)
      if (!isControlPoint(endPoint)) out.push(lerp(endPoint))
      return out
    }
    const sampleCatmull = (src: number[][]): number[][] => {
      const n = src.length
      const interp = (p: CurvePoint) => {
        const i0 = p.index === 0 ? (cyclic ? n - 1 : 0) : p.index - 1
        let i3 = p.next + 1
        if (i3 === n) i3 = cyclic ? 0 : p.next
        return catmullInterpolate(src[i0], src[p.index], src[p.next], src[i3], p.parameter)
      }
      const out: number[][] = []
      if (!isControlPoint(startPoint)) out.push(interp(startPoint))
      for (const i of rangeIndices(range)) out.push(src[i].slice())
      if (count === 1) return out.slice(0, 1)
      if (!isControlPoint(endPoint)) out.push(interp(endPoint))
      return out
    }

    if (evaluatedMode) {
      return {
        settings,
        positions: sampleLinear(ev.positions as number[][]) as Vec3[],
        generic: (src) => sampleLinear(interpolateToEvaluated(ev, src)),
      }
    }
    if (type === "CATMULL_ROM") {
      return { settings, positions: sampleCatmull(data.positions as number[][]) as Vec3[], generic: sampleCatmull }
    }
    if (type === "POLY") {
      return { settings, positions: sampleLinear(data.positions as number[][]) as Vec3[], generic: sampleLinear }
    }
    // Bezier
    const sp = data.positions
    const sl = data.handlesLeft
    const sr = data.handlesRight
    const stl = data.typesLeft
    const str = data.typesRight
    const pos: Vec3[] = []
    const hl: Vec3[] = []
    const hr: Vec3[] = []
    const tl: number[] = []
    const tr: number[] = []
    const r = range
    let startInsert: BezierInsertion | null = null
    let startTrimmed = false
    if (!isControlPoint(startPoint)) {
      startInsert = bezierInsert(sp[startPoint.index], sr[startPoint.index], sl[startPoint.next], sp[startPoint.next], startPoint.parameter)
      pos.push(startInsert.position)
      hl.push(startInsert.leftHandle)
      hr.push(startInsert.rightHandle)
      tl.push(stl[startPoint.index])
      tr.push(str[startPoint.index])
      startTrimmed = true
    }
    void r
    for (const i of rangeIndices(range)) {
      pos.push(sp[i])
      hl.push(sl[i])
      hr.push(sr[i])
      tl.push(stl[i])
      tr.push(str[i])
    }
    if (count > 1) {
      if (startTrimmed) hl[1] = startInsert!.handleNext
      if (endPoint.parameter === 0) {
        if (endPoint.index === startPoint.index) {
          if (startPoint.parameter === 0) {
            hl[0] = pos[0]
            hr[hr.length - 1] = pos[0]
          } else if (startPoint.parameter !== 1) {
            hr[hr.length - 1] = startInsert!.handlePrev
          }
        }
      } else if (endPoint.parameter === 1) {
        if (endPoint.next === startPoint.index) {
          if (startPoint.parameter === 0) {
            hl[0] = pos[0]
            hr[hr.length - 1] = pos[0]
          } else if (startPoint.parameter !== 1) {
            hr[hr.length - 1] = startInsert!.handlePrev
          }
        }
      } else {
        let endInsert: BezierInsertion
        const di = pos.length
        if (startPoint.index === endPoint.index && startPoint.parameter < 1) {
          if (startPoint.parameter > endPoint.parameter) {
            endInsert = bezierInsert(pos[di - 1], startInsert!.handlePrev, startInsert!.leftHandle, startInsert!.position, endPoint.parameter / startPoint.parameter)
            hl[0] = endInsert.handleNext
          } else {
            const parameter = (endPoint.parameter - startPoint.parameter) / (1 - startPoint.parameter)
            const handleNext = startPoint.parameter === 0 ? sl[endPoint.next] : startInsert!.handleNext
            endInsert = bezierInsert(pos[di - 1], hr[di - 1], handleNext, sp[endPoint.next], parameter)
          }
        } else {
          endInsert = bezierInsert(sp[endPoint.index], sr[endPoint.index], sl[endPoint.next], sp[endPoint.next], endPoint.parameter)
          if (
            (startPoint.parameter >= endPoint.parameter && endPoint.index === startPoint.index) ||
            (startPoint.parameter === 0 && endPoint.next === startPoint.index)
          ) {
            hl[0] = endInsert.handleNext
          }
        }
        hr[di - 1] = endInsert.handlePrev
        tr[di - 1] = stl[endPoint.index]
        pos[di] = endInsert.position
        hl[di] = endInsert.leftHandle
        hr[di] = endInsert.rightHandle
        tl[di] = stl[endPoint.next]
        tr[di] = str[endPoint.next]
      }
    }
    return {
      settings,
      positions: pos.slice(0, count),
      handlesLeft: hl.slice(0, count),
      handlesRight: hr.slice(0, count),
      typesLeft: tl.slice(0, count),
      typesRight: tr.slice(0, count),
      generic: sampleLinear,
    }
  })
  return rebuildCurves(state, `${state.label} Trimmed`, rebuilt, ["nurbs_weight"])
}

// ---------------------------------------------------------------------------
// Per-point curve fields
// ---------------------------------------------------------------------------

/** Spline Parameter node outputs per control point. */
export function pointLengths(state: GeoState, factor: boolean): number[] {
  const evals = evaluateCurves(state)
  const result = new Array<number>(state.domains.point.count).fill(0)
  ;(state.curves ?? []).forEach((spline, ci) => {
    const ev = evals[ci]
    const lengths = evaluatedLengths(ev)
    const n = spline.count
    const out = new Array<number>(n).fill(0)
    const lastLen = lengths.length ? lengths[lengths.length - 1] : 0
    let total = lastLen
    switch (curveType(spline)) {
      case "CATMULL_ROM":
        for (let i = 0; i < n - 1; i += 1) out[i + 1] = lengths[ev.data.resolution * (i + 1) - 1]
        break
      case "POLY":
        for (let i = 0; i < n - 1; i += 1) out[i + 1] = lengths[i]
        break
      case "BEZIER": {
        const offsets = ev.bezierOffsets!
        for (let i = 0; i < n - 1; i += 1) out[i + 1] = lengths[offsets[i + 1] - 1]
        break
      }
      case "NURBS": {
        const p = ev.data.positions
        let length = 0
        for (let i = 0; i < n - 1; i += 1) {
          out[i] = length
          length += dist(p[i], p[i + 1])
        }
        out[n - 1] = length
        if (spline.cyclic) length += dist(p[0], p[n - 1])
        total = length
        break
      }
    }
    if (factor) {
      if (total > 0) {
        for (let i = 1; i < n; i += 1) out[i] /= total
      } else if (n === 1) {
        out[0] = 0
      } else {
        for (let i = 0; i < n; i += 1) out[i] = i / (n - 1)
      }
    }
    for (let i = 0; i < n; i += 1) result[spline.start + i] = out[i]
  })
  return result
}

/** Curve tangents / normals at control points (node_geo_input_tangent.cc, curve_normal_point_domain). */
export function pointTangentsOrNormals(state: GeoState, normals: boolean): Vec3[] {
  const evals = evaluateCurves(state)
  const result: Vec3[] = new Array(state.domains.point.count).fill([0, 0, 1])
  ;(state.curves ?? []).forEach((spline, ci) => {
    const ev = evals[ci]
    const values = normals ? evaluatedNormals(ev) : evaluatedTangents(ev)
    const n = spline.count
    const write = (i: number, v: Vec3) => (result[spline.start + i] = v)
    switch (curveType(spline)) {
      case "CATMULL_ROM":
        for (let i = 0; i < n; i += 1) write(i, values[ev.data.resolution * i])
        break
      case "POLY":
        for (let i = 0; i < n; i += 1) write(i, values[i])
        break
      case "BEZIER": {
        const offsets = ev.bezierOffsets!
        write(0, values[0])
        for (let i = 1; i < n; i += 1) write(i, values[offsets[i]])
        break
      }
      case "NURBS": {
        const tangents = polyTangents(ev.data.positions, spline.cyclic)
        const out = !normals
          ? tangents
          : ev.data.normalMode === 1
            ? normalsZUp(tangents)
            : ev.data.normalMode === 0
              ? normalsMinimumTwist(tangents, spline.cyclic)
              : (ev.data.customNormals ?? tangents.map(() => [0, 0, 1] as Vec3))
        out.forEach((v, i) => write(i, v))
        break
      }
    }
  })
  return result
}

export interface CurveSample {
  position: Vec3
  tangent: Vec3
  normal: Vec3
  segment: [number, number]
}

/** Sample Curve node on one curve at an absolute length. */
export function sampleCurveAtLength(ev: EvaluatedSpline, length: number): CurveSample | null {
  const positions = ev.positions
  if (positions.length === 1) {
    return { position: positions[0], tangent: evaluatedTangents(ev)[0], normal: evaluatedNormals(ev)[0], segment: [0, 0] }
  }
  const lengths = evaluatedLengths(ev)
  if (lengths.length === 0) return null
  const total = lengths[lengths.length - 1]
  const [index, factor] = sampleAtLength(lengths, Math.min(total, Math.max(0, length)))
  const pick = (values: Vec3[]) => {
    const a = values[index]
    const b = index === values.length - 1 ? values[0] : values[index + 1]
    return mix(a, b, factor)
  }
  return {
    position: pick(positions),
    tangent: normalize(pick(evaluatedTangents(ev))),
    normal: normalize(pick(evaluatedNormals(ev))),
    segment: [index, factor],
  }
}

// ---------------------------------------------------------------------------
// Curve-domain field evaluation
// ---------------------------------------------------------------------------

const proxySources = new WeakMap<GeoState, GeoState>()
const proxyCache = new WeakMap<GeoState, { key: unknown; proxy: GeoState }>()

/**
 * The runtime has no curve domain, so curve-domain fields are evaluated on a proxy
 * geometry with one "point" per curve whose attributes are the curve-averaged point
 * attributes (Blender's point -> curve domain adaptation). Curve-aware fields
 * recognize the proxy through `curveDomainSource`.
 */
export function curveDomainProxy(state: GeoState): GeoState {
  const key = state.domains.point.attributes.position?.data
  const cached = proxyCache.get(state)
  if (cached && cached.key === key && proxySources.get(cached.proxy) === state) return cached.proxy
  const proxy = createEmptyGeoState(`${state.label} Curves`)
  proxy.kind = "curve"
  const splines = state.curves ?? []
  proxy.curves = splines.map((spline, i) => ({ ...spline, start: i, count: 1 }))
  proxy.domains.point.count = splines.length
  for (const [name, attribute] of Object.entries(state.domains.point.attributes)) {
    const size = attribute.itemSize
    const data = newArray(attribute.kind, splines.length * size)
    splines.forEach((spline, i) => {
      if (attribute.kind === "bool") {
        let all = 1
        for (let p = 0; p < spline.count; p += 1) if (!attribute.data[spline.start + p]) all = 0
        data[i] = all
        return
      }
      for (let k = 0; k < size; k += 1) {
        let sum = 0
        for (let p = 0; p < spline.count; p += 1) sum += Number(attribute.data[(spline.start + p) * size + k])
        const mean = spline.count ? sum / spline.count : 0
        data[i * size + k] = attribute.kind === "int" ? Math.round(mean) : mean
      }
    })
    proxy.domains.point.attributes[name] = { ...attribute, data }
  }
  proxySources.set(proxy, state)
  proxyCache.set(state, { key, proxy })
  return proxy
}

export function curveDomainSource(state: GeoState | null | undefined): GeoState | undefined {
  return state ? proxySources.get(state) : undefined
}

/** Evaluates a field once per curve, in curve-domain context. */
export function evaluateOnCurves<T>(field: { evaluate: (index: number, context: { state: GeoState | null; domain: "point" }) => T }, state: GeoState): T[] {
  const proxy = curveDomainProxy(state)
  const context = { state: proxy, domain: "point" as const }
  return (state.curves ?? []).map((_, i) => field.evaluate(i, context))
}
