/**
 * Exact port of Blender's Voronoi texture (blenlib/intern/noise.cc "Voronoi Noise" section and
 * nodes/shader/nodes/node_shader_tex_voronoi.cc multi-functions), 1D-4D, float32 via Math.fround.
 *
 * 1D hashes floats (hash_float_to_float*), 2D-4D hash integer cells with the PCG hashes.
 * Cell loops run i fastest, then j, k, u (same order as Blender; matters for ties and Smooth F1).
 */
import { hashFloatToFloat, hashFloatToFloat3 } from "./noise"
import type { Vec3 } from "../types"

const f = Math.fround
const FLT_MAX = 3.4028234663852886e38

export type VoronoiFeature = "F1" | "F2" | "SMOOTH_F1" | "DISTANCE_TO_EDGE" | "N_SPHERE_RADIUS"
export type VoronoiMetric = "EUCLIDEAN" | "MANHATTAN" | "CHEBYCHEV" | "MINKOWSKI"

export interface VoronoiParams {
  scale: number
  detail: number
  roughness: number
  lacunarity: number
  smoothness: number
  exponent: number
  randomness: number
  maxDistance: number
  normalize: boolean
  feature: VoronoiFeature
  metric: VoronoiMetric
}

export interface VoronoiOutput {
  distance: number
  color: Vec3
  /** Always 4 components (x, y, z, w); unused ones are 0 (1D stores its coordinate in w). */
  position: number[]
}

/* ---- hashes ---------------------------------------------------------------------------------- */

function pcg2(x: number, y: number): number[] {
  x = (Math.imul(x, 1664525) + 1013904223) | 0
  y = (Math.imul(y, 1664525) + 1013904223) | 0
  x = (x + Math.imul(y, 1664525)) | 0
  y = (y + Math.imul(x, 1664525)) | 0
  x ^= x >> 16
  y ^= y >> 16
  x = (x + Math.imul(y, 1664525)) | 0
  y = (y + Math.imul(x, 1664525)) | 0
  return [x, y]
}

function pcg3(x: number, y: number, z: number): number[] {
  x = (Math.imul(x, 1664525) + 1013904223) | 0
  y = (Math.imul(y, 1664525) + 1013904223) | 0
  z = (Math.imul(z, 1664525) + 1013904223) | 0
  x = (x + Math.imul(y, z)) | 0
  y = (y + Math.imul(z, x)) | 0
  z = (z + Math.imul(x, y)) | 0
  x ^= x >> 16
  y ^= y >> 16
  z ^= z >> 16
  x = (x + Math.imul(y, z)) | 0
  y = (y + Math.imul(z, x)) | 0
  z = (z + Math.imul(x, y)) | 0
  return [x, y, z]
}

function pcg4(x: number, y: number, z: number, w: number): number[] {
  x = (Math.imul(x, 1664525) + 1013904223) | 0
  y = (Math.imul(y, 1664525) + 1013904223) | 0
  z = (Math.imul(z, 1664525) + 1013904223) | 0
  w = (Math.imul(w, 1664525) + 1013904223) | 0
  x = (x + Math.imul(y, w)) | 0
  y = (y + Math.imul(z, x)) | 0
  z = (z + Math.imul(x, y)) | 0
  w = (w + Math.imul(y, z)) | 0
  x ^= x >> 16
  y ^= y >> 16
  z ^= z >> 16
  w ^= w >> 16
  x = (x + Math.imul(y, w)) | 0
  y = (y + Math.imul(z, x)) | 0
  z = (z + Math.imul(x, y)) | 0
  w = (w + Math.imul(y, z)) | 0
  return [x, y, z, w]
}

const INV_INT_MAX = f(1 / f(0x7fffffff))
function intToFloat01(k: number) {
  return f(f(k & 0x7fffffff) * INV_INT_MAX)
}

/** hash_intN_to_floatN for N = 2..4 (cell -> point offset in [0, 1)^N). */
function hashCellToPoint(cell: number[]): number[] {
  switch (cell.length) {
    case 2:
      return pcg2(cell[0], cell[1]).map(intToFloat01)
    case 3:
      return pcg3(cell[0], cell[1], cell[2]).map(intToFloat01)
    default:
      return pcg4(cell[0], cell[1], cell[2], cell[3]).map(intToFloat01)
  }
}

/** hash_intN_to_float3 (cell color) for N = 2..4. */
function hashCellToColor(cell: number[]): Vec3 {
  switch (cell.length) {
    case 2: {
      const h = pcg3(cell[0], cell[1], 0)
      return [intToFloat01(h[0]), intToFloat01(h[1]), intToFloat01(h[2])]
    }
    case 3: {
      const h = pcg3(cell[0], cell[1], cell[2])
      return [intToFloat01(h[0]), intToFloat01(h[1]), intToFloat01(h[2])]
    }
    default: {
      const h = pcg4(cell[0], cell[1], cell[2], cell[3])
      return [intToFloat01(h[0]), intToFloat01(h[1]), intToFloat01(h[2])]
    }
  }
}

/* ---- distances ------------------------------------------------------------------------------- */

function voronoiDistance(a: number[], b: number[], params: VoronoiParams): number {
  const n = a.length
  if (n === 1) {
    return Math.abs(f(b[0] - a[0]))
  }
  switch (params.metric) {
    case "MANHATTAN": {
      let sum = 0
      for (let i = 0; i < n; i += 1) sum = f(sum + Math.abs(f(a[i] - b[i])))
      return sum
    }
    case "CHEBYCHEV": {
      let max = 0
      for (let i = 0; i < n; i += 1) max = Math.max(max, Math.abs(f(a[i] - b[i])))
      return max
    }
    case "MINKOWSKI": {
      let sum = 0
      for (let i = 0; i < n; i += 1) sum = f(sum + f(Math.pow(Math.abs(f(a[i] - b[i])), params.exponent)))
      return f(Math.pow(sum, f(1 / params.exponent)))
    }
    default:
      return f(Math.sqrt(lengthSquared(sub(a, b))))
  }
}

function voronoiDistanceBound(a: number[], b: number[], params: VoronoiParams) {
  if (params.metric === "EUCLIDEAN") {
    return lengthSquared(sub(a, b))
  }
  return voronoiDistance(a, b, params)
}

function sub(a: number[], b: number[]) {
  return a.map((x, i) => f(x - b[i]))
}

function dot(a: number[], b: number[]) {
  let sum = 0
  for (let i = 0; i < a.length; i += 1) sum = f(sum + f(a[i] * b[i]))
  return sum
}

function lengthSquared(a: number[]) {
  return dot(a, a)
}

function normalize(a: number[]) {
  const len2 = lengthSquared(a)
  if (len2 > 1.0e-35) {
    const len = f(Math.sqrt(len2))
    return a.map((x) => f(x / len))
  }
  return a.map(() => 0)
}

function mixf(a: number, b: number, t: number) {
  return f(f(f(1 - t) * a) + f(t * b))
}

function smoothstep(edge0: number, edge1: number, x: number) {
  if (x < edge0) return 0
  if (x >= edge1) return 1
  const t = f(f(x - edge0) / f(edge1 - edge0))
  return f(f(3 - f(2 * t)) * f(t * t))
}

/** Iterates cell offsets in [-r, r]^n with the first component fastest. */
function forEachOffset(n: number, r: number, fn: (offset: number[]) => void) {
  const offset = new Array<number>(n).fill(-r)
  for (;;) {
    fn(offset.slice())
    let d = 0
    while (d < n) {
      offset[d] += 1
      if (offset[d] <= r) break
      offset[d] = -r
      d += 1
    }
    if (d === n) return
  }
}

function toPosition4(position: number[]): number[] {
  switch (position.length) {
    case 1:
      return [0, 0, 0, position[0]]
    case 2:
      return [position[0], position[1], 0, 0]
    case 3:
      return [position[0], position[1], position[2], 0]
    default:
      return position.slice(0, 4)
  }
}

/* ---- 1D (float hashes) ----------------------------------------------------------------------- */

function voronoiF1_1D(params: VoronoiParams, coord: number): VoronoiOutput {
  const cellPosition = Math.floor(coord)
  const localPosition = f(coord - cellPosition)
  let minDistance = FLT_MAX
  let targetOffset = 0
  let targetPosition = 0
  for (let i = -1; i <= 1; i += 1) {
    const pointPosition = f(i + f(hashFloatToFloat(f(cellPosition + i)) * params.randomness))
    const distanceToPoint = Math.abs(f(localPosition - pointPosition))
    if (distanceToPoint < minDistance) {
      targetOffset = i
      minDistance = distanceToPoint
      targetPosition = pointPosition
    }
  }
  return {
    distance: minDistance,
    color: hashFloatToFloat3(f(cellPosition + targetOffset)),
    position: [0, 0, 0, f(targetPosition + cellPosition)],
  }
}

function voronoiSmoothF1_1D(params: VoronoiParams, coord: number): VoronoiOutput {
  const cellPosition = Math.floor(coord)
  const localPosition = f(coord - cellPosition)
  let smoothDistance = 0
  let smoothPosition = 0
  let smoothColor: Vec3 = [0, 0, 0]
  let h = -1
  for (let i = -2; i <= 2; i += 1) {
    const pointPosition = f(i + f(hashFloatToFloat(f(cellPosition + i)) * params.randomness))
    const distanceToPoint = Math.abs(f(localPosition - pointPosition))
    h =
      h === -1
        ? 1
        : smoothstep(0, 1, f(0.5 + f(f(0.5 * f(smoothDistance - distanceToPoint)) / params.smoothness)))
    let correctionFactor = f(f(params.smoothness * h) * f(1 - h))
    smoothDistance = f(mixf(smoothDistance, distanceToPoint, h) - correctionFactor)
    correctionFactor = f(correctionFactor / f(1 + f(3 * params.smoothness)))
    const cellColor = hashFloatToFloat3(f(cellPosition + i))
    const cf = correctionFactor
    smoothColor = smoothColor.map((c, k) => f(mixf(c, cellColor[k], h) - cf)) as Vec3
    smoothPosition = f(mixf(smoothPosition, pointPosition, h) - correctionFactor)
  }
  return { distance: smoothDistance, color: smoothColor, position: [0, 0, 0, f(cellPosition + smoothPosition)] }
}

function voronoiF2_1D(params: VoronoiParams, coord: number): VoronoiOutput {
  const cellPosition = Math.floor(coord)
  const localPosition = f(coord - cellPosition)
  let distanceF1 = FLT_MAX
  let distanceF2 = FLT_MAX
  let offsetF1 = 0
  let positionF1 = 0
  let offsetF2 = 0
  let positionF2 = 0
  for (let i = -1; i <= 1; i += 1) {
    const pointPosition = f(i + f(hashFloatToFloat(f(cellPosition + i)) * params.randomness))
    const distanceToPoint = Math.abs(f(localPosition - pointPosition))
    if (distanceToPoint < distanceF1) {
      distanceF2 = distanceF1
      distanceF1 = distanceToPoint
      offsetF2 = offsetF1
      offsetF1 = i
      positionF2 = positionF1
      positionF1 = pointPosition
    } else if (distanceToPoint < distanceF2) {
      distanceF2 = distanceToPoint
      offsetF2 = i
      positionF2 = pointPosition
    }
  }
  return {
    distance: distanceF2,
    color: hashFloatToFloat3(f(cellPosition + offsetF2)),
    position: [0, 0, 0, f(positionF2 + cellPosition)],
  }
}

function voronoiDistanceToEdge1D(params: VoronoiParams, coord: number) {
  const cellPosition = Math.floor(coord)
  const localPosition = f(coord - cellPosition)
  const mid = f(hashFloatToFloat(cellPosition) * params.randomness)
  const left = f(-1 + f(hashFloatToFloat(f(cellPosition - 1)) * params.randomness))
  const right = f(1 + f(hashFloatToFloat(f(cellPosition + 1)) * params.randomness))
  const dLeft = Math.abs(f(f(f(mid + left) / 2) - localPosition))
  const dRight = Math.abs(f(f(f(mid + right) / 2) - localPosition))
  return Math.min(dLeft, dRight)
}

function voronoiNSphereRadius1D(params: VoronoiParams, coord: number) {
  const cellPosition = Math.floor(coord)
  const localPosition = f(coord - cellPosition)
  let closestPoint = 0
  let closestPointOffset = 0
  let minDistance = FLT_MAX
  for (let i = -1; i <= 1; i += 1) {
    const pointPosition = f(i + f(hashFloatToFloat(f(cellPosition + i)) * params.randomness))
    const distanceToPoint = Math.abs(f(pointPosition - localPosition))
    if (distanceToPoint < minDistance) {
      minDistance = distanceToPoint
      closestPoint = pointPosition
      closestPointOffset = i
    }
  }
  minDistance = FLT_MAX
  let closestPointToClosestPoint = 0
  for (let i = -1; i <= 1; i += 1) {
    if (i === 0) continue
    const cellOffset = i + closestPointOffset
    const pointPosition = f(cellOffset + f(hashFloatToFloat(f(cellPosition + cellOffset)) * params.randomness))
    const distanceToPoint = Math.abs(f(closestPoint - pointPosition))
    if (distanceToPoint < minDistance) {
      minDistance = distanceToPoint
      closestPointToClosestPoint = pointPosition
    }
  }
  return f(Math.abs(f(closestPointToClosestPoint - closestPoint)) / 2)
}

/* ---- 2D-4D (integer cell hashes) ------------------------------------------------------------- */

interface Cells {
  cellF: number[]
  cell: number[]
  local: number[]
}

function cells(coord: number[]): Cells {
  const cellF = coord.map(Math.floor)
  return { cellF, cell: cellF.map((x) => x | 0), local: coord.map((x, i) => f(x - cellF[i])) }
}

function pointIn(c: Cells, offset: number[], randomness: number) {
  const h = hashCellToPoint(c.cell.map((x, i) => (x + offset[i]) | 0))
  return offset.map((o, i) => f(o + f(h[i] * randomness)))
}

function voronoiF1N(params: VoronoiParams, coord: number[]): VoronoiOutput {
  const c = cells(coord)
  let minDistance = FLT_MAX
  let targetOffset = coord.map(() => 0)
  let targetPosition = coord.map(() => 0)
  forEachOffset(coord.length, 1, (offset) => {
    const pointPosition = pointIn(c, offset, params.randomness)
    const d = voronoiDistanceBound(pointPosition, c.local, params)
    if (d < minDistance) {
      targetOffset = offset
      minDistance = d
      targetPosition = pointPosition
    }
  })
  return {
    distance: voronoiDistance(targetPosition, c.local, params),
    color: hashCellToColor(c.cell.map((x, i) => (x + targetOffset[i]) | 0)),
    position: toPosition4(targetPosition.map((x, i) => f(x + c.cellF[i]))),
  }
}

function voronoiSmoothF1N(params: VoronoiParams, coord: number[], calcColor: boolean): VoronoiOutput {
  const c = cells(coord)
  let smoothDistance = 0
  let smoothColor: Vec3 = [0, 0, 0]
  let smoothPosition = coord.map(() => 0)
  let h = -1
  forEachOffset(coord.length, 2, (offset) => {
    const pointPosition = pointIn(c, offset, params.randomness)
    const distanceToPoint = voronoiDistance(pointPosition, c.local, params)
    h =
      h === -1
        ? 1
        : smoothstep(0, 1, f(0.5 + f(f(0.5 * f(smoothDistance - distanceToPoint)) / params.smoothness)))
    let correctionFactor = f(f(params.smoothness * h) * f(1 - h))
    smoothDistance = f(mixf(smoothDistance, distanceToPoint, h) - correctionFactor)
    correctionFactor = f(correctionFactor / f(1 + f(3 * params.smoothness)))
    const cf = correctionFactor
    if (calcColor) {
      const cellColor = hashCellToColor(c.cell.map((x, i) => (x + offset[i]) | 0))
      smoothColor = smoothColor.map((v, k) => f(mixf(v, cellColor[k], h) - cf)) as Vec3
    }
    smoothPosition = smoothPosition.map((v, k) => f(mixf(v, pointPosition[k], h) - cf))
  })
  return {
    distance: smoothDistance,
    color: smoothColor,
    position: toPosition4(smoothPosition.map((x, i) => f(c.cellF[i] + x))),
  }
}

function voronoiF2N(params: VoronoiParams, coord: number[]): VoronoiOutput {
  const c = cells(coord)
  let distanceF1 = FLT_MAX
  let distanceF2 = FLT_MAX
  let offsetF1 = coord.map(() => 0)
  let positionF1 = coord.map(() => 0)
  let offsetF2 = coord.map(() => 0)
  let positionF2 = coord.map(() => 0)
  forEachOffset(coord.length, 1, (offset) => {
    const pointPosition = pointIn(c, offset, params.randomness)
    const d = voronoiDistance(pointPosition, c.local, params)
    if (d < distanceF1) {
      distanceF2 = distanceF1
      distanceF1 = d
      offsetF2 = offsetF1
      offsetF1 = offset
      positionF2 = positionF1
      positionF1 = pointPosition
    } else if (d < distanceF2) {
      distanceF2 = d
      offsetF2 = offset
      positionF2 = pointPosition
    }
  })
  return {
    distance: distanceF2,
    color: hashCellToColor(c.cell.map((x, i) => (x + offsetF2[i]) | 0)),
    position: toPosition4(positionF2.map((x, i) => f(x + c.cellF[i]))),
  }
}

function voronoiDistanceToEdgeN(params: VoronoiParams, coord: number[]) {
  const c = cells(coord)
  let vectorToClosest = coord.map(() => 0)
  let minDistance = FLT_MAX
  forEachOffset(coord.length, 1, (offset) => {
    const vectorToPoint = sub(pointIn(c, offset, params.randomness), c.local)
    const d = dot(vectorToPoint, vectorToPoint)
    if (d < minDistance) {
      minDistance = d
      vectorToClosest = vectorToPoint
    }
  })
  minDistance = FLT_MAX
  forEachOffset(coord.length, 1, (offset) => {
    const vectorToPoint = sub(pointIn(c, offset, params.randomness), c.local)
    const perpendicularToEdge = sub(vectorToPoint, vectorToClosest)
    if (dot(perpendicularToEdge, perpendicularToEdge) > f(0.0001)) {
      const mid = vectorToClosest.map((x, i) => f(f(x + vectorToPoint[i]) / 2))
      const distanceToEdge = dot(mid, normalize(perpendicularToEdge))
      minDistance = Math.min(minDistance, distanceToEdge)
    }
  })
  return minDistance
}

function voronoiNSphereRadiusN(params: VoronoiParams, coord: number[]) {
  const c = cells(coord)
  let closestPoint = coord.map(() => 0)
  let closestPointOffset = coord.map(() => 0)
  let minDistanceSq = FLT_MAX
  forEachOffset(coord.length, 1, (offset) => {
    const pointPosition = pointIn(c, offset, params.randomness)
    const d = lengthSquared(sub(pointPosition, c.local))
    if (d < minDistanceSq) {
      minDistanceSq = d
      closestPoint = pointPosition
      closestPointOffset = offset
    }
  })
  minDistanceSq = FLT_MAX
  let closestPointToClosestPoint = coord.map(() => 0)
  forEachOffset(coord.length, 1, (rel) => {
    if (rel.every((x) => x === 0)) return
    const offset = rel.map((x, i) => x + closestPointOffset[i])
    const pointPosition = pointIn(c, offset, params.randomness)
    const d = lengthSquared(sub(closestPoint, pointPosition))
    if (d < minDistanceSq) {
      minDistanceSq = d
      closestPointToClosestPoint = pointPosition
    }
  })
  return f(f(Math.sqrt(lengthSquared(sub(closestPointToClosestPoint, closestPoint)))) / 2)
}

/* ---- dispatch + fractal ---------------------------------------------------------------------- */

function voronoiOctave(params: VoronoiParams, coord: number[], calcColor: boolean): VoronoiOutput {
  const smooth = params.feature === "SMOOTH_F1" && params.smoothness !== 0
  if (coord.length === 1) {
    if (params.feature === "F2") return voronoiF2_1D(params, coord[0])
    if (smooth) return voronoiSmoothF1_1D(params, coord[0])
    return voronoiF1_1D(params, coord[0])
  }
  if (params.feature === "F2") return voronoiF2N(params, coord)
  if (smooth) return voronoiSmoothF1N(params, coord, calcColor)
  return voronoiF1N(params, coord)
}

function scaleCoord(coord: number[], scale: number) {
  return coord.map((x) => f(x * scale))
}

export function fractalVoronoiXFx(params: VoronoiParams, coord: number[], calcColor: boolean): VoronoiOutput {
  let amplitude = 1
  let maxAmplitude = 0
  let scale = 1
  const output: VoronoiOutput = { distance: 0, color: [0, 0, 0], position: [0, 0, 0, 0] }
  const zeroInput = params.detail === 0 || params.roughness === 0
  const lerp4 = (a: number[], b: number[], t: number) => a.map((x, i) => mixf(x, b[i], t))

  for (let i = 0; i <= Math.ceil(params.detail); i += 1) {
    const octave = voronoiOctave(params, scaleCoord(coord, scale), calcColor)
    if (zeroInput) {
      maxAmplitude = 1
      output.distance = octave.distance
      output.color = octave.color
      output.position = octave.position
      break
    }
    if (i <= params.detail) {
      maxAmplitude = f(maxAmplitude + amplitude)
      output.distance = f(output.distance + f(octave.distance * amplitude))
      output.color = output.color.map((x, k) => f(x + f(octave.color[k] * amplitude))) as Vec3
      output.position = lerp4(output.position, octave.position.map((x) => f(x / scale)), amplitude)
      scale = f(scale * params.lacunarity)
      amplitude = f(amplitude * params.roughness)
    } else {
      const remainder = f(params.detail - Math.floor(params.detail))
      if (remainder !== 0) {
        maxAmplitude = mixf(maxAmplitude, f(maxAmplitude + amplitude), remainder)
        output.distance = mixf(output.distance, f(output.distance + f(octave.distance * amplitude)), remainder)
        output.color = output.color.map((x, k) =>
          mixf(x, f(x + f(octave.color[k] * amplitude)), remainder),
        ) as Vec3
        output.position = lerp4(
          output.position,
          lerp4(output.position, octave.position.map((x) => f(x / scale)), amplitude),
          remainder,
        )
      }
    }
  }

  if (params.normalize) {
    output.distance = f(output.distance / f(maxAmplitude * params.maxDistance))
    output.color = output.color.map((x) => f(x / maxAmplitude)) as Vec3
  }
  output.position =
    params.scale !== 0 ? output.position.map((x) => f(x / params.scale)) : [0, 0, 0, 0]
  return output
}

export function fractalVoronoiDistanceToEdge(params: VoronoiParams, coord: number[]) {
  let amplitude = 1
  let maxAmplitude = params.maxDistance
  let scale = 1
  let distance = 8
  const zeroInput = params.detail === 0 || params.roughness === 0
  const edge = (p: number[]) =>
    p.length === 1 ? voronoiDistanceToEdge1D(params, p[0]) : voronoiDistanceToEdgeN(params, p)

  for (let i = 0; i <= Math.ceil(params.detail); i += 1) {
    const octaveDistance = edge(scaleCoord(coord, scale))
    if (zeroInput) {
      distance = octaveDistance
      break
    }
    if (i <= params.detail) {
      maxAmplitude = mixf(maxAmplitude, f(params.maxDistance / scale), amplitude)
      distance = mixf(distance, Math.min(distance, f(octaveDistance / scale)), amplitude)
      scale = f(scale * params.lacunarity)
      amplitude = f(amplitude * params.roughness)
    } else {
      const remainder = f(params.detail - Math.floor(params.detail))
      if (remainder !== 0) {
        const lerpAmplitude = mixf(maxAmplitude, f(params.maxDistance / scale), amplitude)
        maxAmplitude = mixf(maxAmplitude, lerpAmplitude, remainder)
        const lerpDistance = mixf(distance, Math.min(distance, f(octaveDistance / scale)), amplitude)
        distance = mixf(distance, Math.min(distance, lerpDistance), remainder)
      }
    }
  }
  if (params.normalize) {
    distance = f(distance / maxAmplitude)
  }
  return distance
}

export function voronoiNSphereRadius(params: VoronoiParams, coord: number[]) {
  return coord.length === 1 ? voronoiNSphereRadius1D(params, coord[0]) : voronoiNSphereRadiusN(params, coord)
}

/** Node-level evaluation (node_shader_tex_voronoi.cc). */
export interface VoronoiNodeInput {
  dimensions: 1 | 2 | 3 | 4
  feature: VoronoiFeature
  metric: VoronoiMetric
  normalize: boolean
  vector: readonly number[]
  w: number
  scale: number
  detail: number
  roughness: number
  lacunarity: number
  smoothness: number
  exponent: number
  randomness: number
}

export interface VoronoiNodeOutput {
  distance: number
  color: Vec3
  position: Vec3
  w: number
  radius: number
}

function nodeCoord(input: VoronoiNodeInput, scale: number): number[] {
  const v = input.vector
  switch (input.dimensions) {
    case 1:
      return [f(f(input.w) * scale)]
    case 2:
      return [f(f(v[0]) * scale), f(f(v[1]) * scale)]
    case 3:
      return [f(f(v[0]) * scale), f(f(v[1]) * scale), f(f(v[2]) * scale)]
    default:
      return [f(f(v[0]) * scale), f(f(v[1]) * scale), f(f(v[2]) * scale), f(f(input.w) * scale)]
  }
}

export function voronoiNode(input: VoronoiNodeInput, calcColor = true): VoronoiNodeOutput {
  const randomness = Math.min(Math.max(f(input.randomness), 0), 1)
  const params: VoronoiParams = {
    scale: f(input.scale),
    detail: f(input.detail),
    roughness: f(input.roughness),
    lacunarity: f(input.lacunarity),
    smoothness:
      input.feature === "SMOOTH_F1" ? Math.min(Math.max(f(f(input.smoothness) / 2), 0), 0.5) : 0,
    exponent: input.dimensions !== 1 && input.metric === "MINKOWSKI" ? f(input.exponent) : 0,
    randomness,
    maxDistance: 0,
    normalize: input.normalize,
    feature: input.feature,
    metric: input.metric,
  }
  const coord = nodeCoord(input, params.scale)
  const result: VoronoiNodeOutput = { distance: 0, color: [0, 0, 0], position: [0, 0, 0], w: 0, radius: 0 }

  if (input.feature === "N_SPHERE_RADIUS") {
    result.radius = voronoiNSphereRadius(params, coord)
    return result
  }
  const half = f(0.5 + f(0.5 * randomness))
  if (input.feature === "DISTANCE_TO_EDGE") {
    params.maxDistance = half
    result.distance = fractalVoronoiDistanceToEdge(params, coord)
    return result
  }
  const f2 = input.feature === "F2" ? 2 : 1
  if (input.dimensions === 1) {
    params.maxDistance = f(half * f2)
  } else {
    const zero = coord.map(() => 0)
    params.maxDistance = f(voronoiDistance(zero, coord.map(() => half), params) * f2)
  }
  const output = fractalVoronoiXFx(params, coord, calcColor)
  result.distance = output.distance
  result.color = output.color
  if (input.dimensions === 2) {
    result.position = [output.position[0], output.position[1], 0]
  } else if (input.dimensions !== 1) {
    result.position = [output.position[0], output.position[1], output.position[2]]
  }
  result.w = output.position[3]
  return result
}

