/**
 * Exact ports of Blender's procedural texture multi-functions (geometry nodes evaluation, no
 * texture mapping): Gradient, Wave, Magic, Checker, Brick, Gabor. float32 via Math.fround.
 *
 * Sources: nodes/shader/nodes/node_shader_tex_{gradient,wave,magic,checker,brick,gabor}.cc,
 * blenlib/intern/noise.cc (perlin_fbm, gabor).
 */
import {
  hashFloat3ToFloat,
  hashFloat3ToFloat2,
  hashFloat4ToFloat,
  hashFloat4ToFloat2,
  hashFloat4ToFloat3,
  perlinFbm,
} from "./noise"
import type { Vec3 } from "../types"

const f = Math.fround

/* ---- Gradient -------------------------------------------------------------------------------- */

export function gradientTexture(type: string, vector: readonly number[]): number {
  const x = f(vector[0])
  const y = f(vector[1])
  const z = f(vector[2])
  const clamp01 = (v: number) => Math.min(Math.max(v, 0), 1)
  switch (type) {
    case "QUADRATIC": {
      const r = Math.max(x, 0)
      return clamp01(f(r * r))
    }
    case "EASING": {
      const r = clamp01(x)
      const t = f(r * r)
      return f(f(3 * t) - f(f(2 * t) * r))
    }
    case "DIAGONAL":
      return clamp01(f(f(x + y) * 0.5))
    case "RADIAL":
      return f(f(f(Math.atan2(y, x)) / (Math.PI * 2)) + 0.5)
    case "QUADRATIC_SPHERE": {
      const r = Math.max(f(f(0.999999) - f(Math.sqrt(f(f(f(x * x) + f(y * y)) + f(z * z))))), 0)
      return f(r * r)
    }
    case "SPHERICAL":
      return Math.max(f(f(0.999999) - f(Math.sqrt(f(f(f(x * x) + f(y * y)) + f(z * z))))), 0)
    default:
      return clamp01(x)
  }
}

/* ---- Wave ------------------------------------------------------------------------------------ */

export interface WaveParams {
  waveType: string
  bandsDirection: string
  ringsDirection: string
  profile: string
  vector: readonly number[]
  scale: number
  distortion: number
  detail: number
  detailScale: number
  detailRoughness: number
  phase: number
}

export function waveTexture(p: WaveParams): number {
  const scale = f(p.scale)
  const pos = [0, 1, 2].map((i) => f(f(f(f(p.vector[i]) * scale) + f(0.000001)) * f(0.999999)))
  let n: number
  if (p.waveType === "RINGS") {
    const rp = pos.slice()
    switch (p.ringsDirection) {
      case "X":
        rp[0] = 0
        break
      case "Y":
        rp[1] = 0
        break
      case "Z":
        rp[2] = 0
        break
      default:
        break
    }
    n = f(f(Math.sqrt(f(f(f(rp[0] * rp[0]) + f(rp[1] * rp[1])) + f(rp[2] * rp[2])))) * 20)
  } else {
    switch (p.bandsDirection) {
      case "Y":
        n = f(pos[1] * 20)
        break
      case "Z":
        n = f(pos[2] * 20)
        break
      case "DIAGONAL":
        n = f(f(f(pos[0] + pos[1]) + pos[2]) * 10)
        break
      default:
        n = f(pos[0] * 20)
        break
    }
  }
  n = f(n + f(p.phase))
  const distortion = f(p.distortion)
  if (distortion !== 0) {
    const dscale = f(p.detailScale)
    const fbm = perlinFbm(
      pos.map((x) => f(x * dscale)),
      f(p.detail),
      f(p.detailRoughness),
      2,
      true,
    )
    n = f(n + f(distortion * f(f(fbm * 2) - 1)))
  }
  switch (p.profile) {
    case "SAW": {
      n = f(n / (Math.PI * 2))
      return f(n - Math.floor(n))
    }
    case "TRI": {
      n = f(n / (Math.PI * 2))
      return f(Math.abs(f(n - Math.floor(f(n + 0.5)))) * 2)
    }
    default:
      return f(0.5 + f(0.5 * f(Math.sin(n - Math.PI / 2))))
  }
}

/* ---- Magic ----------------------------------------------------------------------------------- */

export function magicTexture(vector: readonly number[], scaleIn: number, distortionIn: number, depth: number): Vec3 {
  const scale = f(scaleIn)
  const co = [f(f(vector[0]) * scale), f(f(vector[1]) * scale), f(f(vector[2]) * scale)]
  const distort = f(distortionIn)
  let x = f(Math.sin(f(f(f(co[0] + co[1]) + co[2]) * 5)))
  let y = f(Math.cos(f(f(f(-co[0] + co[1]) - co[2]) * 5)))
  let z = f(-Math.cos(f(f(f(-co[0] - co[1]) + co[2]) * 5)))
  if (depth > 0) {
    x = f(x * distort)
    y = f(y * distort)
    z = f(z * distort)
    y = f(-Math.cos(f(f(x - y) + z)))
    y = f(y * distort)
    if (depth > 1) {
      x = f(Math.cos(f(f(x - y) - z)))
      x = f(x * distort)
      if (depth > 2) {
        z = f(Math.sin(f(f(-x - y) - z)))
        z = f(z * distort)
        if (depth > 3) {
          x = f(-Math.cos(f(f(-x + y) - z)))
          x = f(x * distort)
          if (depth > 4) {
            y = f(-Math.sin(f(f(-x + y) + z)))
            y = f(y * distort)
            if (depth > 5) {
              y = f(-Math.cos(f(f(-x + y) + z)))
              y = f(y * distort)
              if (depth > 6) {
                x = f(Math.cos(f(f(x + y) + z)))
                x = f(x * distort)
                if (depth > 7) {
                  z = f(Math.sin(f(f(x + y) - z)))
                  z = f(z * distort)
                  if (depth > 8) {
                    x = f(-Math.cos(f(f(-x - y) + z)))
                    x = f(x * distort)
                    if (depth > 9) {
                      y = f(-Math.sin(f(f(x - y) + z)))
                      y = f(y * distort)
                    }
                  }
                }
              }
            }
          }
        }
      }
    }
  }
  if (distort !== 0) {
    const d = f(distort * 2)
    x = f(x / d)
    y = f(y / d)
    z = f(z / d)
  }
  return [f(0.5 - x), f(0.5 - y), f(0.5 - z)]
}

export function magicFac(color: Vec3) {
  return f(f(f(color[0] + color[1]) + color[2]) * f(1 / 3))
}

/* ---- Checker --------------------------------------------------------------------------------- */

export function checkerFac(vector: readonly number[], scaleIn: number) {
  const scale = f(scaleIn)
  const p = [0, 1, 2].map((i) => f(f(f(f(vector[i]) * scale) + f(0.000001)) * f(0.999999)))
  const xi = Math.abs(Math.floor(p[0]) | 0)
  const yi = Math.abs(Math.floor(p[1]) | 0)
  const zi = Math.abs(Math.floor(p[2]) | 0)
  // ((xi % 2 == yi % 2) == (zi % 2)): bool compared with int -> bool promoted to 0/1.
  return (xi % 2 === yi % 2 ? 1 : 0) === zi % 2 ? 1 : 0
}

/* ---- Brick ----------------------------------------------------------------------------------- */

function brickNoise(nIn: number) {
  let n = ((nIn + 1013) & 0x7fffffff) >>> 0
  n = ((n >>> 13) ^ n) >>> 0
  const inner = (Math.imul(Math.imul(n, n), 60493) + 19990303) >>> 0
  const nn = ((Math.imul(n, inner) + 1376312589) & 0x7fffffff) >>> 0
  return f(0.5 * f(f(nn) / 1073741824))
}

function smoothstepf(x: number) {
  const ff = f(x * x)
  return f(f(3 * ff) - f(f(2 * ff) * x))
}

export interface BrickParams {
  vector: readonly number[]
  scale: number
  mortarSize: number
  mortarSmooth: number
  bias: number
  brickWidth: number
  rowHeight: number
  offsetAmount: number
  offsetFrequency: number
  squashAmount: number
  squashFrequency: number
}

/** Returns [tint, mortar]. */
export function brickTexture(p: BrickParams): [number, number] {
  const scale = f(p.scale)
  const px = f(f(p.vector[0]) * scale)
  const py = f(f(p.vector[1]) * scale)
  const mortarSize = f(p.mortarSize)
  const mortarSmooth = f(p.mortarSmooth)
  let brickWidth = f(p.brickWidth)
  const rowHeight = f(p.rowHeight)
  let offset = 0
  const rownum = Math.floor(f(py / rowHeight)) | 0
  const offsetFrequency = p.offsetFrequency | 0
  const squashFrequency = p.squashFrequency | 0
  if (offsetFrequency && squashFrequency) {
    brickWidth = f(brickWidth * (rownum % squashFrequency ? 1 : f(p.squashAmount)))
    offset = rownum % offsetFrequency ? 0 : f(brickWidth * f(p.offsetAmount))
  }
  const bricknum = Math.floor(f(f(px + offset) / brickWidth)) | 0
  const x = f(f(px + offset) - f(brickWidth * bricknum))
  const y = f(py - f(rowHeight * rownum))
  const noiseIn = ((rownum << 16) + (bricknum & 0xffff)) | 0
  const tint = Math.min(Math.max(f(brickNoise(noiseIn >>> 0) + f(p.bias)), 0), 1)
  let minDist = Math.min(x, y, f(brickWidth - x), f(rowHeight - y))
  let mortar: number
  if (minDist >= mortarSize) {
    mortar = 0
  } else if (mortarSmooth === 0) {
    mortar = 1
  } else {
    minDist = f(1 - f(minDist / mortarSize))
    mortar = minDist < mortarSmooth ? smoothstepf(f(minDist / mortarSmooth)) : 1
  }
  return [tint, mortar]
}

export function brickColor(
  tint: number,
  mortarFactor: number,
  color1: readonly number[],
  color2: readonly number[],
  mortar: readonly number[],
): Vec3 {
  let color = [f(color1[0]), f(color1[1]), f(color1[2])]
  if (mortarFactor !== 1) {
    const facm = f(1 - tint)
    color = [0, 1, 2].map((i) => f(f(f(color1[i]) * facm) + f(f(color2[i]) * tint)))
  }
  return [0, 1, 2].map((i) => f(f(color[i] * f(1 - mortarFactor)) + f(f(mortar[i]) * mortarFactor))) as Vec3
}

/* ---- Gabor ----------------------------------------------------------------------------------- */

const GABOR_IMPULSES = 8

function gaborKernel(distanceSquared: number, angle: number): [number, number] {
  const hann = f(0.5 + 0.5 * Math.cos(Math.PI * distanceSquared))
  const gaussian = f(Math.exp(-Math.PI * distanceSquared))
  const windowed = f(gaussian * hann)
  return [f(windowed * f(Math.cos(angle))), f(windowed * f(Math.sin(angle)))]
}

function gabor2dNoiseCell(cell: number[], position: number[], frequency: number, isotropy: number, baseOrientation: number) {
  const noise: [number, number] = [0, 0]
  for (let i = 0; i < GABOR_IMPULSES; i += 1) {
    const randomOrientation = f((hashFloat3ToFloat(cell[0], cell[1], i * 3) - 0.5) * Math.PI)
    const orientation = f(baseOrientation + f(randomOrientation * isotropy))
    const center = hashFloat3ToFloat2(cell[0], cell[1], i * 3 + 1)
    const pk = [f(position[0] - center[0]), f(position[1] - center[1])]
    const d2 = f(f(pk[0] * pk[0]) + f(pk[1] * pk[1]))
    if (d2 >= 1) continue
    const weight = hashFloat3ToFloat(cell[0], cell[1], i * 3 + 2) < 0.5 ? -1 : 1
    const fv = [f(frequency * f(Math.cos(orientation))), f(frequency * f(Math.sin(orientation)))]
    const angle = f(2 * Math.PI * f(f(pk[0] * fv[0]) + f(pk[1] * fv[1])))
    const k = gaborKernel(d2, angle)
    noise[0] = f(noise[0] + f(weight * k[0]))
    noise[1] = f(noise[1] + f(weight * k[1]))
  }
  return noise
}

function gabor3dOrientation(orientation: Vec3, isotropy: number, seed: number[]): Vec3 {
  if (isotropy === 0) return orientation
  let inclination = f(Math.acos(orientation[2]))
  const xyLength = f(Math.sqrt(f(f(orientation[0] * orientation[0]) + f(orientation[1] * orientation[1]))))
  const sign = orientation[1] > 0 ? 1 : orientation[1] < 0 ? -1 : 0
  let azimuth = f(sign * f(Math.acos(f(orientation[0] / xyLength))))
  const randomAngles = hashFloat4ToFloat2(seed[0], seed[1], seed[2], seed[3]).map((x) => f(x * Math.PI))
  inclination = f(inclination + f(randomAngles[0] * isotropy))
  azimuth = f(azimuth + f(randomAngles[1] * isotropy))
  return [
    f(f(Math.sin(inclination)) * f(Math.cos(azimuth))),
    f(f(Math.sin(inclination)) * f(Math.sin(azimuth))),
    f(Math.cos(inclination)),
  ]
}

function gabor3dNoiseCell(cell: number[], position: number[], frequency: number, isotropy: number, baseOrientation: Vec3) {
  const noise: [number, number] = [0, 0]
  for (let i = 0; i < GABOR_IMPULSES; i += 1) {
    const orientation = gabor3dOrientation(baseOrientation, isotropy, [cell[0], cell[1], cell[2], i * 3])
    const center = hashFloat4ToFloat3(cell[0], cell[1], cell[2], i * 3 + 1)
    const pk = [f(position[0] - center[0]), f(position[1] - center[1]), f(position[2] - center[2])]
    const d2 = f(f(f(pk[0] * pk[0]) + f(pk[1] * pk[1])) + f(pk[2] * pk[2]))
    if (d2 >= 1) continue
    const weight = hashFloat4ToFloat(cell[0], cell[1], cell[2], i * 3 + 2) < 0.5 ? -1 : 1
    const fv = orientation.map((x) => f(frequency * x))
    const angle = f(2 * Math.PI * f(f(f(pk[0] * fv[0]) + f(pk[1] * fv[1])) + f(pk[2] * fv[2])))
    const k = gaborKernel(d2, angle)
    noise[0] = f(noise[0] + f(weight * k[0]))
    noise[1] = f(noise[1] + f(weight * k[1]))
  }
  return noise
}

export interface GaborOutput {
  value: number
  phase: number
  intensity: number
}

function gaborFinish(phasor: [number, number], standardDeviation: number): GaborOutput {
  const normalization = f(6 * standardDeviation)
  return {
    value: f(f(f(phasor[1] / normalization) * 0.5) + 0.5),
    phase: f((f(Math.atan2(phasor[1], phasor[0])) + Math.PI) / (2 * Math.PI)),
    intensity: f(f(Math.sqrt(f(f(phasor[0] * phasor[0]) + f(phasor[1] * phasor[1])))) / normalization),
  }
}

export function gabor2d(vector: readonly number[], scaleIn: number, frequencyIn: number, anisotropy: number, orientationIn: number): GaborOutput {
  const scale = f(scaleIn)
  const coords = [f(f(vector[0]) * scale), f(f(vector[1]) * scale)]
  const isotropy = f(1 - Math.min(Math.max(f(anisotropy), 0), 1))
  const frequency = Math.max(f(0.001), f(frequencyIn))
  const orientation = f(orientationIn)
  const cellPosition = coords.map(Math.floor)
  const local = coords.map((x, i) => f(x - cellPosition[i]))
  const sum: [number, number] = [0, 0]
  for (let j = -1; j <= 1; j += 1) {
    for (let i = -1; i <= 1; i += 1) {
      const cell = [f(cellPosition[0] + i), f(cellPosition[1] + j)]
      const position = [f(local[0] - i), f(local[1] - j)]
      const n = gabor2dNoiseCell(cell, position, frequency, isotropy, orientation)
      sum[0] = f(sum[0] + n[0])
      sum[1] = f(sum[1] + n[1])
    }
  }
  const standardDeviation = f(Math.sqrt(f(f(GABOR_IMPULSES * 0.5) * 0.25)))
  return gaborFinish(sum, standardDeviation)
}

export function gabor3d(vector: readonly number[], scaleIn: number, frequencyIn: number, anisotropy: number, orientationIn: readonly number[]): GaborOutput {
  const scale = f(scaleIn)
  const coords = [0, 1, 2].map((i) => f(f(vector[i]) * scale))
  const isotropy = f(1 - Math.min(Math.max(f(anisotropy), 0), 1))
  const frequency = Math.max(f(0.001), f(frequencyIn))
  const o = orientationIn.map(f)
  const len2 = f(f(f(o[0] * o[0]) + f(o[1] * o[1])) + f(o[2] * o[2]))
  let orientation: Vec3 = [0, 0, 0]
  if (len2 > 1.0e-35) {
    const len = f(Math.sqrt(len2))
    orientation = [f(o[0] / len), f(o[1] / len), f(o[2] / len)]
  }
  const cellPosition = coords.map(Math.floor)
  const local = coords.map((x, i) => f(x - cellPosition[i]))
  const sum: [number, number] = [0, 0]
  for (let k = -1; k <= 1; k += 1) {
    for (let j = -1; j <= 1; j += 1) {
      for (let i = -1; i <= 1; i += 1) {
        const offset = [i, j, k]
        const cell = cellPosition.map((x, a) => f(x + offset[a]))
        const position = local.map((x, a) => f(x - offset[a]))
        const n = gabor3dNoiseCell(cell, position, frequency, isotropy, orientation)
        sum[0] = f(sum[0] + n[0])
        sum[1] = f(sum[1] + n[1])
      }
    }
  }
  const integral = f(1 / (4 * Math.SQRT2))
  const standardDeviation = f(Math.sqrt(f(f(GABOR_IMPULSES * 0.5) * integral)))
  return gaborFinish(sum, standardDeviation)
}
