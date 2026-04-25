import type { Vec3 } from './types'

const TAU = Math.PI * 2

export function clamp(value: number, min: number, max: number) {
  return Math.min(Math.max(value, min), max)
}

export function wrap(value: number, min: number, max: number) {
  const range = max - min
  if (range === 0) {
    return min
  }
  return (((value - min) % range) + range) % range + min
}

export function pingPong(value: number, scale: number) {
  if (scale === 0) {
    return 0
  }
  const wrapped = wrap(value, 0, scale * 2)
  return scale - Math.abs(wrapped - scale)
}

export function fract(value: number) {
  return value - Math.floor(value)
}

export const scalarMathOperations: Record<
  string,
  (a: number, b: number, c: number) => number
> = {
  ADD: (a, b) => a + b,
  SUBTRACT: (a, b) => a - b,
  MULTIPLY: (a, b) => a * b,
  DIVIDE: (a, b) => (b === 0 ? 0 : a / b),
  MULTIPLY_ADD: (a, b, c) => a * b + c,
  POWER: (a, b) => Math.pow(a, b),
  LOGARITHM: (a, b) => {
    if (a <= 0 || b <= 0 || b === 1) {
      return 0
    }
    return Math.log(a) / Math.log(b)
  },
  MINIMUM: (a, b) => Math.min(a, b),
  MAXIMUM: (a, b) => Math.max(a, b),
  ABSOLUTE: (a) => Math.abs(a),
  EXPONENT: (a) => Math.exp(a),
  SQRT: (a) => Math.sqrt(Math.max(a, 0)),
  INVERSE_SQRT: (a) => (a <= 0 ? 0 : 1 / Math.sqrt(a)),
  FLOOR: (a) => Math.floor(a),
  CEIL: (a) => Math.ceil(a),
  ROUND: (a) => Math.round(a),
  TRUNC: (a) => Math.trunc(a),
  FRACTION: (a) => fract(a),
  MODULO: (a, b) => (b === 0 ? 0 : a % b),
  WRAP: (a, b, c) => wrap(a, b, c),
  SNAP: (a, b) => (b === 0 ? a : Math.round(a / b) * b),
  PINGPONG: (a, b) => pingPong(a, b),
  SINE: (a) => Math.sin(a),
  COSINE: (a) => Math.cos(a),
  TANGENT: (a) => Math.tan(a),
  ARCSINE: (a) => Math.asin(clamp(a, -1, 1)),
  ARCCOSINE: (a) => Math.acos(clamp(a, -1, 1)),
  ARCTANGENT: (a) => Math.atan(a),
  ARCTAN2: (a, b) => Math.atan2(a, b),
  RADIANS: (a) => (a * Math.PI) / 180,
  DEGREES: (a) => (a * 180) / Math.PI,
  LESS_THAN: (a, b) => (a < b ? 1 : 0),
  GREATER_THAN: (a, b) => (a > b ? 1 : 0),
  SIGN: (a) => (a === 0 ? 0 : Math.sign(a)),
  COMPARE: (a, b, c) => (Math.abs(a - b) <= Math.abs(c) ? 1 : 0),
  SMOOTH_MIN: (a, b, c) => {
    if (c <= 0) {
      return Math.min(a, b)
    }
    const h = clamp(0.5 + (0.5 * (b - a)) / c, 0, 1)
    return a * h + b * (1 - h) - c * h * (1 - h)
  },
  SMOOTH_MAX: (a, b, c) => {
    if (c <= 0) {
      return Math.max(a, b)
    }
    const h = clamp(0.5 + (0.5 * (a - b)) / c, 0, 1)
    return a * h + b * (1 - h) + c * h * (1 - h)
  },
}

export function addVec3(a: Vec3, b: Vec3): Vec3 {
  return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

export function subVec3(a: Vec3, b: Vec3): Vec3 {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

export function mulVec3(a: Vec3, b: Vec3): Vec3 {
  return [a[0] * b[0], a[1] * b[1], a[2] * b[2]]
}

export function divVec3(a: Vec3, b: Vec3): Vec3 {
  return [
    b[0] === 0 ? 0 : a[0] / b[0],
    b[1] === 0 ? 0 : a[1] / b[1],
    b[2] === 0 ? 0 : a[2] / b[2],
  ]
}

export function scaleVec3(a: Vec3, scale: number): Vec3 {
  return [a[0] * scale, a[1] * scale, a[2] * scale]
}

export function dotVec3(a: Vec3, b: Vec3) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

export function crossVec3(a: Vec3, b: Vec3): Vec3 {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ]
}

export function lengthVec3(a: Vec3) {
  return Math.sqrt(dotVec3(a, a))
}

export function distanceVec3(a: Vec3, b: Vec3) {
  return lengthVec3(subVec3(a, b))
}

export function normalizeVec3(a: Vec3): Vec3 {
  const length = lengthVec3(a)
  return length === 0 ? [0, 0, 0] : [a[0] / length, a[1] / length, a[2] / length]
}

export function minVec3(a: Vec3, b: Vec3): Vec3 {
  return [Math.min(a[0], b[0]), Math.min(a[1], b[1]), Math.min(a[2], b[2])]
}

export function maxVec3(a: Vec3, b: Vec3): Vec3 {
  return [Math.max(a[0], b[0]), Math.max(a[1], b[1]), Math.max(a[2], b[2])]
}

export function reflectVec3(direction: Vec3, normal: Vec3): Vec3 {
  const unitNormal = normalizeVec3(normal)
  return subVec3(direction, scaleVec3(unitNormal, 2 * dotVec3(direction, unitNormal)))
}

export function wrapAngleRadians(value: number) {
  return wrap(value, 0, TAU)
}
