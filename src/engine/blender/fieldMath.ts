/**
 * Exact ports of Blender's float / float3 math multi-functions used by the Math, Vector Math,
 * Map Range, Clamp, Mix and Compare nodes. Blender evaluates in float32, so every operation is
 * rounded with Math.fround (`f`).
 *
 * Sources: functions/intern/multi_function_common.cc, blenlib/intern/math_base_inline.cc,
 * blenlib/intern/math_base_safe_inline.cc, blenlib/BLI_math_vector.hh,
 * nodes/shader/nodes/node_shader_{map_range,clamp,mix}.cc, nodes/function/nodes/node_fn_compare.cc.
 */
import type { Vec3 } from "../types"

const f = Math.fround
const FLT_EPSILON = 1.1920928955078125e-7

export function safeDivide(a: number, b: number) {
  return b !== 0 ? f(a / b) : 0
}

export function safePowf(base: number, exponent: number) {
  if (base < 0 && exponent !== Math.trunc(exponent)) {
    return 0
  }
  return f(Math.pow(base, exponent))
}

function safeLogf(a: number, base: number) {
  if (a <= 0 || base <= 0) {
    return 0
  }
  return safeDivide(f(Math.log(a)), f(Math.log(base)))
}

export function fractf(a: number) {
  return f(a - Math.floor(a))
}

export function wrapf(value: number, max: number, min: number) {
  const range = f(max - min)
  return range !== 0 ? f(value - f(range * Math.floor(f(f(value - min) / range)))) : min
}

export function pingpongf(value: number, scale: number) {
  if (scale === 0) {
    return 0
  }
  return Math.abs(f(f(f(fractf(f(f(value - scale) / f(scale * 2))) * scale) * 2) - scale))
}

export function smoothminf(a: number, b: number, c: number) {
  if (c !== 0) {
    const h = f(Math.max(f(c - Math.abs(f(a - b))), 0) / c)
    return f(Math.min(a, b) - f(f(f(f(h * h) * h) * c) * f(1 / 6)))
  }
  return Math.min(a, b)
}

function compatibleSignf(a: number) {
  return a > 0 ? 1 : a < 0 ? -1 : 0
}

function fmodf(a: number, b: number) {
  return f(a % b)
}

/** ShaderNodeMath operations (float). */
export function mathOperation(operation: string, aIn: number, bIn: number, cIn: number): number {
  const a = f(aIn)
  const b = f(bIn)
  const c = f(cIn)
  switch (operation) {
    case "ADD":
      return f(a + b)
    case "SUBTRACT":
      return f(a - b)
    case "MULTIPLY":
      return f(a * b)
    case "DIVIDE":
      return safeDivide(a, b)
    case "MULTIPLY_ADD":
      return f(f(a * b) + c)
    case "POWER":
      return safePowf(a, b)
    case "LOGARITHM":
      return safeLogf(a, b)
    case "SQRT":
      return f(Math.sqrt(Math.max(a, 0)))
    case "INVERSE_SQRT":
      return a > 0 ? f(1 / f(Math.sqrt(a))) : 0
    case "ABSOLUTE":
      return Math.abs(a)
    case "EXPONENT":
      return f(Math.exp(a))
    case "MINIMUM":
      return Math.min(a, b)
    case "MAXIMUM":
      return Math.max(a, b)
    case "LESS_THAN":
      return a < b ? 1 : 0
    case "GREATER_THAN":
      return a > b ? 1 : 0
    case "SIGN":
      return compatibleSignf(a)
    case "COMPARE":
      return a === b || Math.abs(f(a - b)) <= Math.max(c, FLT_EPSILON) ? 1 : 0
    case "SMOOTH_MIN":
      return smoothminf(a, b, c)
    case "SMOOTH_MAX":
      return -smoothminf(-a, -b, c)
    case "ROUND":
      return Math.floor(f(a + 0.5))
    case "FLOOR":
      return Math.floor(a)
    case "CEIL":
      return Math.ceil(a)
    case "TRUNC":
      return a >= 0 ? Math.floor(a) : Math.ceil(a)
    case "FRACT":
      return fractf(a)
    case "MODULO":
      return b !== 0 ? fmodf(a, b) : 0
    case "FLOORED_MODULO":
      return b !== 0 ? f(a - f(Math.floor(f(a / b)) * b)) : 0
    case "WRAP":
      return wrapf(a, b, c)
    case "SNAP":
      return f(Math.floor(safeDivide(a, b)) * b)
    case "PINGPONG":
      return pingpongf(a, b)
    case "SINE":
      return f(Math.sin(a))
    case "COSINE":
      return f(Math.cos(a))
    case "TANGENT":
      return f(Math.tan(a))
    case "ARCSINE":
      return f(Math.asin(Math.min(Math.max(a, -1), 1)))
    case "ARCCOSINE":
      return f(Math.acos(Math.min(Math.max(a, -1), 1)))
    case "ARCTANGENT":
      return f(Math.atan(a))
    case "ARCTAN2":
      return f(Math.atan2(a, b))
    case "SINH":
      return f(Math.sinh(a))
    case "COSH":
      return f(Math.cosh(a))
    case "TANH":
      return f(Math.tanh(a))
    case "RADIANS":
      return f(a * (Math.PI / 180))
    case "DEGREES":
      return f(a * (180 / Math.PI))
    default:
      return 0
  }
}

/* ---- float3 ---------------------------------------------------------------------------------- */

export function f3(v: readonly number[]): Vec3 {
  return [f(v[0] ?? 0), f(v[1] ?? 0), f(v[2] ?? 0)]
}

function map3(a: Vec3, fn: (x: number, i: number) => number): Vec3 {
  return [fn(a[0], 0), fn(a[1], 1), fn(a[2], 2)]
}

export function dot3(a: Vec3, b: Vec3) {
  return f(f(f(a[0] * b[0]) + f(a[1] * b[1])) + f(a[2] * b[2]))
}

export function length3(a: Vec3) {
  return f(Math.sqrt(dot3(a, a)))
}

export function normalize3(a: Vec3): Vec3 {
  const lengthSquared = dot3(a, a)
  if (lengthSquared > 1.0e-35) {
    const length = f(Math.sqrt(lengthSquared))
    return [f(a[0] / length), f(a[1] / length), f(a[2] / length)]
  }
  return [0, 0, 0]
}

function scale3(a: Vec3, s: number): Vec3 {
  return [f(a[0] * s), f(a[1] * s), f(a[2] * s)]
}

function sub3(a: Vec3, b: Vec3): Vec3 {
  return [f(a[0] - b[0]), f(a[1] - b[1]), f(a[2] - b[2])]
}

function reflect3(incident: Vec3, normal: Vec3): Vec3 {
  const d = 2.0 * dot3(normal, incident)
  return [f(incident[0] - d * normal[0]), f(incident[1] - d * normal[1]), f(incident[2] - d * normal[2])]
}

function refract3(incident: Vec3, normal: Vec3, eta: number): Vec3 {
  const dotNI = dot3(normal, incident)
  const k = f(1 - f(f(eta * eta) * f(1 - f(dotNI * dotNI))))
  if (k < 0) {
    return [0, 0, 0]
  }
  const s = f(f(eta * dotNI) + f(Math.sqrt(k)))
  return [
    f(f(eta * incident[0]) - f(s * normal[0])),
    f(f(eta * incident[1]) - f(s * normal[1])),
    f(f(eta * incident[2]) - f(s * normal[2])),
  ]
}

/** ShaderNodeVectorMath operations. Returns a vector or (for dot/distance/length) a number. */
export function vectorMathOperation(
  operation: string,
  aIn: readonly number[],
  bIn: readonly number[],
  cIn: readonly number[],
  scaleIn: number,
): Vec3 | number {
  const a = f3(aIn)
  const b = f3(bIn)
  const c = f3(cIn)
  const scale = f(scaleIn)
  switch (operation) {
    case "ADD":
      return map3(a, (x, i) => f(x + b[i]))
    case "SUBTRACT":
      return sub3(a, b)
    case "MULTIPLY":
      return map3(a, (x, i) => f(x * b[i]))
    case "DIVIDE":
      return map3(a, (x, i) => safeDivide(x, b[i]))
    case "MULTIPLY_ADD":
      return map3(a, (x, i) => f(f(x * b[i]) + c[i]))
    case "CROSS_PRODUCT":
      return [
        f(a[1] * b[2] - a[2] * b[1]),
        f(a[2] * b[0] - a[0] * b[2]),
        f(a[0] * b[1] - a[1] * b[0]),
      ]
    case "PROJECT": {
      if (b[0] === 0 && b[1] === 0 && b[2] === 0) {
        return [0, 0, 0]
      }
      return scale3(b, f(dot3(a, b) / dot3(b, b)))
    }
    case "REFLECT":
      return reflect3(a, normalize3(b))
    case "REFRACT":
      return refract3(a, normalize3(b), scale)
    case "FACEFORWARD":
      return dot3(c, b) < 0 ? a : [-a[0], -a[1], -a[2]]
    case "DOT_PRODUCT":
      return dot3(a, b)
    case "DISTANCE":
      return length3(sub3(a, b))
    case "LENGTH":
      return length3(a)
    case "SCALE":
      return scale3(a, scale)
    case "NORMALIZE":
      return normalize3(a)
    case "ABSOLUTE":
      return map3(a, Math.abs)
    case "POWER":
      return map3(a, (x, i) => safePowf(x, b[i]))
    case "SIGN":
      return map3(a, compatibleSignf)
    case "MINIMUM":
      return map3(a, (x, i) => Math.min(x, b[i]))
    case "MAXIMUM":
      return map3(a, (x, i) => Math.max(x, b[i]))
    case "FLOOR":
      return map3(a, Math.floor)
    case "CEIL":
      return map3(a, Math.ceil)
    case "ROUND":
      return map3(a, (x) => Math.floor(f(x + 0.5)))
    case "FRACTION":
      return map3(a, fractf)
    case "MODULO":
      return map3(a, (x, i) => (b[i] !== 0 ? fmodf(x, b[i]) : 0))
    case "WRAP":
      return map3(a, (x, i) => wrapf(x, b[i], c[i]))
    case "SNAP":
      return map3(a, (x, i) => f(Math.floor(safeDivide(x, b[i])) * b[i]))
    case "SINE":
      return map3(a, (x) => f(Math.sin(x)))
    case "COSINE":
      return map3(a, (x) => f(Math.cos(x)))
    case "TANGENT":
      return map3(a, (x) => f(Math.tan(x)))
    default:
      return [0, 0, 0]
  }
}

/* ---- Map Range ------------------------------------------------------------------------------- */

function clampRange(value: number, min: number, max: number) {
  return min > max ? Math.min(Math.max(value, max), min) : Math.min(Math.max(value, min), max)
}

export type MapRangeInterpolation = "LINEAR" | "STEPPED" | "SMOOTHSTEP" | "SMOOTHERSTEP"

/** Float Map Range (to_min + factor * (to_max - to_min)). */
export function mapRangeFloat(
  interpolation: string,
  clamp: boolean,
  valueIn: number,
  fromMinIn: number,
  fromMaxIn: number,
  toMinIn: number,
  toMaxIn: number,
  stepsIn: number,
) {
  const value = f(valueIn)
  const fromMin = f(fromMinIn)
  const fromMax = f(fromMaxIn)
  const toMin = f(toMinIn)
  const toMax = f(toMaxIn)
  let factor = safeDivide(f(value - fromMin), f(fromMax - fromMin))
  switch (interpolation) {
    case "STEPPED": {
      const steps = f(stepsIn)
      factor = safeDivide(Math.floor(f(factor * f(steps + 1))), steps)
      break
    }
    case "SMOOTHSTEP":
      factor = Math.min(Math.max(factor, 0), 1)
      return f(toMin + f(f(f(3 - f(2 * factor)) * f(factor * factor)) * f(toMax - toMin)))
    case "SMOOTHERSTEP":
      factor = Math.min(Math.max(factor, 0), 1)
      factor = f(f(f(factor * factor) * factor) * f(f(factor * f(f(factor * 6) - 15)) + 10))
      return f(toMin + f(factor * f(toMax - toMin)))
    default:
      break
  }
  const result = f(toMin + f(factor * f(toMax - toMin)))
  return clamp ? clampRange(result, toMin, toMax) : result
}

/** Vector Map Range (factor * (to_max - to_min) + to_min, per component). */
export function mapRangeVector(
  interpolation: string,
  clamp: boolean,
  value: Vec3,
  fromMin: Vec3,
  fromMax: Vec3,
  toMin: Vec3,
  toMax: Vec3,
  steps: Vec3,
): Vec3 {
  const out: Vec3 = [0, 0, 0]
  for (let i = 0; i < 3; i += 1) {
    const v = f(value[i])
    const tMin = f(toMin[i])
    const tMax = f(toMax[i])
    let factor = safeDivide(f(v - f(fromMin[i])), f(f(fromMax[i]) - f(fromMin[i])))
    if (interpolation === "STEPPED") {
      const s = f(steps[i])
      factor = safeDivide(Math.floor(f(factor * f(s + 1))), s)
    } else if (interpolation === "SMOOTHSTEP") {
      factor = Math.min(Math.max(factor, 0), 1)
      factor = f(f(3 - f(2 * factor)) * f(factor * factor))
    } else if (interpolation === "SMOOTHERSTEP") {
      factor = Math.min(Math.max(factor, 0), 1)
      factor = f(f(f(factor * factor) * factor) * f(f(factor * f(f(factor * 6) - 15)) + 10))
    }
    let result = f(f(factor * f(tMax - tMin)) + tMin)
    if (clamp && (interpolation === "LINEAR" || interpolation === "STEPPED")) {
      result = clampRange(result, tMin, tMax)
    }
    out[i] = result
  }
  return out
}

/* ---- Clamp ----------------------------------------------------------------------------------- */

export function clampNode(type: string, valueIn: number, minIn: number, maxIn: number) {
  const value = f(valueIn)
  const a = f(minIn)
  const b = f(maxIn)
  if (type === "RANGE") {
    return a < b ? Math.min(Math.max(value, a), b) : Math.min(Math.max(value, b), a)
  }
  return Math.min(Math.max(value, a), b)
}

/* ---- Compare (node_fn_compare.cc) ------------------------------------------------------------ */

export function angleV3(a: Vec3, b: Vec3) {
  const v1 = normalize3(a)
  const v2 = normalize3(b)
  if (dot3(v1, v2) >= 0) {
    return f(2 * f(Math.asin(Math.min(Math.max(f(length3(sub3(v1, v2)) / 2), -1), 1))))
  }
  const n: Vec3 = [-v2[0], -v2[1], -v2[2]]
  return f(Math.PI - f(2 * f(Math.asin(Math.min(Math.max(f(length3(sub3(v1, n)) / 2), -1), 1)))))
}

export function compareFloat(operation: string, a: number, b: number, epsilon: number) {
  a = f(a)
  b = f(b)
  switch (operation) {
    case "LESS_THAN":
      return a < b
    case "LESS_EQUAL":
      return a <= b
    case "GREATER_THAN":
      return a > b
    case "GREATER_EQUAL":
      return a >= b
    case "EQUAL":
      return Math.abs(f(a - b)) <= f(epsilon)
    case "NOT_EQUAL":
      return Math.abs(f(a - b)) > f(epsilon)
    default:
      return false
  }
}

export function compareInt(operation: string, a: number, b: number) {
  switch (operation) {
    case "LESS_THAN":
      return a < b
    case "LESS_EQUAL":
      return a <= b
    case "GREATER_THAN":
      return a > b
    case "GREATER_EQUAL":
      return a >= b
    case "EQUAL":
      return a === b
    case "NOT_EQUAL":
      return a !== b
    default:
      return false
  }
}

function componentAverage(a: Vec3) {
  return f(f(f(a[0] + a[1]) + a[2]) / 3)
}

export function compareVector(
  operation: string,
  mode: string,
  aIn: Vec3,
  bIn: Vec3,
  c: number,
  angle: number,
  epsilonIn: number,
) {
  const a = f3(aIn)
  const b = f3(bIn)
  const epsilon = f(epsilonIn)
  const ordered = (x: number, y: number) => {
    switch (operation) {
      case "LESS_THAN":
        return x < y
      case "LESS_EQUAL":
        return x <= y
      case "GREATER_THAN":
        return x > y
      case "GREATER_EQUAL":
        return x >= y
      default:
        return false
    }
  }
  switch (mode) {
    case "ELEMENT":
      if (operation === "EQUAL") {
        return a.every((x, i) => Math.abs(f(x - b[i])) <= epsilon)
      }
      if (operation === "NOT_EQUAL") {
        return a.some((x, i) => Math.abs(f(x - b[i])) > epsilon)
      }
      return a.every((x, i) => ordered(x, b[i]))
    case "LENGTH": {
      const la = length3(a)
      const lb = length3(b)
      if (operation === "EQUAL") return Math.abs(f(la - lb)) <= epsilon
      if (operation === "NOT_EQUAL") return Math.abs(f(la - lb)) > epsilon
      return ordered(la, lb)
    }
    case "AVERAGE": {
      const aa = componentAverage(a)
      const ab = componentAverage(b)
      if (operation === "EQUAL") return Math.abs(f(aa - ab)) <= epsilon
      if (operation === "NOT_EQUAL") return Math.abs(f(aa - ab)) > epsilon
      return ordered(aa, ab)
    }
    case "DOT_PRODUCT": {
      const d = dot3(a, b)
      const comp = f(c)
      if (operation === "EQUAL") return Math.abs(f(d - comp)) <= epsilon
      // Blender uses >= here (node_fn_compare.cc "Not Equal - Dot Product").
      if (operation === "NOT_EQUAL") return Math.abs(f(d - comp)) >= epsilon
      return ordered(d, comp)
    }
    case "DIRECTION": {
      const ang = angleV3(a, b)
      const target = f(angle)
      if (operation === "EQUAL") return Math.abs(f(ang - target)) <= epsilon
      if (operation === "NOT_EQUAL") return Math.abs(f(ang - target)) > epsilon
      return ordered(ang, target)
    }
    default:
      return false
  }
}

/* ---- Mix ------------------------------------------------------------------------------------- */

export function interpolateFloat(a: number, b: number, t: number) {
  return f(f(a * f(1 - t)) + f(b * t))
}
