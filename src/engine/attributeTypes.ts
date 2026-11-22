/**
 * Blender attribute data types and their implicit conversions
 * (port of blenkernel/intern/type_conversions.cc + BLI_color encode/decode).
 *
 * Engine field values are float | bool | vec3 (ints are floats, colors are RGB vec3,
 * rotations are XYZ Euler vec3). Stored attributes keep Blender's layout:
 *   FLOAT/INT/INT8 -> 1, BOOLEAN -> 1, FLOAT2/INT32_2D/INT16_2D -> 2, FLOAT_VECTOR -> 3,
 *   FLOAT_COLOR/BYTE_COLOR (decoded linear floats) -> 4, QUATERNION (w, x, y, z) -> 4,
 *   FLOAT4X4 -> 16.
 */
import { luminance } from "./blender/color"
import { eulerToQuat, quatToEuler } from "./blender/rotationMath"
import type { FieldValueKind } from "./fields"
import type { AttributeBuffer, AttributeKind, Vec3 } from "./types"

export type AttrDataType =
  | "FLOAT"
  | "INT"
  | "BOOLEAN"
  | "FLOAT_VECTOR"
  | "FLOAT_COLOR"
  | "BYTE_COLOR"
  | "FLOAT2"
  | "INT8"
  | "INT16_2D"
  | "INT32_2D"
  | "QUATERNION"
  | "FLOAT4X4"

export type FieldScalar = boolean | number | Vec3

const KNOWN: AttrDataType[] = [
  "FLOAT",
  "INT",
  "BOOLEAN",
  "FLOAT_VECTOR",
  "FLOAT_COLOR",
  "BYTE_COLOR",
  "FLOAT2",
  "INT8",
  "INT16_2D",
  "INT32_2D",
  "QUATERNION",
  "FLOAT4X4",
]

export function normalizeDataType(value: unknown, fallback: AttrDataType = "FLOAT"): AttrDataType {
  const text = String(value ?? "").toUpperCase()
  if (text === "VECTOR") return "FLOAT_VECTOR"
  if (text === "RGBA") return "FLOAT_COLOR"
  if (text === "ROTATION") return "QUATERNION"
  if (text === "MATRIX" || text === "TRANSFORM") return "FLOAT4X4"
  return (KNOWN as string[]).includes(text) ? (text as AttrDataType) : fallback
}

export function storageKind(type: AttrDataType): AttributeKind {
  switch (type) {
    case "INT":
    case "INT8":
      return "int"
    case "BOOLEAN":
      return "bool"
    case "FLOAT2":
    case "INT16_2D":
    case "INT32_2D":
      return "vec2"
    case "FLOAT_VECTOR":
      return "vec3"
    case "FLOAT_COLOR":
    case "BYTE_COLOR":
    case "QUATERNION":
      return "vec4"
    case "FLOAT4X4":
      return "mat4"
    default:
      return "float"
  }
}

/** Engine field kind of a socket carrying this data type. */
export function fieldKindOf(type: AttrDataType): FieldValueKind {
  switch (type) {
    case "BOOLEAN":
      return "bool"
    case "FLOAT":
    case "INT":
    case "INT8":
      return "float"
    default:
      return "vec3"
  }
}

export function isIntegerType(type: AttrDataType) {
  return type === "INT" || type === "INT8" || type === "INT16_2D" || type === "INT32_2D"
}

/** Blender data type of a stored buffer (explicit tag, otherwise inferred from its layout). */
export function bufferDataType(attribute: AttributeBuffer): AttrDataType {
  const tagged = (attribute as AttributeBuffer & { dataType?: string }).dataType
  if (tagged) return normalizeDataType(tagged)
  switch (attribute.kind) {
    case "int":
      return "INT"
    case "bool":
      return "BOOLEAN"
    case "vec2":
      return "FLOAT2"
    case "vec3":
      return "FLOAT_VECTOR"
    case "vec4":
      return "FLOAT_COLOR"
    case "mat4":
      return "FLOAT4X4"
    default:
      return "FLOAT"
  }
}

export function tagBuffer(attribute: AttributeBuffer, type: AttrDataType) {
  ;(attribute as AttributeBuffer & { dataType?: string }).dataType = type
  return attribute
}

// --- sRGB byte colors (BLI_color.hh encode/decode) ---------------------------------------

function linearToSrgb(c: number) {
  if (c < 0.0031308) return c < 0 ? 0 : c * 12.92
  return 1.055 * Math.pow(c, 1 / 2.4) - 0.055
}

function srgbToLinear(c: number) {
  if (c < 0.04045) return c < 0 ? 0 : c * (1 / 12.92)
  return Math.pow((c + 0.055) * (1 / 1.055), 2.4)
}

function unitFloatToByte(v: number) {
  if (v <= 0) return 0
  if (v > 1 - 0.5 / 255) return 255
  return Math.floor(255 * v + 0.5)
}

/** Linear RGBA -> stored byte color, returned decoded (what Blender reports through `.color`). */
export function quantizeByteColor(rgba: number[]): number[] {
  const out: number[] = []
  for (let k = 0; k < 3; k += 1) out.push(Math.fround(srgbToLinear(unitFloatToByte(linearToSrgb(rgba[k] ?? 0)) / 255)))
  out.push(unitFloatToByte(rgba[3] ?? 1) / 255)
  return out
}

// --- conversions -------------------------------------------------------------------------------

function num(value: FieldScalar): number {
  if (typeof value === "boolean") return value ? 1 : 0
  if (Array.isArray(value)) return (value[0] + value[1] + value[2]) / 3
  return Number(value)
}

function vec(value: FieldScalar): Vec3 {
  if (Array.isArray(value)) return [value[0], value[1], value[2]]
  const v = num(value)
  return [v, v, v]
}

const truncInt = (v: number) => (Number.isFinite(v) ? Math.trunc(v) : 0)

/**
 * Engine field value -> stored tuple for `type`. The value is first converted to the
 * Store/Capture input socket type, then to the attribute type (Float2, ByteColor, Int8).
 */
export function encodeValue(type: AttrDataType, value: FieldScalar, sourceKind?: FieldValueKind): number[] {
  switch (type) {
    case "FLOAT":
      return [num(value)]
    case "INT":
      return [truncInt(num(value))]
    case "INT8":
      return [Math.max(-128, Math.min(127, truncInt(num(value))))]
    case "BOOLEAN":
      if (typeof value === "boolean") return [value ? 1 : 0]
      if (Array.isArray(value)) return [value[0] !== 0 || value[1] !== 0 || value[2] !== 0 ? 1 : 0]
      return [Number(value) > 0 ? 1 : 0]
    case "FLOAT_VECTOR":
      return vec(value)
    case "FLOAT2": {
      const v = vec(value)
      return [v[0], v[1]]
    }
    case "INT32_2D":
    case "INT16_2D": {
      const v = vec(value)
      return [truncInt(v[0]), truncInt(v[1])]
    }
    case "FLOAT_COLOR": {
      const v = vec(value)
      return [v[0], v[1], v[2], 1]
    }
    case "BYTE_COLOR": {
      const v = vec(value)
      return quantizeByteColor([v[0], v[1], v[2], 1])
    }
    case "QUATERNION": {
      void sourceKind
      // Rotation sockets carry Blender's exact quaternion (w, x, y, z); Euler values are converted.
      if (Array.isArray(value) && (value as readonly number[]).length === 4) return (value as readonly number[]).map(Number)
      return eulerToQuat(vec(value))
    }
    case "FLOAT4X4":
      return [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
  }
}

/** Stored tuple of `source` type -> engine field value of `target` type (implicit conversion). */
export function decodeValue(source: AttrDataType, tuple: number[], target: AttrDataType): FieldScalar {
  const t = (k: number) => Number(tuple[k] ?? 0)
  // Canonical source value
  let scalar: number | null = null
  let bool: boolean | null = null
  let v3: Vec3 | null = null
  switch (source) {
    case "FLOAT":
    case "INT":
    case "INT8":
      scalar = t(0)
      break
    case "BOOLEAN":
      bool = t(0) !== 0
      break
    case "FLOAT2":
    case "INT16_2D":
    case "INT32_2D":
      v3 = [t(0), t(1), 0]
      break
    case "FLOAT_VECTOR":
      v3 = [t(0), t(1), t(2)]
      break
    case "FLOAT_COLOR":
    case "BYTE_COLOR":
      v3 = [t(0), t(1), t(2)]
      break
    case "QUATERNION":
      v3 = quatToEuler([t(0), t(1), t(2), t(3)])
      break
    default:
      v3 = [0, 0, 0]
  }
  const isColor = source === "FLOAT_COLOR" || source === "BYTE_COLOR"
  const is2d = source === "FLOAT2" || source === "INT16_2D" || source === "INT32_2D"

  const asFloat = (): number => {
    if (scalar !== null) return scalar
    if (bool !== null) return bool ? 1 : 0
    if (isColor) return luminance([v3![0], v3![1], v3![2]])
    if (is2d) return (v3![0] + v3![1]) / 2
    return (v3![0] + v3![1] + v3![2]) / 3
  }

  switch (target) {
    case "FLOAT":
      return asFloat()
    case "INT":
    case "INT8": {
      const value = truncInt(asFloat())
      return target === "INT8" ? Math.max(-128, Math.min(127, value)) : value
    }
    case "BOOLEAN":
      if (bool !== null) return bool
      if (scalar !== null) return scalar > 0
      if (source === "BYTE_COLOR") return v3![0] > 0 || v3![1] > 0 || v3![2] > 0
      if (isColor) return luminance([v3![0], v3![1], v3![2]]) > 0
      return v3![0] !== 0 || v3![1] !== 0 || v3![2] !== 0
    case "FLOAT2":
    case "INT16_2D":
    case "INT32_2D": {
      if (v3) return [v3[0], v3[1], 0]
      const s = asFloat()
      return [s, s, 0]
    }
    default: {
      if (v3) return v3
      const s = asFloat()
      return [s, s, s]
    }
  }
}

/** Mixing tag for a data type (Blender's DefaultMixer accumulation). */
export function mixTagOf(type: AttrDataType): "bool" | "int" | "float" {
  if (type === "BOOLEAN") return "bool"
  if (isIntegerType(type)) return "int"
  return "float"
}

/** Default (zero) engine value of a field kind. */
export function zeroOf(kind: FieldValueKind): FieldScalar {
  return kind === "vec3" ? ([0, 0, 0] as Vec3) : kind === "bool" ? false : 0
}
