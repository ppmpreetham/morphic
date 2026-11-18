/**
 * Function-family nodes (blender/source/blender/nodes/function/nodes). Integers are carried as
 * float fields, colors as RGB vectors (with an optional `alpha` evaluator), rotations as Blender
 * XYZ Euler vectors with an attached exact quaternion evaluator (`quaternion`), matrices as
 * MatrixValue (optionally per-element via `evaluate`) and strings as StringField.
 */
import { createField, floatField, vec3Field, type Field, type FieldContext } from "../fields"
import {
  coerceVector,
  emptyFieldContext,
  fallbackRuntimeValueForSocket,
  readBoolField,
  readFloatField,
  readInput,
  readLinkedValue,
  readOutput,
  readVec3Field,
  type NodeContext,
} from "../context"
import { hash, hashFloat, hashFloat3, hashFloat4 } from "../blender/noise"
import {
  angleNormalized,
  angleSignedOnAxis,
  anyMat3ToEuler,
  axisAngleToMat3,
  axisAngleToQuat,
  cross,
  eulerToMat3,
  eulerToQuat,
  invertQuat,
  isZero,
  mat3ToQuat,
  mat3ToQuatSafe,
  mulMat3,
  mulMat3Vec,
  mulQuat,
  normalize,
  normalizeMat3,
  normalizeQuat,
  quatAngle,
  quatToAxisAngle,
  quatToEuler,
  rotateByQuat,
  type Mat3,
  type Quat,
} from "../blender/rotationMath"
import {
  determinantMat4,
  fromLocRotScale,
  identity4,
  invertMat4,
  mat3ToMat4,
  mat4ToMat3,
  mulMat4,
  projectPoint,
  svd3,
  transformDirection,
  transformPoint,
  transposeMat4,
  type Mat4,
} from "../blender/matrixMath"
import {
  findInString,
  floatToFixed,
  formatString,
  hashString,
  matchString,
  parseFloatPrefix,
  parseIntPrefix,
  replaceString,
  sliceString,
  utf8Length,
  type FormatValue,
} from "../blender/strings"
import { createStringField, isFieldValue, isMatrixValue, isStringField, type MatrixValue, type RuntimeValue } from "../values"
import type { BlenderNode, BlenderSocket, Vec3 } from "../types"
import { registerNode } from "./registry"

type Eval<T> = (index: number, context: FieldContext) => T

/* -------------------------------------------------------------------------------------------- */
/* Value carriers                                                                               */
/* -------------------------------------------------------------------------------------------- */

/** Rotation fields keep Blender's exact quaternion next to the Euler representation. */
export interface RotationField extends Field<Vec3> {
  quaternion: Eval<Quat>
}

/** Color fields may carry an alpha channel next to RGB. */
export interface ColorField extends Field<Vec3> {
  alpha: Eval<number>
}

export function rotationField(label: string, quaternion: Eval<Quat>): RotationField {
  return {
    kind: "field",
    valueKind: "vec3",
    label,
    evaluate: (index, context) => quatToEuler(quaternion(index, context)),
    quaternion,
  }
}

function colorField(label: string, rgb: Eval<Vec3>, alpha: Eval<number>): ColorField {
  return { kind: "field", valueKind: "vec3", label, evaluate: rgb, alpha }
}

function isRotationField(value: unknown): value is RotationField {
  return Boolean(value && typeof (value as RotationField).quaternion === "function")
}

function isColorField(value: unknown): value is ColorField {
  return Boolean(value && typeof (value as ColorField).alpha === "function")
}

export function matrixValue(label: string, evaluate: Eval<Mat4>, single = false): MatrixValue {
  let elements: number[]
  try {
    elements = evaluate(0, emptyFieldContext())
  } catch {
    elements = identity4()
  }
  return single ? { kind: "matrix", label, elements } : { kind: "matrix", label, elements, evaluate }
}

function int(value: number) {
  return Math.trunc(value) | 0
}

/** C float -> int conversion (out of range / NaN become INT_MIN like x86). */
function floatToInt32(value: number) {
  const t = Math.trunc(value)
  if (!Number.isFinite(t) || t > 2147483647 || t < -2147483648) return -2147483648
  return t
}

/* -------------------------------------------------------------------------------------------- */
/* Socket readers                                                                               */
/* -------------------------------------------------------------------------------------------- */

function socketOf(node: BlenderNode, identifier: string) {
  return readInput(node, identifier)
}

function readInt(ctx: NodeContext, node: BlenderNode, identifier: string): Eval<number> {
  const field = readFloatField(ctx, node, identifier)
  return (index, context) => int(field.evaluate(index, context))
}

function readFloat(ctx: NodeContext, node: BlenderNode, identifier: string): Eval<number> {
  const field = readFloatField(ctx, node, identifier)
  return (index, context) => field.evaluate(index, context)
}

function readVec(ctx: NodeContext, node: BlenderNode, identifier: string): Eval<Vec3> {
  const field = readVec3Field(ctx, node, identifier)
  return (index, context) => field.evaluate(index, context)
}

function readRotationOfSocket(ctx: NodeContext, socket: BlenderSocket | undefined): Eval<Quat> {
  const linked = readLinkedValue(ctx, socket)
  if (linked && isRotationField(linked)) return linked.quaternion
  if (linked && isFieldValue(linked)) {
    if (linked.valueKind === "vec3") {
      const field = linked as Field<Vec3>
      return (index, context) => eulerToQuat(field.evaluate(index, context))
    }
    return () => [1, 0, 0, 0]
  }
  const value = eulerToQuat(coerceVector(socket?.value as Vec3 | undefined))
  return () => value
}

function readRotation(ctx: NodeContext, node: BlenderNode, identifier: string): Eval<Quat> {
  return readRotationOfSocket(ctx, socketOf(node, identifier))
}

function readMatrixOfSocket(ctx: NodeContext, socket: BlenderSocket | undefined): Eval<Mat4> {
  const linked = readLinkedValue(ctx, socket)
  if (linked && isMatrixValue(linked)) {
    if (linked.evaluate) return linked.evaluate
    const elements = linked.elements.slice()
    return () => elements
  }
  const identity = identity4()
  return () => identity
}

function readMatrix(ctx: NodeContext, node: BlenderNode, identifier: string): Eval<Mat4> {
  return readMatrixOfSocket(ctx, socketOf(node, identifier))
}

function stringOfValue(linked: RuntimeValue | null, socket: BlenderSocket | undefined): Eval<string> {
  if (linked && isStringField(linked)) return linked.stringValue
  if (linked && isFieldValue(linked)) {
    const field = linked as Field<unknown>
    return (index, context) => String(field.evaluate(index, context))
  }
  const text = typeof socket?.value === "string" ? socket.value : ""
  return () => text
}

function readStringOfSocket(ctx: NodeContext, socket: BlenderSocket | undefined): Eval<string> {
  return stringOfValue(readLinkedValue(ctx, socket), socket)
}

function readString(ctx: NodeContext, node: BlenderNode, identifier: string): Eval<string> {
  return readStringOfSocket(ctx, socketOf(node, identifier))
}

function readColorAlpha(ctx: NodeContext, socket: BlenderSocket | undefined): Eval<number> {
  const linked = readLinkedValue(ctx, socket)
  if (linked && isColorField(linked)) return linked.alpha
  if (!linked && Array.isArray(socket?.value) && socket.value.length > 3) {
    const alpha = Number(socket.value[3])
    return () => alpha
  }
  return () => 1
}

function outputIndex(node: BlenderNode, socketId: string) {
  const index = node.outputs.findIndex((output) => output.identifier === socketId)
  return index >= 0 ? index : Math.max(0, node.outputs.findIndex((output) => output.name === socketId))
}

/* -------------------------------------------------------------------------------------------- */
/* Integer / bit math                                                                           */
/* -------------------------------------------------------------------------------------------- */

function gcd(a: number, b: number) {
  a = Math.abs(a)
  b = Math.abs(b)
  while (b !== 0) [a, b] = [b, a % b]
  return a
}

function divideFloor(a: number, b: number) {
  const d = int(a / b)
  const r = a % b
  return r ? d - ((a < 0) !== (b < 0) ? 1 : 0) : d
}

function safeDivide(a: number, b: number) {
  return b !== 0 ? int(a / b) : 0
}

function sign(a: number) {
  return a > 0 ? 1 : a < 0 ? -1 : 0
}

/** multi_function_common.cc integer functions used by the Integer Math node. */
export function integerMath(operation: string, a: number, b: number, c: number): number {
  switch (operation) {
    case "ADD": return (a + b) | 0
    case "SUBTRACT": return (a - b) | 0
    case "MULTIPLY": return Math.imul(a, b)
    case "DIVIDE": return safeDivide(a, b)
    case "DIVIDE_FLOOR": return b !== 0 ? divideFloor(a, b) | 0 : 0
    case "DIVIDE_CEIL": return b !== 0 ? -divideFloor(a, -b) | 0 : 0
    case "DIVIDE_ROUND": {
      const d = Math.abs(b)
      return (a >= 0 ? safeDivide(2 * a + d, 2 * d) * sign(b) : -safeDivide(2 * -a + d, 2 * d) * sign(b)) | 0
    }
    case "MULTIPLY_ADD": return (Math.imul(a, b) + c) | 0
    case "POWER": return floatToInt32(Math.pow(a, b))
    case "MODULO": return b !== 0 ? (a % b) | 0 : 0
    case "FLOORED_MODULO": return b !== 0 ? (((a % b) + b) % b) | 0 : 0
    case "ABSOLUTE": return Math.abs(a) | 0
    case "SIGN": return sign(a)
    case "MINIMUM": return Math.min(a, b)
    case "MAXIMUM": return Math.max(a, b)
    case "GCD": return gcd(a, b)
    case "LCM": return a === 0 || b === 0 ? 0 : Math.abs(Math.imul(a / gcd(a, b), b)) | 0
    case "NEGATE": return -a | 0
    default: return 0
  }
}

export function bitMath(operation: string, a: number, b: number, shiftBy: number): number {
  switch (operation) {
    case "AND": return a & b
    case "OR": return a | b
    case "XOR": return a ^ b
    case "NOT": return ~a
    case "SHIFT": {
      const shift = Math.min(32, Math.max(-32, shiftBy))
      const wide = BigInt(a >>> 0) << 16n
      const result = BigInt.asUintN(64, shift > 0 ? wide << BigInt(shift) : wide >> BigInt(-shift))
      return Number(BigInt.asUintN(32, result >> 16n)) | 0
    }
    case "ROTATE": {
      const shift = ((shiftBy % 32) + 32) % 32
      const value = BigInt(a >>> 0)
      const wide = value | (value << 32n)
      const doubled = BigInt.asUintN(64, wide << BigInt(shift))
      return Number(BigInt.asUintN(32, doubled | (doubled >> 32n))) | 0
    }
    default: return 0
  }
}

/** C round(): halves away from zero. */
function roundHalfAway(x: number) {
  return x < 0 ? -Math.round(-x) : Math.round(x)
}

/* -------------------------------------------------------------------------------------------- */
/* Colors (math_color.cc)                                                                       */
/* -------------------------------------------------------------------------------------------- */

const clamp01 = (x: number) => Math.min(1, Math.max(0, x))

export function hsvToRgb([h, s, v]: Vec3): Vec3 {
  const nr = clamp01(Math.abs(h * 6 - 3) - 1)
  const ng = clamp01(2 - Math.abs(h * 6 - 2))
  const nb = clamp01(2 - Math.abs(h * 6 - 4))
  return [((nr - 1) * s + 1) * v, ((ng - 1) * s + 1) * v, ((nb - 1) * s + 1) * v]
}

export function hslToRgb([h, s, l]: Vec3): Vec3 {
  const nr = clamp01(Math.abs(h * 6 - 3) - 1)
  const ng = clamp01(2 - Math.abs(h * 6 - 2))
  const nb = clamp01(2 - Math.abs(h * 6 - 4))
  const chroma = (1 - Math.abs(2 * l - 1)) * s
  return [(nr - 0.5) * chroma + l, (ng - 0.5) * chroma + l, (nb - 0.5) * chroma + l]
}

export function rgbToHsv([rIn, gIn, bIn]: Vec3): Vec3 {
  let r = rIn
  let g = gIn
  let b = bIn
  let k = 0
  if (g < b) {
    ;[g, b] = [b, g]
    k = -1
  }
  let minGb = b
  if (r < g) {
    ;[r, g] = [g, r]
    k = -2 / 6 - k
    minGb = Math.min(g, b)
  }
  const chroma = r - minGb
  return [Math.abs(k + (g - b) / (6 * chroma + 1e-20)), chroma / (r + 1e-20), r]
}

export function rgbToHsl([r, g, b]: Vec3): Vec3 {
  const cmax = Math.max(r, g, b)
  const cmin = Math.min(r, g, b)
  const l = Math.min(1, (cmax + cmin) / 2)
  let h = 0
  let s = 0
  if (cmax !== cmin) {
    const d = cmax - cmin
    s = l > 0.5 ? d / (2 - cmax - cmin) : d / (cmax + cmin)
    if (cmax === r) h = (g - b) / d + (g < b ? 6 : 0)
    else if (cmax === g) h = (b - r) / d + 2
    else h = (r - g) / d + 4
  }
  return [h / 6, s, l]
}

/* -------------------------------------------------------------------------------------------- */
/* Rotation algorithms                                                                          */
/* -------------------------------------------------------------------------------------------- */

const AXIS_INDEX: Record<string, number> = { X: 0, Y: 1, Z: 2 }

function unitAxis(index: number): Vec3 {
  const axis: Vec3 = [0, 0, 0]
  axis[index] = 1
  return axis
}

/** Rotation axis for the auto pivot (cross_high_precision with fallbacks). */
function autoPivotAxis(oldAxis: Vec3, newAxis: Vec3) {
  let rotationAxis = cross(oldAxis, newAxis)
  if (isZero(rotationAxis)) {
    rotationAxis = cross(oldAxis, [1, 0, 0])
    if (isZero(rotationAxis)) rotationAxis = cross(oldAxis, [0, 1, 0])
  }
  return rotationAxis
}

/** node_fn_align_rotation_to_vector.cc */
function alignRotation(old: Quat, vector: Vec3, factor: number, mainAxis: number, pivot: string): Quat {
  if (isZero(vector)) return old
  const localMain = unitAxis(mainAxis)
  if (pivot === "AUTO") {
    const oldAxis = rotateByQuat(old, localMain)
    const newAxis = normalize(vector)
    const rotationAxis = autoPivotAxis(oldAxis, newAxis)
    const angle = factor * angleNormalized(oldAxis, newAxis)
    return mulQuat(axisAngleToQuat(normalize(rotationAxis), angle), old)
  }
  const pivotIndex = AXIS_INDEX[pivot] ?? 0
  if (pivotIndex === mainAxis) return old
  const oldAxis = rotateByQuat(old, localMain)
  const pivotAxis = rotateByQuat(old, unitAxis(pivotIndex))
  let fullAngle = angleSignedOnAxis(vector, oldAxis, pivotAxis)
  if (fullAngle > Math.PI) fullAngle -= 2 * Math.PI
  return mulQuat(axisAngleToQuat(normalize(pivotAxis), factor * fullAngle), old)
}

/** node_fn_align_euler_to_vector.cc */
function alignEuler(euler: Vec3, vector: Vec3, factor: number, mainAxis: number, pivot: string): Vec3 {
  if (isZero(vector)) return euler
  const oldRotation = eulerToMat3(euler)
  const localMain = unitAxis(mainAxis)
  const oldAxis = mulMat3Vec(oldRotation, localMain)
  let rotation: Mat3
  if (pivot === "AUTO") {
    const newAxis = normalize(vector)
    const rotationAxis = autoPivotAxis(oldAxis, newAxis)
    rotation = axisAngleToMat3(rotationAxis, factor * angleNormalized(oldAxis, newAxis))
  } else {
    const pivotIndex = AXIS_INDEX[pivot] ?? 0
    if (pivotIndex === mainAxis) return euler
    const pivotAxis = mulMat3Vec(oldRotation, unitAxis(pivotIndex))
    let fullAngle = angleSignedOnAxis(vector, oldAxis, pivotAxis)
    if (fullAngle > Math.PI) fullAngle -= 2 * Math.PI
    rotation = axisAngleToMat3(pivotAxis, factor * fullAngle)
  }
  return anyMat3ToEuler(mulMat3(rotation, oldRotation))
}

function orthogonalOf(v: Vec3): Vec3 {
  if (v[0] !== -v[1]) return [-v[1], v[0], 0]
  if (v[0] !== -v[2]) return [-v[2], 0, v[0]]
  return [0, -v[2], v[1]]
}

/** node_fn_axes_to_rotation.cc */
function axesToRotation(primaryIn: Vec3, secondaryIn: Vec3, primaryAxis: number, secondaryAxis: number): Quat {
  const tertiaryAxis = 3 - primaryAxis - secondaryAxis
  const tertiaryFactor = (secondaryAxis + 1) % 3 === primaryAxis ? -1 : 1
  let primary = normalize(primaryIn)
  let secondary = secondaryIn
  let tertiary: Vec3
  const primaryNonZero = !isZero(primary)
  const secondaryNonZero = !isZero(secondary)
  if (primaryNonZero && secondaryNonZero) {
    tertiary = cross(primary, secondary)
    if (isZero(tertiary)) tertiary = orthogonalOf(primary)
    tertiary = normalize(tertiary)
    secondary = cross(tertiary, primary)
  } else if (primaryNonZero) {
    secondary = normalize(orthogonalOf(primary))
    tertiary = cross(primary, secondary)
  } else if (secondaryNonZero) {
    secondary = normalize(secondary)
    primary = normalize(orthogonalOf(secondary))
    tertiary = cross(primary, secondary)
  } else {
    return [1, 0, 0, 0]
  }
  const mat: Vec3[] = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
  mat[primaryAxis] = primary
  mat[secondaryAxis] = secondary
  mat[tertiaryAxis] = [tertiary[0] * tertiaryFactor, tertiary[1] * tertiaryFactor, tertiary[2] * tertiaryFactor]
  return mat3ToQuat(mat as Mat3)
}

/* -------------------------------------------------------------------------------------------- */
/* Switches                                                                                     */
/* -------------------------------------------------------------------------------------------- */

const NON_FIELD_TYPES = new Set([
  "GEOMETRY", "OBJECT", "COLLECTION", "MATERIAL", "IMAGE", "TEXTURE", "FONT", "SCENE", "TEXT",
  "MASK", "SOUND", "BUNDLE", "CLOSURE", "SHADER",
])

/**
 * Select between `sockets` per element. `pick` returns the chosen socket index or -1 for the
 * type's default value.
 */
function selectValue(
  ctx: NodeContext,
  node: BlenderNode,
  outputSocket: BlenderSocket | undefined,
  sockets: BlenderSocket[],
  pick: Eval<number>,
): RuntimeValue {
  const type = outputSocket?.type ?? "VALUE"
  const label = `${node.name} Switch`
  if (NON_FIELD_TYPES.has(type) || type === "MENU") {
    const chosen = sockets[pick(0, emptyFieldContext())]
    if (!chosen) return fallbackRuntimeValueForSocket(outputSocket, node.name)
    const linked = readLinkedValue(ctx, chosen)
    return linked ?? fallbackRuntimeValueForSocket(chosen, node.name)
  }
  if (type === "STRING") {
    const inputs = sockets.map((socket) => readStringOfSocket(ctx, socket))
    return createStringField(label, (index, context) => inputs[pick(index, context)]?.(index, context) ?? "")
  }
  if (type === "MATRIX") {
    const inputs = sockets.map((socket) => readMatrixOfSocket(ctx, socket))
    const identity = identity4()
    const allSingle = sockets.every((socket) => {
      const linked = readLinkedValue(ctx, socket)
      return !linked || (isMatrixValue(linked) && !linked.evaluate)
    })
    return matrixValue(label, (index, context) => inputs[pick(index, context)]?.(index, context) ?? identity, allSingle && isConstantPick(pick))
  }
  if (type === "ROTATION") {
    const inputs = sockets.map((socket) => readRotationOfSocket(ctx, socket))
    return rotationField(label, (index, context) => inputs[pick(index, context)]?.(index, context) ?? [1, 0, 0, 0])
  }
  if (type === "BOOLEAN") {
    const inputs = sockets.map((socket) => readBoolField(ctx, node, socket.identifier))
    return createField<boolean>(label, "bool", (index, context) => inputs[pick(index, context)]?.evaluate(index, context) ?? false)
  }
  if (type === "VECTOR" || type === "RGBA") {
    const inputs = sockets.map((socket) => readVec3Field(ctx, node, socket.identifier))
    const evaluate: Eval<Vec3> = (index, context) => inputs[pick(index, context)]?.evaluate(index, context) ?? [0, 0, 0]
    if (type === "RGBA") {
      const alphas = sockets.map((socket) => readColorAlpha(ctx, socket))
      return colorField(label, evaluate, (index, context) => alphas[pick(index, context)]?.(index, context) ?? 0)
    }
    return createField<Vec3>(label, "vec3", evaluate)
  }
  const inputs = sockets.map((socket) => readFloatField(ctx, node, socket.identifier))
  const isInt = type === "INT"
  return createField<number>(label, "float", (index, context) => {
    const value = inputs[pick(index, context)]?.evaluate(index, context) ?? 0
    return isInt ? int(value) : value
  })
}

const constantPicks = new WeakSet<object>()

function isConstantPick(pick: Eval<number>) {
  return constantPicks.has(pick)
}

function pickFromField(ctx: NodeContext, node: BlenderNode, identifier: string, map: (value: number) => number): Eval<number> {
  const socket = socketOf(node, identifier)
  const linked = readLinkedValue(ctx, socket)
  const field = readFloatField(ctx, node, identifier)
  const pick: Eval<number> = (index, context) => map(field.evaluate(index, context))
  if (!linked) constantPicks.add(pick)
  return pick
}

/* -------------------------------------------------------------------------------------------- */
/* Registration                                                                                 */
/* -------------------------------------------------------------------------------------------- */

export function registerFunctionNodes() {
  /* --- Inputs --------------------------------------------------------------------------------- */
  registerNode("INPUT_INT", (_ctx, node) =>
    floatField(int(Number(node.integer ?? node.outputs[0]?.value ?? 0)), node.label || node.name),
  )
  registerNode("INPUT_BOOL", (_ctx, node) => {
    const value = Boolean(node.boolean ?? node.outputs[0]?.value ?? false)
    return createField<boolean>(node.label || node.name, "bool", () => value)
  })
  registerNode("INPUT_COLOR", (_ctx, node) => {
    const raw = (node.value as number[] | undefined) ?? (node.outputs[0]?.value as number[] | undefined) ?? [0, 0, 0, 1]
    const rgb = coerceVector(raw as Vec3)
    const alpha = raw.length > 3 ? Number(raw[3]) : 1
    return colorField(node.label || node.name, () => rgb, () => alpha)
  })
  registerNode("INPUT_VECTOR", (_ctx, node) => {
    const value = (node.vector as Vec3 | undefined) ?? (node.outputs[0]?.value as Vec3 | undefined)
    return vec3Field(coerceVector(value), node.label || node.name)
  })
  registerNode("INPUT_ROTATION", (_ctx, node) => {
    const euler = coerceVector((node.rotation_euler as Vec3 | undefined) ?? (node.outputs[0]?.value as Vec3 | undefined))
    const quaternion = eulerToQuat(euler)
    return rotationField(node.label || node.name, () => quaternion)
  })
  registerNode("INPUT_STRING", (_ctx, node) => {
    const text = String(node.string ?? node.outputs[0]?.value ?? "")
    return createStringField(node.label || node.name, () => text)
  })
  registerNode("INPUT_SPECIAL_CHARACTERS", (_ctx, node, socketId) => {
    const text = socketId === "Tab" ? "\t" : "\n"
    return createStringField(node.label || node.name, () => text)
  })

  /* --- Integers ------------------------------------------------------------------------------- */
  registerNode("INTEGER_MATH", (ctx, node) => {
    const operation = String(node.operation ?? "ADD")
    const [a, b, c] = [0, 1, 2].map((i) => {
      const socket = node.inputs[i]
      return socket ? readInt(ctx, node, socket.identifier) : () => 0
    })
    return createField<number>(`Integer ${operation}`, "float", (index, context) =>
      integerMath(operation, a(index, context), b(index, context), c(index, context)),
    )
  })

  registerNode(["BIT_MATH", "FunctionNodeBitMath"], (ctx, node) => {
    const operation = String(node.operation ?? "AND")
    const a = readInt(ctx, node, "A")
    const b = readInt(ctx, node, "B")
    const shift = readInt(ctx, node, "Shift")
    return createField<number>(`Bit ${operation}`, "float", (index, context) =>
      bitMath(operation, a(index, context), b(index, context), shift(index, context)),
    )
  })

  registerNode("FLOAT_TO_INT", (ctx, node) => {
    const value = readFloat(ctx, node, "Float")
    const mode = String(node.rounding_mode ?? "ROUND")
    const round = mode === "FLOOR" ? Math.floor : mode === "CEILING" ? Math.ceil : mode === "TRUNCATE" ? Math.trunc : roundHalfAway
    return createField<number>("Float to Integer", "float", (index, context) =>
      floatToInt32(round(Math.fround(value(index, context)))),
    )
  })

  registerNode("HASH_VALUE", (ctx, node) => {
    const dataType = String(node.data_type ?? "INT")
    const seed = readInt(ctx, node, "Seed")
    let key: Eval<number>
    switch (dataType) {
      case "FLOAT": {
        const value = readFloat(ctx, node, "Value")
        key = (index, context) => hashFloat(value(index, context))
        break
      }
      case "VECTOR": {
        const value = readVec(ctx, node, "Value")
        key = (index, context) => {
          const v = value(index, context)
          return hashFloat3(v[0], v[1], v[2])
        }
        break
      }
      case "RGBA": {
        const value = readVec(ctx, node, "Value")
        const alpha = readColorAlpha(ctx, socketOf(node, "Value"))
        key = (index, context) => {
          const v = value(index, context)
          return hashFloat4(v[0], v[1], v[2], alpha(index, context))
        }
        break
      }
      case "ROTATION": {
        const value = readRotation(ctx, node, "Value")
        key = (index, context) => {
          const q = value(index, context)
          return hashFloat4(q[0], q[1], q[2], q[3])
        }
        break
      }
      case "MATRIX": {
        const value = readMatrix(ctx, node, "Value")
        key = (index, context) => {
          const m = value(index, context)
          return hash(
            hashFloat4(m[0], m[1], m[2], m[3]),
            hashFloat4(m[4], m[5], m[6], m[7]),
            hashFloat4(m[8], m[9], m[10], m[11]),
            hashFloat4(m[12], m[13], m[14], m[15]),
          )
        }
        break
      }
      case "STRING": {
        const value = readString(ctx, node, "Value")
        key = (index, context) => hashString(value(index, context))
        break
      }
      default: {
        const value = readInt(ctx, node, "Value")
        key = (index, context) => hash(value(index, context))
      }
    }
    return createField<number>("Hash", "float", (index, context) => hash(key(index, context), seed(index, context)) | 0)
  })

  /* --- Switches ------------------------------------------------------------------------------- */
  registerNode("SWITCH", (ctx, node, socketId) => {
    const outputSocket = readOutput(node, socketId) ?? node.outputs[0]
    const sockets = [socketOf(node, "False"), socketOf(node, "True")].filter((s): s is BlenderSocket => Boolean(s))
    const condition = readBoolField(ctx, node, "Switch")
    const conditionLinked = Boolean(readLinkedValue(ctx, socketOf(node, "Switch")))
    const pick: Eval<number> = (index, context) => (condition.evaluate(index, context) ? 1 : 0)
    if (!conditionLinked) constantPicks.add(pick)
    return selectValue(ctx, node, outputSocket, sockets, pick)
  })

  registerNode("INDEX_SWITCH", (ctx, node, socketId) => {
    const outputSocket = readOutput(node, socketId) ?? node.outputs[0]
    const sockets = node.inputs.filter(
      (input) => input.identifier !== "Index" && input.identifier !== "__extend__" && input.type !== "CUSTOM",
    )
    const pick = pickFromField(ctx, node, "Index", (value) => {
      const i = int(value)
      return i >= 0 && i < sockets.length ? i : -1
    })
    return selectValue(ctx, node, outputSocket, sockets, pick)
  })

  /* --- Colors --------------------------------------------------------------------------------- */
  registerNode("COMBINE_COLOR", (ctx, node) => {
    const [a, b, c] = ["Red", "Green", "Blue"].map((name, i) =>
      readFloat(ctx, node, readInput(node, name) ? name : node.inputs[i]?.identifier ?? name),
    )
    const alpha = readInput(node, "Alpha") ? readFloat(ctx, node, "Alpha") : () => 1
    const mode = String(node.mode ?? "RGB")
    return colorField(
      "Combine Color",
      (index, context) => {
        const values: Vec3 = [a(index, context), b(index, context), c(index, context)]
        return mode === "HSV" ? hsvToRgb(values) : mode === "HSL" ? hslToRgb(values) : values
      },
      alpha,
    )
  })

  registerNode("SEPARATE_COLOR", (ctx, node, socketId) => {
    const color = readVec(ctx, node, "Color")
    const mode = String(node.mode ?? "RGB")
    const channel = outputIndex(node, socketId)
    if (channel === 3) {
      const alpha = readColorAlpha(ctx, socketOf(node, "Color"))
      return createField<number>("Alpha", "float", alpha)
    }
    return createField<number>("Separate Color", "float", (index, context) => {
      const rgb = color(index, context)
      const values = mode === "HSV" ? rgbToHsv(rgb) : mode === "HSL" ? rgbToHsl(rgb) : rgb
      return values[Math.min(channel, 2)]
    })
  })

  /* --- Rotations ------------------------------------------------------------------------------ */
  registerNode("EULER_TO_ROTATION", (ctx, node) => {
    const euler = readVec(ctx, node, "Euler")
    return rotationField("Euler to Rotation", (index, context) => eulerToQuat(euler(index, context)))
  })

  registerNode("ROTATION_TO_EULER", (ctx, node) => {
    const rotation = readRotation(ctx, node, "Rotation")
    return createField<Vec3>("Rotation to Euler", "vec3", (index, context) => quatToEuler(rotation(index, context)))
  })

  registerNode("AXIS_ANGLE_TO_ROTATION", (ctx, node) => {
    const axis = readVec(ctx, node, "Axis")
    const angle = readFloat(ctx, node, "Angle")
    return rotationField("Axis Angle to Rotation", (index, context) => {
      const v = axis(index, context)
      if (isZero(v)) return [1, 0, 0, 0]
      return axisAngleToQuat(normalize(v), angle(index, context))
    })
  })

  registerNode("ROTATION_TO_AXIS_ANGLE", (ctx, node, socketId) => {
    const rotation = readRotation(ctx, node, "Rotation")
    if (socketId === "Angle") {
      return createField<number>("Angle", "float", (index, context) => quatToAxisAngle(rotation(index, context)).angle)
    }
    return createField<Vec3>("Axis", "vec3", (index, context) => quatToAxisAngle(rotation(index, context)).axis)
  })

  registerNode("QUATERNION_TO_ROTATION", (ctx, node) => {
    const [w, x, y, z] = ["W", "X", "Y", "Z"].map((name) => readFloat(ctx, node, name))
    return rotationField("Quaternion to Rotation", (index, context) =>
      normalizeQuat([w(index, context), x(index, context), y(index, context), z(index, context)]),
    )
  })

  registerNode("ROTATION_TO_QUATERNION", (ctx, node, socketId) => {
    const rotation = readRotation(ctx, node, "Rotation")
    const component = Math.max(0, ["W", "X", "Y", "Z"].indexOf(socketId))
    return createField<number>(`Quaternion ${socketId}`, "float", (index, context) => rotation(index, context)[component])
  })

  registerNode("INVERT_ROTATION", (ctx, node) => {
    const rotation = readRotation(ctx, node, "Rotation")
    return rotationField("Invert Rotation", (index, context) => invertQuat(rotation(index, context)))
  })

  registerNode("ROTATE_ROTATION", (ctx, node) => {
    const rotation = readRotation(ctx, node, "Rotation")
    const by = readRotation(ctx, node, readInput(node, "Rotate By") ? "Rotate By" : "Rotation_001")
    const local = String(node.rotation_space ?? "GLOBAL") === "LOCAL"
    return rotationField("Rotate Rotation", (index, context) => {
      const a = rotation(index, context)
      const b = by(index, context)
      return local ? mulQuat(a, b) : mulQuat(b, a)
    })
  })

  registerNode("ROTATE_VECTOR", (ctx, node) => {
    const vector = readVec(ctx, node, "Vector")
    const rotation = readRotation(ctx, node, "Rotation")
    return createField<Vec3>("Rotate Vector", "vec3", (index, context) =>
      rotateByQuat(rotation(index, context), vector(index, context)),
    )
  })

  registerNode("ALIGN_ROTATION_TO_VECTOR", (ctx, node) => {
    const rotation = readRotation(ctx, node, "Rotation")
    const factor = readFloat(ctx, node, "Factor")
    const vector = readVec(ctx, node, "Vector")
    const axis = AXIS_INDEX[String(node.axis ?? "Z")] ?? 2
    const pivot = String(node.pivot_axis ?? "AUTO")
    return rotationField("Align Rotation to Vector", (index, context) =>
      alignRotation(rotation(index, context), vector(index, context), factor(index, context), axis, pivot),
    )
  })

  registerNode("ALIGN_EULER_TO_VECTOR", (ctx, node) => {
    const rotation = readVec(ctx, node, "Rotation")
    const factor = readFloat(ctx, node, "Factor")
    const vector = readVec(ctx, node, "Vector")
    const axis = AXIS_INDEX[String(node.axis ?? "X")] ?? 0
    const pivot = String(node.pivot_axis ?? "AUTO")
    return createField<Vec3>("Align Euler to Vector", "vec3", (index, context) =>
      alignEuler(rotation(index, context), vector(index, context), factor(index, context), axis, pivot),
    )
  })

  registerNode("AXES_TO_ROTATION", (ctx, node) => {
    const primary = readVec(ctx, node, "Primary Axis")
    const secondary = readVec(ctx, node, "Secondary Axis")
    const primaryAxis = AXIS_INDEX[String(node.primary_axis ?? "Z")] ?? 2
    const secondaryAxis = AXIS_INDEX[String(node.secondary_axis ?? "X")] ?? 0
    return rotationField("Axes to Rotation", (index, context) => {
      if (primaryAxis === secondaryAxis) return [1, 0, 0, 0]
      return axesToRotation(primary(index, context), secondary(index, context), primaryAxis, secondaryAxis)
    })
  })

  registerNode("ROTATE_EULER", (ctx, node) => {
    const rotation = readVec(ctx, node, readInput(node, "Rotation") ? "Rotation" : "Euler")
    const rotateBy = readVec(ctx, node, "Rotate By")
    const axis = readVec(ctx, node, "Axis")
    const angle = readFloat(ctx, node, "Angle")
    const useAxisAngle = String(node.rotation_type ?? "EULER") === "AXIS_ANGLE"
    const local = String(node.space ?? "OBJECT") === "LOCAL"
    return createField<Vec3>("Rotate Euler", "vec3", (index, context) => {
      const input = eulerToMat3(rotation(index, context))
      const rot = useAxisAngle ? axisAngleToMat3(axis(index, context), angle(index, context)) : eulerToMat3(rotateBy(index, context))
      return anyMat3ToEuler(local ? mulMat3(input, rot) : mulMat3(rot, input))
    })
  })

  registerNode("VECTOR_ROTATE", (ctx, node) => {
    const vector = readVec(ctx, node, "Vector")
    const center = readVec(ctx, node, "Center")
    const axis = readVec(ctx, node, "Axis")
    const angle = readFloat(ctx, node, "Angle")
    const rotation = readVec(ctx, node, "Rotation")
    const type = String(node.rotation_type ?? "AXIS_ANGLE")
    const invert = Boolean(node.invert)
    return createField<Vec3>("Vector Rotate", "vec3", (index, context) => {
      const c = center(index, context)
      const p = vector(index, context)
      const v: Vec3 = [p[0] - c[0], p[1] - c[1], p[2] - c[2]]
      const a = angle(index, context) * (invert ? -1 : 1)
      let q: Quat
      switch (type) {
        case "X_AXIS": q = axisAngleToQuat([1, 0, 0], a); break
        case "Y_AXIS": q = axisAngleToQuat([0, 1, 0], a); break
        case "Z_AXIS": q = axisAngleToQuat([0, 0, 1], a); break
        case "EULER_XYZ": {
          q = eulerToQuat(rotation(index, context))
          if (invert) q = invertQuat(q)
          break
        }
        default: {
          const ax = axis(index, context)
          if (isZero(ax)) return p
          q = axisAngleToQuat(normalize(ax), a)
        }
      }
      const r = rotateByQuat(q, v)
      return [r[0] + c[0], r[1] + c[1], r[2] + c[2]]
    })
  })

  /* --- Matrices ------------------------------------------------------------------------------- */
  registerNode("COMBINE_MATRIX", (ctx, node) => {
    const entries: Array<Eval<number>> = []
    for (let col = 1; col <= 4; col += 1) {
      for (let row = 1; row <= 4; row += 1) {
        const name = `Column ${col} Row ${row}`
        entries.push(readInput(node, name) ? readFloat(ctx, node, name) : () => (col === row ? 1 : 0))
      }
    }
    const single = node.inputs.every((input) => input.links.length === 0)
    return matrixValue("Combine Matrix", (index, context) => entries.map((entry) => entry(index, context)), single)
  })

  registerNode("SEPARATE_MATRIX", (ctx, node, socketId) => {
    const matrix = readMatrix(ctx, node, "Matrix")
    const match = /Column (\d) Row (\d)/.exec(socketId)
    const element = match ? (Number(match[1]) - 1) * 4 + (Number(match[2]) - 1) : 0
    return createField<number>(socketId, "float", (index, context) => matrix(index, context)[element])
  })

  registerNode("COMBINE_TRANSFORM", (ctx, node) => {
    const translation = readVec(ctx, node, "Translation")
    const rotation = readRotation(ctx, node, "Rotation")
    const scale = readVec(ctx, node, "Scale")
    const single = node.inputs.every((input) => input.links.length === 0)
    return matrixValue(
      "Combine Transform",
      (index, context) => {
        const q = rotation(index, context)
        // A negligible rotation is skipped entirely (from_location / from_scale).
        return fromLocRotScale(translation(index, context), quatAngle(q) < 1e-7 ? [1, 0, 0, 0] : q, scale(index, context))
      },
      single,
    )
  })

  registerNode("SEPARATE_TRANSFORM", (ctx, node, socketId) => {
    const matrix = readMatrix(ctx, node, "Transform")
    if (socketId === "Translation") {
      return createField<Vec3>("Translation", "vec3", (index, context) => {
        const m = matrix(index, context)
        return [m[12], m[13], m[14]]
      })
    }
    if (socketId === "Scale") {
      return createField<Vec3>("Scale", "vec3", (index, context) => normalizeMat3(mat4ToMat3(matrix(index, context))).size)
    }
    return rotationField("Separate Transform Rotation", (index, context) =>
      mat3ToQuatSafe(normalizeMat3(mat4ToMat3(matrix(index, context))).matrix),
    )
  })

  const matrixUnary = (type: string | string[], label: string, op: (m: Mat4) => Mat4) =>
    registerNode(type, (ctx, node) => {
      const matrix = readMatrix(ctx, node, "Matrix")
      return matrixValue(label, (index, context) => op(matrix(index, context)), isSingleMatrixInput(ctx, node, "Matrix"))
    })
  matrixUnary("TRANSPOSE_MATRIX", "Transpose Matrix", transposeMat4)

  registerNode("INVERT_MATRIX", (ctx, node, socketId) => {
    const matrix = readMatrix(ctx, node, "Matrix")
    if (socketId === "Invertible") {
      return createField<boolean>("Invertible", "bool", (index, context) => invertMat4(matrix(index, context)).invertible)
    }
    return matrixValue("Invert Matrix", (index, context) => invertMat4(matrix(index, context)).matrix, isSingleMatrixInput(ctx, node, "Matrix"))
  })

  registerNode("MATRIX_MULTIPLY", (ctx, node) => {
    const a = readMatrixOfSocket(ctx, node.inputs[0])
    const b = readMatrixOfSocket(ctx, node.inputs[1])
    const single = isSingleMatrixSocket(ctx, node.inputs[0]) && isSingleMatrixSocket(ctx, node.inputs[1])
    return matrixValue("Multiply Matrices", (index, context) => mulMat4(a(index, context), b(index, context)), single)
  })

  registerNode("MATRIX_DETERMINANT", (ctx, node) => {
    const matrix = readMatrix(ctx, node, "Matrix")
    return createField<number>("Determinant", "float", (index, context) => determinantMat4(matrix(index, context)))
  })

  registerNode(["MATRIX_SVD", "FunctionNodeMatrixSVD"], (ctx, node, socketId) => {
    const matrix = readMatrix(ctx, node, "Matrix")
    const compute = (index: number, context: FieldContext) => svd3(mat4ToMat3(matrix(index, context)))
    if (socketId === "S") return createField<Vec3>("S", "vec3", (index, context) => compute(index, context).s)
    const single = isSingleMatrixInput(ctx, node, "Matrix")
    if (socketId === "V") return matrixValue("SVD V", (index, context) => mat3ToMat4(compute(index, context).v), single)
    return matrixValue("SVD U", (index, context) => mat3ToMat4(compute(index, context).u), single)
  })

  const vectorByMatrix = (type: string, vectorName: string, op: (m: Mat4, v: Vec3) => Vec3) =>
    registerNode(type, (ctx, node) => {
      const vector = readVec(ctx, node, vectorName)
      const matrix = readMatrix(ctx, node, "Transform")
      return createField<Vec3>(type, "vec3", (index, context) => op(matrix(index, context), vector(index, context)))
    })
  vectorByMatrix("TRANSFORM_POINT", "Vector", transformPoint)
  vectorByMatrix("TRANSFORM_DIRECTION", "Direction", transformDirection)
  vectorByMatrix("PROJECT_POINT", "Vector", projectPoint)

  /* --- Strings -------------------------------------------------------------------------------- */
  registerNode("STRING_LENGTH", (ctx, node) => {
    const text = readString(ctx, node, "String")
    return createField<number>("String Length", "float", (index, context) => utf8Length(text(index, context)))
  })

  registerNode("SLICE_STRING", (ctx, node) => {
    const text = readString(ctx, node, "String")
    const position = readInt(ctx, node, "Position")
    const length = readInt(ctx, node, "Length")
    return createStringField("Slice String", (index, context) =>
      sliceString(text(index, context), position(index, context), length(index, context)),
    )
  })

  registerNode("REPLACE_STRING", (ctx, node) => {
    const text = readString(ctx, node, "String")
    const find = readString(ctx, node, "Find")
    const replace = readString(ctx, node, "Replace")
    return createStringField("Replace String", (index, context) =>
      replaceString(text(index, context), find(index, context), replace(index, context)),
    )
  })

  registerNode(["FIND_IN_STRING", "FunctionNodeFindInString"], (ctx, node, socketId) => {
    const text = readString(ctx, node, "String")
    const search = readString(ctx, node, "Search")
    const fromEnd = String(node.mode ?? "FROM_START") === "FROM_END"
    const count = socketId === "Count"
    return createField<number>(socketId, "float", (index, context) => {
      const result = findInString(text(index, context), search(index, context), fromEnd)
      return count ? result.count : result.first
    })
  })

  registerNode(["MATCH_STRING", "FunctionNodeMatchString"], (ctx, node) => {
    const text = readString(ctx, node, "String")
    const key = readString(ctx, node, "Key")
    const operation = String(node.operation ?? "STARTS_WITH")
    return createField<boolean>("Match String", "bool", (index, context) =>
      matchString(text(index, context), operation, key(index, context)),
    )
  })

  registerNode("VALUE_TO_STRING", (ctx, node) => {
    const isInt = String(node.data_type ?? "FLOAT") === "INT"
    if (isInt) {
      const value = readInt(ctx, node, "Value")
      return createStringField("Value to String", (index, context) => String(value(index, context)))
    }
    const value = readFloat(ctx, node, "Value")
    const decimals = readInt(ctx, node, "Decimals")
    return createStringField("Value to String", (index, context) => floatToFixed(value(index, context), decimals(index, context)))
  })

  registerNode(["STRING_TO_VALUE", "FunctionNodeStringToValue"], (ctx, node, socketId) => {
    const text = readString(ctx, node, "String")
    const isInt = String(node.data_type ?? "FLOAT") === "INT"
    const parse = isInt ? parseIntPrefix : parseFloatPrefix
    const wantLength = socketId === "Length"
    return createField<number>(socketId, "float", (index, context) => {
      const result = parse(text(index, context))
      return wantLength ? result.length : result.value
    })
  })

  registerNode(["FORMAT_STRING", "FunctionNodeFormatString"], (ctx, node) => {
    const format = readString(ctx, node, "Format")
    const items = node.inputs
      .filter((input) => input.identifier !== "Format" && input.identifier !== "__extend__" && input.type !== "CUSTOM")
      .map((input) => {
        const kind: FormatValue["kind"] = input.type === "INT" ? "int" : input.type === "STRING" ? "string" : "float"
        const value: Eval<FormatValue> =
          kind === "string"
            ? ((reader) => (index, context) => ({ kind, value: reader(index, context) }))(readStringOfSocket(ctx, input))
            : ((reader) => (index, context) => ({ kind, value: kind === "int" ? int(reader(index, context)) : reader(index, context) }) as FormatValue)(
                readFloat(ctx, node, input.identifier),
              )
        return { name: input.name, value }
      })
    return createStringField("Format String", (index, context) =>
      formatString(format(index, context), items.map((item) => ({ name: item.name, value: item.value(index, context) }))) ?? "",
    )
  })

  registerNode("STRING_JOIN", (ctx, node) => {
    const delimiter = readString(ctx, node, "Delimiter")
    const socket = socketOf(node, "Strings")
    const parts = (socket?.links ?? []).map((link) => stringOfValue(ctx.evaluateOutput(link.node, link.socket), undefined))
    return createStringField("Join Strings", (index, context) =>
      parts.map((part) => part(index, context)).join(delimiter(index, context)),
    )
  })
}

function isSingleMatrixSocket(ctx: NodeContext, socket: BlenderSocket | undefined) {
  const linked = readLinkedValue(ctx, socket)
  return !linked || (isMatrixValue(linked) && !linked.evaluate)
}

function isSingleMatrixInput(ctx: NodeContext, node: BlenderNode, identifier: string) {
  return isSingleMatrixSocket(ctx, socketOf(node, identifier))
}
