/**
 * Field math, color and conversion nodes (Math, Vector Math, Map Range, Clamp, Mix, Mix RGB,
 * Compare, Boolean Math, Float / RGB / Vector Curves, Color Ramp, Gamma, Blackbody,
 * Combine / Separate XYZ, Value). Registered before the legacy graph.ts switch, so entries here
 * take precedence over the old handlers. The math itself lives in src/engine/blender/.
 */
import {
  CurveMapping,
  blackbody,
  colorRampEvaluate,
  gammaColor,
  luminance,
  rampBlend,
  type Color4,
  type ColorRampData,
  type CurveMappingData,
} from "../blender/color"
import {
  clampNode,
  compareFloat,
  compareInt,
  compareVector,
  f3,
  interpolateFloat,
  mapRangeFloat,
  mapRangeVector,
  mathOperation,
  vectorMathOperation,
} from "../blender/fieldMath"
import { quatToEulerXYZ, type Quat } from "../blender/rotation"
import {
  readBoolField,
  readFloatField,

  readLinkedValue,
  readOutput,
  readStringValue,
  readVec3Field,
  socketValueKind,
  type NodeContext,
} from "../context"
import { createField, type Field, type FieldContext } from "../fields"
import type { BlenderNode, BlenderSocket, Vec3 } from "../types"
import { isFieldValue } from "../values"
import { registerNode } from "./registry"

const f = Math.fround

/* ---- socket helpers --------------------------------------------------------------------------- */

/** Exact socket lookup (identifier first, then name); undefined when the node has no such socket. */
export function findInput(node: BlenderNode, ...ids: string[]): BlenderSocket | undefined {
  for (const id of ids) {
    const socket =
      node.inputs.find((s) => s.identifier === id && s.enabled !== false) ??
      node.inputs.find((s) => s.identifier === id) ??
      node.inputs.find((s) => s.name === id && s.enabled !== false) ??
      node.inputs.find((s) => s.name === id)
    if (socket) return socket
  }
  return undefined
}

function firstInputId(node: BlenderNode, ...ids: string[]) {
  return findInput(node, ...ids)?.identifier ?? ids[0]
}

/** Type of the output socket feeding `socket` (e.g. "RGBA"), if linked. */
function linkedSourceType(ctx: NodeContext, socket: BlenderSocket | undefined): string | undefined {
  const link = socket?.links[0]
  if (!link) return undefined
  const source = ctx.nodesByName.get(link.node)
  return source?.outputs.find((s) => s.identifier === link.socket)?.type ??
    source?.outputs.find((s) => s.name === link.socket)?.type
}

/**
 * Float input with Blender's implicit conversions: color -> float is the luminance,
 * vector -> float the component average, bool -> 0/1.
 */
export function readFloatIn(ctx: NodeContext, node: BlenderNode, ...ids: string[]): Field<number> {
  const socket = findInput(node, ...ids)
  if (!socket) {
    return createField<number>(ids[0], "float", () => 0)
  }
  if (linkedSourceType(ctx, socket) === "RGBA") {
    const linked = readLinkedValue(ctx, socket)
    if (linked && isFieldValue(linked) && linked.valueKind === "vec3") {
      const color = linked as Field<Vec3>
      return createField<number>(`${color.label} -> Luminance`, "float", (index, context) =>
        luminance(color.evaluate(index, context)),
      )
    }
  }
  return readFloatField(ctx, node, socket.identifier)
}

/** Int input: float values are truncated toward zero (int32(a)). */
export function readIntIn(ctx: NodeContext, node: BlenderNode, ...ids: string[]): Field<number> {
  const field = readFloatIn(ctx, node, ...ids)
  return createField<number>(field.label, "float", (index, context) => Math.trunc(f(field.evaluate(index, context))) | 0)
}

export function readBoolIn(ctx: NodeContext, node: BlenderNode, ...ids: string[]): Field<boolean> {
  const socket = findInput(node, ...ids)
  if (!socket) {
    return createField<boolean>(ids[0], "bool", () => false)
  }
  if (linkedSourceType(ctx, socket) === "RGBA") {
    const lum = readFloatIn(ctx, node, socket.identifier)
    return createField<boolean>(lum.label, "bool", (index, context) => lum.evaluate(index, context) > 0)
  }
  return readBoolField(ctx, node, socket.identifier)
}

export function readVecIn(ctx: NodeContext, node: BlenderNode, ...ids: string[]): Field<Vec3> {
  const socket = findInput(node, ...ids)
  if (!socket) {
    return createField<Vec3>(ids[0], "vec3", () => [0, 0, 0])
  }
  return readVec3Field(ctx, node, socket.identifier)
}

function upper(value: unknown, fallback: string) {
  return String(value ?? fallback).toUpperCase()
}

type FC = FieldContext

/* ---- rotation helpers (Mix ROTATION) --------------------------------------------------------- */

function eulerToQuat(e: Vec3): Quat {
  const ti = e[0] * 0.5
  const tj = e[1] * 0.5
  const th = e[2] * 0.5
  const ci = Math.cos(ti)
  const cj = Math.cos(tj)
  const ch = Math.cos(th)
  const si = Math.sin(ti)
  const sj = Math.sin(tj)
  const sh = Math.sin(th)
  const cc = ci * ch
  const cs = ci * sh
  const sc = si * ch
  const ss = si * sh
  return [cj * cc + sj * ss, cj * sc - sj * cs, cj * ss + sj * cc, cj * cs - sj * sc]
}

function quatMul(a: Quat, b: Quat): Quat {
  return [
    a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
    a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
    a[0] * b[2] + a[2] * b[0] + a[3] * b[1] - a[1] * b[3],
    a[0] * b[3] + a[3] * b[0] + a[1] * b[2] - a[2] * b[1],
  ]
}

/** math::interpolate(Quaternion): a * pow(conj(a) * b, t), shortest path. */
function quatInterpolate(a: Quat, b: Quat, t: number): Quat {
  const dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
  let d = quatMul([a[0], -a[1], -a[2], -a[3]], b)
  if (dot < 0) d = [-d[0], -d[1], -d[2], -d[3]]
  const halfAngle = t * Math.acos(Math.min(Math.max(d[0], -1), 1))
  const len = Math.hypot(d[1], d[2], d[3])
  const s = Math.sin(halfAngle)
  const axis = len > 1e-35 ? [d[1] / len, d[2] / len, d[3] / len] : [0, 0, 0]
  return quatMul(a, [Math.cos(halfAngle), s * axis[0], s * axis[1], s * axis[2]])
}

/* ---- registration ------------------------------------------------------------------------------ */

export function registerMathNodes() {
  registerNode("VALUE", (_ctx, node) => {
    const value = Number(node.outputs[0]?.value ?? 0)
    return createField<number>(node.label || node.name, "float", () => value)
  })

  registerNode("MATH", (ctx, node) => {
    const operation = upper(node.operation, "ADD")
    const a = readFloatIn(ctx, node, "Value")
    const b = readFloatIn(ctx, node, "Value_001")
    const c = readFloatIn(ctx, node, "Value_002")
    const useClamp = Boolean(node.use_clamp)
    return createField<number>(`Math ${operation}`, "float", (index, context) => {
      const result = mathOperation(operation, a.evaluate(index, context), b.evaluate(index, context), c.evaluate(index, context))
      return useClamp ? Math.min(Math.max(result, 0), 1) : result
    })
  })

  registerNode("VECT_MATH", (ctx, node, socketId) => {
    const operation = upper(node.operation, "ADD")
    const a = readVecIn(ctx, node, "Vector")
    const b = readVecIn(ctx, node, "Vector_001")
    const c = readVecIn(ctx, node, "Vector_002")
    const scaleSocket = findInput(node, "Scale")
    const scale = scaleSocket ? readFloatIn(ctx, node, "Scale") : createField<number>("Scale", "float", () => 1)
    const evaluate = (index: number, context: FC) =>
      vectorMathOperation(operation, a.evaluate(index, context), b.evaluate(index, context), c.evaluate(index, context), scale.evaluate(index, context))
    if (socketId === "Value") {
      return createField<number>(`Vector Math ${operation}`, "float", (index, context) => {
        const result = evaluate(index, context)
        return typeof result === "number" ? result : 0
      })
    }
    return createField<Vec3>(`Vector Math ${operation}`, "vec3", (index, context) => {
      const result = evaluate(index, context)
      return typeof result === "number" ? [0, 0, 0] : result
    })
  })

  registerNode("MAP_RANGE", (ctx, node, socketId) => {
    const interpolation = upper(node.interpolation_type, "LINEAR")
    const clampSocket = findInput(node, "Clamp")
    const clamp = node.clamp !== undefined ? Boolean(node.clamp) : clampSocket ? Boolean(clampSocket.value) : true
    const dataType = upper(node.data_type, socketId === "Vector" ? "FLOAT_VECTOR" : "FLOAT")
    if (dataType === "FLOAT_VECTOR") {
      const value = readVecIn(ctx, node, "Vector")
      const fromMin = readVecIn(ctx, node, "From_Min_FLOAT3")
      const fromMax = readVecIn(ctx, node, "From_Max_FLOAT3")
      const toMin = readVecIn(ctx, node, "To_Min_FLOAT3")
      const toMax = readVecIn(ctx, node, "To_Max_FLOAT3")
      const steps = readVecIn(ctx, node, "Steps_FLOAT3")
      return createField<Vec3>("Vector Map Range", "vec3", (index, context) =>
        mapRangeVector(
          interpolation,
          clamp,
          value.evaluate(index, context),
          fromMin.evaluate(index, context),
          fromMax.evaluate(index, context),
          toMin.evaluate(index, context),
          toMax.evaluate(index, context),
          steps.evaluate(index, context),
        ),
      )
    }
    const value = readFloatIn(ctx, node, "Value")
    const fromMin = readFloatIn(ctx, node, "From Min")
    const fromMax = readFloatIn(ctx, node, "From Max")
    const toMin = readFloatIn(ctx, node, "To Min")
    const toMax = readFloatIn(ctx, node, "To Max")
    const steps = readFloatIn(ctx, node, "Steps")
    return createField<number>("Map Range", "float", (index, context) =>
      mapRangeFloat(
        interpolation,
        clamp,
        value.evaluate(index, context),
        fromMin.evaluate(index, context),
        fromMax.evaluate(index, context),
        toMin.evaluate(index, context),
        toMax.evaluate(index, context),
        steps.evaluate(index, context),
      ),
    )
  })

  registerNode("CLAMP", (ctx, node) => {
    const type = upper(node.clamp_type, "MINMAX")
    const value = readFloatIn(ctx, node, "Value")
    const min = readFloatIn(ctx, node, "Min")
    const max = readFloatIn(ctx, node, "Max")
    return createField<number>("Clamp", "float", (index, context) =>
      clampNode(type, value.evaluate(index, context), min.evaluate(index, context), max.evaluate(index, context)),
    )
  })

  registerNode("MIX", (ctx, node, socketId) => {
    const output = readOutput(node, socketId) ?? node.outputs[0]
    const dataType = upper(
      node.data_type,
      output?.type === "RGBA" ? "RGBA" : output?.type === "ROTATION" ? "ROTATION" : socketValueKind(output) === "vec3" ? "VECTOR" : "FLOAT",
    )
    const clampFactor = node.clamp_factor === undefined ? true : Boolean(node.clamp_factor)
    const clampResult = Boolean(node.clamp_result)
    const clamp01 = (t: number) => Math.min(Math.max(t, 0), 1)
    const factor = readFloatIn(ctx, node, "Factor_Float", "Factor", "Fac")

    if (dataType === "VECTOR") {
      const a = readVecIn(ctx, node, firstInputId(node, "A_Vector", "A", "Vector"))
      const b = readVecIn(ctx, node, firstInputId(node, "B_Vector", "B", "Vector_001"))
      if (upper(node.factor_mode, "UNIFORM") === "NON_UNIFORM") {
        const vfac = readVecIn(ctx, node, "Factor_Vector")
        return createField<Vec3>("Mix Vector", "vec3", (index, context) => {
          const t = f3(vfac.evaluate(index, context)).map((x) => (clampFactor ? clamp01(x) : x))
          const va = f3(a.evaluate(index, context))
          const vb = f3(b.evaluate(index, context))
          return [0, 1, 2].map((i) => f(f(va[i] * f(1 - t[i])) + f(vb[i] * t[i]))) as Vec3
        })
      }
      return createField<Vec3>("Mix Vector", "vec3", (index, context) => {
        let t = f(factor.evaluate(index, context))
        if (clampFactor) t = clamp01(t)
        const va = f3(a.evaluate(index, context))
        const vb = f3(b.evaluate(index, context))
        return [0, 1, 2].map((i) => interpolateFloat(va[i], vb[i], t)) as Vec3
      })
    }
    if (dataType === "RGBA") {
      const blend = upper(node.blend_type, "MIX")
      const a = readVecIn(ctx, node, firstInputId(node, "A_Color", "A"))
      const b = readVecIn(ctx, node, firstInputId(node, "B_Color", "B"))
      return createField<Vec3>(`Mix Color ${blend}`, "vec3", (index, context) => {
        let t = f(factor.evaluate(index, context))
        if (clampFactor) t = clamp01(t)
        const va = a.evaluate(index, context)
        const vb = b.evaluate(index, context)
        const result = rampBlend(blend, [va[0], va[1], va[2], 1], t, [vb[0], vb[1], vb[2], 1])
        return (clampResult ? result.slice(0, 3).map(clamp01) : result.slice(0, 3)) as Vec3
      })
    }
    if (dataType === "ROTATION") {
      const a = readVecIn(ctx, node, firstInputId(node, "A_Rotation", "A"))
      const b = readVecIn(ctx, node, firstInputId(node, "B_Rotation", "B"))
      return createField<Vec3>("Mix Rotation", "vec3", (index, context) => {
        let t = f(factor.evaluate(index, context))
        if (clampFactor) t = clamp01(t)
        const qa = eulerToQuat(a.evaluate(index, context))
        const qb = eulerToQuat(b.evaluate(index, context))
        return quatToEulerXYZ(quatInterpolate(qa, qb, t))
      })
    }
    const a = readFloatIn(ctx, node, "A_Float", "A", "Value")
    const b = readFloatIn(ctx, node, "B_Float", "B", "Value_001")
    return createField<number>("Mix Float", "float", (index, context) => {
      let t = f(factor.evaluate(index, context))
      if (clampFactor) t = clamp01(t)
      return interpolateFloat(f(a.evaluate(index, context)), f(b.evaluate(index, context)), t)
    })
  })

  registerNode("MIX_RGB", (ctx, node) => {
    const blend = upper(node.blend_type, "MIX")
    const useClamp = Boolean(node.use_clamp)
    const factor = readFloatIn(ctx, node, "Fac", "Factor")
    const a = readVecIn(ctx, node, "Color1")
    const b = readVecIn(ctx, node, "Color2")
    const clamp01 = (t: number) => Math.min(Math.max(t, 0), 1)
    return createField<Vec3>(`Mix RGB ${blend}`, "vec3", (index, context) => {
      const t = clamp01(f(factor.evaluate(index, context)))
      const va = a.evaluate(index, context)
      const vb = b.evaluate(index, context)
      const result = rampBlend(blend, [va[0], va[1], va[2], 1], t, [vb[0], vb[1], vb[2], 1])
      return (useClamp ? result.slice(0, 3).map(clamp01) : result.slice(0, 3)) as Vec3
    })
  })

  registerNode("COMPARE", (ctx, node) => {
    const operation = upper(node.operation, "GREATER_THAN")
    const dataType = upper(node.data_type, "FLOAT")
    const epsilon = readFloatIn(ctx, node, "Epsilon")
    switch (dataType) {
      case "INT": {
        const a = readIntIn(ctx, node, "A_INT", "A")
        const b = readIntIn(ctx, node, "B_INT", "B")
        return createField<boolean>("Compare Int", "bool", (index, context) =>
          compareInt(operation, a.evaluate(index, context), b.evaluate(index, context)),
        )
      }
      case "VECTOR": {
        const mode = upper(node.mode, "ELEMENT")
        const a = readVecIn(ctx, node, "A_VEC3", "A")
        const b = readVecIn(ctx, node, "B_VEC3", "B")
        const c = readFloatIn(ctx, node, "C")
        const angle = readFloatIn(ctx, node, "Angle")
        return createField<boolean>("Compare Vector", "bool", (index, context) =>
          compareVector(
            operation,
            mode,
            a.evaluate(index, context),
            b.evaluate(index, context),
            c.evaluate(index, context),
            angle.evaluate(index, context),
            epsilon.evaluate(index, context),
          ),
        )
      }
      case "RGBA": {
        const a = readVecIn(ctx, node, "A_COL", "A")
        const b = readVecIn(ctx, node, "B_COL", "B")
        return createField<boolean>("Compare Color", "bool", (index, context) => {
          const ca = f3(a.evaluate(index, context))
          const cb = f3(b.evaluate(index, context))
          const eps = f(epsilon.evaluate(index, context))
          switch (operation) {
            case "EQUAL":
              return ca.every((x, i) => Math.abs(f(x - cb[i])) <= eps)
            case "NOT_EQUAL":
              return ca.some((x, i) => Math.abs(f(x - cb[i])) > eps)
            case "BRIGHTER":
              return luminance(ca) > luminance(cb)
            case "DARKER":
              return luminance(ca) < luminance(cb)
            default:
              return false
          }
        })
      }
      case "STRING": {
        const a = readStringValue(ctx, node, firstInputId(node, "A_STR", "A"))
        const b = readStringValue(ctx, node, firstInputId(node, "B_STR", "B"))
        const result = operation === "NOT_EQUAL" ? a !== b : operation === "EQUAL" ? a === b : false
        return createField<boolean>("Compare String", "bool", () => result)
      }
      default: {
        const a = readFloatIn(ctx, node, "A", "Value")
        const b = readFloatIn(ctx, node, "B", "Value_001")
        return createField<boolean>("Compare", "bool", (index, context) =>
          compareFloat(operation, a.evaluate(index, context), b.evaluate(index, context), epsilon.evaluate(index, context)),
        )
      }
    }
  })

  registerNode("BOOLEAN_MATH", (ctx, node) => {
    const operation = upper(node.operation, "AND")
    const a = readBoolIn(ctx, node, "Boolean")
    const b = readBoolIn(ctx, node, "Boolean_001")
    const op = (x: boolean, y: boolean) => {
      switch (operation) {
        case "AND":
          return x && y
        case "OR":
          return x || y
        case "NOT":
          return !x
        case "NAND":
          return !(x && y)
        case "NOR":
          return !(x || y)
        case "XNOR":
          return x === y
        case "XOR":
          return x !== y
        case "IMPLY":
          return !x || y
        case "NIMPLY":
          return x && !y
        default:
          return false
      }
    }
    return createField<boolean>(`Boolean ${operation}`, "bool", (index, context) =>
      op(a.evaluate(index, context), b.evaluate(index, context)),
    )
  })

  registerNode(["FLOAT_CURVE", "CURVE_FLOAT"], (ctx, node) => {
    const mapping = new CurveMapping(node.mapping as CurveMappingData | undefined, 1, [0, 0, 1, 1])
    const value = readFloatIn(ctx, node, "Value")
    const factor = readFloatIn(ctx, node, "Factor")
    return createField<number>("Float Curve", "float", (index, context) => {
      const input = f(value.evaluate(index, context))
      const out = mapping.evaluateClipped(0, input)
      const fac = f(factor.evaluate(index, context))
      return fac !== 1 ? f(f(f(1 - fac) * input) + f(fac * out)) : out
    })
  })

  registerNode("CURVE_RGB", (ctx, node) => {
    const mapping = new CurveMapping(node.mapping as CurveMappingData | undefined, 4, [0, 0, 1, 1])
    const color = readVecIn(ctx, node, "Color")
    const factor = readFloatIn(ctx, node, "Fac", "Factor")
    return createField<Vec3>("RGB Curves", "vec3", (index, context) => {
      const input = f3(color.evaluate(index, context))
      const out = input.map((x, i) => mapping.evaluateCurve(i, mapping.evaluateCurve(3, x))) as Vec3
      const fac = f(factor.evaluate(index, context))
      return fac !== 1 ? (input.map((x, i) => f(f(f(1 - fac) * x) + f(fac * out[i]))) as Vec3) : out
    })
  })

  registerNode("CURVE_VEC", (ctx, node) => {
    const mapping = new CurveMapping(node.mapping as CurveMappingData | undefined, 3, [-1, -1, 1, 1])
    const vector = readVecIn(ctx, node, "Vector")
    const factor = readFloatIn(ctx, node, "Fac", "Factor")
    return createField<Vec3>("Vector Curves", "vec3", (index, context) => {
      const input = f3(vector.evaluate(index, context))
      const out = input.map((x, i) => mapping.evaluateCurve(i, x)) as Vec3
      const fac = f(factor.evaluate(index, context))
      return fac !== 1 ? (input.map((x, i) => f(f(f(1 - fac) * x) + f(fac * out[i]))) as Vec3) : out
    })
  })

  registerNode(["COLOR_RAMP", "VALTORGB"], (ctx, node, socketId) => {
    const ramp = node.color_ramp as ColorRampData | undefined
    const factor = readFloatIn(ctx, node, "Fac", "Factor")
    const evaluate = (index: number, context: FC): Color4 => colorRampEvaluate(ramp, factor.evaluate(index, context))
    if (socketId === "Alpha") {
      return createField<number>("Color Ramp Alpha", "float", (index, context) => evaluate(index, context)[3])
    }
    return createField<Vec3>("Color Ramp", "vec3", (index, context) => evaluate(index, context).slice(0, 3) as Vec3)
  })

  registerNode("GAMMA", (ctx, node) => {
    const color = readVecIn(ctx, node, "Color")
    const gamma = readFloatIn(ctx, node, "Gamma")
    return createField<Vec3>("Gamma", "vec3", (index, context) =>
      gammaColor(color.evaluate(index, context), gamma.evaluate(index, context)),
    )
  })

  registerNode("BLACKBODY", (ctx, node) => {
    const temperature = readFloatIn(ctx, node, "Temperature")
    return createField<Vec3>("Blackbody", "vec3", (index, context) => blackbody(temperature.evaluate(index, context)))
  })

  registerNode("COMBXYZ", (ctx, node) => {
    const x = readFloatIn(ctx, node, "X")
    const y = readFloatIn(ctx, node, "Y")
    const z = readFloatIn(ctx, node, "Z")
    return createField<Vec3>("Combine XYZ", "vec3", (index, context) => [
      x.evaluate(index, context),
      y.evaluate(index, context),
      z.evaluate(index, context),
    ])
  })

  registerNode("SEPXYZ", (ctx, node, socketId) => {
    const vector = readVecIn(ctx, node, "Vector")
    const axis = socketId === "Y" ? 1 : socketId === "Z" ? 2 : 0
    return createField<number>(`Separate ${socketId}`, "float", (index, context) => vector.evaluate(index, context)[axis])
  })
}

