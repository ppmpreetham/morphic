/**
 * Shared helpers for zones, groups and utility nodes: socket defaults for every socket type,
 * implicit conversions between socket types, string/menu values and zone body contexts.
 */
import { Matrix4 } from "three"
import { asBoolField, asFloatField, createField, type Field } from "../fields"
import { createEmptyGeoState } from "../geo"
import {
  fallbackRuntimeValueForSocket,
  legacyEvaluate,
  readLinkedValue,
  type NodeContext,
} from "../context"
import type { BlenderNode, BlenderSocket, Vec3 } from "../types"
import {
  createMatrixValue,
  createStringField,
  isStringField,
  isFieldValue,
  isGeometryValue,
  type BundleValue,
  type ClosureValue,
  type RuntimeValue,
} from "../values"

// ---------------------------------------------------------------------------
// Strings and menus travel as string fields (values.ts createStringField); menu values
// use the item name as the string.
// ---------------------------------------------------------------------------

export function stringValue(text: string): RuntimeValue {
  return createStringField(text, () => text)
}

export function runtimeString(value: RuntimeValue | null | undefined): string | null {
  if (!value) return null
  if (isStringField(value)) return value.stringValue(0, { state: null, domain: "point" })
  if (isFieldValue(value)) return value.label
  if (isGeometryValue(value)) return value.metadata.name ?? ""
  return null
}

/** Reads a string/menu input: linked value or the socket's own value. */
export function readSocketString(ctx: NodeContext, socket: BlenderSocket | undefined): string {
  const linked = readLinkedValue(ctx, socket)
  const text = runtimeString(linked)
  if (text !== null) return text
  return typeof socket?.value === "string" ? socket.value : ""
}

// ---------------------------------------------------------------------------
// Defaults and conversions
// ---------------------------------------------------------------------------

export function emptyBundle(label = "Bundle"): BundleValue {
  return { kind: "bundle", label, entries: {} }
}

export function emptyClosure(label = "Closure"): ClosureValue {
  return { kind: "closure", label, treeName: "", inputs: [] }
}

/** Blender's default value of a socket (its stored value; empty data for non-value types). */
export function socketDefault(socket: BlenderSocket | undefined, label = "Socket"): RuntimeValue {
  switch (socket?.type as string | undefined) {
    case "STRING":
    case "MENU":
      return stringValue(typeof socket?.value === "string" ? socket.value : "")
    case "BUNDLE":
      return emptyBundle(label)
    case "CLOSURE":
      return emptyClosure(label)
    case "MATRIX":
      return createMatrixValue(`${label} Matrix`, new Matrix4().elements.slice())
    case "INT":
      return createField<number>(String(socket?.value ?? 0), "float", () => Math.trunc(Number(socket?.value ?? 0)))
    default:
      return fallbackRuntimeValueForSocket(socket, label)
  }
}

/** Value of an input socket: the linked value converted to the socket type, else its default. */
export function inputValue(ctx: NodeContext, node: BlenderNode, socket: BlenderSocket | undefined): RuntimeValue {
  const linked = readLinkedValue(ctx, socket)
  if (linked) {
    return convertToSocketType(linked, socket?.type)
  }
  return socketDefault(socket, `${node.name}:${socket?.name ?? "Socket"}`)
}

function fieldKindFor(socketType: string | undefined) {
  switch (socketType) {
    case "VALUE":
    case "INT":
      return "float" as const
    case "BOOLEAN":
      return "bool" as const
    case "VECTOR":
    case "RGBA":
    case "ROTATION":
      return "vec3" as const
    default:
      return null
  }
}

/** Blender's implicit conversions between field types (float/int/bool/vector/color). */
export function convertToSocketType(value: RuntimeValue, socketType: string | undefined): RuntimeValue {
  if (!isFieldValue(value)) return value
  const target = fieldKindFor(socketType)
  if (!target || target === value.valueKind) {
    if (socketType === "INT" && value.valueKind === "float") {
      // Float -> int conversion truncates (type_conversions.cc float_to_int).
      const source = value as Field<number>
      return createField<number>(value.label, "float", (index, context) => {
        const v = Number(source.evaluate(index, context))
        return Number.isFinite(v) ? Math.trunc(v) : 0
      })
    }
    return value
  }
  if (target === "float") {
    if (value.valueKind === "vec3") {
      const source = value as Field<Vec3>
      return createField<number>(value.label, "float", (index, context) => {
        const v = source.evaluate(index, context)
        return (v[0] + v[1] + v[2]) / 3
      })
    }
    return asFloatField(value as Field<number | boolean>)
  }
  if (target === "bool") {
    if (value.valueKind === "vec3") {
      const source = value as Field<Vec3>
      return createField<boolean>(value.label, "bool", (index, context) => {
        const v = source.evaluate(index, context)
        return v[0] !== 0 || v[1] !== 0 || v[2] !== 0
      })
    }
    return asBoolField(value as Field<number | boolean>)
  }
  const source = value as Field<number | boolean>
  return createField<Vec3>(value.label, "vec3", (index, context) => {
    const v = Number(source.evaluate(index, context))
    return [v, v, v]
  })
}

/** Whether a field value depends on the evaluation context (index, position, ...). */
export function evaluateSingle<T>(field: Field<T>): T {
  return field.evaluate(0, { state: null, domain: "point" })
}

// ---------------------------------------------------------------------------
// Zone bodies
// ---------------------------------------------------------------------------

export type ZoneKind = "repeat" | "foreach" | "closure" | "simulation"

/** Contexts created for zone bodies carry the enclosing zone kinds (for nesting checks). */
export interface ZoneAwareContext extends NodeContext {
  zoneStack?: ZoneKind[]
}

export function zoneStackOf(ctx: NodeContext): ZoneKind[] {
  return (ctx as ZoneAwareContext).zoneStack ?? []
}

/** The input node paired with a zone output node. */
export function pairedInputNode(ctx: NodeContext, outputNode: BlenderNode, inputType: string): BlenderNode | null {
  const byPair = ctx.tree.nodes.find(
    (candidate) => candidate.type === inputType && candidate.paired_output === outputNode.name,
  )
  if (byPair) return byPair
  const candidates = ctx.tree.nodes.filter((candidate) => candidate.type === inputType)
  if (candidates.length === 1 && ctx.tree.nodes.filter((n) => n.type === outputNode.type).length === 1) {
    return candidates[0]
  }
  return null
}

const bodyCache = new WeakMap<object, Map<string, Set<string>>>()

/**
 * Nodes inside a zone: everything that (transitively) depends on the zone input node, up to but
 * excluding the zone output node. Other nodes feeding the zone are evaluated once outside.
 */
export function zoneBodyNodes(ctx: NodeContext, inputNodeName: string, outputNodeName: string): Set<string> {
  let perTree = bodyCache.get(ctx.tree)
  if (!perTree) {
    perTree = new Map()
    bodyCache.set(ctx.tree, perTree)
  }
  const key = `${inputNodeName}\u0000${outputNodeName}`
  const cached = perTree.get(key)
  if (cached) return cached
  const dependents = new Map<string, string[]>()
  for (const candidate of ctx.tree.nodes) {
    for (const input of candidate.inputs) {
      for (const link of input.links) {
        const list = dependents.get(link.node) ?? []
        list.push(candidate.name)
        dependents.set(link.node, list)
      }
    }
  }
  const result = new Set<string>()
  const stack = [inputNodeName]
  while (stack.length > 0) {
    const name = stack.pop()!
    for (const next of dependents.get(name) ?? []) {
      if (next === outputNodeName || result.has(next)) continue
      result.add(next)
      stack.push(next)
    }
  }
  perTree.set(key, result)
  return result
}

/**
 * A context that re-evaluates the zone body with the zone input node's outputs bound by
 * `resolveInput`. Nodes outside the body are delegated (and cached) in the parent context.
 */
export function createBodyContext(
  ctx: NodeContext,
  body: Set<string>,
  inputNodeName: string,
  resolveInput: (socketId: string) => RuntimeValue,
  kind: ZoneKind,
): ZoneAwareContext {
  const cache = new Map<string, RuntimeValue>()
  const bodyCtx: ZoneAwareContext = {
    ...ctx,
    zoneStack: [...zoneStackOf(ctx), kind],
    evaluateOutput: (nodeName, socketId) => {
      if (nodeName === inputNodeName) {
        return resolveInput(socketId)
      }
      if (!body.has(nodeName)) {
        return ctx.evaluateOutput(nodeName, socketId)
      }
      const key = `${nodeName}:${socketId}`
      const cached = cache.get(key)
      if (cached) return cached
      const value = legacyEvaluate(bodyCtx, nodeName, socketId)
      cache.set(key, value)
      return value
    },
  }
  return bodyCtx
}

export function emptyGeometry(label: string) {
  return createEmptyGeoState(`${label} Empty`)
}

/** Items of a zone/bundle node: `[{ name, socket_type, ... }]` exported RNA collections. */
export interface NodeItem {
  name: string
  socket_type: string
  attribute_domain?: string
  domain?: string
}

export function nodeItems(node: BlenderNode, key: string): NodeItem[] {
  const items = node[key]
  return Array.isArray(items) ? (items as NodeItem[]) : []
}

/**
 * Value of an output socket that a node did not compute (Blender's set_default_remaining_outputs):
 * the socket type's default (zero, false, empty string, identity matrix, empty geometry), not the
 * socket's stored value.
 */
export function outputDefault(socket: BlenderSocket | undefined, label = "Socket"): RuntimeValue {
  if (!socket) return socketDefault(socket, label)
  const zero: BlenderSocket["value"] =
    socket.type === "BOOLEAN"
      ? false
      : socket.type === "STRING" || socket.type === "MENU"
        ? ""
        : socket.type === "VECTOR" || socket.type === "RGBA" || socket.type === "ROTATION"
          ? [0, 0, 0]
          : 0
  return socketDefault({ ...socket, value: zero }, label)
}
