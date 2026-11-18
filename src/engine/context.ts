import { Matrix4 } from "three"
import { luminance } from "./blender/color"
import {
  asBoolField,
  asFloatField,
  boolField,
  createField,
  floatField,
  type Field,
  type FieldContext,
  vec3Field,
} from "./fields"
import {
  cloneGeoState,
  createEmptyGeoState,
  ensureAttribute,
  writeAttributeValue,
} from "./geo"
import { attributeKindFromDataType } from "./operators"
import {
  DOMAIN_ORDER,
  type AttributeKind,
  type BlenderNode,
  type BlenderNodeTree,
  type BlenderSocket,
  type DomainName,
  type GeoState,
  type SelectionDebugInfo,
  type Vec3,
} from "./types"
import {
  createMatrixValue,
  createSceneObjectValue,
  createStringField,
  isFieldValue,
  isStringField,
  isGeometryValue,
  isSdfGridValue,
  isSceneObjectValue,
  type RuntimeValue,
  type SceneObjectValue,
} from "./values"

export interface SceneGlobals {
  geometryInput: GeoState
  timeSeconds: number
  frame: number
  collectionGeometries: GeoState[]
  collections: Record<string, GeoState[]>
  objects: Record<string, SceneObjectValue>
  images: Record<string, { url: string }>
  activeCamera: SceneObjectValue
  selfObject: SceneObjectValue
  isViewport: boolean
  mousePosition: {
    x: number
    y: number
    regionWidth: number
    regionHeight: number
  }
  mouseRay: {
    origin: Vec3
    direction: Vec3
  }
  viewport: {
    projection: number[]
    view: number[]
    isOrthographic: boolean
  }
}

export interface NodeContext {
  readonly tree: BlenderNodeTree
  readonly treeRegistry: Map<string, BlenderNodeTree>
  readonly nodesByName: Map<string, BlenderNode>
  readonly groupInputValues?: Map<string, RuntimeValue>
  readonly treeStack: string[]
  readonly globals: SceneGlobals
  readonly selections: SelectionDebugInfo[]
  evaluateOutput(nodeName: string, socketId: string): RuntimeValue
}

export type NodeExecutor = (
  ctx: NodeContext,
  node: BlenderNode,
  socketId: string,
) => RuntimeValue

export function outputKey(nodeName: string, socketId: string) {
  return `${nodeName}:${socketId}`
}

export function emptyFieldContext(domain: DomainName = "point"): FieldContext {
  return {
    state: null,
    domain,
  }
}

export function findSocket(sockets: BlenderSocket[], identifier: string, fallbackIndex = 0) {
  // Exact identifiers win; name lookups prefer sockets Blender marks as available,
  // because many nodes keep one hidden socket per data type under the same name.
  return (
    sockets.find((socket) => socket.identifier === identifier && socket.enabled !== false) ??
    sockets.find((socket) => socket.name === identifier && socket.enabled !== false) ??
    sockets.find((socket) => socket.identifier === identifier) ??
    sockets.find((socket) => socket.name === identifier) ??
    sockets[fallbackIndex]
  )
}

export function readInput(node: BlenderNode, socketIdentifier: string) {
  return findSocket(node.inputs, socketIdentifier)
}

export function readOutput(node: BlenderNode, socketIdentifier: string) {
  return findSocket(node.outputs, socketIdentifier)
}

export function interfaceSockets(sockets: BlenderSocket[]) {
  return sockets.filter((socket) => socket.identifier !== "__extend__")
}

export function matchInterfaceSocket(
  sockets: BlenderSocket[],
  referenceSocket: BlenderSocket | undefined,
  fallbackIndex = 0,
) {
  const filtered = interfaceSockets(sockets)
  if (referenceSocket) {
    const matched = filtered.find(
      (socket) =>
        socket.identifier === referenceSocket.identifier || socket.name === referenceSocket.name,
    )
    if (matched) {
      return matched
    }
  }
  return filtered[fallbackIndex]
}

export function socketIndexInInterface(
  sockets: BlenderSocket[],
  socket: BlenderSocket | undefined,
) {
  if (!socket) {
    return 0
  }
  return Math.max(0, interfaceSockets(sockets).findIndex((entry) => entry === socket))
}

export function coerceVector(
  value: boolean | number | string | Vec3 | [number, number, number, number] | null | undefined,
): Vec3 {
  if (Array.isArray(value)) {
    return [Number(value[0] ?? 0), Number(value[1] ?? 0), Number(value[2] ?? 0)]
  }
  return [Number(value ?? 0), Number(value ?? 0), Number(value ?? 0)]
}

export function coerceFloatValue(
  value: boolean | number | string | Vec3 | [number, number, number, number] | null | undefined,
) {
  if (Array.isArray(value)) {
    const length = Math.max(1, Math.min(value.length, 4))
    let sum = 0
    for (let index = 0; index < length; index += 1) {
      sum += Number(value[index] ?? 0)
    }
    return sum / length
  }
  if (typeof value === "boolean") {
    return value ? 1 : 0
  }
  return Number(value ?? 0)
}

export function coerceBoolValue(
  value: boolean | number | string | Vec3 | [number, number, number, number] | null | undefined,
) {
  if (Array.isArray(value)) {
    return value.some((component) => Math.abs(Number(component ?? 0)) > 1e-6)
  }
  if (typeof value === "number") {
    return value > 0
  }
  if (typeof value === "string") {
    return value.length > 0
  }
  return Boolean(value)
}

function coerceFloatFieldFromSocket(socket: BlenderSocket | undefined) {
  return floatField(coerceFloatValue(socket?.value))
}

function coerceBoolFieldFromSocket(socket: BlenderSocket | undefined) {
  return boolField(coerceBoolValue(socket?.value))
}

function coerceVectorFieldFromSocket(socket: BlenderSocket | undefined) {
  return vec3Field(coerceVector(socket?.value))
}

export function socketValueKind(socket: BlenderSocket | undefined) {
  switch (socket?.type) {
    case "BOOLEAN":
      return "bool" as const
    case "VECTOR":
    case "RGBA":
    case "ROTATION":
      return "vec3" as const
    default:
      return "float" as const
  }
}

export function fallbackFieldForSocket(socket: BlenderSocket | undefined) {
  const kind = socketValueKind(socket)
  if (kind === "bool") {
    return boolField(Boolean(socket?.value))
  }
  if (kind === "vec3") {
    return vec3Field(coerceVector(socket?.value))
  }
  return floatField(Number(socket?.value ?? 0))
}

export function buildSelectionMask(values: boolean[]) {
  const words = new Uint32Array(Math.ceil(values.length / 32))
  let selectedCount = 0

  values.forEach((value, index) => {
    if (!value) {
      return
    }
    const wordIndex = Math.floor(index / 32)
    const bitOffset = index % 32
    words[wordIndex] |= 1 << bitOffset
    selectedCount += 1
  })

  return {
    mask: words,
    selectedCount,
  }
}

export function groupInputLookupKeys(socket: BlenderSocket | undefined, index: number) {
  return [socket?.identifier, socket?.name, `index:${index}`].filter((value): value is string =>
    Boolean(value),
  )
}

export function setGroupInputValue(
  values: Map<string, RuntimeValue>,
  socket: BlenderSocket | undefined,
  index: number,
  value: RuntimeValue,
) {
  groupInputLookupKeys(socket, index).forEach((key) => values.set(key, value))
}

export function readGroupInputValue(ctx: NodeContext, node: BlenderNode, socketId: string) {
  const socket = readOutput(node, socketId) ?? node.outputs[0]
  const index = socketIndexInInterface(node.outputs, socket)
  for (const key of groupInputLookupKeys(socket, index)) {
    const value = ctx.groupInputValues?.get(key)
    if (value) {
      return value
    }
  }
  return null
}

export function readLinkedValue(ctx: NodeContext, socket: BlenderSocket | undefined) {
  const link = socket?.links[0]
  if (!link) {
    return null
  }
  return ctx.evaluateOutput(link.node, link.socket)
}

export function readStringValue(
  ctx: NodeContext,
  node: BlenderNode,
  socketIdentifier: string,
  fallback = "",
) {
  const socket = readInput(node, socketIdentifier)
  const linked = readLinkedValue(ctx, socket)
  if (linked && isStringField(linked)) {
    return linked.stringValue(0, emptyFieldContext())
  }
  if (linked && isFieldValue(linked) && linked.valueKind === "float") {
    return String(linked.evaluate(0, emptyFieldContext()))
  }
  if (typeof socket?.value === "string") {
    return socket.value
  }
  if (typeof socket?.name === "string" && socket.type === "STRING") {
    return String(socket.value ?? fallback)
  }
  return fallback
}

export function fallbackRuntimeValueForSocket(
  socket: BlenderSocket | undefined,
  label = "Socket",
): RuntimeValue {
  if (socket?.type === "GEOMETRY") {
    return createEmptyGeoState(`${label} Empty`)
  }
  if (socket?.type === "OBJECT") {
    return createSceneObjectValue(`${label} Object`)
  }
  if (socket?.type === "MATRIX") {
    return createMatrixValue(`${label} Matrix`, new Matrix4().elements.slice())
  }
  if (socket?.type === "STRING") {
    const text = typeof socket.value === "string" ? socket.value : ""
    return createStringField(`${label} String`, () => text)
  }
  return fallbackFieldForSocket(socket)
}

export function readRuntimeSocketValue(
  ctx: NodeContext,
  node: BlenderNode,
  socket: BlenderSocket | undefined,
): RuntimeValue {
  const linked = readLinkedValue(ctx, socket)
  if (linked) {
    return linked
  }
  return fallbackRuntimeValueForSocket(socket, `${node.name}:${socket?.name ?? "Socket"}`)
}

export function readFloatField(ctx: NodeContext, node: BlenderNode, socketIdentifier: string) {
  const socket = readInput(node, socketIdentifier)
  const linked = readLinkedValue(ctx, socket)
  if (linked && isFieldValue(linked)) {
    if (linked.valueKind === "vec3") {
      // Blender's implicit conversions: color -> float uses luminance, vector -> float averages.
      const link = socket?.links[0]
      const sourceType = link
        ? ctx.nodesByName.get(link.node)?.outputs.find((output) => output.identifier === link.socket)?.type
        : undefined
      if (sourceType === "RGBA") {
        return createField(`${linked.label} -> Float`, "float", (index, context) =>
          luminance(linked.evaluate(index, context) as Vec3),
        )
      }
      return createField(`${linked.label} -> Float`, "float", (index, context) => {
        const value = linked.evaluate(index, context) as Vec3
        return (value[0] + value[1] + value[2]) / 3
      })
    }
    const asFloat = asFloatField(linked as Field<number | boolean>)
    if (socket?.type === "INT" && linked.valueKind === "float") {
      // Blender's implicit float -> int conversion truncates (int32_t(a)).
      return createField(`${linked.label} -> Int`, "float", (index, context) =>
        Math.trunc(asFloat.evaluate(index, context)),
      )
    }
    return asFloat
  }
  return coerceFloatFieldFromSocket(socket)
}

export function readBoolField(ctx: NodeContext, node: BlenderNode, socketIdentifier: string) {
  const socket = readInput(node, socketIdentifier)
  const linked = readLinkedValue(ctx, socket)
  if (linked && isFieldValue(linked)) {
    if (linked.valueKind === "vec3") {
      return createField(`${linked.label} -> Boolean`, "bool", (index, context) => {
        const value = linked.evaluate(index, context) as Vec3
        return Math.abs(value[0]) > 1e-6 || Math.abs(value[1]) > 1e-6 || Math.abs(value[2]) > 1e-6
      })
    }
    return asBoolField(linked as Field<number | boolean>)
  }
  return coerceBoolFieldFromSocket(socket)
}

export function readVec3Field(ctx: NodeContext, node: BlenderNode, socketIdentifier: string) {
  const socket = readInput(node, socketIdentifier)
  const linked = readLinkedValue(ctx, socket)
  if (linked && isFieldValue(linked)) {
    if (linked.valueKind === "vec3") {
      return linked as unknown as Field<Vec3>
    }
    if (linked.valueKind === "bool") {
      return createField(`${linked.label} -> Vector`, "vec3", (index, context) => {
        const value = linked.evaluate(index, context) ? 1 : 0
        return [value, value, value] as Vec3
      })
    }
    return createField(`${linked.label} -> Vector`, "vec3", (index, context) => {
      const value = Number(linked.evaluate(index, context))
      return [value, value, value] as Vec3
    })
  }
  return coerceVectorFieldFromSocket(socket)
}

export function readGeometry(ctx: NodeContext, node: BlenderNode, socketIdentifier: string) {
  const socket = readInput(node, socketIdentifier)
  const linked = readLinkedValue(ctx, socket)
  if (linked && isGeometryValue(linked)) {
    return linked
  }
  return createEmptyGeoState(`${node.name} Empty`)
}

export function readSceneObject(
  ctx: NodeContext,
  node: BlenderNode,
  socketIdentifier: string,
  fallback: SceneObjectValue,
) {
  const socket = readInput(node, socketIdentifier)
  const linked = readLinkedValue(ctx, socket)
  if (linked && isSceneObjectValue(linked)) {
    return linked
  }
  return fallback
}

export function readSdfGrid(ctx: NodeContext, node: BlenderNode, socketIdentifier: string) {
  const socket = readInput(node, socketIdentifier)
  const linked = readLinkedValue(ctx, socket)
  if (linked && isSdfGridValue(linked)) {
    return linked
  }
  return null
}


export function readLinkedGeometries(ctx: NodeContext, node: BlenderNode, socketIdentifier: string) {
  const socket = readInput(node, socketIdentifier)
  return (
    socket?.links
      .map((link) => ctx.evaluateOutput(link.node, link.socket))
      .filter(isGeometryValue) ?? []
  )
}

export function pushSelectionDebug(
  ctx: NodeContext,
  node: BlenderNode,
  domain: DomainName,
  selection: boolean[],
) {
  const selectionDebug = buildSelectionMask(selection.map(Boolean))
  ctx.selections.push({
    nodeName: node.name,
    domain,
    totalCount: selection.length,
    selectedCount: selectionDebug.selectedCount,
    mask: selectionDebug.mask,
  })
}

export function evaluateFieldArray<T>(
  field: Field<T>,
  count: number,
  state: GeoState,
  domain: DomainName,
) {
  const context: FieldContext = { state, domain }
  const values: T[] = []
  for (let index = 0; index < count; index += 1) {
    values.push(field.evaluate(index, context))
  }
  return values
}

export function evaluateSplineFieldArray<T>(field: Field<T>, state: GeoState) {
  const context: FieldContext = { state, domain: "point" }
  return (state.curves ?? []).map((spline) => field.evaluate(spline.start, context))
}

export function captureFieldOnGeometry(
  geometry: GeoState,
  domain: DomainName,
  name: string,
  field: Field<boolean | number | Vec3>,
) {
  const target = cloneGeoState(geometry)
  const domainStore = target.domains[domain]
  const kind = field.valueKind === "vec3" ? "vec3" : field.valueKind === "bool" ? "bool" : "float"

  const attribute = ensureAttribute(target, domain, name, kind)
  const values = evaluateFieldArray(field, domainStore.count, target, domain)
  values.forEach((value, index) => writeAttributeValue(attribute, index, value))

  if (!target.metadata.captured.includes(name)) {
    target.metadata.captured.push(name)
  }

  return target
}

export function normalizeDomainName(
  value: string | undefined,
  fallback: DomainName = "point",
): DomainName {
  switch ((value ?? "").toLowerCase()) {
    case "point":
      return "point"
    case "edge":
      return "edge"
    case "face":
      return "face"
    case "corner":
      return "corner"
    case "instance":
      return "instance"
    default:
      return fallback
  }
}

export function resolveDomain(
  geometry: GeoState,
  node: BlenderNode,
  fallback: DomainName = "point",
): DomainName {
  if (node.domain) {
    return normalizeDomainName(node.domain, fallback)
  }
  if (geometry.kind === "instances") {
    return "instance"
  }
  return fallback
}

export function fieldAttributeKind(field: Field<boolean | number | Vec3>, node: BlenderNode) {
  if (field.valueKind === "vec3") {
    return "vec3" as const
  }
  if (field.valueKind === "bool") {
    return "bool" as const
  }
  return attributeKindFromDataType(node.data_type)
}

export function readValueField(
  ctx: NodeContext,
  node: BlenderNode,
  socketIdentifier: string,
): Field<boolean | number | Vec3> {
  const socket = readInput(node, socketIdentifier)
  const linked = readLinkedValue(ctx, socket)
  if (linked && isFieldValue(linked)) {
    return linked as Field<boolean | number | Vec3>
  }
  return fallbackFieldForSocket(socket)
}

export function dataTypeAttributeKind(dataType: string | undefined): AttributeKind {
  return attributeKindFromDataType(dataType)
}

export function domainCounts(state: GeoState) {
  return DOMAIN_ORDER.reduce<Record<string, number>>((counts, domain) => {
    counts[domain] = state.domains[domain].count
    return counts
  }, {})
}

export { filterGeometryByDomain as filterByDomain } from "./operators"

type LegacyEvaluator = (ctx: NodeContext, nodeName: string, socketId: string) => RuntimeValue

let legacyEvaluator: LegacyEvaluator | null = null

export function bindLegacyEvaluator(evaluator: LegacyEvaluator) {
  if (!legacyEvaluator) {
    legacyEvaluator = evaluator
  }
}

export function legacyEvaluate(ctx: NodeContext, nodeName: string, socketId: string): RuntimeValue {
  if (!legacyEvaluator) {
    throw new Error("Node evaluator is not initialized")
  }
  return legacyEvaluator(ctx, nodeName, socketId)
}
