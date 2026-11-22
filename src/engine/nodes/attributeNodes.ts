import { boolField, createField, floatField, vec3Field, type Field, type FieldContext } from "../fields"
import { cloneGeoState } from "../geo"
import {
  coerceBoolValue,
  coerceFloatValue,
  coerceVector,
  emptyFieldContext,
  normalizeDomainName,
  readBoolField,
  readGeometry,
  readInput,
  readLinkedValue,
  readStringValue,
} from "../context"
import { isFieldValue, type RuntimeValue } from "../values"
import type { BlenderNode, BlenderSocket, DomainName, GeoState, Vec3 } from "../types"
import type { NodeContext } from "../context"
import { registerNode } from "./registry"
import { geometryComponents } from "../mesh"
import {
  attributeField,
  domainsOf,
  evaluateOn,
  findAttribute,
  mapComponents,
  nativeDomainField,
  writeAttribute,
  type AnyField,
} from "../attributeAccess"
import {
  decodeValue,
  encodeValue,
  fieldKindOf,
  isIntegerType,
  normalizeDataType,
  zeroOf,
  type AttrDataType,
  type FieldScalar,
} from "../attributeTypes"
import { getMeshMaps, roundHalfAway } from "../domainAdapt"
import { faceSmoothField, edgeSmoothField, idInputField, radiusInputField } from "../builtinFields"

/**
 * Blender's Attribute Statistic on a flat list of values (no weights; the node has none).
 * Vectors are handled per component.
 */
interface Statistic<T> {
  mean: T
  median: T
  sum: T
  min: T
  max: T
  range: T
  stdDev: T
  variance: T
}

export function statisticOfValues(values: Array<number | Vec3>): Statistic<number> | Statistic<Vec3> {
  const first = values[0]
  if (Array.isArray(first)) {
    const per: Statistic<number>[] = [0, 1, 2].map((axis) => scalarStatistic((values as Vec3[]).map((v) => v[axis] ?? 0)))
    const pick = (key: keyof Statistic<number>): Vec3 => [per[0][key], per[1][key], per[2][key]]
    return {
      mean: pick("mean"),
      median: pick("median"),
      sum: pick("sum"),
      min: pick("min"),
      max: pick("max"),
      range: pick("range"),
      stdDev: pick("stdDev"),
      variance: pick("variance"),
    }
  }
  return scalarStatistic(values as number[])
}

function scalarStatistic(data: number[]): Statistic<number> {
  const f = Math.fround
  if (data.length === 0) {
    return { mean: 0, median: 0, sum: 0, min: 0, max: 0, range: 0, stdDev: 0, variance: 0 }
  }
  const sorted = [...data].map(f).sort((a, b) => a - b)
  const half = Math.floor(sorted.length / 2)
  const median = sorted.length % 2 === 0 ? f((sorted[half] + sorted[half - 1]) * 0.5) : sorted[half]
  let sum = 0
  for (const v of data) sum = f(sum + f(v))
  const mean = f(sum / data.length)
  let squared = 0
  for (const v of data) {
    const d = f(mean - f(v))
    squared = f(squared + f(d * d))
  }
  const variance = data.length <= 1 ? 0 : f(squared / data.length)
  const min = sorted[0]
  const max = sorted[sorted.length - 1]
  return { mean, median, sum, min, max, range: f(max - min), stdDev: f(Math.sqrt(variance)), variance }
}

// ---------------------------------------------------------------------------------------
// Socket helpers
// ---------------------------------------------------------------------------------------

function enabledInput(node: BlenderNode, name: string): BlenderSocket | undefined {
  return (
    node.inputs.find((socket) => socket.identifier === name && socket.enabled !== false) ??
    node.inputs.find((socket) => socket.name === name && socket.enabled !== false) ??
    readInput(node, name)
  )
}

function socketDefault(socket: BlenderSocket | undefined): FieldScalar {
  if (!socket) return 0
  switch (socket.type) {
    case "BOOLEAN":
      return coerceBoolValue(socket.value)
    case "VECTOR":
    case "RGBA":
    case "ROTATION":
      return coerceVector(socket.value)
    default:
      return coerceFloatValue(socket.value)
  }
}

/** A field of the given data type read from a socket, with Blender's implicit socket conversion. */
export function readTypedField(ctx: NodeContext, node: BlenderNode, socket: BlenderSocket | undefined, type: AttrDataType): AnyField {
  const kind = fieldKindOf(type)
  const linked = readLinkedValue(ctx, socket)
  const convert = (value: FieldScalar): FieldScalar => decodeValue(type, encodeValue(type, value), type)
  const quaternion = (linked as { quaternion?: unknown } | null)?.quaternion
  if (type === "QUATERNION" && typeof quaternion === "function") {
    // Keep the exact quaternion (its sign is lost in the Euler representation); encodeValue takes it as is.
    const exact = quaternion as (index: number, context: FieldContext) => number[]
    return createField(`${(linked as AnyField).label} as QUATERNION`, kind, (index, context) => exact(index, context) as unknown as FieldScalar)
  }
  if (linked && isFieldValue(linked)) {
    const source = linked as AnyField
    return createField(`${source.label} as ${type}`, kind, (index, context) => convert(source.evaluate(index, context)))
  }
  const constant = convert(socketDefault(socket))
  return createField(`${node.name}:${socket?.name ?? "value"}`, kind, () => constant)
}

function readIntField(ctx: NodeContext, node: BlenderNode, name: string): Field<number> {
  return readTypedField(ctx, node, enabledInput(node, name), "INT") as Field<number>
}

function singleValue(field: AnyField): FieldScalar {
  return field.evaluate(0, emptyFieldContext())
}

function nodeDomain(node: BlenderNode, fallback: DomainName = "point"): DomainName {
  return normalizeDomainName(String(node.domain ?? ""), fallback)
}

function anonymousName(ctx: NodeContext, node: BlenderNode, key: string) {
  return `__anon:${ctx.treeStack.join("/")}/${node.name}:${key}`
}

function addVals(a: FieldScalar, b: FieldScalar, isVec: boolean): FieldScalar {
  if (isVec) {
    const x = a as Vec3
    const y = b as Vec3
    return [Math.fround(x[0] + y[0]), Math.fround(x[1] + y[1]), Math.fround(x[2] + y[2])]
  }
  return Math.fround(Number(a) + Number(b))
}

/** Values of a field evaluated on `domain` of the geometry the outer field is evaluated on. */
function domainValues(field: AnyField, state: GeoState, domain: DomainName): FieldScalar[] | null {
  if (!domainsOf(state).includes(domain)) return null
  if (state.domains[domain].count === 0) return null
  return evaluateOn(field, state, domain)
}

/**
 * Field computed on `sourceDomain` (per geometry) and adapted to the evaluation domain,
 * like Blender's GeometryFieldInputs that end with attributes.adapt_domain().
 */
function sourceDomainField(
  label: string,
  type: AttrDataType,
  sourceDomain: DomainName,
  compute: (state: GeoState) => FieldScalar[] | null,
): AnyField {
  return nativeDomainField(label, fieldKindOf(type), sourceDomain, (state) => compute(state), isIntegerType(type))
}

function groupBy(groups: number[]) {
  const map = new Map<number, number[]>()
  groups.forEach((group, index) => {
    const list = map.get(group)
    if (list) list.push(index)
    else map.set(group, [index])
  })
  return map
}

// ---------------------------------------------------------------------------------------
// Geometry helpers for store/capture
// ---------------------------------------------------------------------------------------

function supportsDomain(state: GeoState, domain: DomainName) {
  return domainsOf(state).includes(domain)
}

/** foreach_real_geometry: applies `fn` to real components, recursing into instance references. */
function mapRealGeometry(state: GeoState, fn: (component: GeoState) => GeoState): GeoState {
  return mapComponents(state, (component) => {
    if (component.kind === "instances") {
      const copy = cloneGeoState(component)
      copy.references = component.references.map((reference) => ({
        ...reference,
        geometry: mapRealGeometry(reference.geometry, fn),
      }))
      return copy
    }
    return fn(component)
  })
}

function storeOnComponent(
  component: GeoState,
  name: string,
  domain: DomainName,
  type: AttrDataType,
  valueField: AnyField,
  selectionField: Field<boolean> | null,
): GeoState {
  if (!supportsDomain(component, domain)) return component
  const values = evaluateOn(valueField, component, domain)
  const selection = selectionField ? (evaluateOn(selectionField as AnyField, component, domain) as boolean[]) : null
  const fullSelection = selection ? selection.every(Boolean) : true
  return writeAttribute(component, name, domain, type, values, fullSelection ? null : selection, valueField.valueKind) ?? component
}

// ---------------------------------------------------------------------------------------
// Registration
// ---------------------------------------------------------------------------------------

export function registerAttributeNodes() {
  const register = registerNode

  // --- Store / Capture / Named / Remove ---------------------------------------------

  register("STORE_NAMED_ATTRIBUTE", (ctx, node) => {
    const geometry = readGeometry(ctx, node, "Geometry")
    const name = readStringValue(ctx, node, "Name", "")
    if (!name || name.startsWith("__anon:")) return geometry
    const type = normalizeDataType(node.data_type)
    const domain = nodeDomain(node)
    const valueField = readTypedField(ctx, node, enabledInput(node, "Value"), type)
    const selectionSocket = enabledInput(node, "Selection")
    const selectionField = selectionSocket ? readBoolField(ctx, node, "Selection") : null
    if (domain === "instance") {
      return mapComponents(geometry, (component) =>
        component.kind === "instances" ? storeOnComponent(component, name, domain, type, valueField, selectionField) : component,
      )
    }
    return mapRealGeometry(geometry, (component) => storeOnComponent(component, name, domain, type, valueField, selectionField))
  })

  register("CAPTURE_ATTRIBUTE", (ctx, node, socketId) => {
    const items = (node.capture_items as Array<{ name?: string; data_type?: string }> | undefined) ?? []
    const valueInputs = node.inputs.filter((s) => s.type !== "GEOMETRY" && s.identifier !== "__extend__")
    const outputs = node.outputs.filter((s) => s.type !== "GEOMETRY" && s.identifier !== "__extend__")
    const typeOf = (k: number) => {
      const item = items[k]
      if (item?.data_type) return normalizeDataType(item.data_type)
      const socket = valueInputs[k]
      return normalizeDataType(socket?.type === "VALUE" ? "FLOAT" : socket?.type)
    }
    const domain = nodeDomain(node)

    if (socketId !== "Geometry") {
      let k = outputs.findIndex((s) => s.identifier === socketId)
      if (k < 0) k = outputs.findIndex((s) => s.name === socketId)
      if (k < 0) k = 0
      return attributeField(anonymousName(ctx, node, String(k)), typeOf(k), `Captured ${outputs[k]?.name ?? k}`)
    }

    const geometry = readGeometry(ctx, node, "Geometry")
    const fields = valueInputs.map((socket, k) => readTypedField(ctx, node, socket, typeOf(k)))
    const capture = (component: GeoState) => {
      if (!supportsDomain(component, domain)) return component
      let result = component
      // All items are evaluated on the input geometry before any is written.
      const evaluated = fields.map((field) => evaluateOn(field, component, domain))
      evaluated.forEach((values, k) => {
        result = writeAttribute(result, anonymousName(ctx, node, String(k)), domain, typeOf(k), values, null) ?? result
      })
      return result
    }
    if (domain === "instance") {
      return mapComponents(geometry, (component) => (component.kind === "instances" ? capture(component) : component))
    }
    return mapComponents(geometry, capture)
  })

  register(["INPUT_NAMED_ATTRIBUTE", "NAMED_ATTRIBUTE"], (ctx, node, socketId) => {
    const name = readStringValue(ctx, node, "Name", "")
    const type = normalizeDataType(node.data_type)
    if (socketId === "Exists") {
      return createField(`${name} Exists`, "bool", (_index, context) =>
        Boolean(context.state && name && findAttribute(context.state, name)),
      )
    }
    if (!name) return createField("Missing", fieldKindOf(type), () => zeroOf(fieldKindOf(type)))
    return attributeField(name, type)
  })

  register("REMOVE_ATTRIBUTE", (ctx, node) => {
    const geometry = readGeometry(ctx, node, "Geometry")
    const pattern = readStringValue(ctx, node, "Name", "")
    if (!pattern) return geometry
    let mode = String(node.pattern_mode ?? "EXACT").toUpperCase()
    const stars = pattern.split("*").length - 1
    if (mode === "WILDCARD" && stars === 0) mode = "EXACT"
    if (mode === "WILDCARD" && stars >= 2) return geometry
    const star = pattern.indexOf("*")
    const prefix = pattern.slice(0, star)
    const suffix = pattern.slice(star + 1)
    const matches = (name: string) => {
      if (name.startsWith("__")) return false
      if (mode === "EXACT") return name === pattern
      return name.length >= prefix.length + suffix.length && name.startsWith(prefix) && name.endsWith(suffix)
    }
    const protectedNames = new Set(["position", "transform", "reference_index"])
    const removeFrom = (state: GeoState): GeoState => {
      if (state.kind === "empty") return state
      const copy = cloneGeoState(state)
      for (const domain of Object.keys(copy.domains) as DomainName[]) {
        for (const name of Object.keys(copy.domains[domain].attributes)) {
          if (!protectedNames.has(name) && matches(name)) delete copy.domains[domain].attributes[name]
        }
      }
      copy.references = copy.references.map((reference) => ({ ...reference, geometry: removeFrom(reference.geometry) }))
      return copy
    }
    return removeFrom(geometry)
  })

  // --- Domain size / statistics -------------------------------------------------------

  register("ATTRIBUTE_DOMAIN_SIZE", (ctx, node, socketId) => {
    const geometry = readGeometry(ctx, node, "Geometry")
    const componentType = String(node.component ?? "MESH").toUpperCase()
    const kind = componentType === "POINTCLOUD" ? "points" : componentType === "CURVE" ? "curve" : componentType === "INSTANCES" ? "instances" : "mesh"
    const component = geometryComponents(geometry).find((part) => part.kind === kind)
    if (!component) return floatField(0)
    const counts: Record<string, number> =
      kind === "mesh"
        ? {
            "Point Count": component.domains.point.count,
            "Edge Count": component.domains.edge.count,
            "Face Count": component.domains.face.count,
            "Face Corner Count": component.domains.corner.count,
          }
        : kind === "curve"
          ? { "Point Count": component.domains.point.count, "Spline Count": component.curves?.length ?? 0 }
          : kind === "points"
            ? { "Point Count": component.domains.point.count }
            : { "Instance Count": component.domains.instance.count }
    const output = node.outputs.find((s) => s.identifier === socketId) ?? node.outputs.find((s) => s.name === socketId)
    return floatField(counts[output?.name ?? socketId] ?? 0)
  })

  register("ATTRIBUTE_STATISTIC", (ctx, node, socketId) => {
    const geometry = readGeometry(ctx, node, "Geometry")
    const type = normalizeDataType(node.data_type) === "FLOAT_VECTOR" ? "FLOAT_VECTOR" : "FLOAT"
    const domain = nodeDomain(node)
    const attribute = readTypedField(ctx, node, enabledInput(node, "Attribute"), type)
    const selectionField = readBoolField(ctx, node, "Selection")
    const data: Array<number | Vec3> = []
    for (const component of geometryComponents(geometry)) {
      if (!supportsDomain(component, domain) || component.domains[domain].count === 0) continue
      const selection = evaluateOn(selectionField as AnyField, component, domain)
      const values = evaluateOn(attribute, component, domain)
      values.forEach((value, i) => {
        if (selection[i]) data.push(value as number | Vec3)
      })
    }
    const stats = statisticOfValues(data)
    const output = node.outputs.find((s) => s.identifier === socketId && s.enabled !== false) ?? node.outputs.find((s) => s.identifier === socketId) ?? node.outputs.find((s) => s.name === socketId)
    const key: Record<string, keyof Statistic<number>> = {
      Mean: "mean",
      Median: "median",
      Sum: "sum",
      Min: "min",
      Max: "max",
      Range: "range",
      "Standard Deviation": "stdDev",
      Variance: "variance",
    }
    const value = (stats as unknown as Record<string, number | Vec3>)[key[output?.name ?? "Mean"] ?? "mean"]
    if (type === "FLOAT_VECTOR") {
      const v = Array.isArray(value) ? value : [0, 0, 0]
      return vec3Field([v[0], v[1], v[2]])
    }
    return floatField(Array.isArray(value) ? 0 : Number(value ?? 0))
  })

  // --- Group-aware field functions ----------------------------------------------------

  register("ACCUMULATE_FIELD", (ctx, node, socketId) => {
    const type = normalizeDataType(node.data_type)
    const domain = nodeDomain(node)
    const valueField = readTypedField(ctx, node, enabledInput(node, "Value"), type)
    const groupField = readIntField(ctx, node, "Group ID")
    const isVec = fieldKindOf(type) === "vec3"
    const isInt = isIntegerType(type)
    const zero = zeroOf(fieldKindOf(type))
    const mode = String(socketId).startsWith("Trailing") ? "trailing" : String(socketId).startsWith("Total") ? "total" : "leading"
    const add = (a: FieldScalar, b: FieldScalar) => (isInt ? Number(a) + Number(b) : addVals(a, b, isVec))
    return sourceDomainField(`Accumulate ${mode}`, type, domain, (state) => {
      const values = domainValues(valueField, state, domain)
      if (!values) return null
      const groups = evaluateOn(groupField as AnyField, state, domain).map(Number)
      const out: FieldScalar[] = new Array(values.length)
      const running = new Map<number, FieldScalar>()
      for (let i = 0; i < values.length; i += 1) {
        const current = running.get(groups[i]) ?? zero
        const next = add(current, values[i])
        out[i] = mode === "trailing" ? current : next
        running.set(groups[i], next)
      }
      if (mode === "total") {
        for (let i = 0; i < values.length; i += 1) out[i] = running.get(groups[i]) ?? zero
      }
      return out
    })
  })

  const groupedReduction = (
    label: string,
    reduce: (values: FieldScalar[], isVec: boolean, isInt: boolean) => FieldScalar,
    forceType?: AttrDataType,
  ) =>
    (ctx: NodeContext, node: BlenderNode): RuntimeValue => {
      const type = forceType ?? normalizeDataType(node.data_type)
      const domain = nodeDomain(node)
      const valueField = readTypedField(ctx, node, enabledInput(node, "Value"), type)
      const groupField = readIntField(ctx, node, "Group ID")
      const isVec = fieldKindOf(type) === "vec3"
      const isInt = isIntegerType(type)
      return sourceDomainField(label, type, domain, (state) => {
        const values = domainValues(valueField, state, domain)
        if (!values) return null
        const groups = evaluateOn(groupField as AnyField, state, domain).map(Number)
        const out: FieldScalar[] = new Array(values.length)
        for (const indices of groupBy(groups).values()) {
          const result = reduce(indices.map((i) => values[i]), isVec, isInt)
          for (const i of indices) out[i] = result
        }
        return out
      })
    }

  const perComponent = (values: FieldScalar[], isVec: boolean, fn: (list: number[]) => number): FieldScalar =>
    isVec
      ? ([0, 1, 2].map((axis) => fn(values.map((v) => (v as Vec3)[axis]))) as Vec3)
      : fn(values.map(Number))

  const meanOf = (list: number[], isInt: boolean) => {
    let sum = 0
    for (const v of list) sum = isInt ? sum + v : Math.fround(sum + v)
    return isInt ? Math.trunc(sum / list.length) : Math.fround(sum / list.length)
  }
  const medianOf = (list: number[]) => {
    const sorted = [...list].sort((a, b) => a - b)
    const half = Math.floor(sorted.length / 2)
    return sorted.length % 2 === 0 ? (sorted[half - 1] + sorted[half]) / 2 : sorted[half]
  }
  const varianceOf = (list: number[], isInt: boolean) => {
    const mean = meanOf(list, isInt)
    let sum = 0
    for (const v of list) sum += (mean - v) * (mean - v)
    return isInt ? Math.trunc(sum / list.length) : Math.fround(sum / list.length)
  }

  register("FIELD_AVERAGE", (ctx, node, socketId) =>
    groupedReduction(
      `Field ${socketId}`,
      (values, isVec, isInt) =>
        socketId === "Median" ? perComponent(values, isVec, medianOf) : perComponent(values, isVec, (l) => meanOf(l, isInt)),
    )(ctx, node),
  )
  register("FIELD_MIN_AND_MAX", (ctx, node, socketId) =>
    groupedReduction(`Field ${socketId}`, (values, isVec) =>
      perComponent(values, isVec, (l) => (socketId === "Max" ? Math.max(...l) : Math.min(...l))),
    )(ctx, node),
  )
  register("FIELD_VARIANCE", (ctx, node, socketId) =>
    groupedReduction(`Field ${socketId}`, (values, isVec, isInt) =>
      perComponent(values, isVec, (l) => {
        const variance = varianceOf(l, isInt)
        return socketId === "Standard Deviation" ? Math.fround(Math.sqrt(variance)) : variance
      }),
    )(ctx, node),
  )

  // --- Blur -----------------------------------------------------------------------------

  register("BLUR_ATTRIBUTE", (ctx, node) => {
    const type = normalizeDataType(node.data_type)
    const valueField = readTypedField(ctx, node, enabledInput(node, "Value"), type)
    const iterations = Math.trunc(Number(singleValue(readIntField(ctx, node, "Iterations") as AnyField)))
    const weightField = readTypedField(ctx, node, enabledInput(node, "Weight"), "FLOAT")
    return blurField(valueField, weightField, iterations, isIntegerType(type))
  })

  // --- Evaluate at index / on domain ------------------------------------------------------

  register("EVALUATE_AT_INDEX", (ctx, node) => {
    const type = normalizeDataType(node.data_type)
    const domain = nodeDomain(node)
    const valueField = readTypedField(ctx, node, enabledInput(node, "Value"), type)
    const indexField = readIntField(ctx, node, "Index")
    const zero = zeroOf(fieldKindOf(type))
    const cache = new WeakMap<GeoState, FieldScalar[] | null>()
    return createField(`Evaluate at Index (${node.name})`, fieldKindOf(type), (index, context) => {
      const state = context.state
      if (!state) return zero
      let values = cache.get(state)
      if (values === undefined) {
        values = supportsDomain(state, domain) ? evaluateOn(valueField, state, domain) : null
        cache.set(state, values)
      }
      const target = Number(indexField.evaluate(index, context))
      if (!values || target < 0 || target >= values.length) return zero
      return values[target]
    })
  })

  register("EVALUATE_ON_DOMAIN", (ctx, node) => {
    const type = normalizeDataType(node.data_type)
    const domain = nodeDomain(node)
    const valueField = readTypedField(ctx, node, enabledInput(node, "Value"), type)
    return sourceDomainField(`Evaluate on Domain (${node.name})`, type, domain, (state) =>
      supportsDomain(state, domain) ? evaluateOn(valueField, state, domain) : null,
    )
  })

  // --- Lists ---------------------------------------------------------------------------------

  register("FIELD_TO_LIST", (ctx, node, socketId) => {
    const count = Math.max(0, Math.trunc(Number(singleValue(readIntField(ctx, node, "Count") as AnyField))))
    const items = (node.list_items as Array<{ socket_type?: string }> | undefined) ?? []
    const fieldInputs = node.inputs.filter((s) => s.identifier !== "Count" && s.identifier !== "__extend__")
    const outputs = node.outputs.filter((s) => s.identifier !== "__extend__")
    let k = outputs.findIndex((s) => s.identifier === socketId)
    if (k < 0) k = 0
    const type = normalizeDataType(items[k]?.socket_type ?? fieldInputs[k]?.type)
    const field = readTypedField(ctx, node, fieldInputs[k], type)
    const values: RuntimeValue[] = []
    const context: FieldContext = emptyFieldContext()
    for (let i = 0; i < count; i += 1) {
      const value = field.evaluate(i, context)
      values.push(
        Array.isArray(value) ? vec3Field([value[0], value[1], value[2]]) : typeof value === "boolean" ? boolField(value) : floatField(Number(value)),
      )
    }
    return { kind: "list", label: `${node.name} List`, items: values }
  })

  register(["LIST_GET_ITEM", "LIST_LENGTH"], (ctx, node, socketId) => {
    const listSocket = readInput(node, "List")
    const link = listSocket?.links[0]
    const linkedList = link ? ctx.evaluateOutput(link.node, link.socket) : null
    const items =
      linkedList && typeof linkedList === "object" && "items" in linkedList ? (linkedList.items as RuntimeValue[]) : []
    if (node.type === "LIST_LENGTH" || socketId === "Length") {
      return floatField(items.length)
    }
    const index = Math.trunc(Number(singleValue(readIntField(ctx, node, "Index") as AnyField)))
    const item = items[index]
    if (item && isFieldValue(item)) return item
    const output = node.outputs[0]
    const kind = output?.type === "BOOLEAN" ? "bool" : output?.type === "VECTOR" || output?.type === "RGBA" || output?.type === "ROTATION" ? "vec3" : "float"
    return createField("List Item", kind, () => zeroOf(kind))
  })

  // --- Built-in inputs -------------------------------------------------------------------------

  register(["INPUT_ID", "ID"], () => idInputField)
  register("INPUT_RADIUS", () => radiusInputField)
  register(["INPUT_SHADE_SMOOTH", "INPUT_FACE_SMOOTH", "IS_FACE_SMOOTH"], () => faceSmoothField)
  register(["INPUT_EDGE_SMOOTH", "IS_EDGE_SMOOTH"], () => edgeSmoothField)

  // --- Misc ----------------------------------------------------------------------------------

  register("INPUT_NAMED_LAYER_SELECTION", () => floatField(0))

  register("SAMPLE_SOUND_FREQUENCIES", () => vec3Field([0, 0, 0]))
  // Field to Grid is owned by the volume family (gridNodes.ts).
}

// ---------------------------------------------------------------------------------------
// Blur (node_geo_blur_attribute.cc)
// ---------------------------------------------------------------------------------------

function blurNeighbors(state: GeoState, domain: DomainName): number[][] | null {
  const maps = getMeshMaps(state)
  if (state.kind === "mesh" && maps) {
    if (domain === "point") {
      return maps.vertEdges.map((edges, vert) =>
        edges.map((e) => (maps.edgeVerts[e * 2] === vert ? maps.edgeVerts[e * 2 + 1] : maps.edgeVerts[e * 2])),
      )
    }
    if (domain === "edge") {
      const out: number[][] = []
      for (let e = 0; e < maps.edgeCount; e += 1) {
        const list: number[] = []
        for (const v of [maps.edgeVerts[e * 2], maps.edgeVerts[e * 2 + 1]]) {
          for (const other of maps.vertEdges[v] ?? []) if (other !== e) list.push(other)
        }
        out.push(list)
      }
      return out
    }
    if (domain === "face") {
      const edgeFaces = maps.edgeCorners.map((corners) => corners.map((c) => maps.cornerFace[c]))
      const out: number[][] = []
      for (let face = 0; face < maps.faceCount; face += 1) {
        const list: number[] = []
        for (let c = maps.faceStart[face]; c < maps.faceStart[face + 1]; c += 1) {
          for (const other of edgeFaces[maps.cornerEdge[c]] ?? []) if (other !== face) list.push(other)
        }
        out.push(list)
      }
      return out
    }
    return null
  }
  if (state.kind === "curve" && domain === "point") {
    const out: number[][] = Array.from({ length: state.domains.point.count }, () => [])
    for (const spline of state.curves ?? []) {
      const first = spline.start
      const last = spline.start + spline.count - 1
      if (spline.count <= 1) continue
      for (let i = first + 1; i < last; i += 1) out[i] = [i - 1, i + 1]
      out[first] = [first + 1]
      out[last] = [last - 1]
      if (spline.cyclic) {
        out[first].push(last)
        out[last].push(first)
      }
    }
    return out
  }
  return null
}

function blurField(valueField: AnyField, weightField: AnyField, iterations: number, isInt: boolean): AnyField {
  const kind = valueField.valueKind
  const isVec = kind === "vec3"
  const cache = new WeakMap<GeoState, Map<DomainName, FieldScalar[]>>()
  const zero = zeroOf(kind)
  return createField(`Blur ${valueField.label}`, kind, (index, context) => {
    const state = context.state
    if (!state) return valueField.evaluate(index, context)
    let entries = cache.get(state)
    if (!entries) {
      entries = new Map()
      cache.set(state, entries)
    }
    let result = entries.get(context.domain)
    if (!result) {
      const count = state.domains[context.domain].count
      let current = evaluateOn(valueField, state, context.domain)
      const neighbors = count > 1 && iterations > 0 ? blurNeighbors(state, context.domain) : null
      if (neighbors) {
        const weights = evaluateOn(weightField, state, context.domain).map(Number)
        const size = isVec ? 3 : 1
        const get = (values: FieldScalar[], i: number) => (isVec ? (values[i] as Vec3) : [Number(values[i])])
        for (let iteration = 0; iteration < iterations; iteration += 1) {
          const next: FieldScalar[] = new Array(count)
          for (let i = 0; i < count; i += 1) {
            const w = weights[i]
            const acc = get(current, i).slice()
            let total = 1
            for (const n of neighbors[i]) {
              const v = get(current, n)
              for (let k = 0; k < size; k += 1) acc[k] += v[k] * w
              total += w
            }
            const out = acc.map((v) => (total > 0 ? v / total : 0))
            if (isVec) next[i] = [Math.fround(out[0]), Math.fround(out[1]), Math.fround(out[2])] as Vec3
            else if (total <= 0) next[i] = 0
            else next[i] = isInt ? roundHalfAway(out[0]) : Math.fround(out[0])
          }
          current = next
        }
      }
      result = current
      entries.set(context.domain, result)
    }
    return result[index] ?? zero
  })
}


