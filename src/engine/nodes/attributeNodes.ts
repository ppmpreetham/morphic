import { boolField, createField, floatField, vec3Field, type Field, type FieldValueKind } from "../fields"
import { createEmptyGeoState } from "../geo"
import { clamp } from "../math"
import { computeBounds } from "../operators"
import {
  emptyFieldContext,
  evaluateFieldArray,
  fallbackFieldForSocket,
  readBoolField,
  readFloatField,
  readGeometry,
  readInput,
  readLinkedValue,
  readValueField,
} from "../context"
import { createGridValue, type GridValue } from "../types"
import { isFieldValue, type RuntimeValue } from "../values"
import type { BlenderNode, DomainName, GeoState, Vec3 } from "../types"
import type { NodeContext } from "../context"
import { registerNode } from "./registry"
import { cachedKeyed, cachedStateValue } from "./cached"

type AnyField = Field<boolean | number | Vec3>

function statisticOfValues(values: Array<number | Vec3>) {
  const first = values[0]
  const isVector = Array.isArray(first)
  const count = Math.max(1, values.length)

  if (isVector) {
    const vectors = values as Vec3[]
    const sum: Vec3 = [0, 0, 0]
    for (const vector of vectors) {
      sum[0] += vector[0] ?? 0
      sum[1] += vector[1] ?? 0
      sum[2] += vector[2] ?? 0
    }
    const mean: Vec3 = [sum[0] / count, sum[1] / count, sum[2] / count]
    const min: Vec3 = [Infinity, Infinity, Infinity]
    const max: Vec3 = [-Infinity, -Infinity, -Infinity]
    for (const vector of vectors) {
      for (let axis = 0; axis < 3; axis += 1) {
        min[axis] = Math.min(min[axis], vector[axis] ?? 0)
        max[axis] = Math.max(max[axis], vector[axis] ?? 0)
      }
    }
    let varianceTotal = 0
    for (const vector of vectors) {
      varianceTotal += (vector[0] - mean[0]) ** 2 + (vector[1] - mean[1]) ** 2 + (vector[2] - mean[2]) ** 2
    }
    const variance = varianceTotal / count
    return {
      mean,
      median: mean,
      sum,
      min,
      max,
      range: [max[0] - min[0], max[1] - min[1], max[2] - min[2]] as Vec3,
      stdDev: [Math.sqrt(variance / 3), Math.sqrt(variance / 3), Math.sqrt(variance / 3)] as Vec3,
      variance: [variance / 3, variance / 3, variance / 3] as Vec3,
    }
  }

  const scalars = (values as number[]).map(Number)
  const sorted = [...scalars].sort((a, b) => a - b)
  const sum = scalars.reduce((total, value) => total + value, 0)
  const mean = sum / count
  const median =
    sorted.length === 0 ? 0 : sorted.length % 2 === 1
      ? sorted[(sorted.length - 1) / 2] ?? 0
      : ((sorted[sorted.length / 2 - 1] ?? 0) + (sorted[sorted.length / 2] ?? 0)) / 2
  const min = sorted[0] ?? 0
  const max = sorted.at(-1) ?? 0
  const variance = scalars.reduce((total, value) => total + (value - mean) ** 2, 0) / count
  return {
    mean,
    median,
    sum,
    min,
    max,
    range: max - min,
    stdDev: Math.sqrt(variance),
    variance,
  }
}

type Statistic = ReturnType<typeof statisticOfValues>

export function registerAttributeNodes() {
  const register = registerNode
  register("ACCUMULATE_FIELD", (ctx, node, socketId) => {
    const valueField = readValueField(ctx, node, "Value")
    const groupField = readFloatField(ctx, node, "Group ID")
    const cache = new WeakMap<GeoState, Map<string, unknown[]>>()

    const ensureAccumulation = (
      context: Parameters<AnyField["evaluate"]>[1],
      mode: "leading" | "trailing" | "total",
    ) => {
      const state = context.state
      if (!state) {
        return []
      }
      const key = `${mode}@${context.domain}`
      return cachedKeyed(cache, state, key, () => {
        const count = state.domains[context.domain].count
        const values = evaluateFieldArray(valueField, count, state, context.domain)
        const groups = evaluateFieldArray(groupField, count, state, context.domain).map((value) =>
          Math.round(Number(value)),
        )
        const groupedIndices = new Map<number, number[]>()
        groups.forEach((group, index) => {
          const list = groupedIndices.get(group) ?? []
          list.push(index)
          groupedIndices.set(group, list)
        })

        const leading: Array<number | Vec3> = new Array(count).fill(0)
        const trailing: Array<number | Vec3> = new Array(count).fill(0)
        const total: Array<number | Vec3> = new Array(count).fill(0)

        for (const indices of groupedIndices.values()) {
          let running: number | Vec3 = valueField.valueKind === "vec3" ? ([0, 0, 0] as Vec3) : 0
          for (const index of indices) {
            leading[index] = running
            const value = values[index] ?? 0
            running =
              valueField.valueKind === "vec3"
                ? [
                    (running as Vec3)[0] + (value as Vec3)[0],
                    (running as Vec3)[1] + (value as Vec3)[1],
                    (running as Vec3)[2] + (value as Vec3)[2],
                  ]
                : Number(running) + Number(value)
            total[index] = running
          }
          let trailingRun: number | Vec3 = valueField.valueKind === "vec3" ? ([0, 0, 0] as Vec3) : 0
          for (let offset = indices.length - 1; offset >= 0; offset -= 1) {
            trailing[indices[offset]] = trailingRun
            const index = indices[offset]
            const value = values[index] ?? 0
            trailingRun =
              valueField.valueKind === "vec3"
                ? [
                    (trailingRun as Vec3)[0] + (value as Vec3)[0],
                    (trailingRun as Vec3)[1] + (value as Vec3)[1],
                    (trailingRun as Vec3)[2] + (value as Vec3)[2],
                  ]
                : Number(trailingRun) + Number(value)
          }
        }

        return mode === "leading" ? leading : mode === "trailing" ? trailing : total
      })
    }

    return createField(
      `Accumulate ${socketId}`,
      valueField.valueKind,
      (index, context): boolean | number | Vec3 => {
        const values = ensureAccumulation(context, socketId.toLowerCase() as "leading")
        const value = values[index]
        return valueField.valueKind === "vec3"
          ? ((value as Vec3) ?? ([0, 0, 0] as Vec3))
          : Number(value ?? 0)
      },
    )
  })

  register("ATTRIBUTE_DOMAIN_SIZE", (ctx, node, socketId) => {
    const geometry = readGeometry(ctx, node, "Geometry")
    const counts: Record<string, number> = {
      "Point Count": geometry.domains.point.count,
      "Edge Count": geometry.domains.edge.count,
      "Face Count": geometry.domains.face.count,
      "Face Corner Count": geometry.domains.corner.count,
      "Spline Count": geometry.curves?.length ?? 0,
      "Instance Count": geometry.domains.instance.count,
      "Layer Count": 0,
    }
    return floatField(counts[socketId] ?? 0, `${socketId} of ${geometry.label}`)
  })

  const statisticExecutor = (
    ctx: NodeContext,
    node: BlenderNode,
    socketId: string,
    source: "attribute" | "field",
  ): RuntimeValue => {
    const outputSocket = readInput(node, socketId) ?? node.outputs.find((o) => o.name === socketId)
    const kind: FieldValueKind =
      node.data_type === "FLOAT_VECTOR" || socketValueKindIsVector(outputSocket?.type)
        ? "vec3"
        : "float"

    const attributeField =
      source === "attribute"
        ? readValueField(ctx, node, "Attribute")
        : readValueField(ctx, node, "Value")
    const selectionField = readBoolFieldFor(ctx, node)
    const weightField = readInput(node, "Weight") ? readFloatField(ctx, node, "Weight") : null

    const statsCache = new WeakMap<GeoState, Map<string, Statistic>>()
    const ensureStats = (state: GeoState | null, domain: DomainName) => {
      if (!state) {
        return null
      }
      return cachedStateValue(statsCache, { state, domain }, "stats", (target) => {
        const count = target.domains[domain].count
        const selection = evaluateFieldArray(selectionField, count, target, domain).map(Boolean)
        const values = evaluateFieldArray(attributeField, count, target, domain)
        const weights = weightField
          ? evaluateFieldArray(weightField, count, target, domain).map(Number)
          : null
        const filtered: Array<number | Vec3> = []
        values.forEach((value, index) => {
          if (!selection[index]) {
            return
          }
          if (weights && kind !== "vec3") {
            const weight = Math.max(0, weights[index] ?? 0)
            filtered.push(Number(value) * weight)
          } else {
            filtered.push(value as number | Vec3)
          }
        })
        return statisticOfValues(filtered)
      }) as Statistic | null
    }

    return createField(`${socketId} Statistic`, kind, (_index, context): boolean | number | Vec3 => {
      const stats = ensureStats(context.state, context.domain)
      if (!stats) {
        return kind === "vec3" ? ([0, 0, 0] as Vec3) : 0
      }
      if (kind === "vec3") {
        const key = socketId.toLowerCase().replace(/ /g, "_")
        return ((stats as unknown as Record<string, Vec3>)[key] ?? [0, 0, 0]) as Vec3
      }
      switch (socketId) {
        case "Mean":
          return Number(stats.mean)
        case "Median":
          return Number(stats.median)
        case "Sum":
          return Number(stats.sum)
        case "Min":
          return Number(stats.min)
        case "Max":
          return Number(stats.max)
        case "Range":
          return Number(stats.range)
        case "Standard Deviation":
          return Number(stats.stdDev)
        default:
          return Number(stats.variance)
      }
    })
  }

  register("ATTRIBUTE_STATISTIC", (ctx, node, socketId) =>
    statisticExecutor(ctx, node, socketId, "attribute"),
  )
  register(["FIELD_AVERAGE"], (ctx, node) => statisticExecutor(ctx, node, "Average", "field"))
  register(["FIELD_MIN_AND_MAX"], (ctx, node, socketId) =>
    statisticExecutor(ctx, node, socketId === "Max" ? "Max" : "Min", "field"),
  )
  register("FIELD_VARIANCE", (ctx, node, socketId) =>
    statisticExecutor(
      ctx,
      node,
      socketId === "Standard Deviation" ? "Standard Deviation" : "Variance",
      "field",
    ),
  )

  register("BLUR_ATTRIBUTE", (ctx, node) => {
    const valueField = readValueField(ctx, node, "Value")
    const iterationsField = readFloatField(ctx, node, "Iterations")
    return blurField(node.name, valueField, iterationsField)
  })

  register("EVALUATE_AT_INDEX", (ctx, node) => {
    const indexField = readFloatField(ctx, node, "Index")
    const valueField = readValueField(ctx, node, "Value")
    return createField(`Evaluate At Index (${node.name})`, valueField.valueKind, (index, context) => {
      if (!context.state) {
        return valueField.evaluate(index, context)
      }
      const targetIndex = Math.round(Number(indexField.evaluate(index, context)))
      const count = context.state.domains[context.domain].count
      if (targetIndex < 0 || targetIndex >= count) {
        return fallbackZero(valueField)
      }
      return valueField.evaluate(targetIndex, context)
    })
  })

  register("EVALUATE_ON_DOMAIN", (ctx, node) => {
    const valueField = readValueField(ctx, node, "Value")
    const indexField = readFloatField(ctx, node, "Index")
    const targetDomain = normalizeDomainProp(node.domain)
    return createField(`Evaluate On Domain (${node.name})`, valueField.valueKind, (index, context) => {
      const targetIndex = Math.round(Number(indexField.evaluate(index, context)))
      if (!context.state) {
        return valueField.evaluate(targetIndex, context)
      }
      const count = context.state.domains[targetDomain].count
      if (targetIndex < 0 || targetIndex >= count) {
        return fallbackZero(valueField)
      }
      return valueField.evaluate(targetIndex, { state: context.state, domain: targetDomain })
    })
  })

  register("FIELD_TO_LIST", (ctx, node) => {
    const count = Math.max(
      0,
      Math.round(readFloatField(ctx, node, "Count").evaluate(0, emptyFieldContext())),
    )
    const items: RuntimeValue[] = []
    for (const input of node.inputs) {
      if (!input || input.identifier === "__extend__" || input.identifier === "Count") {
        continue
      }
      if (items.length >= count) {
        break
      }
      const linked = readLinkedValue(ctx, input)
      if (!linked || !isFieldValue(linked)) {
        continue
      }
      const evaluated = linked.evaluate(items.length, emptyFieldContext())
      items.push(
        Array.isArray(evaluated)
          ? vec3Field([evaluated[0] ?? 0, evaluated[1] ?? 0, evaluated[2] ?? 0])
          : boolField(typeof evaluated === "boolean" ? evaluated : Number(evaluated) > 0),
      )
    }
    return {
      kind: "list",
      label: `${node.name} List`,
      items,
    }
  })

  register(["LIST_GET_ITEM", "LIST_LENGTH"], (ctx, node, socketId) => {
    const listSocket = readInput(node, "List")
    const link = listSocket?.links[0]
    const linkedList = link ? ctx.evaluateOutput(link.node, link.socket) : null
    const items =
      linkedList && typeof linkedList === "object" && "items" in linkedList
        ? (linkedList.items as RuntimeValue[])
        : []

    if (socketId === "Length") {
      return floatField(items.length)
    }

    const index = Math.max(
      0,
      Math.round(readFloatField(ctx, node, "Index").evaluate(0, emptyFieldContext())),
    )
    const item = items[index]
    if (item && isFieldValue(item)) {
      return item
    }
    return fallbackFieldForSocket(readInput(node, "Value"))
  })

  register("INPUT_NAMED_LAYER_SELECTION", () => floatField(0))

  register("SAMPLE_SOUND_FREQUENCIES", () => vec3Field([0, 0, 0]))

  register("FIELD_TO_GRID", (ctx, node) => {
    const geometry = readGeometry(ctx, node, "Geometry")
    const valueField = readValueField(ctx, node, "Value")
    const voxelSize = Math.max(0.01, readFloatField(ctx, node, "Voxel Size").evaluate(0, emptyFieldContext()))
    return fieldToGrid(node.name, geometry, valueField, voxelSize)
  })
}

function socketValueKindIsVector(type: string | undefined) {
  return type === "VECTOR" || type === "RGBA"
}

function normalizeDomainProp(domain: string | undefined): DomainName {
  switch ((domain ?? "").toLowerCase()) {
    case "edge":
      return "edge"
    case "face":
      return "face"
    case "corner":
      return "corner"
    case "instance":
      return "instance"
    default:
      return "point"
  }
}

function fallbackZero(field: AnyField): boolean | number | Vec3 {
  if (field.valueKind === "vec3") {
    return [0, 0, 0] as Vec3
  }
  return field.valueKind === "bool" ? false : 0
}

function readBoolFieldFor(ctx: NodeContext, node: BlenderNode) {
  if (!readInput(node, "Selection")) {
    return boolField(true)
  }
  return readBoolField(ctx, node, "Selection")
}

function blurField(label: string, valueField: AnyField, iterationsField: Field<number>): AnyField {
  const cache = new WeakMap<GeoState, Map<string, unknown[]>>()

  return createField(`Blur ${label}`, valueField.valueKind, (index, context) => {
    if (!context.state) {
      return valueField.evaluate(index, context)
    }
    const domain = context.domain
    const iterations = Math.max(0, Math.round(iterationsField.evaluate(index, context)))

    const blurred = cachedStateValue(cache, context, `blur_${iterations}`, (target) => {
      const count = target.domains[domain].count
      const values = evaluateFieldArray(valueField, count, target, domain)
      let current: Array<number | Vec3> = values.map((value) =>
        valueField.valueKind === "vec3"
          ? ([...(value as Vec3)] as Vec3)
          : Number(value),
      )

      for (let iteration = 0; iteration < iterations; iteration += 1) {
        const next: Array<number | Vec3> = current.map(() =>
          valueField.valueKind === "vec3" ? [0, 0, 0] : 0,
        )
        for (let elementIndex = 0; elementIndex < count; elementIndex += 1) {
          const neighbors = [elementIndex - 1, elementIndex, elementIndex + 1].filter(
            (candidate) => candidate >= 0 && candidate < count,
          )
          if (valueField.valueKind === "vec3") {
            const totals: Vec3 = [0, 0, 0]
            for (const neighbor of neighbors) {
              const value = current[neighbor] as Vec3
              totals[0] += value[0] ?? 0
              totals[1] += value[1] ?? 0
              totals[2] += value[2] ?? 0
            }
            next[elementIndex] = [
              totals[0] / neighbors.length,
              totals[1] / neighbors.length,
              totals[2] / neighbors.length,
            ] as Vec3
          } else {
            let total = 0
            for (const neighbor of neighbors) {
              total += Number(current[neighbor])
            }
            next[elementIndex] = total / neighbors.length
          }
        }
        current = next
      }

      return current as unknown[]
    }) as unknown[]

    if (valueField.valueKind === "vec3") {
      const value = blurred[index] as Vec3
      return [value?.[0] ?? 0, value?.[1] ?? 0, value?.[2] ?? 0] as Vec3
    }
    return Number(blurred[index] ?? 0)
  })
}

function fieldToGrid(
  label: string,
  geometry: GeoState,
  valueField: AnyField,
  voxelSize: number,
): RuntimeValue {
  const bounds = computeBounds(geometry)
  const padding = voxelSize * 2
  const origin: Vec3 = [
    bounds.min[0] - padding,
    bounds.min[1] - padding,
    bounds.min[2] - padding,
  ]
  const size: Vec3 = [
    Math.max(voxelSize, bounds.size[0] + padding * 2),
    Math.max(voxelSize, bounds.size[1] + padding * 2),
    Math.max(voxelSize, bounds.size[2] + padding * 2),
  ]
  const dims: [number, number, number] = [
    Math.max(2, Math.min(64, Math.ceil(size[0] / voxelSize) + 1)),
    Math.max(2, Math.min(64, Math.ceil(size[1] / voxelSize) + 1)),
    Math.max(2, Math.min(64, Math.ceil(size[2] / voxelSize) + 1)),
  ]

  const data = new Float32Array(dims[0] * dims[1] * dims[2])
  const pointCount = geometry.domains.point.count
  const positions = geometry.domains.point.attributes.position

  for (let index = 0; index < pointCount; index += 1) {
    const position = positions
      ? ([
          Number(positions.data[index * 3] ?? 0),
          Number(positions.data[index * 3 + 1] ?? 0),
          Number(positions.data[index * 3 + 2] ?? 0),
        ] as Vec3)
      : ([0, 0, 0] as Vec3)
    const value = Number(valueField.evaluate(index, { state: geometry, domain: "point" }))
    const gx = clamp(Math.floor((position[0] - origin[0]) / voxelSize), 0, dims[0] - 1)
    const gy = clamp(Math.floor((position[1] - origin[1]) / voxelSize), 0, dims[1] - 1)
    const gz = clamp(Math.floor((position[2] - origin[2]) / voxelSize), 0, dims[2] - 1)
    data[gx + gy * dims[0] + gz * dims[0] * dims[1]] = value
  }

  const grid: GridValue = createGridValue({
    label,
    gridName: label,
    origin,
    voxelSize,
    dims,
    data,
    background: 0,
    transform: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, ...origin, 1],
    sampleAt: (x, y, z) => {
      const gx = clamp(Math.round(x), 0, dims[0] - 1)
      const gy = clamp(Math.round(y), 0, dims[1] - 1)
      const gz = clamp(Math.round(z), 0, dims[2] - 1)
      return data[gx + gy * dims[0] + gz * dims[0] * dims[1]]
    },
  })

  const result = createEmptyGeoState(`${label} Carrier`)
  result.grids = { [label]: grid }
  return result
}
