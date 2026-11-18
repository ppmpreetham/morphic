import { Euler, Quaternion, Vector3 } from "three"
import {
  addVec3,
  clamp,
  crossVec3,
  distanceVec3,
  divVec3,
  dotVec3,
  lengthVec3,
  maxVec3,
  minVec3,
  mulVec3,
  normalizeVec3,
  reflectVec3,
  scaleVec3,
  scalarMathOperations,
  subVec3,
} from "./math"
import {
  curvePointCyclic,
  curvePointHandle,
  curvePointParameter,
  curvePointResolution,
  curvePointTangent,
  meshCornerOffsetInFace,
  meshEdgeAdjacentFaces,
  meshEdgeIsBoundary,
  meshEdgeIsSmooth,
  meshFaceIsPlanar,
  meshFaceIsSmooth,
  readNamedAttribute,
} from "./geo"
import type { DomainName, GeoState, Vec3 } from "./types"

export type FieldValueKind = "bool" | "float" | "vec3"

export interface FieldContext {
  state: GeoState | null
  domain: DomainName
}

export interface Field<T> {
  kind: "field"
  valueKind: FieldValueKind
  label: string
  evaluate: (index: number, context: FieldContext) => T
}

export function createField<T>(
  label: string,
  valueKind: FieldValueKind,
  evaluate: Field<T>["evaluate"],
): Field<T> {
  return {
    kind: "field",
    valueKind,
    label,
    evaluate,
  }
}

export function floatField(value: number, label = `${value}`): Field<number> {
  return createField(label, "float", () => value)
}

export function boolField(value: boolean, label = String(value)): Field<boolean> {
  return createField(label, "bool", () => value)
}

export function vec3Field(value: Vec3, label = `(${value.join(", ")})`): Field<Vec3> {
  return createField(label, "vec3", () => value)
}

export const indexField = createField("Index", "float", (index) => index)

export const positionField = createField("Position", "vec3", (index, context) => {
  // On the instance domain Blender's Position is the instance translation.
  const transform = context.domain === "instance" ? context.state?.domains.instance.attributes.transform : undefined
  if (transform && !context.state?.domains.instance.attributes.position) {
    return [transform.data[index * 16 + 12], transform.data[index * 16 + 13], transform.data[index * 16 + 14]] as Vec3
  }
  const sampled = readNamedAttribute(context.state, context.domain, "position", index)
  return (Array.isArray(sampled) ? sampled.slice(0, 3) : [0, 0, 0]) as Vec3
})

export const normalField = createField("Normal", "vec3", (index, context) => {
  const sampled = readNamedAttribute(context.state, context.domain, "normal", index)
  if (Array.isArray(sampled)) {
    return sampled.slice(0, 3) as Vec3
  }
  if (context.state?.kind === "curve") {
    return curvePointTangent(context.state, index)
  }
  return [0, 1, 0] as Vec3
})

export const idField = createField("ID", "float", (index, context) => {
  const sampled = readNamedAttribute(context.state, context.domain, "id", index)
  return typeof sampled === "number" ? sampled : index
})

export const splineParameterField = createField("Spline Parameter", "float", (index, context) => {
  if (!context.state || context.state.kind !== "curve") {
    return 0
  }
  return curvePointParameter(context.state, index)
})

export const tangentField = createField("Curve Tangent", "vec3", (index, context) => {
  if (!context.state || context.state.kind !== "curve") {
    return [0, 0, 1] as Vec3
  }
  return curvePointTangent(context.state, index)
})

export const curveTiltField = createField("Curve Tilt", "float", (index, context) => {
  const sampled = readNamedAttribute(context.state, context.domain, "tilt", index)
  return typeof sampled === "number" ? sampled : 0
})

export const splineResolutionField = createField("Spline Resolution", "float", (index, context) => {
  if (!context.state || context.state.kind !== "curve") {
    return 0
  }
  return curvePointResolution(context.state, index)
})

export const splineCyclicField = createField("Is Spline Cyclic", "bool", (index, context) => {
  if (!context.state || context.state.kind !== "curve") {
    return false
  }
  return curvePointCyclic(context.state, index)
})

export function curveHandleField(
  side: "left" | "right",
  relative: Field<boolean> = boolField(false),
) {
  return createField(
    side === "left" ? "Curve Handle Left" : "Curve Handle Right",
    "vec3",
    (index, context) => {
      if (!context.state || context.state.kind !== "curve") {
        return [0, 0, 0] as Vec3
      }
      return curvePointHandle(context.state, index, side, relative.evaluate(index, context))
    },
  )
}

export function facePlanarField(threshold: Field<number>) {
  return createField("Is Face Planar", "bool", (index, context) => {
    if (!context.state || context.state.kind !== "mesh") {
      return false
    }
    return meshFaceIsPlanar(context.state, index, threshold.evaluate(index, context))
  })
}

export const edgeSmoothField = createField("Is Edge Smooth", "bool", (index, context) => {
  if (!context.state || context.state.kind !== "mesh") {
    return false
  }
  return meshEdgeIsSmooth(context.state, index)
})

export const faceSmoothField = createField("Is Face Smooth", "bool", (index, context) => {
  if (!context.state || context.state.kind !== "mesh") {
    return false
  }
  return meshFaceIsSmooth(context.state, index)
})

export const edgeBoundaryField = createField("Is Edge Boundary", "bool", (index, context) => {
  if (!context.state || context.state.kind !== "mesh") {
    return false
  }
  return meshEdgeIsBoundary(context.state, index)
})

export function faceGroupBoundariesField(faceGroupId: Field<number>) {
  return createField("Face Group Boundaries", "bool", (index, context) => {
    if (!context.state || context.state.kind !== "mesh") {
      return false
    }

    const adjacentFaces = meshEdgeAdjacentFaces(context.state, index)
    if (adjacentFaces.length < 2) {
      return false
    }

    const faceContext: FieldContext = { state: context.state, domain: "face" }
    const firstGroup = Math.round(faceGroupId.evaluate(adjacentFaces[0] ?? 0, faceContext))
    return adjacentFaces.some(
      (faceIndex) => Math.round(faceGroupId.evaluate(faceIndex, faceContext)) !== firstGroup,
    )
  })
}

export function offsetCornerInFaceField(cornerIndex: Field<number>, offset: Field<number>) {
  return createField("Offset Corner In Face", "float", (index, context) => {
    if (!context.state || context.state.kind !== "mesh") {
      return 0
    }

    return meshCornerOffsetInFace(
      context.state,
      Math.round(cornerIndex.evaluate(index, context)),
      Math.round(offset.evaluate(index, context)),
    )
  })
}

function indexOfNearestCacheEntry(
  position: Field<Vec3>,
  groupId: Field<number>,
  context: FieldContext,
) {
  const state = context.state
  if (!state) {
    return {
      hasNeighbor: [] as boolean[],
      nearestIndices: [] as number[],
    }
  }

  const count = state.domains[context.domain].count
  const sampleContext: FieldContext = { state, domain: context.domain }
  const positions = new Array<Vec3>(count)
  const groups = new Array<number>(count)
  const nearestIndices = new Array<number>(count).fill(0)
  const hasNeighbor = new Array<boolean>(count).fill(false)

  for (let index = 0; index < count; index += 1) {
    positions[index] = position.evaluate(index, sampleContext)
    groups[index] = Math.round(groupId.evaluate(index, sampleContext))
  }

  const groupedIndices = new Map<number, number[]>()
  for (let index = 0; index < count; index += 1) {
    const group = groupedIndices.get(groups[index] ?? 0) ?? []
    group.push(index)
    groupedIndices.set(groups[index] ?? 0, group)
  }

  for (const indices of groupedIndices.values()) {
    if (indices.length <= 1) {
      continue
    }

    indices.forEach((sourceIndex) => {
      const sourcePosition = positions[sourceIndex] ?? [0, 0, 0]
      let bestDistance = Infinity
      let bestIndex = 0
      indices.forEach((targetIndex) => {
        if (sourceIndex === targetIndex) {
          return
        }
        const targetPosition = positions[targetIndex] ?? [0, 0, 0]
        const dx = sourcePosition[0] - targetPosition[0]
        const dy = sourcePosition[1] - targetPosition[1]
        const dz = sourcePosition[2] - targetPosition[2]
        const distance = dx * dx + dy * dy + dz * dz
        if (distance < bestDistance || (distance === bestDistance && targetIndex < bestIndex)) {
          bestDistance = distance
          bestIndex = targetIndex
        }
      })
      nearestIndices[sourceIndex] = bestIndex
      hasNeighbor[sourceIndex] = true
    })
  }

  return { hasNeighbor, nearestIndices }
}

export function indexOfNearestField(position: Field<Vec3>, groupId: Field<number>) {
  const cache = new WeakMap<
    GeoState,
    Map<DomainName, ReturnType<typeof indexOfNearestCacheEntry>>
  >()

  return createField("Index Of Nearest", "float", (index, context) => {
    if (!context.state) {
      return 0
    }

    const domainCache = cache.get(context.state) ?? new Map()
    cache.set(context.state, domainCache)
    let entry = domainCache.get(context.domain)
    if (!entry) {
      entry = indexOfNearestCacheEntry(position, groupId, context)
      domainCache.set(context.domain, entry)
    }
    return entry.nearestIndices[index] ?? 0
  })
}

export function hasNeighborField(position: Field<Vec3>, groupId: Field<number>) {
  const cache = new WeakMap<
    GeoState,
    Map<DomainName, ReturnType<typeof indexOfNearestCacheEntry>>
  >()

  return createField("Has Neighbor", "bool", (index, context) => {
    if (!context.state) {
      return false
    }

    const domainCache = cache.get(context.state) ?? new Map()
    cache.set(context.state, domainCache)
    let entry = domainCache.get(context.domain)
    if (!entry) {
      entry = indexOfNearestCacheEntry(position, groupId, context)
      domainCache.set(context.domain, entry)
    }
    return entry.hasNeighbor[index] ?? false
  })
}

function quaternionFromEuler(value: Vec3) {
  return new Quaternion().setFromEuler(new Euler(value[0], value[1], value[2], "ZYX") /* Blender EulerXYZ = Rz*Ry*Rx */)
}

function eulerFromQuaternion(value: Quaternion): Vec3 {
  const euler = new Euler().setFromQuaternion(value, "ZYX") /* Blender EulerXYZ = Rz*Ry*Rx */
  return [euler.x, euler.y, euler.z] as Vec3
}

export function rotateVectorField(vector: Field<Vec3>, rotation: Field<Vec3>) {
  return createField("Rotate Vector", "vec3", (index, context) => {
    const source = vector.evaluate(index, context)
    const quaternion = quaternionFromEuler(rotation.evaluate(index, context))
    const rotated = new Vector3(source[0], source[1], source[2]).applyQuaternion(quaternion)
    return [rotated.x, rotated.y, rotated.z] as Vec3
  })
}

export function invertRotationField(rotation: Field<Vec3>) {
  return createField("Invert Rotation", "vec3", (index, context) => {
    const quaternion = quaternionFromEuler(rotation.evaluate(index, context)).invert()
    return eulerFromQuaternion(quaternion)
  })
}

export function rotateRotationField(
  rotation: Field<Vec3>,
  rotateBy: Field<Vec3>,
  space: "GLOBAL" | "LOCAL" = "GLOBAL",
) {
  return createField("Rotate Rotation", "vec3", (index, context) => {
    const base = quaternionFromEuler(rotation.evaluate(index, context))
    const applied = quaternionFromEuler(rotateBy.evaluate(index, context))
    const result = space === "LOCAL" ? base.multiply(applied) : applied.multiply(base)
    return eulerFromQuaternion(result)
  })
}

export function namedAttributeField(
  attributeName: string,
  fallback: Field<boolean | number | Vec3>,
): Field<boolean | number | Vec3>
export function namedAttributeField<T extends boolean | number | Vec3>(
  attributeName: string,
  fallback: Field<T>,
): Field<T>
export function namedAttributeField<T extends boolean | number | Vec3>(
  attributeName: string,
  fallback: Field<T>,
) {
  return createField(attributeName, fallback.valueKind, (index, context) => {
    const sampled = readNamedAttribute(context.state, context.domain, attributeName, index)
    if (sampled === null) {
      return fallback.evaluate(index, context)
    }
    if (fallback.valueKind === "vec3") {
      return (Array.isArray(sampled) ? sampled.slice(0, 3) : [0, 0, 0]) as T
    }
    if (fallback.valueKind === "bool") {
      return Boolean(sampled) as T
    }
    return Number(sampled) as T
  })
}

export function namedAttributeExistsField(attributeName: string) {
  return createField(`${attributeName} Exists`, "bool", (index, context) => {
    const sampled = readNamedAttribute(context.state, context.domain, attributeName, index)
    return sampled !== null
  })
}

export function asFloatField(value: Field<number | boolean> | number | boolean) {
  if (typeof value === "number") {
    return floatField(value)
  }
  if (typeof value === "boolean") {
    return floatField(Number(value))
  }
  if (value.valueKind === "bool") {
    return createField(value.label, "float", (index, context) =>
      value.evaluate(index, context) ? 1 : 0,
    )
  }
  return value as Field<number>
}

export function asBoolField(value: Field<number | boolean> | number | boolean) {
  if (typeof value === "number") {
    return boolField(value > 0.0)
  }
  if (typeof value === "boolean") {
    return boolField(value)
  }
  if (value.valueKind === "float") {
    return createField(
      value.label,
      "bool",
      (index, context) => Number(value.evaluate(index, context)) > 0.0,
    )
  }
  return value as Field<boolean>
}

export function asVec3Field(value: Field<Vec3> | Vec3) {
  if (Array.isArray(value)) {
    return vec3Field(value)
  }
  return value
}

export function scalarMathField(operation: string, inputs: Array<Field<number>>, useClamp = false) {
  const mathOperation = scalarMathOperations[operation] ?? scalarMathOperations.ADD
  return createField(`${operation} Field`, "float", (index, context) => {
    const a = inputs[0]?.evaluate(index, context) ?? 0
    const b = inputs[1]?.evaluate(index, context) ?? 0
    const c = inputs[2]?.evaluate(index, context) ?? 0
    const value = mathOperation(a, b, c)
    return useClamp ? clamp(value, 0, 1) : value
  })
}

export function mapRangeField(
  value: Field<number>,
  fromMin: Field<number>,
  fromMax: Field<number>,
  toMin: Field<number>,
  toMax: Field<number>,
  clampResult = false,
) {
  return createField("Map Range", "float", (index, context) => {
    const input = value.evaluate(index, context)
    const inputMin = fromMin.evaluate(index, context)
    const inputMax = fromMax.evaluate(index, context)
    const outputMin = toMin.evaluate(index, context)
    const outputMax = toMax.evaluate(index, context)
    const denominator = inputMax - inputMin
    const factor = denominator === 0 ? 0 : (input - inputMin) / denominator
    const mapped = outputMin + factor * (outputMax - outputMin)
    return clampResult
      ? clamp(mapped, Math.min(outputMin, outputMax), Math.max(outputMin, outputMax))
      : mapped
  })
}

function random01(seed: number) {
  let t = seed >>> 0
  t += 0x6d2b79f5
  let value = Math.imul(t ^ (t >>> 15), t | 1)
  value ^= value + Math.imul(value ^ (value >>> 7), value | 61)
  return ((value ^ (value >>> 14)) >>> 0) / 4294967296
}

export function randomFloatField(
  minValue: Field<number>,
  maxValue: Field<number>,
  seedValue: Field<number>,
  idValue: Field<number> = idField,
) {
  return createField("Random Value", "float", (index, context) => {
    const min = minValue.evaluate(index, context)
    const max = maxValue.evaluate(index, context)
    const seed = Math.round(
      seedValue.evaluate(index, context) + idValue.evaluate(index, context) * 977,
    )
    return min + (max - min) * random01(seed)
  })
}

export function randomVectorField(
  minValue: Field<Vec3>,
  maxValue: Field<Vec3>,
  seedValue: Field<number>,
  idValue: Field<number> = idField,
) {
  return createField("Random Vector", "vec3", (index, context) => {
    const min = minValue.evaluate(index, context)
    const max = maxValue.evaluate(index, context)
    const baseSeed = Math.round(
      seedValue.evaluate(index, context) + idValue.evaluate(index, context) * 977,
    )
    return [
      min[0] + (max[0] - min[0]) * random01(baseSeed),
      min[1] + (max[1] - min[1]) * random01(baseSeed + 1),
      min[2] + (max[2] - min[2]) * random01(baseSeed + 2),
    ] as Vec3
  })
}

export function combineXYZField(x: Field<number>, y: Field<number>, z: Field<number>): Field<Vec3> {
  return createField(
    "Combine XYZ",
    "vec3",
    (index, context) =>
      [x.evaluate(index, context), y.evaluate(index, context), z.evaluate(index, context)] as Vec3,
  )
}

export function componentField(vector: Field<Vec3>, axis: 0 | 1 | 2) {
  return createField(
    `Vector ${axis}`,
    "float",
    (index, context) => vector.evaluate(index, context)[axis],
  )
}

export function compareField(
  operation: string,
  a: Field<number>,
  b: Field<number>,
  epsilon: Field<number>,
) {
  return createField(`${operation} Compare`, "bool", (index, context) => {
    const left = a.evaluate(index, context)
    const right = b.evaluate(index, context)
    const threshold = Math.abs(epsilon.evaluate(index, context))
    switch (operation) {
      case "EQUAL":
        return Math.abs(left - right) <= threshold
      case "NOT_EQUAL":
        return Math.abs(left - right) > threshold
      case "GREATER_THAN":
        return left > right
      case "GREATER_EQUAL":
        return left >= right
      case "LESS_THAN":
        return left < right
      case "LESS_EQUAL":
        return left <= right
      default:
        return Math.abs(left - right) <= threshold
    }
  })
}

export function booleanMathField(operation: string, a: Field<boolean>, b: Field<boolean>) {
  return createField(`${operation} Boolean`, "bool", (index, context) => {
    const left = a.evaluate(index, context)
    const right = b.evaluate(index, context)
    switch (operation) {
      case "AND":
        return left && right
      case "OR":
        return left || right
      case "XOR":
        return left !== right
      case "NAND":
        return !(left && right)
      case "NOR":
        return !(left || right)
      case "XNOR":
        return left === right
      case "NOT":
        return !left
      default:
        return left && right
    }
  })
}

export function mixFloatField(factor: Field<number>, a: Field<number>, b: Field<number>) {
  return createField("Mix Float", "float", (index, context) => {
    const t = factor.evaluate(index, context)
    const left = a.evaluate(index, context)
    const right = b.evaluate(index, context)
    return left + (right - left) * t
  })
}

export function mixVec3Field(factor: Field<number>, a: Field<Vec3>, b: Field<Vec3>) {
  return createField("Mix Vector", "vec3", (index, context) => {
    const t = factor.evaluate(index, context)
    const left = a.evaluate(index, context)
    const right = b.evaluate(index, context)
    return [
      left[0] + (right[0] - left[0]) * t,
      left[1] + (right[1] - left[1]) * t,
      left[2] + (right[2] - left[2]) * t,
    ] as Vec3
  })
}

export function switchFloatField(
  condition: Field<boolean>,
  whenFalse: Field<number>,
  whenTrue: Field<number>,
) {
  return createField("Switch Float", "float", (index, context) =>
    condition.evaluate(index, context)
      ? whenTrue.evaluate(index, context)
      : whenFalse.evaluate(index, context),
  )
}

export function switchVec3Field(
  condition: Field<boolean>,
  whenFalse: Field<Vec3>,
  whenTrue: Field<Vec3>,
) {
  return createField("Switch Vector", "vec3", (index, context) =>
    condition.evaluate(index, context)
      ? whenTrue.evaluate(index, context)
      : whenFalse.evaluate(index, context),
  )
}

export function alignRotationToVectorField(
  vector: Field<Vec3>,
  rotation: Field<Vec3> = vec3Field([0, 0, 0]),
  factor: Field<number> = floatField(1),
  axis: "X" | "Y" | "Z" = "Z",
) {
  return createField("Align Rotation to Vector", "vec3", (index, context) => {
    const direction = normalizeVec3(vector.evaluate(index, context))
    if (direction[0] === 0 && direction[1] === 0 && direction[2] === 0) {
      return rotation.evaluate(index, context)
    }

    const baseRotation = quaternionFromEuler(rotation.evaluate(index, context))
    const localAxis =
      axis === "X"
        ? new Vector3(1, 0, 0)
        : axis === "Y"
          ? new Vector3(0, 1, 0)
          : new Vector3(0, 0, 1)
    const oldAxis = localAxis.clone().applyQuaternion(baseRotation).normalize()
    const newAxis = new Vector3(direction[0], direction[1], direction[2]).normalize()
    const delta = new Quaternion().setFromUnitVectors(oldAxis, newAxis)
    const eased = new Quaternion()
    eased.slerpQuaternions(new Quaternion(), delta, clamp(factor.evaluate(index, context), 0, 1))

    return eulerFromQuaternion(eased.multiply(baseRotation))
  })
}

export function vectorMathField(
  operation: string,
  a: Field<Vec3>,
  b: Field<Vec3>,
  scale: Field<number>,
  output: "float" | "vec3",
): Field<number> | Field<Vec3> {
  if (output === "float") {
    return createField(`${operation} Value`, "float", (index, context) => {
      const left = a.evaluate(index, context)
      const right = b.evaluate(index, context)

      switch (operation) {
        case "LENGTH":
          return lengthVec3(left)
        case "DISTANCE":
          return distanceVec3(left, right)
        case "DOT_PRODUCT":
          return dotVec3(left, right)
        case "SCALE":
          return lengthVec3(scaleVec3(left, scale.evaluate(index, context)))
        default:
          return lengthVec3(left)
      }
    })
  }

  return createField(`${operation} Vector`, "vec3", (index, context) => {
    const left = a.evaluate(index, context)
    const right = b.evaluate(index, context)
    const factor = scale.evaluate(index, context)

    switch (operation) {
      case "ADD":
        return addVec3(left, right)
      case "SUBTRACT":
        return subVec3(left, right)
      case "MULTIPLY":
        return mulVec3(left, right)
      case "DIVIDE":
        return divVec3(left, right)
      case "SCALE":
        return scaleVec3(left, factor)
      case "NORMALIZE":
        return normalizeVec3(left)
      case "CROSS_PRODUCT":
        return crossVec3(left, right)
      case "REFLECT":
        return reflectVec3(left, right)
      case "MINIMUM":
        return minVec3(left, right)
      case "MAXIMUM":
        return maxVec3(left, right)
      default:
        return addVec3(left, right)
    }
  }) as Field<Vec3>
}
