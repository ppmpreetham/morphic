import { ADDITION, Brush, Evaluator, INTERSECTION, SUBTRACTION } from "three-bvh-csg"
import { MeshBVH } from "three-mesh-bvh"
import {
  Box3,
  BoxGeometry,
  BufferGeometry,
  CatmullRomCurve3,
  DoubleSide,
  Euler,
  ExtrudeGeometry,
  Float32BufferAttribute,
  Mesh,
  MeshBasicMaterial,
  Quaternion,
  Ray,
  Shape,
  TubeGeometry,
  Vector2,
  Vector3,
} from "three"
import { MarchingCubes } from "three/examples/jsm/objects/MarchingCubes.js"
import { MeshSurfaceSampler } from "three/examples/jsm/math/MeshSurfaceSampler.js"
import { mergeGeometries } from "three/examples/jsm/utils/BufferGeometryUtils.js"
import {
  cloneGeoState,
  composeTransformMatrix,
  createCurveGeometry,
  createEmptyGeoState,
  createMeshGeometry,
  createPointsGeometry,
  curveSplineRange,
  ensureAttribute,
  findAttributeDomain,
  fromThreeGeometry,
  mergeStates,
  readAttributeValue,
  realizeInstances,
  toThreeGeometry,
  writeAttributeValue,
} from "./geo"
import { clamp, distanceVec3, normalizeVec3 } from "./math"
import type { AttributeKind, DomainName, GeoState, SdfGridValue, Vec3 } from "./types"

function mulberry32(seed: number) {
  let t = seed >>> 0
  return () => {
    t += 0x6d2b79f5
    let value = Math.imul(t ^ (t >>> 15), t | 1)
    value ^= value + Math.imul(value ^ (value >>> 7), value | 61)
    return ((value ^ (value >>> 14)) >>> 0) / 4294967296
  }
}

function vectorFrom(value: Vec3) {
  return new Vector3(value[0], value[1], value[2])
}

function vec3FromVector(vector: Vector3): Vec3 {
  return [vector.x, vector.y, vector.z]
}

function cloneMask(mask: boolean[]) {
  return mask.map(Boolean)
}

function invertMask(mask: boolean[]) {
  return mask.map((value) => !value)
}

function copyPointAttributes(source: GeoState, target: GeoState, pointMap: number[]) {
  for (const [name, attribute] of Object.entries(source.domains.point.attributes)) {
    const targetAttribute = ensureAttribute(target, "point", name, attribute.kind)
    pointMap.forEach((sourceIndex, targetIndex) => {
      writeAttributeValue(targetAttribute, targetIndex, readAttributeValue(attribute, sourceIndex))
    })
  }
}

function subsetSimplePoints(state: GeoState, pointSelection: boolean[]) {
  const selectedIndices = pointSelection.flatMap((selected, index) => (selected ? [index] : []))
  const positions = new Float32Array(selectedIndices.length * 3)
  const radii = new Float32Array(selectedIndices.length)
  const positionAttribute = state.domains.point.attributes.position
  const radiusAttribute = state.domains.point.attributes.radius

  selectedIndices.forEach((sourceIndex, targetIndex) => {
    if (positionAttribute) {
      const position = readAttributeValue(positionAttribute, sourceIndex) as Vec3
      positions.set(position, targetIndex * 3)
    }
    radii[targetIndex] = radiusAttribute
      ? Number(readAttributeValue(radiusAttribute, sourceIndex))
      : 0.05
  })

  const result = createPointsGeometry(
    `${state.label} Filtered`,
    selectedIndices.length,
    positions,
    radii,
  )
  copyPointAttributes(state, result, selectedIndices)
  result.metadata = {
    ...state.metadata,
    captured: state.metadata.captured.slice(),
    sourceNodes: state.metadata.sourceNodes.slice(),
  }
  return result
}

function subsetCurve(state: GeoState, pointSelection: boolean[]) {
  const splines = (state.curves ?? []).flatMap((spline) => {
    const points: Vec3[] = []
    for (let localIndex = 0; localIndex < spline.count; localIndex += 1) {
      const pointIndex = spline.start + localIndex
      if (!pointSelection[pointIndex]) {
        continue
      }
      const position = readAttributeValue(
        state.domains.point.attributes.position,
        pointIndex,
      ) as Vec3
      points.push(position)
    }
    return points.length > 0 ? [{ points, cyclic: spline.cyclic && points.length > 2 }] : []
  })

  const result = createCurveGeometry(`${state.label} Filtered`, splines)
  const selectedIndices = pointSelection.flatMap((selected, index) => (selected ? [index] : []))
  copyPointAttributes(state, result, selectedIndices)
  result.metadata = {
    ...state.metadata,
    captured: state.metadata.captured.slice(),
    sourceNodes: state.metadata.sourceNodes.slice(),
  }
  return result
}

function subsetInstances(state: GeoState, instanceSelection: boolean[]) {
  const result = createEmptyGeoState(`${state.label} Filtered`)
  result.kind = "instances"
  result.references = state.references.slice()
  const selectedIndices = instanceSelection.flatMap((selected, index) => (selected ? [index] : []))
  result.domains.instance.count = selectedIndices.length

  for (const [name, attribute] of Object.entries(state.domains.instance.attributes)) {
    const targetAttribute = ensureAttribute(result, "instance", name, attribute.kind)
    selectedIndices.forEach((sourceIndex, targetIndex) => {
      writeAttributeValue(targetAttribute, targetIndex, readAttributeValue(attribute, sourceIndex))
    })
  }

  result.metadata = {
    ...state.metadata,
    captured: state.metadata.captured.slice(),
    sourceNodes: state.metadata.sourceNodes.slice(),
  }
  return result
}

function subsetMeshByFaces(state: GeoState, faceSelection: boolean[]) {
  const source = realizeInstances(state)
  if (source.kind !== "mesh" || !source.topology) {
    return createEmptyGeoState(`${state.label} Filtered`)
  }

  const positionAttribute = source.domains.point.attributes.position
  if (!positionAttribute) {
    return createEmptyGeoState(`${state.label} Filtered`)
  }

  const keptFaces = faceSelection.flatMap((selected, faceIndex) => (selected ? [faceIndex] : []))
  const usedPoints = new Set<number>()
  const indices: number[] = []

  keptFaces.forEach((faceIndex) => {
    const baseIndex = faceIndex * 3
    usedPoints.add(source.topology!.indices[baseIndex] ?? 0)
    usedPoints.add(source.topology!.indices[baseIndex + 1] ?? 0)
    usedPoints.add(source.topology!.indices[baseIndex + 2] ?? 0)
  })

  const sortedPoints = Array.from(usedPoints).sort((left, right) => left - right)
  const pointMap = new Map<number, number>(
    sortedPoints.map((pointIndex, mappedIndex) => [pointIndex, mappedIndex]),
  )
  const positions = new Float32Array(sortedPoints.length * 3)

  sortedPoints.forEach((sourcePointIndex, mappedIndex) => {
    const position = readAttributeValue(positionAttribute, sourcePointIndex) as Vec3
    positions.set(position, mappedIndex * 3)
  })

  keptFaces.forEach((faceIndex) => {
    const baseIndex = faceIndex * 3
    indices.push(
      pointMap.get(source.topology!.indices[baseIndex] ?? 0) ?? 0,
      pointMap.get(source.topology!.indices[baseIndex + 1] ?? 0) ?? 0,
      pointMap.get(source.topology!.indices[baseIndex + 2] ?? 0) ?? 0,
    )
  })

  const geometry = new BufferGeometry()
  geometry.setAttribute("position", new Float32BufferAttribute(positions, 3))
  geometry.setIndex(indices)

  const result = fromThreeGeometry(`${state.label} Filtered`, geometry)
  copyPointAttributes(source, result, sortedPoints)
  result.metadata = {
    ...source.metadata,
    captured: source.metadata.captured.slice(),
    sourceNodes: source.metadata.sourceNodes.slice(),
  }
  return result
}

export function filterGeometryByDomain(state: GeoState, domain: DomainName, selection: boolean[]) {
  if (state.kind === "instances" || domain === "instance") {
    return subsetInstances(state, selection)
  }

  if (state.kind === "points") {
    return subsetSimplePoints(state, selection)
  }

  if (state.kind === "curve") {
    return subsetCurve(state, selection)
  }

  if (state.kind === "mesh") {
    if (domain === "face") {
      return subsetMeshByFaces(state, selection)
    }

    const pointSelection =
      domain === "point" ? selection : new Array(state.domains.point.count).fill(true)
    const faceSelection = new Array(state.domains.face.count).fill(false)
    for (let faceIndex = 0; faceIndex < state.domains.face.count; faceIndex += 1) {
      const baseIndex = faceIndex * 3
      const a = state.topology?.indices[baseIndex] ?? 0
      const b = state.topology?.indices[baseIndex + 1] ?? 0
      const c = state.topology?.indices[baseIndex + 2] ?? 0
      faceSelection[faceIndex] = Boolean(
        pointSelection[a] && pointSelection[b] && pointSelection[c],
      )
    }
    return subsetMeshByFaces(state, faceSelection)
  }

  return cloneGeoState(state)
}

export function separateGeometry(state: GeoState, domain: DomainName, selection: boolean[]) {
  return {
    selection: filterGeometryByDomain(state, domain, cloneMask(selection)),
    inverted: filterGeometryByDomain(state, domain, invertMask(selection)),
  }
}

export function deleteGeometry(state: GeoState, domain: DomainName, selection: boolean[]) {
  return filterGeometryByDomain(state, domain, invertMask(selection))
}

export function storeNamedAttribute(
  state: GeoState,
  domain: DomainName,
  name: string,
  kind: AttributeKind,
  values: Array<boolean | number | Vec3>,
  selection: boolean[],
) {
  const result = cloneGeoState(state)
  const attribute = ensureAttribute(result, domain, name, kind)
  values.forEach((value, index) => {
    if (!selection[index]) {
      return
    }
    writeAttributeValue(attribute, index, value)
  })
  if (!result.metadata.captured.includes(name)) {
    result.metadata.captured.push(name)
  }
  return result
}

export function setMaterialName(state: GeoState, materialName: string) {
  const result = cloneGeoState(state)
  result.metadata.materialName = materialName
  return result
}

function copyPointAttributeOrder(source: GeoState, target: GeoState, sourceIndices: number[]) {
  for (const [name, attribute] of Object.entries(source.domains.point.attributes)) {
    const targetAttribute = ensureAttribute(target, "point", name, attribute.kind)
    sourceIndices.forEach((sourceIndex, targetIndex) => {
      writeAttributeValue(targetAttribute, targetIndex, readAttributeValue(attribute, sourceIndex))
    })
  }
}

export function pointsToVertices(state: GeoState, selection: boolean[]) {
  if (state.kind !== "points") {
    return cloneGeoState(state)
  }

  const selectedIndices = selection.flatMap((isSelected, index) => (isSelected ? [index] : []))
  const positions = new Float32Array(selectedIndices.length * 3)
  const positionAttribute = state.domains.point.attributes.position
  if (positionAttribute) {
    selectedIndices.forEach((sourceIndex, targetIndex) => {
      const position = readAttributeValue(positionAttribute, sourceIndex) as Vec3
      positions.set(position, targetIndex * 3)
    })
  }

  const result = createMeshGeometry(`${state.label} Vertices`, positions)
  copyPointAttributeOrder(state, result, selectedIndices)
  result.metadata = {
    ...state.metadata,
    captured: state.metadata.captured.slice(),
    sourceNodes: state.metadata.sourceNodes.slice(),
  }
  return result
}

export function pointsToCurves(state: GeoState, groupIds: number[], weights: number[]) {
  if (state.kind !== "points") {
    return cloneGeoState(state)
  }

  const positionAttribute = state.domains.point.attributes.position
  if (!positionAttribute || state.domains.point.count === 0) {
    return createCurveGeometry(`${state.label} Curves`, [])
  }

  const grouped = new Map<number, Array<{ index: number; weight: number }>>()
  for (let index = 0; index < state.domains.point.count; index += 1) {
    const groupId = Math.trunc(groupIds[index] ?? 0)
    const items = grouped.get(groupId) ?? []
    items.push({ index, weight: weights[index] ?? 0 })
    grouped.set(groupId, items)
  }

  const orderedPointIndices: number[] = []
  const splines = Array.from(grouped.values()).map((items) => {
    items.sort((left, right) => {
      if (left.weight === right.weight) {
        return left.index - right.index
      }
      return left.weight - right.weight
    })
    orderedPointIndices.push(...items.map((item) => item.index))
    return {
      points: items.map((item) => readAttributeValue(positionAttribute, item.index) as Vec3),
      cyclic: false,
    }
  })

  const result = createCurveGeometry(`${state.label} Curves`, splines)
  copyPointAttributeOrder(state, result, orderedPointIndices)
  result.metadata = {
    ...state.metadata,
    captured: state.metadata.captured.slice(),
    sourceNodes: state.metadata.sourceNodes.slice(),
  }
  return result
}

function isProtectedAttributeName(attributeName: string) {
  return new Set([
    "position",
    "normal",
    "radius",
    "id",
    "transform",
    "reference_index",
    "point_index",
    "face_index",
  ]).has(attributeName)
}

function matchesAttributePattern(attributeName: string, patternMode: string, pattern: string) {
  if (patternMode !== "WILDCARD" || !pattern.includes("*")) {
    return attributeName === pattern
  }
  const wildcardIndex = pattern.indexOf("*")
  const prefix = pattern.slice(0, wildcardIndex)
  const suffix = pattern.slice(wildcardIndex + 1)
  return attributeName.startsWith(prefix) && attributeName.endsWith(suffix)
}

export function removeNamedAttribute(state: GeoState, patternMode: string, pattern: string) {
  const result = cloneGeoState(state)
  if (!pattern) {
    return result
  }

  for (const domain of ["point", "edge", "face", "corner", "instance"] as const) {
    for (const attributeName of Object.keys(result.domains[domain].attributes)) {
      if (isProtectedAttributeName(attributeName)) {
        continue
      }
      if (matchesAttributePattern(attributeName, patternMode, pattern)) {
        delete result.domains[domain].attributes[attributeName]
      }
    }
  }

  result.references = result.references.map((reference) => ({
    ...reference,
    geometry: removeNamedAttribute(reference.geometry, patternMode, pattern),
  }))

  return result
}

export function renameNamedAttribute(
  state: GeoState,
  mode: string,
  oldName: string,
  newName: string,
  overwrite: boolean,
) {
  const result = cloneGeoState(state)
  if (!oldName || oldName === newName) {
    return result
  }

  for (const domain of ["point", "edge", "face", "corner", "instance"] as const) {
    const attributes = result.domains[domain].attributes
    const renamePairs =
      mode === "PREFIX"
        ? Object.keys(attributes)
            .filter((attributeName) => attributeName.startsWith(oldName))
            .map(
              (attributeName) =>
                [attributeName, `${newName}${attributeName.slice(oldName.length)}`] as const,
            )
        : ([[oldName, newName]] as const)

    renamePairs.forEach(([fromName, toName]) => {
      if (!(fromName in attributes) || isProtectedAttributeName(fromName)) {
        return
      }
      if (!overwrite && toName in attributes) {
        return
      }
      const attribute = attributes[fromName]
      delete attributes[fromName]
      attributes[toName] = {
        ...attribute,
        name: toName,
      }
    })
  }

  result.references = result.references.map((reference) => ({
    ...reference,
    geometry: renameNamedAttribute(reference.geometry, mode, oldName, newName, overwrite),
  }))

  return result
}

export function setShadeSmooth(
  state: GeoState,
  domain: DomainName,
  selection: boolean[],
  shadeSmooth: boolean[],
) {
  const result = cloneGeoState(state)
  if (result.kind !== "mesh") {
    return result
  }

  const targetDomain = domain === "edge" ? "edge" : "face"
  const attributeName = targetDomain === "edge" ? "sharp_edge" : "sharp_face"
  const allSelected = selection.length > 0 && selection.every(Boolean)
  const allSmooth = shadeSmooth.length > 0 && shadeSmooth.every(Boolean)
  if (allSelected && allSmooth) {
    delete result.domains[targetDomain].attributes[attributeName]
    return result
  }

  const attribute = ensureAttribute(result, targetDomain, attributeName, "bool")
  for (let index = 0; index < result.domains[targetDomain].count; index += 1) {
    const currentValue = Number(attribute.data[index] ?? 0)
    attribute.data[index] = selection[index] ? Number(!shadeSmooth[index]) : currentValue
  }

  return result
}

export function setSplineCyclic(state: GeoState, selection: boolean[], cyclicValues: boolean[]) {
  const result = cloneGeoState(state)
  if (result.kind !== "curve") {
    return result
  }

  const cyclicAttribute = ensureAttribute(result, "point", "cyclic", "bool")
  ;(result.curves ?? []).forEach((spline, splineIndex) => {
    const nextValue = selection[splineIndex] ? cyclicValues[splineIndex] : spline.cyclic
    spline.cyclic = nextValue
    for (let pointIndex = spline.start; pointIndex < spline.start + spline.count; pointIndex += 1) {
      cyclicAttribute.data[pointIndex] = Number(nextValue)
    }
  })

  return result
}

function averageRadius(state: GeoState) {
  const attribute = state.domains.point.attributes.radius
  if (!attribute || state.domains.point.count === 0) {
    return 0.05
  }
  let total = 0
  for (let index = 0; index < state.domains.point.count; index += 1) {
    total += Number(readAttributeValue(attribute, index))
  }
  return total / state.domains.point.count
}

function curveToThreeCurve(points: Vec3[], closed: boolean) {
  return new CatmullRomCurve3(points.map(vectorFrom), closed, "centripetal", 0.5)
}

export function createLineCurveGeometry(label: string, start: Vec3, end: Vec3) {
  return createCurveGeometry(label, [{ points: [start, end], cyclic: false }])
}

export function createCircleCurveGeometry(
  label: string,
  resolution: number,
  radius: number,
  pointsMode: { point1: Vec3; point2: Vec3; point3: Vec3 } | null = null,
) {
  if (pointsMode) {
    const p1 = vectorFrom(pointsMode.point1)
    const p2 = vectorFrom(pointsMode.point2)
    const p3 = vectorFrom(pointsMode.point3)
    const tangent = new Vector3().subVectors(p2, p1).normalize()
    const bitangent = new Vector3().subVectors(p3, p2).normalize()
    const normal = new Vector3().crossVectors(tangent, bitangent).normalize()
    if (!Number.isFinite(normal.length()) || normal.length() === 0) {
      return createCurveGeometry(label, [
        { points: [pointsMode.point1, pointsMode.point2, pointsMode.point3], cyclic: true },
      ])
    }
  }

  const points: Vec3[] = []
  for (let index = 0; index < Math.max(3, resolution); index += 1) {
    const angle = (index / Math.max(3, resolution)) * Math.PI * 2
    points.push([Math.cos(angle) * radius, Math.sin(angle) * radius, 0])
  }
  return createCurveGeometry(label, [{ points, cyclic: true }])
}

export function resampleCurve(
  state: GeoState,
  mode: string,
  count: number,
  length: number,
  keepLastSegment: boolean,
) {
  if (state.kind !== "curve") {
    return cloneGeoState(state)
  }

  const splines = (state.curves ?? []).flatMap((_, splineIndex) => {
    const { start, end, cyclic } = curveSplineRange(state, splineIndex)
    const points: Vec3[] = []
    for (let pointIndex = start; pointIndex < end; pointIndex += 1) {
      points.push(readAttributeValue(state.domains.point.attributes.position, pointIndex) as Vec3)
    }
    if (points.length <= 1) {
      return points.length ? [{ points, cyclic }] : []
    }

    const curve = curveToThreeCurve(points, cyclic)
    let samples = points.length
    if (mode === "COUNT") {
      samples = Math.max(2, count)
    } else if (mode === "LENGTH") {
      const curveLength = curve.getLength()
      samples = Math.max(
        2,
        Math.ceil(curveLength / Math.max(length, 0.0001)) + (keepLastSegment ? 1 : 0),
      )
    }

    return [
      {
        points: curve.getSpacedPoints(samples - 1).map(vec3FromVector),
        cyclic,
      },
    ]
  })

  const result = createCurveGeometry(`${state.label} Resampled`, splines)
  result.metadata = {
    ...state.metadata,
    captured: state.metadata.captured.slice(),
    sourceNodes: state.metadata.sourceNodes.slice(),
  }
  return result
}

export function trimCurve(state: GeoState, startValue: number, endValue: number, mode: string) {
  if (state.kind !== "curve") {
    return cloneGeoState(state)
  }

  const splines = (state.curves ?? []).flatMap((_, splineIndex) => {
    const { start, end, cyclic } = curveSplineRange(state, splineIndex)
    const points: Vec3[] = []
    for (let pointIndex = start; pointIndex < end; pointIndex += 1) {
      points.push(readAttributeValue(state.domains.point.attributes.position, pointIndex) as Vec3)
    }
    if (points.length <= 1) {
      return []
    }

    const curve = curveToThreeCurve(points, cyclic)
    const curveLength = curve.getLength()
    const normalizedStart = clamp(
      mode === "LENGTH" ? startValue / Math.max(curveLength, 0.0001) : startValue,
      0,
      1,
    )
    const normalizedEnd = clamp(
      mode === "LENGTH" ? endValue / Math.max(curveLength, 0.0001) : endValue,
      0,
      1,
    )
    const sampleCount = Math.max(2, points.length)
    const trimmed: Vec3[] = []

    for (let index = 0; index < sampleCount; index += 1) {
      const t = normalizedStart + (normalizedEnd - normalizedStart) * (index / (sampleCount - 1))
      trimmed.push(vec3FromVector(curve.getPointAt(clamp(t, 0, 1))))
    }

    return trimmed.length ? [{ points: trimmed, cyclic: false }] : []
  })

  return createCurveGeometry(`${state.label} Trimmed`, splines)
}

export function setCurveRadius(state: GeoState, values: number[], selection: boolean[]) {
  const result = cloneGeoState(state)
  const radius = ensureAttribute(result, "point", "radius", "float")
  for (let index = 0; index < result.domains.point.count; index += 1) {
    if (!selection[index]) {
      continue
    }
    writeAttributeValue(radius, index, values[index] ?? values[0] ?? 0.05)
  }
  return result
}

export function setCurveTilt(state: GeoState, values: number[], selection: boolean[]) {
  const result = cloneGeoState(state)
  const tilt = ensureAttribute(result, "point", "tilt", "float")
  for (let index = 0; index < result.domains.point.count; index += 1) {
    if (!selection[index]) {
      continue
    }
    writeAttributeValue(tilt, index, values[index] ?? values[0] ?? 0)
  }
  return result
}

export function setSplineResolution(state: GeoState, values: number[], selection: boolean[]) {
  if (state.kind !== "curve") {
    return cloneGeoState(state)
  }

  const result = cloneGeoState(state)
  const resolution = ensureAttribute(result, "point", "resolution", "int")
  ;(result.curves ?? []).forEach((spline, splineIndex) => {
    if (!selection[splineIndex]) {
      return
    }
    const value = Math.max(1, Math.round(values[splineIndex] ?? values[0] ?? 12))
    for (let offset = 0; offset < spline.count; offset += 1) {
      writeAttributeValue(resolution, spline.start + offset, value)
    }
  })
  return result
}

export function reverseCurve(state: GeoState, selection: boolean[]) {
  if (state.kind !== "curve") {
    return cloneGeoState(state)
  }

  const positions = state.domains.point.attributes.position
  if (!positions) {
    return cloneGeoState(state)
  }

  const splines: Array<{ points: Vec3[]; cyclic?: boolean }> = []
  const pointMap: number[] = []
  const reversedTargetFlags: boolean[] = []

  ;(state.curves ?? []).forEach((spline, splineIndex) => {
    const sourceIndices = Array.from(
      { length: spline.count },
      (_, localIndex) => spline.start + localIndex,
    )
    const ordered = selection[splineIndex] ? sourceIndices.reverse() : sourceIndices
    splines.push({
      points: ordered.map((pointIndex) => readAttributeValue(positions, pointIndex) as Vec3),
      cyclic: spline.cyclic,
    })
    ordered.forEach((pointIndex) => {
      pointMap.push(pointIndex)
      reversedTargetFlags.push(Boolean(selection[splineIndex]))
    })
  })

  const result = createCurveGeometry(`${state.label} Reversed`, splines)
  for (const [name, attribute] of Object.entries(state.domains.point.attributes)) {
    const targetName = name
    const targetKind = attribute.kind
    const targetAttribute = ensureAttribute(result, "point", targetName, targetKind)
    pointMap.forEach((sourceIndex, targetIndex) => {
      const reversed = reversedTargetFlags[targetIndex]
      const sourceAttribute =
        reversed && name === "handle_left"
          ? state.domains.point.attributes.handle_right
          : reversed && name === "handle_right"
            ? state.domains.point.attributes.handle_left
            : attribute
      if (!sourceAttribute) {
        return
      }
      writeAttributeValue(
        targetAttribute,
        targetIndex,
        readAttributeValue(sourceAttribute, sourceIndex),
      )
    })
  }

  result.metadata = {
    ...state.metadata,
    captured: state.metadata.captured.slice(),
    sourceNodes: state.metadata.sourceNodes.slice(),
  }
  return result
}

export function curveToMesh(
  state: GeoState,
  profile: GeoState | null,
  scaleValues: number[],
  fillCaps: boolean,
) {
  if (state.kind !== "curve") {
    return cloneGeoState(state)
  }

  const geometries: BufferGeometry[] = []
  const profileRadius = profile
    ? computeBounds(profile).size[0] * 0.5 || averageRadius(profile)
    : averageRadius(state)
  const radius = Math.max(0.001, profileRadius * (scaleValues[0] ?? 1))

  ;(state.curves ?? []).forEach((spline, splineIndex) => {
    if (spline.count < 2) {
      return
    }

    const points: Vec3[] = []
    const { start, end } = curveSplineRange(state, splineIndex)
    for (let pointIndex = start; pointIndex < end; pointIndex += 1) {
      points.push(readAttributeValue(state.domains.point.attributes.position, pointIndex) as Vec3)
    }

    const curve = curveToThreeCurve(points, spline.cyclic)
    geometries.push(
      new TubeGeometry(
        curve,
        Math.max(8, spline.count * 8),
        radius,
        Math.max(6, profile?.domains.point.count ?? 8),
        spline.cyclic,
      ),
    )
  })

  if (fillCaps && profile && profile.kind === "curve" && geometries.length > 0) {
    return fromThreeGeometry(
      `${state.label} Mesh`,
      mergeGeometries(geometries, false) ?? geometries[0],
    )
  }

  if (geometries.length === 0) {
    return createEmptyGeoState(`${state.label} Mesh`)
  }

  return fromThreeGeometry(
    `${state.label} Mesh`,
    mergeGeometries(geometries, false) ?? geometries[0],
  )
}

export function fillCurve(state: GeoState) {
  if (state.kind !== "curve") {
    return cloneGeoState(state)
  }

  const firstSpline = state.curves?.[0]
  if (!firstSpline || firstSpline.count < 3) {
    return createEmptyGeoState(`${state.label} Fill`)
  }

  const shape = new Shape()
  for (let offset = 0; offset < firstSpline.count; offset += 1) {
    const point = readAttributeValue(
      state.domains.point.attributes.position,
      firstSpline.start + offset,
    ) as Vec3
    const vertex = new Vector2(point[0], point[1])
    if (offset === 0) {
      shape.moveTo(vertex.x, vertex.y)
    } else {
      shape.lineTo(vertex.x, vertex.y)
    }
  }
  shape.closePath()

  return fromThreeGeometry(
    `${state.label} Filled`,
    new ExtrudeGeometry(shape, { depth: 0.001, bevelEnabled: false }),
  )
}

export function meshToCurve(state: GeoState, mode: string, selection: boolean[]) {
  const source = realizeInstances(state)
  if (source.kind !== "mesh" || !source.topology) {
    return createEmptyGeoState(`${state.label} Curve`)
  }

  const splines: Array<{ points: Vec3[]; cyclic?: boolean }> = []
  const positionAttribute = source.domains.point.attributes.position
  if (!positionAttribute) {
    return createEmptyGeoState(`${state.label} Curve`)
  }

  if (mode === "FACES") {
    for (let faceIndex = 0; faceIndex < source.domains.face.count; faceIndex += 1) {
      if (!selection[faceIndex]) {
        continue
      }
      const baseIndex = faceIndex * 3
      splines.push({
        points: [
          readAttributeValue(positionAttribute, source.topology.indices[baseIndex] ?? 0) as Vec3,
          readAttributeValue(
            positionAttribute,
            source.topology.indices[baseIndex + 1] ?? 0,
          ) as Vec3,
          readAttributeValue(
            positionAttribute,
            source.topology.indices[baseIndex + 2] ?? 0,
          ) as Vec3,
        ],
        cyclic: true,
      })
    }
  } else {
    for (let edgeIndex = 0; edgeIndex < source.domains.edge.count; edgeIndex += 1) {
      if (!selection[edgeIndex]) {
        continue
      }
      const a = source.topology.edgePointIndices[edgeIndex * 2] ?? 0
      const b = source.topology.edgePointIndices[edgeIndex * 2 + 1] ?? 0
      splines.push({
        points: [
          readAttributeValue(positionAttribute, a) as Vec3,
          readAttributeValue(positionAttribute, b) as Vec3,
        ],
        cyclic: false,
      })
    }
  }

  return createCurveGeometry(`${state.label} Curve`, splines)
}

export function distributePointsOnFaces(
  state: GeoState,
  densityValues: number[],
  selection: boolean[],
  seed: number,
) {
  const source = realizeInstances(state)
  const geometry = toThreeGeometry(source)
  const positionAttribute = geometry.getAttribute("position")
  if (!positionAttribute || !geometry.index || source.domains.face.count === 0) {
    return createEmptyGeoState(`${state.label} Points`)
  }

  const filtered = selection.some((value) => !value)
    ? toThreeGeometry(filterGeometryByDomain(source, "face", selection))
    : geometry.clone()
  if (!filtered.getAttribute("position") || !filtered.index) {
    return createEmptyGeoState(`${state.label} Points`)
  }

  const sampler = new MeshSurfaceSampler(new Mesh(filtered)).build()
  const densityTotal = densityValues.reduce((sum, value, index) => {
    return sum + (selection[index] ? Math.max(0, value) : 0)
  }, 0)
  const averageDensity = densityTotal / Math.max(1, selection.filter(Boolean).length)
  filtered.computeBoundingBox()
  const bounds = filtered.boundingBox ?? new Box3()
  const areaEstimate = Math.max(
    0.001,
    bounds.getSize(new Vector3()).x * bounds.getSize(new Vector3()).z,
  )
  const count = Math.max(0, Math.round(areaEstimate * averageDensity))
  const positions = new Float32Array(count * 3)
  const radii = new Float32Array(count)
  const result = createPointsGeometry(`${state.label} Points`, count, positions, radii)
  const normalAttribute = ensureAttribute(result, "point", "normal", "vec3")
  const rotationAttribute = ensureAttribute(result, "point", "rotation", "vec3")
  const idAttribute = ensureAttribute(result, "point", "id", "int")
  const random = mulberry32(seed)
  const originalRandom = Math.random
  Math.random = random

  try {
    const position = new Vector3()
    const normal = new Vector3(0, 1, 0)
    const up = new Vector3(0, 1, 0)
    const quaternion = new Quaternion()

    for (let index = 0; index < count; index += 1) {
      sampler.sample(position, normal)
      positions.set([position.x, position.y, position.z], index * 3)
      radii[index] = 0.05
      writeAttributeValue(normalAttribute, index, [normal.x, normal.y, normal.z])
      quaternion.setFromUnitVectors(up, normal.clone().normalize())
      const euler = new Euler().setFromQuaternion(quaternion, "XYZ")
      writeAttributeValue(rotationAttribute, index, [euler.x, euler.y, euler.z])
      writeAttributeValue(idAttribute, index, seed + index)
    }
  } finally {
    Math.random = originalRandom
  }

  ensureAttribute(result, "point", "position", "vec3").data.set(positions)
  ensureAttribute(result, "point", "radius", "float").data.set(radii)
  return result
}

export function computeBounds(state: GeoState) {
  const geometry = toThreeGeometry(state)
  geometry.computeBoundingBox()
  const bounds = geometry.boundingBox ?? new Box3()
  const min = vec3FromVector(bounds.min)
  const max = vec3FromVector(bounds.max)
  const sizeVector = new Vector3()
  bounds.getSize(sizeVector)
  const centerVector = new Vector3()
  bounds.getCenter(centerVector)
  return {
    min,
    max,
    size: vec3FromVector(sizeVector),
    center: vec3FromVector(centerVector),
  }
}

function samplePositionInBounds(
  bounds: SdfGridValue["bounds"],
  fx: number,
  fy: number,
  fz: number,
): Vec3 {
  return [
    bounds.min[0] + (bounds.max[0] - bounds.min[0]) * fx,
    bounds.min[1] + (bounds.max[1] - bounds.min[1]) * fy,
    bounds.min[2] + (bounds.max[2] - bounds.min[2]) * fz,
  ]
}

function pointInsideMesh(bvh: MeshBVH, point: Vec3) {
  const ray = new Ray(vectorFrom(point), new Vector3(1, 0.3125, 0.125).normalize())
  const hits = bvh.raycast(ray, DoubleSide, 1e-5, Infinity)
  return hits.length % 2 === 1
}

export function meshToSdfGrid(
  label: string,
  state: GeoState,
  voxelSize: number,
  bandWidth: number,
): SdfGridValue | null {
  const source = realizeInstances(state)
  const geometry = toThreeGeometry(source)
  const positions = geometry.getAttribute("position")
  if (!positions || !geometry.index) {
    return null
  }

  geometry.computeBoundingBox()
  const boundsBox = geometry.boundingBox?.clone() ?? new Box3()
  const padding = Math.max(0.01, voxelSize) * Math.max(1, bandWidth)
  boundsBox.expandByScalar(padding)

  const size = boundsBox.getSize(new Vector3())
  const longestAxis = Math.max(size.x, size.y, size.z, voxelSize)
  const resolution = Math.max(12, Math.min(48, Math.ceil(longestAxis / Math.max(voxelSize, 0.01))))
  const bvh = new MeshBVH(geometry)

  return {
    kind: "sdf_grid",
    label,
    bounds: {
      min: vec3FromVector(boundsBox.min),
      max: vec3FromVector(boundsBox.max),
    },
    voxelSize: Math.max(0.01, voxelSize),
    bandWidth: Math.max(1, Math.round(bandWidth)),
    resolution,
    sample(position: Vec3) {
      const nearest = bvh.closestPointToPoint(vectorFrom(position))
      if (!nearest) {
        return longestAxis
      }
      const sign = pointInsideMesh(bvh, position) ? -1 : 1
      return nearest.distance * sign
    },
  }
}

export function booleanSdfGrid(
  label: string,
  grids: SdfGridValue[],
  operation: string,
): SdfGridValue | null {
  if (grids.length === 0) {
    return null
  }

  if (grids.length === 1) {
    return {
      ...grids[0],
      label,
    }
  }

  const min = [
    Math.min(...grids.map((grid) => grid.bounds.min[0])),
    Math.min(...grids.map((grid) => grid.bounds.min[1])),
    Math.min(...grids.map((grid) => grid.bounds.min[2])),
  ] as Vec3
  const max = [
    Math.max(...grids.map((grid) => grid.bounds.max[0])),
    Math.max(...grids.map((grid) => grid.bounds.max[1])),
    Math.max(...grids.map((grid) => grid.bounds.max[2])),
  ] as Vec3

  return {
    kind: "sdf_grid",
    label,
    bounds: { min, max },
    voxelSize: Math.min(...grids.map((grid) => grid.voxelSize)),
    bandWidth: Math.max(...grids.map((grid) => grid.bandWidth)),
    resolution: Math.max(...grids.map((grid) => grid.resolution)),
    sample(position: Vec3) {
      const values = grids.map((grid) => grid.sample(position))
      switch (operation) {
        case "INTERSECT":
        case "INTERSECTION":
          return Math.max(...values)
        case "DIFFERENCE":
        case "SUBTRACT":
          return values
            .slice(1)
            .reduce((accumulator, value) => Math.max(accumulator, -value), values[0] ?? 0)
        default:
          return Math.min(...values)
      }
    },
  }
}

export function filletSdfGrid(label: string, grid: SdfGridValue, iterations: number): SdfGridValue {
  const count = Math.max(0, Math.round(iterations))
  if (count === 0) {
    return {
      ...grid,
      label,
    }
  }

  return {
    ...grid,
    label,
    sample(position: Vec3) {
      let value = grid.sample(position)
      for (let iteration = 0; iteration < count; iteration += 1) {
        const radius = grid.voxelSize * (iteration + 1)
        const neighbors: Vec3[] = [
          [position[0] + radius, position[1], position[2]],
          [position[0] - radius, position[1], position[2]],
          [position[0], position[1] + radius, position[2]],
          [position[0], position[1] - radius, position[2]],
          [position[0], position[1], position[2] + radius],
          [position[0], position[1], position[2] - radius],
        ]
        const smoothed =
          neighbors.reduce((sum, neighbor) => sum + grid.sample(neighbor), grid.sample(position)) /
          (neighbors.length + 1)
        value = (value + smoothed) * 0.5
      }
      return value
    },
  }
}

export function gridToMesh(
  label: string,
  grid: SdfGridValue,
  threshold: number,
  adaptivity: number,
) {
  const resolution = Math.max(
    12,
    Math.min(48, Math.round(grid.resolution * (1 - clamp(adaptivity, 0, 1) * 0.35))),
  )
  const marching = new MarchingCubes(
    resolution,
    new MeshBasicMaterial(),
    false,
    false,
    resolution * resolution * 8,
  )
  marching.isolation = 0
  marching.reset()

  for (let z = 0; z < resolution; z += 1) {
    for (let y = 0; y < resolution; y += 1) {
      for (let x = 0; x < resolution; x += 1) {
        const world = samplePositionInBounds(
          grid.bounds,
          resolution <= 1 ? 0 : x / (resolution - 1),
          resolution <= 1 ? 0 : y / (resolution - 1),
          resolution <= 1 ? 0 : z / (resolution - 1),
        )
        marching.setCell(x, y, z, threshold - grid.sample(world))
      }
    }
  }

  marching.update()
  const positionAttribute = marching.geometry.getAttribute("position")
  const normalAttribute = marching.geometry.getAttribute("normal")
  const vertexCount = marching.geometry.drawRange.count

  if (!positionAttribute || vertexCount <= 0) {
    return createEmptyGeoState(label)
  }

  const geometry = new BufferGeometry()
  geometry.setAttribute(
    "position",
    new Float32BufferAttribute(
      (positionAttribute.array as Float32Array).slice(0, vertexCount * 3),
      3,
    ),
  )
  if (normalAttribute) {
    geometry.setAttribute(
      "normal",
      new Float32BufferAttribute(
        (normalAttribute.array as Float32Array).slice(0, vertexCount * 3),
        3,
      ),
    )
  }
  geometry.setIndex(Array.from({ length: vertexCount }, (_, index) => index))

  const boundsMin = vectorFrom(grid.bounds.min)
  const boundsMax = vectorFrom(grid.bounds.max)
  const boundsSize = boundsMax.clone().sub(boundsMin)
  const boundsCenter = boundsMin.clone().add(boundsMax).multiplyScalar(0.5)
  geometry.applyMatrix4(
    composeTransformMatrix(
      vec3FromVector(boundsCenter),
      [0, 0, 0],
      [boundsSize.x * 0.5, boundsSize.y * 0.5, boundsSize.z * 0.5],
    ),
  )
  geometry.computeVertexNormals()

  return fromThreeGeometry(label, geometry)
}

export function boundingBoxGeometry(label: string, state: GeoState) {
  const bounds = computeBounds(state)
  const geometry = new BoxGeometry(
    bounds.size[0] || 0.001,
    bounds.size[1] || 0.001,
    bounds.size[2] || 0.001,
  )
  geometry.applyMatrix4(composeTransformMatrix(bounds.center, [0, 0, 0], [1, 1, 1]))
  return {
    bounds,
    geometry: fromThreeGeometry(label, geometry),
  }
}

export function computeGeometryProximity(
  source: GeoState,
  target: GeoState,
  targetElement = "FACES",
) {
  const targetGeometry = toThreeGeometry(realizeInstances(target))
  const positionAttribute = source.domains.point.attributes.position
  const sourceCount = source.domains.point.count
  const positions: Vec3[] = []
  const distances: number[] = []
  const valid: boolean[] = []

  if (!positionAttribute || sourceCount === 0) {
    return { positions, distances, valid }
  }

  if (targetElement === "POINTS" || !targetGeometry.index) {
    const targetPositions = targetGeometry.getAttribute("position")
    for (let index = 0; index < sourceCount; index += 1) {
      const sourcePosition = readAttributeValue(positionAttribute, index) as Vec3
      let bestDistance = Infinity
      let bestPoint: Vec3 = [0, 0, 0]
      for (let targetIndex = 0; targetIndex < (targetPositions?.count ?? 0); targetIndex += 1) {
        const point = [
          targetPositions?.getX(targetIndex) ?? 0,
          targetPositions?.getY(targetIndex) ?? 0,
          targetPositions?.getZ(targetIndex) ?? 0,
        ] as Vec3
        const distance = distanceVec3(sourcePosition, point)
        if (distance < bestDistance) {
          bestDistance = distance
          bestPoint = point
        }
      }
      positions.push(bestPoint)
      distances.push(bestDistance === Infinity ? 0 : bestDistance)
      valid.push(bestDistance !== Infinity)
    }
    return { positions, distances, valid }
  }

  const bvh = new MeshBVH(targetGeometry)
  const hit = { point: new Vector3(), distance: 0, faceIndex: 0 }
  for (let index = 0; index < sourceCount; index += 1) {
    const sourcePosition = vectorFrom(readAttributeValue(positionAttribute, index) as Vec3)
    const nearest = bvh.closestPointToPoint(sourcePosition, hit)
    if (!nearest) {
      positions.push([0, 0, 0])
      distances.push(0)
      valid.push(false)
      continue
    }
    positions.push(vec3FromVector(nearest.point))
    distances.push(nearest.distance)
    valid.push(true)
  }
  return { positions, distances, valid }
}

export function raycastGeometry(target: GeoState, origins: Vec3[], directions: Vec3[]) {
  const geometry = toThreeGeometry(realizeInstances(target))
  const bvh = new MeshBVH(geometry)
  const positions: Vec3[] = []
  const distances: number[] = []
  const valid: boolean[] = []

  for (let index = 0; index < origins.length; index += 1) {
    const origin = vectorFrom(origins[index] ?? [0, 0, 0])
    const direction = vectorFrom(normalizeVec3(directions[index] ?? [0, -1, 0]))
    const hit = bvh.raycastFirst(new Ray(origin, direction))
    if (!hit) {
      positions.push([0, 0, 0])
      distances.push(0)
      valid.push(false)
      continue
    }
    positions.push(vec3FromVector(hit.point))
    distances.push(hit.distance)
    valid.push(true)
  }

  return { positions, distances, valid }
}

export function alignRotationToVectors(vectors: Vec3[]) {
  const up = new Vector3(0, 1, 0)
  return vectors.map((vector) => {
    const direction = vectorFrom(normalizeVec3(vector))
    const quaternion = new Quaternion().setFromUnitVectors(up, direction)
    const euler = new Euler().setFromQuaternion(quaternion, "XYZ")
    return [euler.x, euler.y, euler.z] as Vec3
  })
}

export function subdivideMesh(state: GeoState, levels: number) {
  let geometry = toThreeGeometry(realizeInstances(state))
  for (let level = 0; level < Math.max(0, Math.round(levels)); level += 1) {
    const indexed = geometry.index ? geometry : geometry.toNonIndexed()
    const positionAttribute = indexed.getAttribute("position")
    const indexArray = indexed.index
      ? Array.from(indexed.index.array as ArrayLike<number>)
      : Array.from({ length: positionAttribute.count }, (_, index) => index)
    const vertices = Array.from(
      { length: positionAttribute.count },
      (_, index) =>
        new Vector3(
          positionAttribute.getX(index),
          positionAttribute.getY(index),
          positionAttribute.getZ(index),
        ),
    )
    const midpointCache = new Map<string, number>()
    const nextIndices: number[] = []

    const midpointIndex = (left: number, right: number) => {
      const key = left < right ? `${left}:${right}` : `${right}:${left}`
      const cached = midpointCache.get(key)
      if (cached !== undefined) {
        return cached
      }
      const midpoint = vertices[left].clone().add(vertices[right]).multiplyScalar(0.5)
      const index = vertices.length
      vertices.push(midpoint)
      midpointCache.set(key, index)
      return index
    }

    for (let index = 0; index < indexArray.length; index += 3) {
      const a = indexArray[index] ?? 0
      const b = indexArray[index + 1] ?? 0
      const c = indexArray[index + 2] ?? 0
      const ab = midpointIndex(a, b)
      const bc = midpointIndex(b, c)
      const ca = midpointIndex(c, a)
      nextIndices.push(a, ab, ca, b, bc, ab, c, ca, bc, ab, bc, ca)
    }

    const nextPositions = new Float32Array(vertices.length * 3)
    vertices.forEach((vertex, index) =>
      nextPositions.set([vertex.x, vertex.y, vertex.z], index * 3),
    )
    geometry = new BufferGeometry()
    geometry.setAttribute("position", new Float32BufferAttribute(nextPositions, 3))
    geometry.setIndex(nextIndices)
    geometry.computeVertexNormals()
  }

  return fromThreeGeometry(`${state.label} Subdivided`, geometry)
}

export function extrudeMesh(
  state: GeoState,
  selection: boolean[],
  offsets: Vec3[],
  scales: number[],
) {
  const source = realizeInstances(state)
  if (source.kind !== "mesh" || !source.topology) {
    return cloneGeoState(state)
  }

  const geometry = toThreeGeometry(source)
  const positionAttribute = geometry.getAttribute("position")
  if (!positionAttribute || !geometry.index) {
    return cloneGeoState(state)
  }

  const vertices = Array.from(
    { length: positionAttribute.count },
    (_, index) =>
      new Vector3(
        positionAttribute.getX(index),
        positionAttribute.getY(index),
        positionAttribute.getZ(index),
      ),
  )
  const nextIndices = Array.from(geometry.index.array as ArrayLike<number>)
  const topFaceFlags = new Array(nextIndices.length / 3).fill(false)
  const sideFaceFlags = new Array(nextIndices.length / 3).fill(false)

  for (let faceIndex = 0; faceIndex < source.domains.face.count; faceIndex += 1) {
    if (!selection[faceIndex]) {
      continue
    }

    const baseIndex = faceIndex * 3
    const a = nextIndices[baseIndex] ?? 0
    const b = nextIndices[baseIndex + 1] ?? 0
    const c = nextIndices[baseIndex + 2] ?? 0
    const offset = vectorFrom(offsets[faceIndex] ?? [0, 0, 0])
    const normal = new Vector3()
      .subVectors(vertices[b], vertices[a])
      .cross(new Vector3().subVectors(vertices[c], vertices[a]))
      .normalize()
      .multiplyScalar(scales[faceIndex] ?? 0)
    const extrusion = offset.add(normal)

    const a2 = vertices.push(vertices[a].clone().add(extrusion)) - 1
    const b2 = vertices.push(vertices[b].clone().add(extrusion)) - 1
    const c2 = vertices.push(vertices[c].clone().add(extrusion)) - 1

    const faceStart = topFaceFlags.length
    nextIndices.push(a2, b2, c2)
    topFaceFlags.push(true)
    sideFaceFlags.push(false)

    nextIndices.push(a, b, b2, a, b2, a2)
    nextIndices.push(b, c, c2, b, c2, b2)
    nextIndices.push(c, a, a2, c, a2, c2)
    for (let side = 0; side < 6; side += 1) {
      topFaceFlags.push(false)
      sideFaceFlags.push(true)
    }
    void faceStart
  }

  const nextPositions = new Float32Array(vertices.length * 3)
  vertices.forEach((vertex, index) => nextPositions.set([vertex.x, vertex.y, vertex.z], index * 3))
  const nextGeometry = new BufferGeometry()
  nextGeometry.setAttribute("position", new Float32BufferAttribute(nextPositions, 3))
  nextGeometry.setIndex(nextIndices)
  nextGeometry.computeVertexNormals()

  const result = fromThreeGeometry(`${state.label} Extruded`, nextGeometry)
  const topAttribute = ensureAttribute(result, "face", "__extrude_top", "bool")
  const sideAttribute = ensureAttribute(result, "face", "__extrude_side", "bool")
  topFaceFlags.slice(0, result.domains.face.count).forEach((value, index) => {
    writeAttributeValue(topAttribute, index, value)
  })
  sideFaceFlags.slice(0, result.domains.face.count).forEach((value, index) => {
    writeAttributeValue(sideAttribute, index, value)
  })
  return result
}

function toBooleanOperation(operation: string) {
  switch (operation) {
    case "INTERSECT":
    case "INTERSECTION":
      return INTERSECTION
    case "DIFFERENCE":
    case "SUBTRACT":
      return SUBTRACTION
    default:
      return ADDITION
  }
}

export function meshBoolean(label: string, states: GeoState[], operation: string) {
  const meshes = states
    .map((state) => toThreeGeometry(realizeInstances(state)))
    .filter((geometry) => geometry.getAttribute("position") !== undefined)

  if (meshes.length === 0) {
    return createEmptyGeoState(label)
  }

  if (meshes.length === 1) {
    return fromThreeGeometry(label, meshes[0])
  }

  const evaluator = new Evaluator()
  let current = new Brush(meshes[0].clone())
  current.updateMatrixWorld(true)

  for (let index = 1; index < meshes.length; index += 1) {
    const brush = new Brush(meshes[index].clone())
    brush.updateMatrixWorld(true)
    current = evaluator.evaluate(current, brush, toBooleanOperation(operation))
    current.updateMatrixWorld(true)
  }

  return fromThreeGeometry(label, current.geometry.clone())
}

export function transferNamedAttribute(
  source: GeoState,
  target: GeoState,
  attributeName: string,
  fallbackKind: AttributeKind,
) {
  const found = findAttributeDomain(source, attributeName)
  if (!found) {
    return cloneGeoState(target)
  }

  const result = cloneGeoState(target)
  const targetAttribute = ensureAttribute(
    result,
    "point",
    attributeName,
    found.attribute.kind ?? fallbackKind,
  )
  const sourcePositions = source.domains.point.attributes.position
  const targetPositions = target.domains.point.attributes.position

  if (!sourcePositions || !targetPositions) {
    return result
  }

  for (let targetIndex = 0; targetIndex < result.domains.point.count; targetIndex += 1) {
    const targetPoint = readAttributeValue(targetPositions, targetIndex) as Vec3
    let bestSourceIndex = 0
    let bestDistance = Infinity
    for (let sourceIndex = 0; sourceIndex < source.domains.point.count; sourceIndex += 1) {
      const sourcePoint = readAttributeValue(sourcePositions, sourceIndex) as Vec3
      const distance = distanceVec3(sourcePoint, targetPoint)
      if (distance < bestDistance) {
        bestDistance = distance
        bestSourceIndex = sourceIndex
      }
    }
    writeAttributeValue(
      targetAttribute,
      targetIndex,
      readAttributeValue(found.attribute, bestSourceIndex) as boolean | number | Vec3,
    )
  }

  return result
}

export function joinGeometries(label: string, states: GeoState[]) {
  const curves = states.filter((state) => state.kind === "curve")
  if (curves.length === states.length) {
    const splines = curves.flatMap((state) =>
      (state.curves ?? []).map((_, splineIndex) => {
        const { start, end, cyclic } = curveSplineRange(state, splineIndex)
        const points: Vec3[] = []
        for (let pointIndex = start; pointIndex < end; pointIndex += 1) {
          points.push(
            readAttributeValue(state.domains.point.attributes.position, pointIndex) as Vec3,
          )
        }
        return { points, cyclic }
      }),
    )
    return createCurveGeometry(label, splines)
  }

  return mergeStates(label, states)
}

export function attributeKindFromDataType(dataType: string | undefined): AttributeKind {
  switch (dataType) {
    case "FLOAT_VECTOR":
    case "FLOAT_COLOR":
    case "VECTOR":
      return "vec3"
    case "BOOLEAN":
      return "bool"
    case "INT":
    case "INT32":
      return "int"
    default:
      return "float"
  }
}
