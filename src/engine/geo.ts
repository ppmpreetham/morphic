import {
  BoxGeometry,
  BufferAttribute,
  BufferGeometry,
  Euler,
  Float32BufferAttribute,
  Matrix4,
  Quaternion,
  Uint32BufferAttribute,
  Vector3,
} from "three"
import {
  DOMAIN_ORDER,
  type AttributeBuffer,
  type AttributeKind,
  type DomainName,
  type DomainStore,
  type GeoState,
  type GeometryTopology,
  type InstanceReference,
  type NumericArray,
  type Vec2,
  type Vec3,
  type Vec4,
} from "./types"
import { joinAny, realizeAll } from "./mesh"
import { getAdjacency } from "./topology"
import { adaptAttributeElement } from "./domainAdapt"

type AttributeValue = boolean | number | Vec2 | Vec3 | Vec4

function createDomainStore(count = 0): DomainStore {
  return {
    count,
    attributes: {},
  }
}

export function createEmptyGeoState(label = "Empty"): GeoState {
  return {
    label,
    kind: "empty",
    domains: {
      point: createDomainStore(),
      edge: createDomainStore(),
      face: createDomainStore(),
      corner: createDomainStore(),
      instance: createDomainStore(),
    },
    curves: [],
    references: [],
    grids: {},
    metadata: {
      captured: [],
      sourceNodes: [],
    },
  }
}

export function cloneGeoState(state: GeoState): GeoState {
  const clone = createEmptyGeoState(state.label)
  clone.kind = state.kind
  clone.curves = state.curves?.map((spline) => ({ ...spline })) ?? []
  clone.references = state.references.map((reference) => ({
    ...reference,
    geometry: cloneGeoState(reference.geometry),
  }))
  clone.grids = Object.fromEntries(
    Object.entries(state.grids ?? {}).map(([name, grid]) => [name, { ...grid }]),
  )
  if (state.volume) {
    // Volume grids are treated as immutable values; operations copy before writing.
    clone.volume = state.volume.slice()
  }
  clone.metadata = {
    captured: state.metadata.captured.slice(),
    sourceNodes: state.metadata.sourceNodes.slice(),
    materialName: state.metadata.materialName,
    materials: state.metadata.materials?.slice(),
    componentShell: state.metadata.componentShell,
    name: state.metadata.name,
  }

  for (const domain of DOMAIN_ORDER) {
    const sourceDomain = state.domains[domain]
    clone.domains[domain] = {
      count: sourceDomain.count,
      attributes: Object.fromEntries(
        Object.entries(sourceDomain.attributes).map(([name, attribute]) => {
          const copied = createNumericArray(attribute.kind, attribute.data.length)
          copied.set(attribute.data)
          return [
            name,
            {
              ...attribute,
              data: copied,
            },
          ]
        }),
      ),
    }
  }

  if (state.topology) {
    clone.topology = {
      indices: new Uint32Array(state.topology.indices),
      faceOffsets: new Uint32Array(state.topology.faceOffsets),
      cornerPointIndices: new Uint32Array(state.topology.cornerPointIndices),
      cornerEdgeIndices: state.topology.cornerEdgeIndices
        ? new Uint32Array(state.topology.cornerEdgeIndices)
        : undefined,
      edgePointIndices: new Uint32Array(state.topology.edgePointIndices),
    }
  }

  return clone
}

function createNumericArray(kind: AttributeKind, length: number): NumericArray {
  switch (kind) {
    case "int":
      return new Int32Array(length)
    case "bool":
      return new Uint32Array(length)
    default:
      return new Float32Array(length)
  }
}

export function attributeItemSize(kind: AttributeKind) {
  switch (kind) {
    case "float":
    case "int":
    case "bool":
      return 1
    case "vec2":
      return 2
    case "vec3":
      return 3
    case "vec4":
      return 4
    case "mat4":
      return 16
  }
}

export function ensureAttribute(
  state: GeoState,
  domain: DomainName,
  name: string,
  kind: AttributeKind,
) {
  const domainStore = state.domains[domain]
  const existing = domainStore.attributes[name]
  if (existing) {
    return existing
  }

  const itemSize = attributeItemSize(kind)
  const attribute: AttributeBuffer = {
    name,
    kind,
    itemSize,
    data: createNumericArray(kind, domainStore.count * itemSize),
  }
  domainStore.attributes[name] = attribute
  return attribute
}

export function setDomainCount(state: GeoState, domain: DomainName, count: number) {
  const domainStore = state.domains[domain]
  domainStore.count = count

  for (const attribute of Object.values(domainStore.attributes)) {
    attribute.data = createNumericArray(attribute.kind, count * attribute.itemSize)
  }
}

export function writeAttributeValue(
  attribute: AttributeBuffer,
  index: number,
  value: AttributeValue,
) {
  const offset = index * attribute.itemSize
  if (attribute.itemSize === 1) {
    if (attribute.kind === "bool") {
      attribute.data[offset] = Number(Boolean(value))
      return
    }
    attribute.data[offset] = typeof value === "number" ? value : Number(Boolean(value))
    return
  }

  const values = Array.isArray(value) ? value : [Number(value)]
  for (let itemIndex = 0; itemIndex < attribute.itemSize; itemIndex += 1) {
    attribute.data[offset + itemIndex] = values[itemIndex] ?? 0
  }
}

export function readAttributeValue(attribute: AttributeBuffer, index: number): AttributeValue {
  const offset = index * attribute.itemSize

  if (attribute.itemSize === 1) {
    const value = attribute.data[offset]
    return attribute.kind === "bool" ? value > 0.5 : value
  }

  const values = Array.from(attribute.data.slice(offset, offset + attribute.itemSize)) as Vec4

  if (attribute.kind === "vec2") {
    return values.slice(0, 2) as Vec2
  }
  if (attribute.kind === "vec3") {
    return values.slice(0, 3) as Vec3
  }
  return values
}

function toScalarValue(value: AttributeValue) {
  return typeof value === "boolean" ? Number(value) : Number(value)
}

function averageValues(values: AttributeValue[], kind: AttributeKind): AttributeValue {
  if (values.length === 0) {
    if (kind === "bool") {
      return false
    }
    if (kind === "vec2") {
      return [0, 0]
    }
    if (kind === "vec3") {
      return [0, 0, 0]
    }
    if (kind === "vec4" || kind === "mat4") {
      return [0, 0, 0, 0]
    }
    return 0
  }

  if (kind === "float" || kind === "int" || kind === "bool") {
    const total = values.reduce<number>((sum, value) => sum + toScalarValue(value), 0)
    return kind === "bool" ? total / values.length > 0.5 : total / values.length
  }

  const itemSize = kind === "vec2" ? 2 : kind === "vec3" ? 3 : 4
  const totals = new Array<number>(itemSize).fill(0)
  for (const value of values) {
    const vector = value as Vec4
    for (let index = 0; index < itemSize; index += 1) {
      totals[index] += vector[index] ?? 0
    }
  }

  return totals.map((value) => value / values.length) as Vec4
}

export function findAttributeDomain(
  state: GeoState,
  name: string,
): { domain: DomainName; attribute: AttributeBuffer } | null {
  for (const domain of DOMAIN_ORDER) {
    const attribute = state.domains[domain].attributes[name]
    if (attribute) {
      return { domain, attribute }
    }
  }
  return null
}

function faceCornerRange(topology: GeometryTopology, faceIndex: number) {
  const start = topology.faceOffsets[faceIndex] ?? 0
  const end =
    faceIndex + 1 < topology.faceOffsets.length
      ? topology.faceOffsets[faceIndex + 1]
      : topology.cornerPointIndices.length

  return { start, end }
}

// Adjacency lookups use the cached MeshAdjacency (topology.ts); the old linear scans
// made domain interpolation O(n^2) on large meshes.
function pointCorners(state: GeoState, pointIndex: number) {
  return getAdjacency(state).cornersOfPoint[pointIndex] ?? []
}

function cornerFaceIndex(state: GeoState, cornerIndex: number) {
  return getAdjacency(state).cornerFace[cornerIndex] ?? 0
}

function cornerEdgeIndex(state: GeoState, cornerIndex: number) {
  const topology = state.topology!
  if (topology.cornerEdgeIndices && topology.cornerEdgeIndices.length > cornerIndex) {
    return topology.cornerEdgeIndices[cornerIndex]
  }
  const adj = getAdjacency(state)
  const face = adj.cornerFace[cornerIndex] ?? 0
  const start = adj.faceOffsets[face] ?? 0
  return adj.edgesOfFace[face]?.[cornerIndex - start] ?? 0
}

function edgePointRange(topology: GeometryTopology, edgeIndex: number) {
  return [
    topology.edgePointIndices[edgeIndex * 2] ?? 0,
    topology.edgePointIndices[edgeIndex * 2 + 1] ?? 0,
  ] as const
}

export function sampleAttribute(
  state: GeoState,
  sourceDomain: DomainName,
  attributeName: string,
  targetDomain: DomainName,
  targetIndex: number,
): AttributeValue | null {
  const attribute = state.domains[sourceDomain].attributes[attributeName]
  if (!attribute) {
    return null
  }

  if (sourceDomain === targetDomain) {
    return readAttributeValue(attribute, targetIndex)
  }

  const topology = state.topology
  if (!topology) {
    return null
  }

  // Native meshes: Blender's adapt_mesh_domain rules (bool/int/float mixers), see domainAdapt.ts.
  if (state.kind === "mesh") {
    const adapted = adaptAttributeElement(state, attribute, sourceDomain, targetDomain, targetIndex)
    if (adapted !== null) {
      return adapted as AttributeValue
    }
  }

  if (sourceDomain === "point" && targetDomain === "corner") {
    return readAttributeValue(attribute, topology.cornerPointIndices[targetIndex] ?? 0)
  }

  if (sourceDomain === "corner" && targetDomain === "point") {
    const corners = pointCorners(state, targetIndex)
    return averageValues(
      corners.map((cornerIndex) => readAttributeValue(attribute, cornerIndex)),
      attribute.kind,
    )
  }

  if (sourceDomain === "point" && targetDomain === "face") {
    const { start, end } = faceCornerRange(topology, targetIndex)
    const values: AttributeValue[] = []
    for (let cornerIndex = start; cornerIndex < end; cornerIndex += 1) {
      const pointIndex = topology.cornerPointIndices[cornerIndex] ?? 0
      values.push(readAttributeValue(attribute, pointIndex))
    }
    return averageValues(values, attribute.kind)
  }

  if (sourceDomain === "face" && targetDomain === "point") {
    const corners = pointCorners(state, targetIndex)
    const values = corners.map((cornerIndex) =>
      readAttributeValue(attribute, cornerFaceIndex(state, cornerIndex)),
    )
    return averageValues(values, attribute.kind)
  }

  if (sourceDomain === "face" && targetDomain === "corner") {
    return readAttributeValue(attribute, cornerFaceIndex(state, targetIndex))
  }

  if (sourceDomain === "corner" && targetDomain === "face") {
    const { start, end } = faceCornerRange(topology, targetIndex)
    const values: AttributeValue[] = []
    for (let cornerIndex = start; cornerIndex < end; cornerIndex += 1) {
      values.push(readAttributeValue(attribute, cornerIndex))
    }
    return averageValues(values, attribute.kind)
  }

  if (sourceDomain === "point" && targetDomain === "edge") {
    const [a, b] = edgePointRange(topology, targetIndex)
    return averageValues(
      [readAttributeValue(attribute, a), readAttributeValue(attribute, b)],
      attribute.kind,
    )
  }

  if (sourceDomain === "edge" && targetDomain === "point") {
    const edges = getAdjacency(state).edgesOfPoint[targetIndex] ?? []
    return averageValues(edges.map((edge) => readAttributeValue(attribute, edge)), attribute.kind)
  }

  if (sourceDomain === "face" && targetDomain === "edge") {
    const faces = getAdjacency(state).facesOfEdge[targetIndex] ?? []
    return averageValues(faces.map((face) => readAttributeValue(attribute, face)), attribute.kind)
  }

  if (sourceDomain === "edge" && targetDomain === "face") {
    const { start, end } = faceCornerRange(topology, targetIndex)
    const values: AttributeValue[] = []
    for (let corner = start; corner < end; corner += 1) {
      values.push(readAttributeValue(attribute, cornerEdgeIndex(state, corner)))
    }
    return averageValues(values, attribute.kind)
  }

  if (sourceDomain === "edge" && targetDomain === "corner") {
    // Blender mixes the corner's own edge and the previous corner's edge.
    const face = cornerFaceIndex(state, targetIndex)
    const { start, end } = faceCornerRange(topology, face)
    const previous = targetIndex === start ? end - 1 : targetIndex - 1
    return averageValues(
      [readAttributeValue(attribute, cornerEdgeIndex(state, targetIndex)), readAttributeValue(attribute, cornerEdgeIndex(state, previous))],
      attribute.kind,
    )
  }

  if (sourceDomain === "corner" && targetDomain === "edge") {
    const [a, b] = edgePointRange(topology, targetIndex)
    const values: AttributeValue[] = []
    for (const face of getAdjacency(state).facesOfEdge[targetIndex] ?? []) {
      const { start, end } = faceCornerRange(topology, face)
      for (let corner = start; corner < end; corner += 1) {
        const vert = topology.cornerPointIndices[corner]
        if (vert === a || vert === b) values.push(readAttributeValue(attribute, corner))
      }
    }
    return averageValues(values, attribute.kind)
  }

  return null
}

export function readNamedAttribute(
  state: GeoState | null,
  targetDomain: DomainName,
  attributeName: string,
  targetIndex: number,
) {
  if (!state) {
    return null
  }

  const found = findAttributeDomain(state, attributeName)
  if (!found) {
    return null
  }

  return sampleAttribute(state, found.domain, attributeName, targetDomain, targetIndex)
}

function buildTriangleTopology(indices: Uint32Array, pointCount: number): GeometryTopology {
  const faceCount = Math.floor(indices.length / 3)
  const faceOffsets = new Uint32Array(faceCount)

  for (let faceIndex = 0; faceIndex < faceCount; faceIndex += 1) {
    faceOffsets[faceIndex] = faceIndex * 3
  }

  const edges = new Map<string, [number, number]>()
  for (let index = 0; index < indices.length; index += 3) {
    const triangle = [indices[index], indices[index + 1], indices[index + 2]]
    for (let edgeIndex = 0; edgeIndex < 3; edgeIndex += 1) {
      const a = triangle[edgeIndex] ?? 0
      const b = triangle[(edgeIndex + 1) % 3] ?? 0
      const key = a < b ? `${a}:${b}` : `${b}:${a}`
      if (!edges.has(key) && a < pointCount && b < pointCount) {
        edges.set(key, a < b ? [a, b] : [b, a])
      }
    }
  }

  const edgePointIndices = new Uint32Array(edges.size * 2)
  Array.from(edges.values()).forEach(([a, b], edgeIndex) => {
    edgePointIndices[edgeIndex * 2] = a
    edgePointIndices[edgeIndex * 2 + 1] = b
  })

  return {
    indices,
    faceOffsets,
    cornerPointIndices: new Uint32Array(indices),
    edgePointIndices,
  }
}

export function fromThreeGeometry(label: string, geometry: BufferGeometry): GeoState {
  const state = createEmptyGeoState(label)
  const working = geometry.clone()
  const rawPositions = working.getAttribute("position")

  if (!rawPositions) {
    return state
  }

  // Blender meshes share points between faces; three.js primitives emit one
  // vertex per corner. Weld identical positions so domain counts match Blender.
  const weldMap: number[] = []
  const weldedIndexToOriginal: number[] = []
  const seen = new Map<string, number>()
  const positionKey = (index: number) =>
    `${rawPositions.getX(index).toFixed(5)},${rawPositions.getY(index).toFixed(5)},${rawPositions.getZ(index).toFixed(5)}`

  const originalCount = rawPositions.count
  for (let index = 0; index < originalCount; index += 1) {
    const key = positionKey(index)
    const existing = seen.get(key)
    if (existing === undefined) {
      seen.set(key, weldedIndexToOriginal.length)
      weldMap.push(weldedIndexToOriginal.length)
      weldedIndexToOriginal.push(index)
    } else {
      weldMap.push(existing)
    }
  }

  const indexArray = (
    working.index
      ? Array.from(working.index.array as ArrayLike<number>)
      : Array.from({ length: originalCount }, (_, index) => index)
  ).map((originalIndex) => weldMap[originalIndex])

  state.kind = working.index ? "mesh" : "points"
  state.topology = buildTriangleTopology(
    Uint32Array.from(indexArray),
    weldedIndexToOriginal.length,
  )

  state.domains.point.count = weldedIndexToOriginal.length
  state.domains.face.count = Math.floor(indexArray.length / 3)
  state.domains.corner.count = indexArray.length
  state.domains.edge.count = state.topology.edgePointIndices.length / 2

  const positionAttribute = ensureAttribute(state, "point", "position", "vec3")
  weldedIndexToOriginal.forEach((originalIndex, weldedIndex) => {
    positionAttribute.data[weldedIndex * 3] = Number(rawPositions.getX(originalIndex))
    positionAttribute.data[weldedIndex * 3 + 1] = Number(rawPositions.getY(originalIndex))
    positionAttribute.data[weldedIndex * 3 + 2] = Number(rawPositions.getZ(originalIndex))
  })

  const normal = working.getAttribute("normal")
  if (normal) {
    // Keep the first-seen corner normal per welded point (approximation of area blend).
    const normalAttribute = ensureAttribute(state, "point", "normal", "vec3")
    weldedIndexToOriginal.forEach((originalIndex, weldedIndex) => {
      normalAttribute.data[weldedIndex * 3] = Number(normal.getX(originalIndex))
      normalAttribute.data[weldedIndex * 3 + 1] = Number(normal.getY(originalIndex))
      normalAttribute.data[weldedIndex * 3 + 2] = Number(normal.getZ(originalIndex))
    })
  }

  const radiusAttribute = ensureAttribute(state, "point", "radius", "float")
  radiusAttribute.data.fill(0.1)

  const cornerPointAttribute = ensureAttribute(state, "corner", "point_index", "int")
  cornerPointAttribute.data.set(Uint32Array.from(indexArray))

  const cornerFaceAttribute = ensureAttribute(state, "corner", "face_index", "int")
  for (let faceIndex = 0; faceIndex < state.domains.face.count; faceIndex += 1) {
    const baseIndex = faceIndex * 3
    cornerFaceAttribute.data[baseIndex] = faceIndex
    cornerFaceAttribute.data[baseIndex + 1] = faceIndex
    cornerFaceAttribute.data[baseIndex + 2] = faceIndex
  }

  state.metadata.sourceNodes.push(label)

  return state
}

export function createPointsGeometry(
  label: string,
  pointCount: number,
  positions: Float32Array,
  radii: Float32Array,
): GeoState {
  const state = createEmptyGeoState(label)
  state.kind = "points"
  state.domains.point.count = pointCount
  ensureAttribute(state, "point", "position", "vec3").data.set(positions)
  ensureAttribute(state, "point", "radius", "float").data.set(radii)
  state.metadata.sourceNodes.push(label)
  return state
}

export function createInstanceGeometry(
  label: string,
  transforms: Float32Array,
  referenceIndices: Uint32Array,
  references: InstanceReference[],
): GeoState {
  const state = createEmptyGeoState(label)
  state.kind = "instances"
  state.references = references
  state.domains.instance.count = referenceIndices.length
  ensureAttribute(state, "instance", "transform", "mat4").data.set(transforms)
  ensureAttribute(state, "instance", "reference_index", "int").data.set(referenceIndices)
  state.metadata.sourceNodes.push(label)
  return state
}

export function createMeshGeometry(
  label: string,
  positions: Float32Array,
  faceIndices = new Uint32Array(0),
  edgePointIndices?: Uint32Array,
) {
  const state = createEmptyGeoState(label)
  state.kind = "mesh"
  state.domains.point.count = Math.floor(positions.length / 3)
  state.domains.face.count = Math.floor(faceIndices.length / 3)
  state.domains.corner.count = faceIndices.length

  ensureAttribute(state, "point", "position", "vec3").data.set(positions)
  ensureAttribute(state, "point", "radius", "float").data.fill(0.1)

  if (faceIndices.length > 0) {
    state.topology = buildTriangleTopology(faceIndices, state.domains.point.count)
    if (edgePointIndices) {
      state.topology.edgePointIndices = new Uint32Array(edgePointIndices)
    }
  } else {
    const safeEdges = edgePointIndices ?? new Uint32Array(0)
    state.topology = {
      indices: new Uint32Array(0),
      faceOffsets: new Uint32Array(0),
      cornerPointIndices: new Uint32Array(0),
      edgePointIndices: new Uint32Array(safeEdges),
    }
  }

  state.domains.edge.count = state.topology.edgePointIndices.length / 2

  if (faceIndices.length > 0) {
    const cornerPointAttribute = ensureAttribute(state, "corner", "point_index", "int")
    cornerPointAttribute.data.set(faceIndices)

    const cornerFaceAttribute = ensureAttribute(state, "corner", "face_index", "int")
    for (let faceIndex = 0; faceIndex < state.domains.face.count; faceIndex += 1) {
      const baseIndex = faceIndex * 3
      cornerFaceAttribute.data[baseIndex] = faceIndex
      cornerFaceAttribute.data[baseIndex + 1] = faceIndex
      cornerFaceAttribute.data[baseIndex + 2] = faceIndex
    }
  }

  state.metadata.sourceNodes.push(label)
  return state
}

export function createCurveGeometry(
  label: string,
  splines: Array<{ points: Vec3[]; cyclic?: boolean }>,
) {
  const state = createEmptyGeoState(label)
  state.kind = "curve"
  state.curves = []

  const positions = splines.flatMap((spline) => spline.points)
  state.domains.point.count = positions.length

  const positionAttribute = ensureAttribute(state, "point", "position", "vec3")
  positions.forEach((point, index) => {
    writeAttributeValue(positionAttribute, index, point)
  })

  const radiusAttribute = ensureAttribute(state, "point", "radius", "float")
  radiusAttribute.data.fill(0.05)

  let pointOffset = 0
  for (const spline of splines) {
    const count = spline.points.length
    if (count === 0) {
      continue
    }
    state.curves.push({
      start: pointOffset,
      count,
      cyclic: Boolean(spline.cyclic),
    })
    pointOffset += count
  }

  state.metadata.sourceNodes.push(label)
  return state
}

export function curveSplineRange(state: GeoState, splineIndex: number) {
  const spline = state.curves?.[splineIndex]
  if (!spline) {
    return { start: 0, end: 0, count: 0, cyclic: false }
  }
  return {
    start: spline.start,
    end: spline.start + spline.count,
    count: spline.count,
    cyclic: spline.cyclic,
  }
}

export function curvePointSplineIndex(state: GeoState, pointIndex: number) {
  if (!state.curves?.length) {
    return { splineIndex: 0, localIndex: pointIndex, count: state.domains.point.count }
  }

  for (let splineIndex = 0; splineIndex < state.curves.length; splineIndex += 1) {
    const spline = state.curves[splineIndex]
    if (pointIndex >= spline.start && pointIndex < spline.start + spline.count) {
      return {
        splineIndex,
        localIndex: pointIndex - spline.start,
        count: spline.count,
      }
    }
  }

  return { splineIndex: 0, localIndex: pointIndex, count: state.domains.point.count }
}

export function curvePointParameter(state: GeoState, pointIndex: number) {
  const info = curvePointSplineIndex(state, pointIndex)
  if (info.count <= 1) {
    return 0
  }
  return info.localIndex / (info.count - 1)
}

export function curvePointTangent(state: GeoState, pointIndex: number): Vec3 {
  const positions = state.domains.point.attributes.position
  if (!positions) {
    return [0, 0, 1]
  }

  const info = curvePointSplineIndex(state, pointIndex)
  const spline = state.curves?.[info.splineIndex]
  const start = spline?.start ?? 0
  const localIndex = info.localIndex
  const count = info.count

  const prevIndex =
    count <= 1
      ? pointIndex
      : localIndex === 0
        ? spline?.cyclic
          ? start + count - 1
          : pointIndex
        : pointIndex - 1
  const nextIndex =
    count <= 1
      ? pointIndex
      : localIndex === count - 1
        ? spline?.cyclic
          ? start
          : pointIndex
        : pointIndex + 1

  const previous = readAttributeValue(positions, prevIndex) as Vec3
  const next = readAttributeValue(positions, nextIndex) as Vec3
  const tangent = new Vector3(
    next[0] - previous[0],
    next[1] - previous[1],
    next[2] - previous[2],
  ).normalize()

  return [tangent.x || 0, tangent.y || 0, tangent.z || 1]
}

export function curvePointHandle(
  state: GeoState,
  pointIndex: number,
  side: "left" | "right",
  relative = false,
): Vec3 {
  const positions = state.domains.point.attributes.position
  if (!positions) {
    return [0, 0, 0]
  }

  const position = readAttributeValue(positions, pointIndex) as Vec3
  const attributeName = side === "left" ? "handle_left" : "handle_right"
  const storedHandle = readNamedAttribute(state, "point", attributeName, pointIndex)
  if (Array.isArray(storedHandle)) {
    const handle = storedHandle.slice(0, 3) as Vec3
    return relative
      ? [handle[0] - position[0], handle[1] - position[1], handle[2] - position[2]]
      : handle
  }

  const tangent = curvePointTangent(state, pointIndex)
  const info = curvePointSplineIndex(state, pointIndex)
  const spline = state.curves?.[info.splineIndex]
  const prevIndex =
    info.count <= 1
      ? pointIndex
      : info.localIndex === 0
        ? spline?.cyclic
          ? spline.start + info.count - 1
          : pointIndex
        : pointIndex - 1
  const nextIndex =
    info.count <= 1
      ? pointIndex
      : info.localIndex === info.count - 1
        ? spline?.cyclic
          ? spline.start
          : pointIndex
        : pointIndex + 1
  const prev = readAttributeValue(positions, prevIndex) as Vec3
  const next = readAttributeValue(positions, nextIndex) as Vec3
  const prevDistance = new Vector3(
    position[0] - prev[0],
    position[1] - prev[1],
    position[2] - prev[2],
  ).length()
  const nextDistance = new Vector3(
    next[0] - position[0],
    next[1] - position[1],
    next[2] - position[2],
  ).length()
  const handleLength = Math.max(prevDistance, nextDistance, 0.0001) / 3
  const direction = side === "left" ? -1 : 1
  const handle: Vec3 = [
    position[0] + tangent[0] * handleLength * direction,
    position[1] + tangent[1] * handleLength * direction,
    position[2] + tangent[2] * handleLength * direction,
  ]
  return relative
    ? [handle[0] - position[0], handle[1] - position[1], handle[2] - position[2]]
    : handle
}

export function curvePointResolution(state: GeoState, pointIndex: number) {
  const sampled = readNamedAttribute(state, "point", "resolution", pointIndex)
  if (typeof sampled === "number") {
    return Math.max(1, Math.round(sampled))
  }
  return 12
}

export function curvePointCyclic(state: GeoState, pointIndex: number) {
  const info = curvePointSplineIndex(state, pointIndex)
  const spline = state.curves?.[info.splineIndex]
  if (!spline) {
    return false
  }
  const sampled = readNamedAttribute(state, "point", "cyclic", pointIndex)
  if (typeof sampled === "boolean") {
    return sampled
  }
  if (typeof sampled === "number") {
    return sampled > 0.5
  }
  return spline.cyclic
}

export function meshCornerOffsetInFace(state: GeoState, cornerIndex: number, offset: number) {
  if (!state.topology) {
    return 0
  }

  for (let faceIndex = 0; faceIndex < state.topology.faceOffsets.length; faceIndex += 1) {
    const start = state.topology.faceOffsets[faceIndex] ?? 0
    const end =
      faceIndex + 1 < state.topology.faceOffsets.length
        ? state.topology.faceOffsets[faceIndex + 1]
        : state.topology.cornerPointIndices.length
    if (cornerIndex < start || cornerIndex >= end) {
      continue
    }

    const faceSize = Math.max(1, end - start)
    const localCorner = cornerIndex - start
    const wrapped = (((localCorner + Math.trunc(offset)) % faceSize) + faceSize) % faceSize
    return start + wrapped
  }

  return 0
}

export function meshFacePointIndices(state: GeoState, faceIndex: number) {
  if (!state.topology) {
    return []
  }
  const start = state.topology.faceOffsets[faceIndex] ?? faceIndex * 3
  const end =
    faceIndex + 1 < state.topology.faceOffsets.length
      ? state.topology.faceOffsets[faceIndex + 1]
      : state.topology.cornerPointIndices.length
  return Array.from(state.topology.cornerPointIndices.slice(start, end))
}

export function meshFaceNormal(state: GeoState, faceIndex: number): Vec3 {
  const positions = state.domains.point.attributes.position
  if (!positions) {
    return [0, 1, 0]
  }

  const points = meshFacePointIndices(state, faceIndex)
  if (points.length < 3) {
    return [0, 1, 0]
  }

  const a = readAttributeValue(positions, points[0]) as Vec3
  const b = readAttributeValue(positions, points[1]) as Vec3
  const c = readAttributeValue(positions, points[2]) as Vec3
  const normal = new Vector3(b[0] - a[0], b[1] - a[1], b[2] - a[2])
    .cross(new Vector3(c[0] - a[0], c[1] - a[1], c[2] - a[2]))
    .normalize()

  return [normal.x || 0, normal.y || 1, normal.z || 0]
}

export function meshFaceIsPlanar(state: GeoState, faceIndex: number, threshold: number) {
  const positions = state.domains.point.attributes.position
  if (!positions) {
    return false
  }

  const points = meshFacePointIndices(state, faceIndex)
  if (points.length <= 3) {
    return true
  }

  // Blender's face normal (mesh.face_normals()): diagonals for quads, Newell for n-gons.
  const corners = points.map((pointIndex) => readAttributeValue(positions, pointIndex) as Vec3)
  let nx = 0
  let ny = 0
  let nz = 0
  if (corners.length === 4) {
    const [a, b, c, d] = corners
    const d1 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]]
    const d2 = [d[0] - b[0], d[1] - b[1], d[2] - b[2]]
    nx = d1[1] * d2[2] - d1[2] * d2[1]
    ny = d1[2] * d2[0] - d1[0] * d2[2]
    nz = d1[0] * d2[1] - d1[1] * d2[0]
  } else {
    let prev = corners[corners.length - 1]
    for (const cur of corners) {
      nx += (prev[1] - cur[1]) * (prev[2] + cur[2])
      ny += (prev[2] - cur[2]) * (prev[0] + cur[0])
      nz += (prev[0] - cur[0]) * (prev[1] + cur[1])
      prev = cur
    }
  }
  const length = Math.hypot(nx, ny, nz)
  const normal: Vec3 = length > 0 ? [nx / length, ny / length, nz / length] : [0, 0, 0]
  let min = Infinity
  let max = -Infinity

  for (const position of corners) {
    const dot = Math.fround(normal[0] * position[0] + normal[1] * position[1] + normal[2] * position[2])
    min = Math.min(min, dot)
    max = Math.max(max, dot)
  }

  return Math.fround(max - min) < Math.fround(threshold) / 2
}

export function meshFaceIsSmooth(state: GeoState, faceIndex: number) {
  const sharpFace = state.domains.face.attributes.sharp_face
  if (sharpFace) {
    return !readAttributeValue(sharpFace, faceIndex)
  }

  const normals = state.domains.point.attributes.normal
  if (!normals) {
    return true
  }

  const faceNormal = meshFaceNormal(state, faceIndex)
  const points = meshFacePointIndices(state, faceIndex)
  if (points.length === 0) {
    return true
  }

  return !points.every((pointIndex) => {
    const normal = readAttributeValue(normals, pointIndex) as Vec3
    return (
      Math.abs(normal[0] - faceNormal[0]) < 1e-4 &&
      Math.abs(normal[1] - faceNormal[1]) < 1e-4 &&
      Math.abs(normal[2] - faceNormal[2]) < 1e-4
    )
  })
}

export function meshEdgeAdjacentFaces(state: GeoState, edgeIndex: number) {
  if (!state.topology) {
    return []
  }

  const edgeA = state.topology.edgePointIndices[edgeIndex * 2] ?? 0
  const edgeB = state.topology.edgePointIndices[edgeIndex * 2 + 1] ?? 0
  const faces: number[] = []

  for (let faceIndex = 0; faceIndex < state.domains.face.count; faceIndex += 1) {
    const points = meshFacePointIndices(state, faceIndex)
    if (points.includes(edgeA) && points.includes(edgeB)) {
      faces.push(faceIndex)
    }
  }

  return faces
}

export function meshEdgeIsBoundary(state: GeoState, edgeIndex: number) {
  return meshEdgeAdjacentFaces(state, edgeIndex).length <= 1
}

export function meshEdgeIsSmooth(state: GeoState, edgeIndex: number) {
  const sharpEdge = state.domains.edge.attributes.sharp_edge
  if (sharpEdge) {
    return !readAttributeValue(sharpEdge, edgeIndex)
  }

  const adjacentFaces = meshEdgeAdjacentFaces(state, edgeIndex)
  if (adjacentFaces.length <= 1) {
    return true
  }

  return adjacentFaces.every((faceIndex) => meshFaceIsSmooth(state, faceIndex))
}

function toCustomBufferAttribute(attribute: AttributeBuffer): BufferAttribute | null {
  if (attribute.kind === "mat4") {
    return null
  }

  if (attribute.kind === "int" || attribute.kind === "bool") {
    const normalized = Float32Array.from(attribute.data, (value) => Number(value))
    return new Float32BufferAttribute(normalized, attribute.itemSize)
  }

  return new Float32BufferAttribute(attribute.data as Float32Array, attribute.itemSize)
}

export function toThreeGeometry(state: GeoState): BufferGeometry {
  if (state.kind === "empty") {
    return new BufferGeometry()
  }

  if (state.kind === "instances") {
    return toThreeGeometry(realizeInstances(state))
  }

  const geometry = new BufferGeometry()
  const positions = state.domains.point.attributes.position

  if (positions) {
    geometry.setAttribute("position", new Float32BufferAttribute(positions.data as Float32Array, 3))
  }

  const normals = state.domains.point.attributes.normal
  if (normals) {
    geometry.setAttribute("normal", new Float32BufferAttribute(normals.data as Float32Array, 3))
  }

  if (state.kind === "curve") {
    const indices: number[] = []
    for (const spline of state.curves ?? []) {
      for (let index = 0; index < Math.max(0, spline.count - 1); index += 1) {
        indices.push(spline.start + index, spline.start + index + 1)
      }
      if (spline.cyclic && spline.count > 2) {
        indices.push(spline.start + spline.count - 1, spline.start)
      }
    }
    if (indices.length > 0) {
      geometry.setIndex(indices)
    }
  } else if (state.topology?.indices.length) {
    geometry.setIndex(new Uint32BufferAttribute(state.topology.indices, 1))
  }

  for (const [name, attribute] of Object.entries(state.domains.point.attributes)) {
    if (name === "position" || name === "normal") {
      continue
    }
    const customAttribute = toCustomBufferAttribute(attribute)
    if (customAttribute) {
      geometry.setAttribute(name, customAttribute)
    }
  }

  if (!normals && state.kind === "mesh") {
    geometry.computeVertexNormals()
  }

  geometry.computeBoundingBox()
  geometry.computeBoundingSphere()

  return geometry
}

export function composeTransformMatrix(translation: Vec3, rotationEuler: Vec3, scale: Vec3) {
  const matrix = new Matrix4()
  matrix.compose(
    new Vector3(...translation),
    new Quaternion().setFromEuler(new Euler(...rotationEuler, "ZYX") /* Blender EulerXYZ = Rz*Ry*Rx */),
    new Vector3(...scale),
  )
  return matrix
}

export function realizeInstances(state: GeoState): GeoState {
  if (state.kind !== "instances") {
    return cloneGeoState(state)
  }
  return realizeAll(state)
}

export function mergeStates(label: string, states: GeoState[]) {
  return joinAny(label, states)
}

export function createCubeGeometry(label: string, size: Vec3) {
  return fromThreeGeometry(label, new BoxGeometry(size[0], size[1], size[2], 1, 1, 1))
}

export function createInstanceShell(label: string, parts: GeoState[]): GeoState {
  const result = createEmptyGeoState(label)
  result.kind = "instances"
  result.references = parts.map((part, index) => ({ key: `${label}:${index}`, geometry: part }))
  const count = parts.length
  result.domains.instance.count = count
  const transforms = new Float32Array(count * 16)
  const identity = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
  for (let index = 0; index < count; index += 1) {
    transforms.set(identity, index * 16)
  }
  ensureAttribute(result, "instance", "transform", "mat4").data.set(transforms)
  const referenceIndices = new Uint32Array(count)
  referenceIndices.forEach((_, index) => {
    referenceIndices[index] = index
  })
  ensureAttribute(result, "instance", "reference_index", "int").data.set(referenceIndices)
  return result
}
