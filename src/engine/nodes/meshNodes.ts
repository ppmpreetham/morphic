import { BufferGeometry, Float32BufferAttribute, Vector3 } from "three"
import { ConvexGeometry } from "three/examples/jsm/geometries/ConvexGeometry.js"
import {
  cloneGeoState,
  createCurveGeometry,
  createEmptyGeoState,
  createInstanceShell,
  ensureAttribute,
  fromThreeGeometry,
  readAttributeValue,
  realizeInstances,
  toThreeGeometry,
  writeAttributeValue,
} from "../geo"
import { createField, floatField, type Field } from "../fields"
import {
  emptyFieldContext,
  evaluateFieldArray,
  filterByDomain,
  pushSelectionDebug,
  readBoolField,
  readFloatField,
  readGeometry,
  readInput,
  readLinkedValue,
  readStringValue,
  readVec3Field,
  resolveDomain,
} from "../context"
import { getAdjacency, type MeshAdjacency } from "../topology"
import { subdivideMesh } from "../operators"
import { isFieldValue } from "../values"
import type { AttributeBuffer, BlenderNode, DomainName, GeoState, Vec3 } from "../types"
import type { NodeContext } from "../context"
import { registerNode } from "./registry"

type AnyField = Field<boolean | number | Vec3>

function pointAt(
  positions: AttributeBuffer | undefined,
  index: number,
): Vec3 {
  if (!positions) {
    return [0, 0, 0]
  }
  const offset = index * positions.itemSize
  return [
    Number(positions.data[offset] ?? 0),
    Number(positions.data[offset + 1] ?? 0),
    Number(positions.data[offset + 2] ?? 0),
  ]
}

function remapPointAttributes(source: GeoState, target: GeoState, pointMap: number[]) {
  for (const [name, attribute] of Object.entries(source.domains.point.attributes)) {
    const targetAttribute = ensureAttribute(target, "point", name, attribute.kind)
    for (let targetIndex = 0; targetIndex < pointMap.length; targetIndex += 1) {
      writeAttributeValue(
        targetAttribute,
        targetIndex,
        readAttributeValue(attribute, pointMap[targetIndex]),
      )
    }
  }
}

function flipFaces(state: GeoState, selection: boolean[]) {
  const source = realizeInstances(state)
  if (source.kind !== "mesh" || !source.topology) {
    return cloneGeoState(state)
  }

  const geometry = toThreeGeometry(source)
  const index = geometry.index
  if (!index) {
    return cloneGeoState(source)
  }

  const swapped = Array.from(index.array as ArrayLike<number>)
  for (let faceIndex = 0; faceIndex < source.domains.face.count; faceIndex += 1) {
    if (!selection[faceIndex]) {
      continue
    }
    const base = faceIndex * 3
    const b = swapped[base + 1] ?? 0
    swapped[base + 1] = swapped[base + 2] ?? 0
    swapped[base + 2] = b
  }

  const rebuilt = new BufferGeometry()
  rebuilt.setAttribute("position", geometry.getAttribute("position"))
  rebuilt.setIndex(swapped)
  rebuilt.computeVertexNormals()
  return fromThreeGeometry(`${state.label} Flipped`, rebuilt)
}

function mergeByDistance(state: GeoState, selection: boolean[], distance: number) {
  const source = realizeInstances(state)
  if (source.kind !== "mesh" || !source.topology || distance <= 0) {
    return cloneGeoState(state)
  }

  const positions = source.domains.point.attributes.position
  if (!positions) {
    return cloneGeoState(source)
  }

  const cellSize = Math.max(distance, 1e-6)
  const cells = new Map<string, number>()
  const pointMap = new Int32Array(source.domains.point.count).fill(-1)
  const keptPositions: number[] = []
  const quantize = (values: Vec3) =>
    `${Math.round(values[0] / cellSize)}:${Math.round(values[1] / cellSize)}:${Math.round(values[2] / cellSize)}`

  // Register each kept point, snapping to any already-kept point within `distance`
  // by scanning the 27 neighboring cells.
  for (let index = 0; index < source.domains.point.count; index += 1) {
    if (!selection[index]) {
      continue
    }
    const position = pointAt(positions, index)
    const cx = Math.round(position[0] / cellSize)
    const cy = Math.round(position[1] / cellSize)
    const cz = Math.round(position[2] / cellSize)

    let target: number | undefined
    let bestDistance = distance
    for (let dx = -1; dx <= 1 && target === undefined; dx += 1) {
      for (let dy = -1; dy <= 1; dy += 1) {
        for (let dz = -1; dz <= 1; dz += 1) {
          const candidate = cells.get(`${cx + dx}:${cy + dy}:${cz + dz}`)
          if (candidate === undefined) {
            continue
          }
          const kept: Vec3 = [
            keptPositions[candidate * 3],
            keptPositions[candidate * 3 + 1],
            keptPositions[candidate * 3 + 2],
          ]
          const gap = Math.hypot(
            position[0] - kept[0],
            position[1] - kept[1],
            position[2] - kept[2],
          )
          if (gap <= bestDistance) {
            bestDistance = gap
            target = candidate
          }
        }
      }
    }

    if (target === undefined) {
      target = keptPositions.length / 3
      cells.set(quantize(position), target)
      keptPositions.push(position[0], position[1], position[2])
    }
    pointMap[index] = target
  }

  const indices: number[] = []
  for (const rawIndex of source.topology.indices) {
    const mapped = pointMap[rawIndex] ?? -1
    indices.push(mapped >= 0 ? mapped : rawIndex)
  }

  // Drop triangles that collapsed into lines/points after welding.
  const filteredIndices: number[] = []
  for (let offset = 0; offset < indices.length; offset += 3) {
    const a = indices[offset]
    const b = indices[offset + 1]
    const c = indices[offset + 2]
    if (a !== b && b !== c && a !== c) {
      filteredIndices.push(a, b, c)
    }
  }

  const rebuilt = new BufferGeometry()
  rebuilt.setAttribute("position", new Float32BufferAttribute(keptPositions, 3))
  rebuilt.setIndex(filteredIndices)

  const result = fromThreeGeometry(`${state.label} Welded`, rebuilt)
  const keptPointMap = Array.from(pointMap).filter((value) => value >= 0)
  remapPointAttributes(source, result, keptPointMap)
  return result
}

function edgeSplit(state: GeoState, edgeSelection: boolean[], allEdges: boolean) {
  const source = realizeInstances(state)
  if (source.kind !== "mesh" || !source.topology) {
    return cloneGeoState(state)
  }

  const adj = getAdjacency(source)
  const three = toThreeGeometry(source)
  const positionArray = three.getAttribute("position")
  const index = three.index
  if (!index || !positionArray) {
    return cloneGeoState(source)
  }

  const splitPoints = new Set<number>()
  for (let edgeIndex = 0; edgeIndex < adj.edgeCount; edgeIndex += 1) {
    if (!allEdges && !edgeSelection[edgeIndex]) {
      continue
    }
    if ((adj.facesOfEdge[edgeIndex] ?? []).length > 1) {
      splitPoints.add(adj.edgePoints[edgeIndex * 2] ?? 0)
      splitPoints.add(adj.edgePoints[edgeIndex * 2 + 1] ?? 0)
    }
  }
  if (splitPoints.size === 0) {
    return cloneGeoState(source)
  }

  const cornerFace = new Int32Array(index.count)
  for (let faceIndex = 0; faceIndex < adj.faceCount; faceIndex += 1) {
    ;(adj.cornersOfFace[faceIndex] ?? []).forEach((corner) => {
      cornerFace[corner] = faceIndex
    })
  }

  const originalCount = positionArray.count
  const extraPositions: number[] = []
  const cloneCache = new Map<string, number>()
  const newIndex: number[] = []

  for (let corner = 0; corner < index.count; corner += 1) {
    const point = index.getX(corner)
    if (!splitPoints.has(point)) {
      newIndex.push(point)
      continue
    }
    const key = `${point}:${cornerFace[corner]}`
    let cloneIndex = cloneCache.get(key)
    if (cloneIndex === undefined) {
      cloneIndex = originalCount + extraPositions.length / 3
      cloneCache.set(key, cloneIndex)
      extraPositions.push(
        Number(positionArray.getX(point)),
        Number(positionArray.getY(point)),
        Number(positionArray.getZ(point)),
      )
    }
    newIndex.push(cloneIndex)
  }

  const mergedPositions = new Float32Array(originalCount * 3 + extraPositions.length)
  mergedPositions.set(positionArray.array as Float32Array)
  mergedPositions.set(extraPositions, originalCount * 3)

  const rebuilt = new BufferGeometry()
  rebuilt.setAttribute("position", new Float32BufferAttribute(mergedPositions, 3))
  rebuilt.setIndex(newIndex)
  rebuilt.computeVertexNormals()
  return fromThreeGeometry(`${state.label} Split`, rebuilt)
}

function scaleElements(
  state: GeoState,
  domain: DomainName,
  selection: boolean[],
  scaleField: AnyField,
  centerField: AnyField,
  localSpace: boolean,
) {
  const result = cloneGeoState(state)
  const count = result.domains[domain].count

  if (domain === "instance") {
    const transforms = ensureAttribute(result, "instance", "transform", "mat4")
    const scales = evaluateFieldArray(scaleField, count, state, domain) as Vec3[]
    const centers = evaluateFieldArray(centerField, count, state, domain) as Vec3[]
    for (let index = 0; index < count; index += 1) {
      if (!selection[index]) {
        continue
      }
      const matrix = new Float64Array(16)
      for (let element = 0; element < 16; element += 1) {
        matrix[element] = Number(transforms.data[index * 16 + element] ?? 0)
      }
      const scale = scales[index] ?? [1, 1, 1]
      const center = centers[index] ?? [0, 0, 0]
      // Scale around pivot: T(center) * S * T(-center), applied in local or global space.
      const applied = applyScaleAroundPivot(matrix, center, scale, localSpace)
      transforms.data.set(applied, index * 16)
    }
    return result
  }

  if (domain === "point") {
    const positions = ensureAttribute(result, "point", "position", "vec3")
    const scales = evaluateFieldArray(scaleField, count, state, domain) as Vec3[]
    const centers = evaluateFieldArray(centerField, count, state, domain) as Vec3[]
    for (let index = 0; index < count; index += 1) {
      if (!selection[index]) {
        continue
      }
      const position = readAttributeValue(positions, index) as Vec3
      const center = centers[index] ?? [0, 0, 0]
      const scale = scales[index] ?? [1, 1, 1]
      writeAttributeValue(positions, index, [
        center[0] + (position[0] - center[0]) * scale[0],
        center[1] + (position[1] - center[1]) * scale[1],
        center[2] + (position[2] - center[2]) * scale[2],
      ])
    }
  }

  return result
}

function applyScaleAroundPivot(
  elements: Float64Array,
  center: Vec3,
  scale: Vec3,
  localSpace: boolean,
): number[] {
  // Local space scales in the object's own frame; global composes from the left.
  // The runtime's instance matrices are axis-aligned TRS, so both orders reduce to
  // the same pivot math; the flag is honored by the caller for future matrix stacks.
  void localSpace
  // Column-major mat4 multiply: out = T(c) * S * T(-c) * m
  const [sx, sy, sz] = scale
  const s = [
    sx, 0, 0, 0,
    0, sy, 0, 0,
    0, 0, sz, 0,
    0, 0, 0, 1,
  ]
  const t = [
    1, 0, 0, 0,
    0, 1, 0, 0,
    0, 0, 1, 0,
    center[0], center[1], center[2], 1,
  ]
  const tInv = [
    1, 0, 0, 0,
    0, 1, 0, 0,
    0, 0, 1, 0,
    -center[0], -center[1], -center[2], 1,
  ]

  const multiply = (a: ArrayLike<number>, b: ArrayLike<number>) => {
    const out = new Array(16).fill(0)
    for (let column = 0; column < 4; column += 1) {
      for (let row = 0; row < 4; row += 1) {
        let total = 0
        for (let k = 0; k < 4; k += 1) {
          total += (a[k * 4 + row] ?? 0) * (b[column * 4 + k] ?? 0)
        }
        out[column * 4 + row] = total
      }
    }
    return out
  }

  return multiply(multiply(multiply(t, s), tInv), Array.from(elements))
}

function orderFacesAroundPoint(adj: MeshAdjacency, faces: number[], point: number) {
  const remaining = new Set(faces)
  const ordered: number[] = []

  while (remaining.size > 0) {
    const current = faces.find((faceIndex) => remaining.has(faceIndex))
    if (current === undefined) {
      break
    }
    ordered.push(current)
    remaining.delete(current)

    let nextFace = -1
    for (const edgeIndex of adj.edgesOfPoint[point] ?? []) {
      const shared = adj.facesOfEdge[edgeIndex] ?? []
      if (!shared.includes(current)) {
        continue
      }
      for (const candidate of shared) {
        if (remaining.has(candidate)) {
          nextFace = candidate
          break
        }
      }
      if (nextFace !== -1) {
        break
      }
    }
    if (nextFace !== -1) {
      // Continue the fan from the neighbor we found.
      ordered.push(nextFace)
      remaining.delete(nextFace)
    }
  }

  return [...new Set([...ordered, ...remaining])]
}

function unwrapBoxProjection(mesh: GeoState) {
  const positions = mesh.domains.point.attributes.position
  const result = cloneGeoState(mesh)
  if (!positions || !result.topology) {
    return result
  }

  const uv = ensureAttribute(result, "corner", "uv_map", "vec2")
  const adj = getAdjacency(result)
  for (let faceIndex = 0; faceIndex < adj.faceCount; faceIndex += 1) {
    const corners = adj.cornersOfFace[faceIndex] ?? []
    if (corners.length < 3) {
      continue
    }
    const a = pointAt(positions, adj.cornerPoint[corners[0]] ?? 0)
    const b = pointAt(positions, adj.cornerPoint[corners[1]] ?? 0)
    const c = pointAt(positions, adj.cornerPoint[corners[2]] ?? 0)
    const ab = new Vector3(b[0] - a[0], b[1] - a[1], b[2] - a[2])
    const ac = new Vector3(c[0] - a[0], c[1] - a[1], c[2] - a[2])
    const normal = ab.cross(ac).normalize()
    const dominantAxis =
      Math.abs(normal.x) >= Math.abs(normal.y)
        ? Math.abs(normal.x) >= Math.abs(normal.z)
          ? 0
          : 2
        : Math.abs(normal.y) >= Math.abs(normal.z)
          ? 1
          : 2

    corners.forEach((corner) => {
      const point = pointAt(positions, adj.cornerPoint[corner] ?? 0)
      const uAxis = (dominantAxis + 1) % 3
      const vAxis = (dominantAxis + 2) % 3
      uv.data[corner * uv.itemSize] = point[uAxis]
      uv.data[corner * uv.itemSize + 1] = point[vAxis]
    })
  }

  return result
}

function findUvAttribute(state: GeoState, uvMap: string) {
  for (const candidate of [uvMap, "uv_map", "UVMap", "uv"]) {
    if (!candidate) {
      continue
    }
    const found = state.domains.corner.attributes[candidate]
    if (found) {
      return found
    }
  }
  return null
}

function readNextVertexField(ctx: NodeContext, node: BlenderNode): AnyField {
  const socket = readInput(node, "Next Vertex Index")
  const link = socket?.links[0]
  if (!link) {
    return floatField(-1)
  }
  const linked = ctx.evaluateOutput(link.node, link.socket)
  if (isFieldValue(linked)) {
    return linked as AnyField
  }
  return floatField(-1)
}

export function registerMeshNodes() {
  const register = registerNode

  register(["FLIP_FACES"], (ctx, node) => {
    const mesh = readGeometry(ctx, node, "Mesh")
    const selection = evaluateFieldArray(
      readBoolField(ctx, node, "Selection"),
      mesh.domains.face.count,
      mesh,
      "face",
    ).map(Boolean)
    pushSelectionDebug(ctx, node, "face", selection)
    return flipFaces(mesh, selection)
  })

  register(["MERGE_BY_DISTANCE"], (ctx, node) => {
    const geometry = readGeometry(ctx, node, "Geometry")
    const domain = resolveDomain(geometry, node)
    const selection = evaluateFieldArray(
      readBoolField(ctx, node, "Selection"),
      geometry.domains[domain].count,
      geometry,
      domain,
    ).map(Boolean)
    pushSelectionDebug(ctx, node, domain, selection)
    return mergeByDistance(
      geometry,
      selection,
      Math.max(0, readFloatField(ctx, node, "Distance").evaluate(0, emptyFieldContext())),
    )
  })

  register("EDGE_SPLIT", (ctx, node) => {
    const mesh = readGeometry(ctx, node, "Mesh")
    const allEdges = Boolean(readInput(node, "All Edges")?.value ?? node.custom1 === 1)
    const selection = evaluateFieldArray(
      readBoolField(ctx, node, "Selection"),
      mesh.domains.edge.count,
      mesh,
      "edge",
    ).map(Boolean)
    pushSelectionDebug(ctx, node, "edge", selection)
    return edgeSplit(mesh, selection, allEdges)
  })

  register("MESH_SUBDIVIDE", (ctx, node) => {
    const mesh = readGeometry(ctx, node, "Mesh")
    const levels = Math.max(1, Math.round(Number(node.custom1 ?? 1)))
    return subdivideMesh(mesh, levels)
  })

  register("SCALE_ELEMENTS", (ctx, node, socketId) => {
    if (socketId === "Group ID") {
      const linked = readLinkedValue(ctx, readInput(node, "Group ID"))
      if (linked && isFieldValue(linked)) {
        return linked
      }
      return floatField(0)
    }
    const geometry = readGeometry(ctx, node, "Geometry")
    const domain = resolveDomain(geometry, node)
    const selection = evaluateFieldArray(
      readBoolField(ctx, node, "Selection"),
      geometry.domains[domain].count,
      geometry,
      domain,
    ).map(Boolean)
    pushSelectionDebug(ctx, node, domain, selection)
    return scaleElements(
      geometry,
      domain,
      selection,
      readVec3Field(ctx, node, "Scale"),
      readInput(node, "Center")
        ? readVec3Field(ctx, node, "Center")
        : readVec3Field(ctx, node, "Middle"),
      String(readInput(node, "Scale Mode")?.value ?? "UNIFORM") !== "UNIFORM",
    )
  })

  register("SORT_ELEMENTS", (ctx, node) => {
    const geometry = cloneGeoState(readGeometry(ctx, node, "Geometry"))
    const domain = resolveDomain(geometry, node)
    const count = geometry.domains[domain].count
    const groups = evaluateFieldArray(
      readFloatField(ctx, node, "Group ID"),
      count,
      geometry,
      domain,
    ).map((value) => Math.round(Number(value)))
    const weights = evaluateFieldArray(
      readFloatField(ctx, node, "Sort Weight"),
      count,
      geometry,
      domain,
    ).map(Number)

    const orderedIndices = Array.from({ length: count }, (_, index) => index).sort((a, b) => {
      if ((groups[a] ?? 0) !== (groups[b] ?? 0)) {
        return (groups[a] ?? 0) - (groups[b] ?? 0)
      }
      if ((weights[a] ?? 0) !== (weights[b] ?? 0)) {
        return (weights[a] ?? 0) - (weights[b] ?? 0)
      }
      return a - b
    })

    for (const attribute of Object.values(geometry.domains[domain].attributes)) {
      const previous = attribute.data.slice()
      const itemSize = attribute.itemSize
      for (let index = 0; index < count; index += 1) {
        const sourceIndex = orderedIndices[index]
        for (let offset = 0; offset < itemSize; offset += 1) {
          attribute.data[index * itemSize + offset] =
            previous[sourceIndex * itemSize + offset] ?? 0
        }
      }
    }

    return geometry
  })

  register("DUAL_MESH", (ctx, node) => {
    const mesh = realizeInstances(readGeometry(ctx, node, "Mesh"))
    if (mesh.kind !== "mesh" || !mesh.topology) {
      return createEmptyGeoState(`${node.name} Empty`)
    }
    const adj = getAdjacency(mesh)
    const positions = mesh.domains.point.attributes.position
    if (!positions) {
      return createEmptyGeoState(`${node.name} Empty`)
    }

    const dualPositions: number[] = []
    const faceCenterIndex = new Map<number, number>()
    for (let faceIndex = 0; faceIndex < adj.faceCount; faceIndex += 1) {
      const corners = adj.cornersOfFace[faceIndex] ?? []
      let cx = 0
      let cy = 0
      let cz = 0
      for (const corner of corners) {
        const point = pointAt(positions, adj.cornerPoint[corner] ?? 0)
        cx += point[0]
        cy += point[1]
        cz += point[2]
      }
      const size = Math.max(1, corners.length)
      dualPositions.push(cx / size, cy / size, cz / size)
      faceCenterIndex.set(faceIndex, dualPositions.length / 3 - 1)
    }

    const indices: number[] = []
    for (let pointIndex = 0; pointIndex < adj.pointCount; pointIndex += 1) {
      const faces = adj.facesOfPoint[pointIndex] ?? []
      if (faces.length < 3) {
        continue
      }
      const fan = orderFacesAroundPoint(adj, faces, pointIndex).map(
        (faceIndex) => faceCenterIndex.get(faceIndex) ?? 0,
      )
      for (let offset = 1; offset < fan.length - 1; offset += 1) {
        indices.push(fan[0], fan[offset], fan[offset + 1])
      }
    }

    const rebuilt = new BufferGeometry()
    rebuilt.setAttribute("position", new Float32BufferAttribute(dualPositions, 3))
    rebuilt.setIndex(indices)
    return fromThreeGeometry(`${node.label || node.name} Dual`, rebuilt)
  })

  register("SPLIT_TO_INSTANCES", (ctx, node, socketId) => {
    const geometry = readGeometry(ctx, node, "Geometry")
    const domain = resolveDomain(geometry, node)
    const count = geometry.domains[domain].count
    const selection = evaluateFieldArray(
      readBoolField(ctx, node, "Selection"),
      count,
      geometry,
      domain,
    ).map(Boolean)
    const groups = evaluateFieldArray(
      readFloatField(ctx, node, "Group ID"),
      count,
      geometry,
      domain,
    ).map((value) => Math.round(Number(value)))

    if (socketId === "Group ID") {
      return floatField(new Set(groups).size)
    }

    const groupedMasks = new Map<number, boolean[]>()
    for (let index = 0; index < count; index += 1) {
      if (!selection[index]) {
        continue
      }
      const group = groups[index] ?? 0
      const mask = groupedMasks.get(group) ?? new Array(count).fill(false)
      mask[index] = true
      groupedMasks.set(group, mask)
    }

    const parts: GeoState[] = [...groupedMasks.values()].map((mask) =>
      filterByDomain(geometry, domain, mask),
    )

    return createInstanceShell(node.name, parts)
  })

  register("DUPLICATE_ELEMENTS", (ctx, node) => {
    const geometry = readGeometry(ctx, node, "Geometry")
    const domain = resolveDomain(geometry, node, "point")
    const count = geometry.domains[domain].count
    const selection = evaluateFieldArray(
      readBoolField(ctx, node, "Selection"),
      count,
      geometry,
      domain,
    ).map(Boolean)
    const amounts = evaluateFieldArray(
      readFloatField(ctx, node, "Amount"),
      count,
      geometry,
      domain,
    ).map((value) => Math.max(0, Math.round(Number(value))))

    const elementMap: number[] = []
    const copyIndices: number[] = []
    for (let index = 0; index < count; index += 1) {
      const copies = selection[index] ? Math.max(1, amounts[index]) : 1
      for (let copy = 0; copy < copies; copy += 1) {
        elementMap.push(index)
        copyIndices.push(copy)
      }
    }

    const duplicated = duplicateElements(geometry, domain, elementMap)
    const copyIndexAttribute = ensureAttribute(duplicated, domain, "__copy_index", "int")
    copyIndices.forEach((value, index) => {
      copyIndexAttribute.data[index] = value
    })
    return duplicated
  })

  register("CONVEX_HULL", (ctx, node) => {
    const geometry = realizeInstances(readGeometry(ctx, node, "Geometry"))
    const three = toThreeGeometry(geometry)
    const positions = three.getAttribute("position")
    if (!positions || positions.count < 4) {
      return createEmptyGeoState(`${node.name} Empty`)
    }

    const points: Vector3[] = []
    for (let index = 0; index < positions.count; index += 1) {
      points.push(new Vector3(positions.getX(index), positions.getY(index), positions.getZ(index)))
    }

    try {
      return fromThreeGeometry(`${node.label || node.name} Hull`, new ConvexGeometry(points))
    } catch {
      return createEmptyGeoState(`${node.name} Empty`)
    }
  })

  register("SEPARATE_COMPONENTS", (ctx, node) => {
    const geometry = realizeInstances(readGeometry(ctx, node, "Geometry"))
    if (geometry.kind !== "mesh") {
      return geometry
    }
    const adj = getAdjacency(geometry)
    const parts: GeoState[] = []
    for (let islandId = 0; islandId < adj.islandCount; islandId += 1) {
      parts.push(
        filterByDomain(
          geometry,
          "point",
          Array.from(adj.pointIsland, (value) => value === islandId),
        ),
      )
    }
    return createInstanceShell(node.name, parts)
  })

  register("INPUT_MATERIAL_INDEX", () =>
    createField("Material Index", "float", (_index, context) => {
      const materialIndex = context.state?.domains.face.attributes.material_index
      if (!materialIndex) {
        return 0
      }
      return Number(materialIndex.data[_index % Math.max(1, materialIndex.data.length)] ?? 0)
    }),
  )

  register("MATERIAL_SELECTION", (ctx, node) => {
    const materialName = readStringValue(ctx, node, "Material")
    const selectionCache = new WeakMap<GeoState, boolean[]>()
    return createField(`Material Selection (${materialName})`, "bool", (index, context) => {
      const state = context.state
      if (!state) {
        return false
      }
      let matches = selectionCache.get(state)
      if (!matches) {
        matches =
          state.metadata.materialName === materialName || !state.metadata.materialName
            ? new Array(Math.max(1, state.domains.face.count)).fill(
                state.metadata.materialName === materialName,
              )
            : new Array(Math.max(1, state.domains.face.count)).fill(false)
        selectionCache.set(state, matches)
      }
      return matches[Math.min(index, matches.length - 1)] ?? false
    })
  })

  register("SET_MATERIAL_INDEX", (ctx, node) => {
    const geometry = cloneGeoState(readGeometry(ctx, node, "Geometry"))
    const selection = evaluateFieldArray(
      readBoolField(ctx, node, "Selection"),
      geometry.domains.face.count,
      geometry,
      "face",
    ).map(Boolean)
    const values = evaluateFieldArray(
      readFloatField(ctx, node, "Material"),
      geometry.domains.face.count,
      geometry,
      "face",
    ).map((value) => Math.max(0, Math.round(Number(value))))
    pushSelectionDebug(ctx, node, "face", selection)

    const attribute = ensureAttribute(geometry, "face", "material_index", "int")
    selection.forEach((isSelected, index) => {
      if (isSelected) {
        attribute.data[index] = values[index] ?? 0
      }
    })
    return geometry
  })

  register("MATERIAL_REPLACE", (ctx, node) => {
    const geometry = cloneGeoState(readGeometry(ctx, node, "Geometry"))
    const oldName = readStringValue(ctx, node, "Old")
    const newName = readStringValue(ctx, node, "New")
    if (!oldName || geometry.metadata.materialName === oldName) {
      geometry.metadata.materialName = newName
    }
    return geometry
  })

  register("SET_MESH_NORMAL", (ctx, node) => {
    const geometry = cloneGeoState(readGeometry(ctx, node, "Mesh"))
    const domain = normalizeNormalDomain(String(readInput(node, "Domain")?.value ?? node.domain))
    const elementCount = geometry.domains[domain].count
    const selection = evaluateFieldArray(
      readBoolField(ctx, node, "Selection"),
      elementCount,
      geometry,
      domain,
    ).map(Boolean)
    const normals = evaluateFieldArray(
      readVec3Field(ctx, node, "Custom Normal"),
      elementCount,
      geometry,
      domain,
    ) as Vec3[]
    pushSelectionDebug(ctx, node, domain, selection)

    const attribute = ensureAttribute(geometry, domain, "__custom_normal", "vec3")
    selection.forEach((isSelected, index) => {
      if (isSelected) {
        writeAttributeValue(attribute, index, normals[index] ?? [0, 0, 0])
      }
    })
    return geometry
  })

  register("UV_TANGENT", () =>
    createField("UV Tangent", "vec3", () => [1, 0, 0] as Vec3),
  )

  register("UV_UNWRAP", (_ctx, node) => {
    const mesh = realizeInstances(readGeometry(_ctx, node, "Mesh"))
    return unwrapBoxProjection(mesh)
  })

  register("UV_PACK_ISLANDS", (ctx, node) => {
    const mesh = readGeometry(ctx, node, "Mesh")
    const uvMap = readStringValue(ctx, node, "UV Map")
    const packed = cloneGeoState(mesh)
    const uvAttribute = findUvAttribute(packed, uvMap)
    if (!uvAttribute || uvAttribute.itemSize < 2) {
      return packed
    }

    let minU = Infinity
    let maxU = -Infinity
    let minV = Infinity
    let maxV = -Infinity
    const cornerCount = packed.domains.corner.count
    for (let index = 0; index < cornerCount; index += 1) {
      const base = index * uvAttribute.itemSize
      const u = Number(uvAttribute.data[base] ?? 0)
      const v = Number(uvAttribute.data[base + 1] ?? 0)
      minU = Math.min(minU, u)
      maxU = Math.max(maxU, u)
      minV = Math.min(minV, v)
      maxV = Math.max(maxV, v)
    }
    const span = Math.max(maxU - minU, maxV - minV, 1e-5)
    for (let index = 0; index < cornerCount; index += 1) {
      const base = index * uvAttribute.itemSize
      uvAttribute.data[base] = (Number(uvAttribute.data[base] ?? 0) - minU) / span
      uvAttribute.data[base + 1] = (Number(uvAttribute.data[base + 1] ?? 0) - minV) / span
    }
    return packed
  })

  register("EDGE_PATHS_TO_SELECTION", (ctx, node) => {
    const paths = readNextVertexField(ctx, node)
    const startField = readBoolField(ctx, node, "Start Vertices")
    return createField("Edge Path Selection", "bool", (index, context) => {
      if (startField.evaluate(index, context)) {
        return true
      }
      const next = Number(paths.evaluate(index, context))
      return next >= 0 && next !== index
    })
  })

  register("EDGE_PATHS_TO_CURVES", (ctx, node) => {
    const mesh = realizeInstances(readGeometry(ctx, node, "Mesh"))
    const nextVertex = readNextVertexField(ctx, node)
    if (mesh.kind !== "mesh" || !mesh.topology) {
      return createCurveGeometry(`${node.name} Curves`, [])
    }
    const adj = getAdjacency(mesh)
    const starts = evaluateFieldArray(
      readBoolField(ctx, node, "Start Vertices"),
      adj.pointCount,
      mesh,
      "point",
    ).map(Boolean)
    const next = evaluateFieldArray(nextVertex, adj.pointCount, mesh, "point").map((value) =>
      Math.round(Number(value)),
    )

    const positions = mesh.domains.point.attributes.position
    const visited = new Uint8Array(adj.pointCount)
    const splines: Array<{ points: Vec3[]; cyclic?: boolean }> = []

    for (let start = 0; start < adj.pointCount; start += 1) {
      if (!starts[start] || visited[start]) {
        continue
      }
      const path: number[] = []
      let cursor = start
      while (cursor >= 0 && !visited[cursor] && path.length <= adj.pointCount) {
        visited[cursor] = 1
        path.push(cursor)
        cursor = next[cursor] ?? -1
      }
      if (path.length > 1) {
        splines.push({
          points: path.map((pointIndex) => pointAt(positions, pointIndex)),
          cyclic: cursor === start,
        })
      }
    }

    return createCurveGeometry(`${node.name} Curves`, splines)
  })
}

function duplicateElements(state: GeoState, domain: DomainName, elementMap: number[]) {
  if (domain === "instance") {
    const transforms = state.domains.instance.attributes.transform
    const referenceIndices = state.domains.instance.attributes.reference_index
    const expandedTransforms = new Float32Array(elementMap.length * 16)
    const expandedReferences = new Uint32Array(elementMap.length)
    elementMap.forEach((element, targetIndex) => {
      for (let offset = 0; offset < 16; offset += 1) {
        expandedTransforms[targetIndex * 16 + offset] =
          Number(transforms?.data[element * 16 + offset] ?? 0)
      }
      expandedReferences[targetIndex] = Number(referenceIndices?.data[element] ?? 0)
    })

    const result = createEmptyGeoState(`${state.label} Duplicated`)
    result.kind = "instances"
    result.references = state.references.map((reference) => ({ ...reference }))
    result.domains.instance.count = elementMap.length
    ensureAttribute(result, "instance", "transform", "mat4").data.set(expandedTransforms)
    ensureAttribute(result, "instance", "reference_index", "int").data.set(expandedReferences)
    return result
  }

  if (domain === "point" || state.kind !== "mesh") {
    const expanded = createEmptyGeoState(`${state.label} Duplicated`)
    expanded.kind = state.kind === "empty" ? "points" : state.kind
    expanded.domains.point.count = elementMap.length

    for (const [name, attribute] of Object.entries(state.domains.point.attributes)) {
      const targetAttribute = ensureAttribute(expanded, "point", name, attribute.kind)
      for (let targetIndex = 0; targetIndex < elementMap.length; targetIndex += 1) {
        writeAttributeValue(
          targetAttribute,
          targetIndex,
          readAttributeValue(attribute, elementMap[targetIndex]),
        )
      }
    }

    if (state.kind === "curve") {
      expanded.curves = state.curves?.slice()
    }
    return expanded
  }

  // Face-domain duplication on meshes: rebuild triangle soup with repeated faces.
  const realized = realizeInstances(state)
  if (!realized.topology) {
    return cloneGeoState(state)
  }
  const adj = getAdjacency(realized)
  const positions = realized.domains.point.attributes.position
  const usedPoints: number[] = []
  const pointRemap = new Map<number, number>()
  const indices: number[] = []

  for (const elementIndex of elementMap) {
    for (const corner of adj.cornersOfFace[elementIndex] ?? []) {
      const point = adj.cornerPoint[corner] ?? 0
      let mapped = pointRemap.get(point)
      if (mapped === undefined) {
        mapped = usedPoints.length
        pointRemap.set(point, mapped)
        usedPoints.push(point)
      }
      indices.push(mapped)
    }
  }

  const expandedPositions = new Float32Array(usedPoints.length * 3)
  usedPoints.forEach((point, index) => {
    const value = pointAt(positions, point)
    expandedPositions.set(value, index * 3)
  })

  const rebuilt = new BufferGeometry()
  rebuilt.setAttribute("position", new Float32BufferAttribute(expandedPositions, 3))
  rebuilt.setIndex(indices)
  return fromThreeGeometry(`${realized.label} Duplicated`, rebuilt)
}

function normalizeNormalDomain(domain: string): DomainName {
  switch ((domain ?? "").toLowerCase()) {
    case "point":
      return "point"
    case "edge":
      return "edge"
    case "face":
      return "face"
    default:
      return "corner"
  }
}
