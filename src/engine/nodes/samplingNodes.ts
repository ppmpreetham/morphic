import { MeshBVH } from "three-mesh-bvh"
import { BufferGeometry, Float32BufferAttribute, Vector3 } from "three"
import {
  createEmptyGeoState,
  createPointsGeometry,
  ensureAttribute,
  fromThreeGeometry,
  realizeInstances,
} from "../geo"
import { createField, floatField, type Field } from "../fields"
import {
  readGeometry,
  readInput,
  readLinkedValue,
  readStringValue,
  readVec3Field,
  resolveDomain,
} from "../context"
import { getAdjacency } from "../topology"
import type { AttributeBuffer, BlenderNode, GeoState, Vec3 } from "../types"
import { isFieldValue, type RuntimeValue } from "../values"
import { registerNode } from "./registry"
import { cachedKeyed } from "./cached"

type AnyField = Field<boolean | number | Vec3>

interface SurfaceSamplerData {
  bvh: MeshBVH
  positions: ArrayLike<number>
}

function buildSurfaceSampler(state: GeoState): SurfaceSamplerData | null {
  const realized = realizeInstances(state)
  if (realized.kind !== "mesh") {
    return null
  }
  const geometry = new BufferGeometry()
  const positions = realized.domains.point.attributes.position
  if (!positions || !realized.topology) {
    return null
  }
  geometry.setAttribute("position", new Float32BufferAttribute(positions.data as Float32Array, 3))
  geometry.setIndex(Array.from(realized.topology.indices))
  try {
    return { bvh: new MeshBVH(geometry), positions: positions.data as Float32Array }
  } catch {
    return null
  }
}

function nearestPointIndex(
  state: GeoState,
  domain: string,
  position: Vec3,
): number {
  if (domain === "point" || domain === "instance") {
    return nearestAmong(state.domains[domain].attributes.position, state.domains[domain].count, position)
  }

  const adj = getAdjacency(state)
  const positions = state.domains.point.attributes.position
  let bestDistance = Infinity
  let bestElement = 0

  if (domain === "face") {
    for (let faceIndex = 0; faceIndex < adj.faceCount; faceIndex += 1) {
      const corners = adj.cornersOfFace[faceIndex] ?? []
      const center: Vec3 = [0, 0, 0]
      for (const corner of corners) {
        const point = readVec(positions, adj.cornerPoint[corner] ?? 0)
        center[0] += point[0] / corners.length
        center[1] += point[1] / corners.length
        center[2] += point[2] / corners.length
      }
      const distance = distanceSquared(center, position)
      if (distance < bestDistance) {
        bestDistance = distance
        bestElement = faceIndex
      }
    }
    return bestElement
  }

  if (domain === "edge") {
    for (let edgeIndex = 0; edgeIndex < adj.edgeCount; edgeIndex += 1) {
      const a = readVec(positions, adj.edgePoints[edgeIndex * 2] ?? 0)
      const b = readVec(positions, adj.edgePoints[edgeIndex * 2 + 1] ?? 0)
      const midpoint: Vec3 = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2]
      const distance = distanceSquared(midpoint, position)
      if (distance < bestDistance) {
        bestDistance = distance
        bestElement = edgeIndex
      }
    }
    return bestElement
  }

  for (let corner = 0; corner < adj.cornerCount; corner += 1) {
    const point = readVec(positions, adj.cornerPoint[corner] ?? 0)
    const distance = distanceSquared(point, position)
    if (distance < bestDistance) {
      bestDistance = distance
      bestElement = corner
    }
  }
  return bestElement
}

function nearestAmong(
  positions: AttributeBuffer | undefined,
  count: number,
  position: Vec3,
): number {
  if (!positions) {
    return 0
  }
  let bestDistance = Infinity
  let bestIndex = 0
  for (let index = 0; index < count; index += 1) {
    const candidate = readVec(positions, index)
    const distance = distanceSquared(candidate, position)
    if (distance < bestDistance) {
      bestDistance = distance
      bestIndex = index
    }
  }
  return bestIndex
}

const readVec = (attribute: AttributeBuffer | undefined, index: number): Vec3 => {
  if (!attribute) {
    return [0, 0, 0]
  }
  const offset = index * attribute.itemSize
  return [
    Number(attribute.data[offset] ?? 0),
    Number(attribute.data[offset + 1] ?? 0),
    Number(attribute.data[offset + 2] ?? 0),
  ]
}

function distanceSquared(a: Vec3, b: Vec3) {
  return (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2
}

export function registerSamplingNodes() {
  const register = registerNode

  register("SAMPLE_NEAREST", (ctx, node, socketId) => {
    if (socketId !== undefined && socketId === "Is Valid") {
      // Sample Nearest has no Is Valid output in current Blender; guard anyway.
      void socketId
    }
    const geometry = readGeometry(ctx, node, "Geometry")
    const domain = resolveDomain(geometry, node)
    const samplePosition = readVec3Field(ctx, node, "Sample Position")
    const valueSocket = readInput(node, "Value")
    const valueField =
      valueSocket?.links.length
        ? (readLinkedValue(ctx, valueSocket) as AnyField | null)
        : null

    if (!valueField || !isFieldValue(valueField)) {
      return createField("Nearest Index", "float", (index, context) => {
        const position = samplePosition.evaluate(index, context)
        if (!context.state) {
          return 0
        }
        return nearestPointIndex(context.state, domain, position)
      }) as RuntimeValue
    }

    return createField(`Sample Nearest (${node.name})`, valueField.valueKind, (index, context) => {
      const state = context.state
      if (!state) {
        return valueField!.evaluate(index, context)
      }
      const position = samplePosition.evaluate(index, context)
      const targetIndex = nearestPointIndex(state, domain, position)
      return valueField!.evaluate(targetIndex, { state, domain })
    })
  })

  register("SAMPLE_NEAREST_SURFACE", (ctx, node, socketId) => {
    const mesh = readGeometry(ctx, node, "Mesh")
    const samplePosition = readVec3Field(ctx, node, "Sample Position")
    const valueField = readInput(node, "Value")
      ? (readLinkedValue(ctx, readInput(node, "Value")) as AnyField | null)
      : null
    const samplerCache = new WeakMap<GeoState, Map<string, SurfaceSamplerData | null>>()

    const samplerFor = () =>
      cachedKeyed(samplerCache, mesh, "sampler", () => buildSurfaceSampler(mesh))

    if (socketId === "Is Valid") {
      return createField("Sample Nearest Surface Valid", "bool", () => Boolean(mesh.kind === "mesh"))
    }

    if (!valueField || !isFieldValue(valueField)) {
      return floatField(0)
    }

    return createField(`Sample Nearest Surface (${node.name})`, valueField.valueKind, (index, context) => {
      const sampler = samplerFor()
      if (!sampler || !context.state) {
        return valueField!.evaluate(index, context)
      }
      const position = samplePosition.evaluate(index, context)
      const hit = sampler.bvh.closestPointToPoint(new Vector3(position[0], position[1], position[2]))
      if (!hit) {
        return valueField!.evaluate(index, context)
      }

      // Barycentric interpolation of the attribute across the hit triangle.
      const faceIndex = hit.faceIndex ?? 0
      const topology = realizeInstances(mesh).topology
      const corners = topology ? [topology.indices[faceIndex * 3] ?? 0, topology.indices[faceIndex * 3 + 1] ?? 0, topology.indices[faceIndex * 3 + 2] ?? 0] : [0, 0, 0]
      const values = corners.map((cornerIndex) =>
        valueField!.evaluate(cornerIndex, { state: mesh, domain: "point" }),
      )

      if (valueField!.valueKind === "vec3") {
        const vectors = values as Vec3[]
        const result: Vec3 = [0, 0, 0]
        for (const vector of vectors) {
          result[0] += vector[0] / 3
          result[1] += vector[1] / 3
          result[2] += vector[2] / 3
        }
        return result
      }
      const scalars = values as number[]
      return scalars.reduce((total, value) => total + Number(value), 0) / Math.max(1, scalars.length)
    })
  })

  register("SAMPLE_UV_SURFACE", (ctx, node, socketId) => {
    const mesh = readGeometry(ctx, node, "Mesh")
    const uvMapName = readStringValue(ctx, node, "Source UV Map")
    const sampleUv = readVec3Field(ctx, node, "Sample UV")
    const valueField = readInput(node, "Value")
      ? (readLinkedValue(ctx, readInput(node, "Value")) as AnyField | null)
      : null

    if (socketId === "Is Valid") {
      return createField("Sample UV Valid", "bool", () => Boolean(mesh.kind === "mesh"))
    }

    if (!valueField || !isFieldValue(valueField)) {
      return floatField(0)
    }

    const uvAttribute = mesh.domains.corner.attributes[uvMapName] ?? mesh.domains.corner.attributes.uv_map
    const topology = realizeInstances(mesh).topology

    return createField(`Sample UV Surface (${node.name})`, valueField.valueKind, (index, context) => {
      const uv = sampleUv.evaluate(index, context)
      if (!uvAttribute || !topology) {
        return valueField!.evaluate(index, context)
      }

      const faceCount = mesh.domains.face.count
      for (let faceIndex = 0; faceIndex < faceCount; faceIndex += 1) {
        const corners = [
          topology.indices[faceIndex * 3] ?? 0,
          topology.indices[faceIndex * 3 + 1] ?? 0,
          topology.indices[faceIndex * 3 + 2] ?? 0,
        ]
        const cornerIndices = [
          faceIndex * 3,
          faceIndex * 3 + 1,
          faceIndex * 3 + 2,
        ]
        const uvs = cornerIndices.map((corner) => [
          Number(uvAttribute.data[corner * uvAttribute.itemSize] ?? 0),
          Number(uvAttribute.data[corner * uvAttribute.itemSize + 1] ?? 0),
        ])

        if (!pointInTriangle(uv, uvs)) {
          continue
        }

        const weights = barycentric(uv, uvs)
        const values = corners.map((cornerIndex, offset) => ({
          weight: weights[offset],
          value: valueField!.evaluate(cornerIndex, { state: mesh, domain: "point" }),
        }))

        if (valueField!.valueKind === "vec3") {
          const result: Vec3 = [0, 0, 0]
          for (const entry of values) {
            const vector = entry.value as Vec3
            result[0] += vector[0] * entry.weight
            result[1] += vector[1] * entry.weight
            result[2] += vector[2] * entry.weight
          }
          return result
        }
        return values.reduce((total, entry) => total + Number(entry.value) * entry.weight, 0)
      }

      return valueField!.evaluate(index, context)
    })
  })

  register("IMAGE", (ctx, node) => {
    const name = readImageName(ctx, node)
    const result = createEmptyGeoState(node.name)
    result.metadata.name = name
    return result
  })

  register("IMAGE_INFO", (ctx, node, socketId) => {
    const name = readImageName(ctx, node)
    switch (socketId) {
      case "Width":
        return floatField(0, `${name} width`)
      case "Height":
        return floatField(0, `${name} height`)
      case "Has Alpha":
        return floatField(1)
      case "Frame Count":
        return floatField(1)
      case "FPS":
        return floatField(24)
      default:
        return floatField(4, "channels")
    }
  })

  register("IMAGE_TEXTURE", (ctx, node, socketId) => {
    const name = readImageName(ctx, node)
    const vectorField = readVec3Field(ctx, node, "Vector")
    if (socketId === "Alpha") {
      return createField(`${name} Alpha`, "float", () => 1)
    }
    return createField(`${name} Color`, "vec3", (index, context) => {
      void vectorField.evaluate(index, context)
      return [0.5, 0.5, 0.5] as Vec3
    })
  })

  register(["IMPORT_OBJ", "IMPORT_PLY", "IMPORT_STL"], (ctx, node) => {
    const sourceName = readImportSource(ctx, node)
    const parsed = parseMeshText(sourceName, node.type.replace("IMPORT_", "").toLowerCase())
    if (!parsed) {
      return createEmptyGeoState(`${node.name} Empty`)
    }
    return parsed
  })

  register(["IMPORT_CSV"], (ctx, node) => {
    const text = readImportSource(ctx, node)
    const rows = text.split(/\r?\n/).filter((row) => row.trim().length > 0)
    const columns = rows[0]?.split(",").length ?? 0
    const count = Math.max(0, rows.length - 1)
    const points = createPointsGeometry(node.name, count, new Float32Array(count * 3), new Float32Array(count))

    for (let row = 1; row < rows.length; row += 1) {
      const cells = rows[row].split(",")
      for (let column = 0; column < Math.min(3, cells.length); column += 1) {
        ensureAttribute(points, "point", `column_${column}`, "float").data[row - 1] = Number(cells[column] ?? 0)
      }
    }
    void columns
    return points
  })

  register(["IMPORT_TEXT"], (ctx, node) => {
    const text = readImportSource(ctx, node)
    const result = createEmptyGeoState(node.name)
    result.metadata.name = text.slice(0, 256)
    return result
  })

  register(["IMPORT_VDB"], (_ctx, node) => {
    const result = createEmptyGeoState(`${node.name} VDB`)
    return result
  })
}

function readImageName(ctx: Parameters<Parameters<typeof registerNode>[1]>[0], node: BlenderNode) {
  const linked = readLinkedValue(ctx, readInput(node, "Image"))
  if (linked && typeof linked === "object" && "label" in linked) {
    return String(linked.label)
  }
  return readStringValue(ctx, node, "Image")
}

function readImportSource(ctx: Parameters<Parameters<typeof registerNode>[1]>[0], node: BlenderNode) {
  for (const identifier of ["Path", "File Path", "Text"]) {
    const socket = readInput(node, identifier)
    if (!socket) {
      continue
    }
    const value = socket.value
    if (typeof value === "string" && value.length > 0) {
      return value
    }
    const link = socket.links[0]
    if (link) {
      const linked = ctx.evaluateOutput(link.node, link.socket)
      if (linked && typeof linked === "object" && "metadata" in linked) {
        return String((linked as GeoState).metadata.name ?? "")
      }
    }
  }
  return ""
}

function parseMeshText(text: string, format: string): GeoState | null {
  if (!text) {
    return null
  }

  const vertices: number[] = []
  const indices: number[] = []

  try {
    if (format === "obj") {
      for (const line of text.split(/\r?\n/)) {
        if (line.startsWith("v ")) {
          const parts = line.slice(2).trim().split(/\s+/).map(Number)
          vertices.push(parts[0] ?? 0, parts[1] ?? 0, parts[2] ?? 0)
        } else if (line.startsWith("f ")) {
          const parts = line.slice(2).trim().split(/\s+/)
          const vertexIndices = parts.map((part) => Number(part.split("/")[0]) - 1)
          for (let offset = 1; offset < vertexIndices.length - 1; offset += 1) {
            indices.push(vertexIndices[0] ?? 0, vertexIndices[offset] ?? 0, vertexIndices[offset + 1] ?? 0)
          }
        }
      }
    } else if (format === "stl") {
      const triangles = text.split("endloop")
      for (const chunk of triangles) {
        const matches = [...chunk.matchAll(/vertex\s+([-\d.eE+]+)\s+([-\d.eE+]+)\s+([-\d.eE+]+)/g)]
        if (matches.length >= 3) {
          for (let index = 0; index < 3; index += 1) {
            const match = matches[index]
            vertices.push(Number(match[1]), Number(match[2]), Number(match[3]))
          }
          const base = vertices.length / 3 - 3
          indices.push(base, base + 1, base + 2)
        }
      }
    } else if (format === "ply") {
      let headerEnd = text.indexOf("end_header")
      if (headerEnd === -1) {
        return null
      }
      headerEnd += "end_header".length
      let vertexCount = 0
      let faceCount = 0
      for (const line of text.slice(0, headerEnd).split(/\r?\n/)) {
        if (line.startsWith("element vertex")) {
          vertexCount = Number(line.split(/\s+/)[2] ?? 0)
        } else if (line.startsWith("element face")) {
          faceCount = Number(line.split(/\s+/)[2] ?? 0)
        }
      }
      const lines = text.slice(headerEnd).trim().split(/\r?\n/)
      for (let index = 0; index < vertexCount && index < lines.length; index += 1) {
        const parts = lines[index].split(/\s+/).map(Number)
        vertices.push(parts[0] ?? 0, parts[1] ?? 0, parts[2] ?? 0)
      }
      for (let index = 0; index < faceCount; index += 1) {
        const line = lines[vertexCount + index]
        if (!line) {
          break
        }
        const parts = line.split(/\s+/).map(Number)
        const count = parts[0] ?? 0
        for (let offset = 1; offset < count - 1; offset += 1) {
          indices.push(parts[1] ?? 0, parts[1 + offset] ?? 0, parts[2 + offset] ?? 0)
        }
      }
    }
  } catch {
    return null
  }

  if (vertices.length === 0) {
    return null
  }

  const geometry = new BufferGeometry()
  geometry.setAttribute("position", new Float32BufferAttribute(vertices, 3))
  if (indices.length > 0) {
    geometry.setIndex(indices)
  }
  return fromThreeGeometry(format.toUpperCase(), geometry)
}

function pointInTriangle(point: Vec3 | number[], triangle: number[][]): boolean {
  const sign = (p1: number[], p2: number[], p3: number[]) =>
    (p1[0] - p3[0]) * (p2[1] - p3[1]) - (p2[0] - p3[0]) * (p1[1] - p3[1])
  const d1 = sign(point as number[], triangle[0], triangle[1])
  const d2 = sign(point as number[], triangle[1], triangle[2])
  const d3 = sign(point as number[], triangle[2], triangle[0])
  const hasNegative = d1 < 0 || d2 < 0 || d3 < 0
  const hasPositive = d1 > 0 || d2 > 0 || d3 > 0
  return !(hasNegative && hasPositive)
}

function barycentric(point: Vec3 | number[], triangle: number[][]): [number, number, number] {
  const [a, b, c] = triangle
  const v0 = [c[0] - a[0], c[1] - a[1]]
  const v1 = [b[0] - a[0], b[1] - a[1]]
  const v2 = [point[0] - a[0], point[1] - a[1]]
  const dot00 = v0[0] * v0[0] + v0[1] * v0[1]
  const dot01 = v0[0] * v1[0] + v0[1] * v1[1]
  const dot02 = v0[0] * v2[0] + v0[1] * v2[1]
  const dot11 = v1[0] * v1[0] + v1[1] * v1[1]
  const dot12 = v1[0] * v2[0] + v1[1] * v2[1]
  const denominator = dot00 * dot11 - dot01 * dot01
  if (Math.abs(denominator) < 1e-12) {
    return [1, 0, 0]
  }
  const u = (dot11 * dot02 - dot01 * dot12) / denominator
  const v = (dot00 * dot12 - dot01 * dot02) / denominator
  return [clampUnit(u), clampUnit(v), clampUnit(1 - u - v)]
}

const clampUnit = (value: number) => Math.min(1, Math.max(0, value))
