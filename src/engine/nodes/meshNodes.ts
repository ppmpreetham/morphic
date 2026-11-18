/**
 * Mesh operation nodes. Every operation runs on the real meshes of the input and inside
 * instances (geometry::foreach_real_geometry), like Blender. Additional node families are
 * registered from registerMeshOpsNodes() and registerElementNodes().
 */
import { foreachRealGeometry, realizeInstancesBlender } from "../componentOps"
import { cloneGeoState, createCurveGeometry } from "../geo"
import { boolField, createField, floatField, namedAttributeField, positionField, type Field } from "../fields"
import {
  emptyFieldContext,
  evaluateFieldArray,
  pushSelectionDebug,
  readGeometry,
  readInput,
  readLinkedValue,
  readStringValue,
  type NodeContext,
} from "../context"
import { getAdjacency } from "../topology"
import { subdivideMeshBlender } from "../meshSubdiv"
import { isFieldValue } from "../values"
import type { BlenderNode, DomainName, GeoState, Vec3 } from "../types"
import { registerNode } from "./registry"
import { registerMeshOpsNodes } from "./meshOpsNodes"
import { registerElementNodes } from "./elementNodes"
import { boolIn, floatIn, hasInput, vec3In } from "./inputDefaults"
import { dualMeshExact } from "../meshDual"
import { flipFacesBlender, scaleElementsBlender, splitEdgesBlender } from "../meshEdit"
import { extrudeEdges, extrudeFaceRegions, extrudeFacesIndividual, extrudeVertices } from "../meshExtrude"
import { facesOf, faceNormals, positionsOf, vertexNormals } from "../meshOps"

type AnyField = Field<boolean | number | Vec3>

function pointAt(positions: { data: ArrayLike<number> } | undefined, index: number): Vec3 {
  if (!positions) return [0, 0, 0]
  return [Number(positions.data[index * 3] ?? 0), Number(positions.data[index * 3 + 1] ?? 0), Number(positions.data[index * 3 + 2] ?? 0)]
}

function findUvAttribute(state: GeoState, uvMap: string) {
  for (const candidate of [uvMap, "uv_map", "UVMap", "uv"]) {
    if (!candidate) continue
    const found = state.domains.corner.attributes[candidate]
    if (found) return found
  }
  return null
}

function readNextVertexField(ctx: NodeContext, node: BlenderNode): AnyField {
  const socket = readInput(node, "Next Vertex Index")
  const link = socket?.links[0]
  if (!link) return floatField(-1)
  const linked = ctx.evaluateOutput(link.node, link.socket)
  return isFieldValue(linked) ? (linked as AnyField) : floatField(-1)
}

function normalizeVec3(v: Vec3): Vec3 {
  const length = Math.hypot(v[0], v[1], v[2])
  return length > 0 ? [v[0] / length, v[1] / length, v[2] / length] : [0, 0, 0]
}

/** Applies `fn` to every real mesh of the input, recursing into instances. */
function perMesh(geometry: GeoState, fn: (mesh: GeoState) => GeoState | undefined): GeoState {
  return foreachRealGeometry(geometry, (set) => {
    if (set.mesh && set.mesh.topology) set.mesh = fn(set.mesh)
  })
}

function extrude(ctx: NodeContext, node: BlenderNode, mesh: GeoState): GeoState {
  const mode = String(node.mode ?? "FACES").toUpperCase()
  const domain: DomainName = mode === "VERTICES" ? "point" : mode === "EDGES" ? "edge" : "face"
  const count = mesh.domains[domain].count
  const selection = evaluateFieldArray(boolIn(ctx, node, "Selection", true), count, mesh, domain).map(Boolean)
  pushSelectionDebug(ctx, node, domain, selection)
  const offsetSocket = readInput(node, "Offset")
  let offsets: Vec3[]
  if (offsetSocket && offsetSocket.name === "Offset" && offsetSocket.links.length > 0) {
    offsets = evaluateFieldArray(vec3In(ctx, node, "Offset", [0, 0, 0]), count, mesh, domain) as Vec3[]
  } else {
    // The implicit Offset is the Normal field on the extruded domain.
    const positions = positionsOf(mesh)
    const faces = facesOf(mesh)
    const normals = faceNormals(positions, faces)
    const pointNormals = vertexNormals(positions, faces, normals).map((normal, index) =>
      Math.hypot(...normal) === 0 || !Number.isFinite(normal[0]) ? normalizeVec3(positions[index]) : normal,
    )
    const edges = mesh.topology!.edgePointIndices
    offsets =
      domain === "face"
        ? normals
        : domain === "edge"
          ? Array.from({ length: mesh.domains.edge.count }, (_, e) => {
              const a = pointNormals[edges[e * 2]]
              const b = pointNormals[edges[e * 2 + 1]]
              return normalizeVec3([a[0] + b[0], a[1] + b[1], a[2] + b[2]])
            })
          : pointNormals
  }
  const scales = evaluateFieldArray(floatIn(ctx, node, "Offset Scale", 1), count, mesh, domain)
  const scaled = offsets.map((offset, index) => {
    const scale = Number(scales[index] ?? 1)
    return [offset[0] * scale, offset[1] * scale, offset[2] * scale] as Vec3
  })
  if (mode === "VERTICES") return extrudeVertices(mesh, selection, scaled)
  if (mode === "EDGES") return extrudeEdges(mesh, selection, scaled)
  const individual = hasInput(node, "Individual") ? boolIn(ctx, node, "Individual", true).evaluate(0, emptyFieldContext()) : true
  return individual ? extrudeFacesIndividual(mesh, selection, scaled) : extrudeFaceRegions(mesh, selection, scaled)
}

export function registerMeshNodes() {
  registerMeshOpsNodes()
  registerElementNodes()
  const register = registerNode

  register("FLIP_FACES", (ctx, node) =>
    perMesh(readGeometry(ctx, node, "Mesh"), (mesh) => {
      const selection = evaluateFieldArray(boolIn(ctx, node, "Selection", true), mesh.domains.face.count, mesh, "face").map(Boolean)
      pushSelectionDebug(ctx, node, "face", selection)
      return flipFacesBlender(mesh, selection)
    }),
  )

  register("EDGE_SPLIT", (ctx, node) =>
    perMesh(readGeometry(ctx, node, "Mesh"), (mesh) => {
      const selection = evaluateFieldArray(boolIn(ctx, node, "Selection", true), mesh.domains.edge.count, mesh, "edge").map(Boolean)
      pushSelectionDebug(ctx, node, "edge", selection)
      return splitEdgesBlender(mesh, selection)
    }),
  )

  register("MESH_SUBDIVIDE", (ctx, node) => {
    const level = Math.max(0, Math.round(floatIn(ctx, node, "Level", 1).evaluate(0, emptyFieldContext())))
    const geometry = readGeometry(ctx, node, "Mesh")
    if (level === 0) return geometry
    return perMesh(geometry, (mesh) => subdivideMeshBlender(mesh, { level, smooth: false }))
  })

  register("DUAL_MESH", (ctx, node) => {
    const keepBoundaries = boolIn(ctx, node, "Keep Boundaries", false).evaluate(0, emptyFieldContext())
    return perMesh(readGeometry(ctx, node, "Mesh"), (mesh) => dualMeshExact(mesh, keepBoundaries))
  })

  register("EXTRUDE_MESH", (ctx, node, socketId) => {
    if (socketId === "Top") return namedAttributeField("__extrude_top", boolField(false))
    if (socketId === "Side") return namedAttributeField("__extrude_side", boolField(false))
    return perMesh(readGeometry(ctx, node, "Mesh"), (mesh) => extrude(ctx, node, mesh))
  })

  register("SCALE_ELEMENTS", (ctx, node, socketId) => {
    if (socketId === "Group ID") {
      const linked = readLinkedValue(ctx, readInput(node, "Group ID"))
      return linked && isFieldValue(linked) ? linked : floatField(0)
    }
    const domain: DomainName = String(node.domain ?? "FACE").toUpperCase() === "EDGE" ? "edge" : "face"
    const centerSocket = readInput(node, "Center")
    const centerField =
      centerSocket && centerSocket.name === "Center" && centerSocket.links.length > 0 ? vec3In(ctx, node, "Center", [0, 0, 0]) : positionField
    const scaleMode = node.inputs.find((socket) => socket.name === "Scale Mode")?.value ?? node.scale_mode ?? "UNIFORM"
    const singleAxis = String(scaleMode).toUpperCase().replace(/\s+/g, "_") !== "UNIFORM"
    return perMesh(readGeometry(ctx, node, "Geometry"), (mesh) => {
      const count = mesh.domains[domain].count
      const selection = evaluateFieldArray(boolIn(ctx, node, "Selection", true), count, mesh, domain).map(Boolean)
      pushSelectionDebug(ctx, node, domain, selection)
      return scaleElementsBlender(
        mesh,
        domain,
        selection,
        evaluateFieldArray(floatIn(ctx, node, "Scale", 1), count, mesh, domain).map(Number),
        evaluateFieldArray(centerField, count, mesh, domain) as Vec3[],
        singleAxis ? (evaluateFieldArray(vec3In(ctx, node, "Axis", [1, 0, 0]), count, mesh, domain) as Vec3[]) : null,
      )
    })
  })

  register("UV_TANGENT", () => createField("UV Tangent", "vec3", () => [1, 0, 0] as Vec3))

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
    const startField = boolIn(ctx, node, "Start Vertices", false)
    return createField("Edge Path Selection", "bool", (index, context) => {
      if (startField.evaluate(index, context)) {
        return true
      }
      const next = Number(paths.evaluate(index, context))
      return next >= 0 && next !== index
    })
  })

  register("EDGE_PATHS_TO_CURVES", (ctx, node) => {
    const mesh = realizeInstancesBlender(readGeometry(ctx, node, "Mesh"))
    const nextVertex = readNextVertexField(ctx, node)
    if (mesh.kind !== "mesh" || !mesh.topology) {
      return createCurveGeometry(`${node.name} Curves`, [])
    }
    const adj = getAdjacency(mesh)
    const starts = evaluateFieldArray(
      boolIn(ctx, node, "Start Vertices", false),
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
