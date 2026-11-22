/**
 * UV Unwrap, Pack UV Islands and UV Tangent node executors (Blender 5.1 semantics).
 * Each returns a corner-domain field computed once per mesh and adapted to the requested domain.
 */
import { evaluateFieldArray, type NodeContext } from "../context"
import { createField, type Field } from "../fields"
import { sampleAttribute } from "../geo"
import { meshCornerNormals } from "../meshNormals"
import { calcUvTangentsExact, calcUvTangentsFast } from "../blender/mikktspace"
import { packUVs, unwrapUVs, type UnwrapMethod } from "../uvUnwrap"
import type { BlenderNode, GeoState, Vec3 } from "../types"
import { boolIn, floatIn, vec3In } from "./inputDefaults"

function menuValue(node: BlenderNode, socket: string, prop: string, fallback: string): string {
  const record = node as unknown as Record<string, unknown>
  if (typeof record[prop] === "string") return String(record[prop]).toUpperCase()
  const s = node.inputs.find((item) => item.name === socket)
  return String(s?.value ?? fallback)
    .trim()
    .replace(/[^A-Za-z0-9]+/g, "_")
    .toUpperCase()
}

const constant = <T>(field: Field<T>): T => field.evaluate(0, { state: null, domain: "point" })

/** Wraps a per-corner Float32Array (3 per corner) computation as a cached corner field. */
function cornerVectorField(label: string, compute: (mesh: GeoState) => Float32Array | null): Field<Vec3> {
  const cache = new WeakMap<GeoState, Float32Array | null>()
  return createField(label, "vec3", (index, context) => {
    const state = context.state
    if (!state || state.kind !== "mesh" || !state.topology) return [0, 0, 0] as Vec3
    let data = cache.get(state)
    if (data === undefined) {
      data = state.domains.face.count > 0 ? compute(state) : null
      cache.set(state, data)
    }
    if (!data) return [0, 0, 0] as Vec3
    if (context.domain === "corner") return [data[index * 3], data[index * 3 + 1], data[index * 3 + 2]] as Vec3
    const proxy = {
      ...state,
      domains: {
        ...state.domains,
        corner: { count: state.domains.corner.count, attributes: { __uvnode: { name: "__uvnode", kind: "vec3" as const, itemSize: 3, data } } },
      },
    }
    const value = sampleAttribute(proxy, "corner", "__uvnode", context.domain, index)
    return (Array.isArray(value) ? [value[0], value[1], value[2]] : [0, 0, 0]) as Vec3
  }) as Field<Vec3>
}

export function uvUnwrapExecutor(ctx: NodeContext, node: BlenderNode) {
  const selectionField = boolIn(ctx, node, "Selection", true)
  const seamField = boolIn(ctx, node, "Seam", false)
  const margin = Number(constant(floatIn(ctx, node, "Margin", 0.001)))
  const fillHoles = Boolean(constant(boolIn(ctx, node, "Fill Holes", true)))
  const method = menuValue(node, "Method", "method", "ANGLE_BASED") as UnwrapMethod
  return cornerVectorField("UV Unwrap", (mesh) => {
    const faces = evaluateFieldArray(selectionField, mesh.domains.face.count, mesh, "face").map(Boolean)
    if (!faces.some(Boolean)) return null
    const seams = evaluateFieldArray(seamField, mesh.domains.edge.count, mesh, "edge").map(Boolean)
    return unwrapUVs(mesh, faces, seams, { method, fillHoles, margin })
  })
}

export function uvPackExecutor(ctx: NodeContext, node: BlenderNode) {
  const selectionField = boolIn(ctx, node, "Selection", true)
  const uvField = vec3In(ctx, node, "UV", [0, 0, 0])
  const margin = Number(constant(floatIn(ctx, node, "Margin", 0.001)))
  const rotate = Boolean(constant(boolIn(ctx, node, "Rotate", true)))
  const shapeName = menuValue(node, "Method", "method", "BOUNDING_BOX")
  const shape = shapeName === "CONVEX_HULL" ? "CONVEX" : shapeName === "EXACT_SHAPE" ? "CONCAVE" : "AABB"
  const bottomLeft = constant(vec3In(ctx, node, "Bottom Left", [0, 0, 0]))
  const topRight = constant(vec3In(ctx, node, "Top Right", [1, 1, 0]))
  return cornerVectorField("Pack UV Islands", (mesh) => {
    const faces = evaluateFieldArray(selectionField, mesh.domains.face.count, mesh, "face").map(Boolean)
    if (!faces.some(Boolean)) return null
    const corners = mesh.domains.corner.count
    const uv = new Float32Array(corners * 3)
    evaluateFieldArray(uvField, corners, mesh, "corner").forEach((v, i) => {
      const value = v as Vec3
      uv[i * 3] = value[0]
      uv[i * 3 + 1] = value[1]
      uv[i * 3 + 2] = value[2]
    })
    return packUVs(mesh, faces, uv, { rotate, margin, shape, bottomLeft, topRight })
  })
}

export function uvTangentExecutor(ctx: NodeContext, node: BlenderNode) {
  const uvField = vec3In(ctx, node, "UV", [0, 0, 0])
  const method = menuValue(node, "Method", "method", "EXACT")
  return cornerVectorField("UV Tangent", (mesh) => {
    const t = mesh.topology!
    const corners = mesh.domains.corner.count
    const uvs = new Float32Array(corners * 2)
    evaluateFieldArray(uvField, corners, mesh, "corner").forEach((v, i) => {
      const value = v as Vec3
      uvs[i * 2] = value[0]
      uvs[i * 2 + 1] = value[1]
    })
    const positions = mesh.domains.point.attributes.position.data
    const out = new Float32Array(corners * 3)
    if (method === "FAST") {
      return calcUvTangentsFast({ positions, faceOffsets: t.faceOffsets, cornerVerts: t.cornerPointIndices, uvs })
    }
    const normals = meshCornerNormals(mesh)
    const cornerNormals = new Float32Array(corners * 3)
    normals.forEach((n, i) => {
      cornerNormals[i * 3] = n[0]
      cornerNormals[i * 3 + 1] = n[1]
      cornerNormals[i * 3 + 2] = n[2]
    })
    const tangents = calcUvTangentsExact({ positions, faceOffsets: t.faceOffsets, cornerVerts: t.cornerPointIndices, cornerNormals, uvs })
    for (let c = 0; c < corners; c++) {
      out[c * 3] = tangents[c * 4]
      out[c * 3 + 1] = tangents[c * 4 + 1]
      out[c * 3 + 2] = tangents[c * 4 + 2]
    }
    return out
  })
}
