/**
 * Geometry sampling nodes ported from Blender: Sample Index, Sample Nearest, Sample Nearest
 * Surface, Sample UV Surface, Raycast, Geometry Proximity
 * (nodes/geometry/nodes/node_geo_sample_*.cc, node_geo_raycast.cc, node_geo_proximity.cc,
 * blenkernel/intern/mesh_sample.cc, geometry/intern/reverse_uv_sampler.cc).
 */
import { createField, type Field, type FieldContext } from "../fields"
import { readGeometry, readInput, readLinkedValue } from "../context"
import type { NodeContext } from "../context"
import { geometryComponents } from "../mesh"
import { domainsOf, evaluateOn, type AnyField } from "../attributeAccess"
import { fieldKindOf, isIntegerType, normalizeDataType, zeroOf, type AttrDataType, type FieldScalar } from "../attributeTypes"
import { getMeshMaps } from "../domainAdapt"
import { roundHalfAway } from "../domainAdapt"
import {
  meshTris,
  nearestEdge,
  nearestPoint,
  nearestTri,
  nearestTriCorner,
  raycastMesh,
  triangleWeights,
} from "../surfaceSample"
import type { BlenderNode, DomainName, GeoState, Vec3 } from "../types"
import { registerNode } from "./registry"
import {
  bvhFromEdges,
  bvhFromTris,
  bvhFromVerts,
  edgesNearestCallback,
  float3Positions,
  newNearest,
  trisNearestCallback,
  type BVHNearest,
  type BVHNearestCallback,
  type BVHTree,
} from "../blender/bvh"
import { readTypedField } from "./attributeNodes"

type Register = typeof registerNode

function typed(ctx: NodeContext, node: BlenderNode, name: string, type: AttrDataType): AnyField {
  const socket =
    node.inputs.find((s) => (s.identifier === name || s.name === name) && s.enabled !== false) ?? readInput(node, name)
  return readTypedField(ctx, node, socket, type)
}

function isLinked(ctx: NodeContext, node: BlenderNode, name: string) {
  return Boolean(readLinkedValue(ctx, readInput(node, name)))
}

/** Per-geometry cache for the source side of a sampling node. */
function perState<T>(compute: (state: GeoState | null) => T) {
  const cache = new WeakMap<object, T>()
  const empty = {}
  return (state: GeoState | null) => {
    const key = state ?? empty
    if (!cache.has(key)) cache.set(key, compute(state))
    return cache.get(key) as T
  }
}

/** mix3 for the engine's field kinds (bool: >= 0.5, int: rounded). */
function mix3(values: FieldScalar[], w: Vec3, kind: "float" | "bool" | "vec3", isInt: boolean): FieldScalar {
  if (kind === "vec3") {
    const out: Vec3 = [0, 0, 0]
    values.forEach((v, k) => {
      const vec = v as Vec3
      out[0] += vec[0] * w[k]
      out[1] += vec[1] * w[k]
      out[2] += vec[2] * w[k]
    })
    return out
  }
  let sum = 0
  values.forEach((v, k) => {
    sum += Number(v) * w[k]
  })
  if (kind === "bool") return sum >= 0.5
  return isInt ? roundHalfAway(sum) : sum
}

/** Per-geometry BVH trees (Mesh::bvh_verts / bvh_edges / bvh_corner_tris, PointCloud::bvh_tree). */
interface BvhCache {
  positions: Float32Array
  trees: Partial<Record<"verts" | "edges" | "tris", { tree: BVHTree | null; callback: BVHNearestCallback | null }>>
}
const bvhCache = new WeakMap<GeoState, BvhCache>()

function bvhData(state: GeoState): BvhCache {
  let data = bvhCache.get(state)
  if (!data) {
    const count = state.domains.point.count
    data = { positions: float3Positions(state.domains.point.attributes.position?.data, count), trees: {} }
    bvhCache.set(state, data)
  }
  return data
}

function bvhTree(state: GeoState, type: "verts" | "edges" | "tris") {
  const data = bvhData(state)
  let entry = data.trees[type]
  if (!entry) {
    const { positions } = data
    if (type === "verts") {
      entry = { tree: bvhFromVerts(positions, state.domains.point.count), callback: null }
    } else if (type === "edges") {
      const maps = getMeshMaps(state)
      entry = maps
        ? { tree: bvhFromEdges(positions, maps.edgeVerts, maps.edgeCount), callback: edgesNearestCallback(positions, maps.edgeVerts) }
        : { tree: null, callback: null }
    } else {
      const maps = getMeshMaps(state)
      const tris = meshTris(state).tris
      const triVerts = new Int32Array(tris.length * 3)
      if (maps) {
        for (let t = 0; t < tris.length; t += 1) {
          for (let k = 0; k < 3; k += 1) triVerts[t * 3 + k] = maps.cornerVert[tris[t][k]]
        }
      }
      entry = { tree: maps ? bvhFromTris(positions, triVerts, tris.length) : null, callback: trisNearestCallback(positions, triVerts) }
    }
    data.trees[type] = entry
  }
  return entry
}

/** BLI_bvhtree_find_nearest on the geometry's cached tree; index -1 when there is no tree. */
function bvhNearest(state: GeoState, type: "verts" | "edges" | "tris", p: Vec3): BVHNearest {
  const nearest = newNearest()
  const { tree, callback } = bvhTree(state, type)
  if (tree) tree.findNearest(p, nearest, callback)
  return nearest
}

function firstMesh(geometry: GeoState) {
  return geometryComponents(geometry).find((c) => c.kind === "mesh" && c.domains.point.count > 0) ?? null
}

export function registerSamplingFieldNodes(register: Register) {
  register("SAMPLE_INDEX", (ctx, node) => {
    const geometry = readGeometry(ctx, node, "Geometry")
    const type = normalizeDataType(node.data_type)
    const domain = String(node.domain ?? "POINT").toLowerCase() as DomainName
    const valueField = typed(ctx, node, "Value", type)
    const indexField = typed(ctx, node, "Index", "INT") as Field<number>
    const kind = fieldKindOf(type)
    const zero = zeroOf(kind)
    // find_source_component: mesh, point cloud, curve, instances.
    const order = ["mesh", "points", "curve", "instances"]
    const component =
      order
        .map((kindName) => geometryComponents(geometry).find((c) => c.kind === kindName))
        .find((c) => c && domainsOf(c).includes(domain) && c.domains[domain].count > 0) ?? null
    const values = component ? evaluateOn(valueField, component, domain) : null
    const clampIndex = Boolean(node.clamp)
    return createField(`Sample Index (${node.name})`, kind, (index, context) => {
      if (!values) return zero
      let target = Number(indexField.evaluate(index, context))
      if (clampIndex) target = Math.min(Math.max(target, 0), values.length - 1)
      if (target < 0 || target >= values.length) return zero
      return values[target]
    })
  })

  register("SAMPLE_NEAREST", (ctx, node) => {
    const geometry = readGeometry(ctx, node, "Geometry")
    const domain = String(node.domain ?? "POINT").toLowerCase() as DomainName
    const position = typed(ctx, node, "Sample Position", "FLOAT_VECTOR") as Field<Vec3>
    const source =
      geometryComponents(geometry).find((c) => c.kind === "mesh" && domainsOf(c).includes(domain) && c.domains[domain].count > 0) ??
      geometryComponents(geometry).find((c) => c.kind === "points" && domain === "point" && c.domains.point.count > 0) ??
      null
    return createField(`Sample Nearest (${node.name})`, "float", (index, context) => {
      if (!source) return 0
      const p = position.evaluate(index, context)
      if (source.kind === "points" || domain === "point") return bvhNearest(source, "verts", p).index
      if (domain === "edge") return bvhNearest(source, "edges", p).index
      const tri = bvhNearest(source, "tris", p).index
      if (tri < 0) return 0
      const face = meshTris(source).triFaces[tri]
      if (domain === "face") return face
      // Corner: the closest corner of the closest face (get_closest_mesh_corners).
      const maps = getMeshMaps(source)!
      const positions = bvhData(source).positions
      const q = [Math.fround(p[0]), Math.fround(p[1]), Math.fround(p[2])]
      let best = 0
      let bestD = 3.4028234663852886e38
      for (let c = maps.faceStart[face]; c < maps.faceStart[face + 1]; c += 1) {
        const v = maps.cornerVert[c] * 3
        const dx = Math.fround(q[0] - positions[v])
        const dy = Math.fround(q[1] - positions[v + 1])
        const dz = Math.fround(q[2] - positions[v + 2])
        const d = Math.fround(Math.fround(Math.fround(dx * dx) + Math.fround(dy * dy)) + Math.fround(dz * dz))
        if (d < bestD) {
          bestD = d
          best = c
        }
      }
      return best
    })
  })

  register("SAMPLE_NEAREST_SURFACE", (ctx, node, socketId) => {
    const geometry = readGeometry(ctx, node, "Mesh")
    const mesh = firstMesh(geometry)
    const type = normalizeDataType(node.data_type)
    const kind = fieldKindOf(type)
    const zero = zeroOf(kind)
    const valueField = typed(ctx, node, "Value", type)
    const position = typed(ctx, node, "Sample Position", "FLOAT_VECTOR") as Field<Vec3>
    const groupField = typed(ctx, node, "Group ID", "INT")
    const sampleGroup = typed(ctx, node, "Sample Group ID", "INT") as Field<number>
    const faceGroups = mesh ? (evaluateOn(groupField, mesh, "face") as number[]) : []
    const groupSet = new Set(faceGroups)
    const cornerValues = mesh && socketId !== "Is Valid" ? evaluateOn(valueField, mesh, "corner") : null
    const sample = (index: number, context: FieldContext) => {
      if (!mesh) return null
      const group = Number(sampleGroup.evaluate(index, context))
      if (!groupSet.has(group)) return null
      const p = position.evaluate(index, context)
      return nearestTri(mesh, p, (face) => faceGroups[face] === group)
    }
    if (socketId === "Is Valid") {
      return createField("Sample Nearest Surface Valid", "bool", (index, context) => sample(index, context) !== null)
    }
    return createField(`Sample Nearest Surface (${node.name})`, kind, (index, context) => {
      const hit = sample(index, context)
      if (!hit || !mesh || !cornerValues) return zero
      const w = triangleWeights(mesh, hit.index, hit.position)
      const corners = meshTris(mesh).tris[hit.index]
      return mix3(corners.map((c) => cornerValues[c]), w, kind, isIntegerType(type))
    })
  })

  register("SAMPLE_UV_SURFACE", (ctx, node, socketId) => {
    const geometry = readGeometry(ctx, node, "Mesh")
    const mesh = firstMesh(geometry)
    const type = normalizeDataType(node.data_type)
    const kind = fieldKindOf(type)
    const zero = zeroOf(kind)
    const valueField = typed(ctx, node, "Value", type)
    const uvField = typed(ctx, node, "UV Map", "FLOAT2") as Field<Vec3>
    const sampleUv = typed(ctx, node, "Sample UV", "FLOAT2") as Field<Vec3>
    const uvs = mesh ? (evaluateOn(uvField as AnyField, mesh, "corner") as Vec3[]) : []
    const cornerValues = mesh && socketId !== "Is Valid" ? evaluateOn(valueField, mesh, "corner") : null
    const lookup = (index: number, context: FieldContext): { tri: number; w: Vec3 } | null => {
      if (!mesh) return null
      const q = sampleUv.evaluate(index, context)
      const tris = meshTris(mesh).tris
      let bestDist = Infinity
      let best: { tri: number; w: Vec3 } | null = null
      const area = (a: Vec3, b: Vec3, c: Vec3) => Math.abs((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])) * 0.5
      for (let t = 0; t < tris.length; t += 1) {
        const [u0, u1, u2] = tris[t].map((c) => uvs[c]) as [Vec3, Vec3, Vec3]
        const det = (u1[1] - u2[1]) * (u0[0] - u2[0]) + (u2[0] - u1[0]) * (u0[1] - u2[1])
        if (det === 0) continue
        const w0 = ((u1[1] - u2[1]) * (q[0] - u2[0]) + (u2[0] - u1[0]) * (q[1] - u2[1])) / det
        const w1 = ((u2[1] - u0[1]) * (q[0] - u2[0]) + (u0[0] - u2[0]) * (q[1] - u2[1])) / det
        const w: Vec3 = [w0, w1, 1 - w0 - w1]
        const dist = Math.max(...w.map((x) => Math.max(-x, x - 1)))
        if (dist <= 0 && bestDist <= 0) {
          if (Math.max(dist, bestDist) < -0.00001) {
            const [b0, b1, b2] = tris[t].map((c) => uvs[c]) as [Vec3, Vec3, Vec3]
            if (area(b0, b1, b2) > 0.00001 && area(u0, u1, u2) > 0.00001) return null
          }
        }
        if (dist < bestDist) {
          bestDist = dist
          best = { tri: t, w: w.map((x) => Math.min(1, Math.max(0, x))) as Vec3 }
        }
      }
      return bestDist < 0.00001 ? best : null
    }
    if (socketId === "Is Valid") {
      return createField("Sample UV Valid", "bool", (index, context) => lookup(index, context) !== null)
    }
    return createField(`Sample UV Surface (${node.name})`, kind, (index, context) => {
      const hit = lookup(index, context)
      if (!hit || !mesh || !cornerValues) return zero
      const corners = meshTris(mesh).tris[hit.tri]
      return mix3(corners.map((c) => cornerValues[c]), hit.w, kind, isIntegerType(type))
    })
  })

  register("RAYCAST", (ctx, node, socketId) => {
    const geometry = readGeometry(ctx, node, "Target Geometry")
    const mesh = firstMesh(geometry)
    const type = normalizeDataType(node.data_type)
    const kind = fieldKindOf(type)
    const origin = typed(ctx, node, "Source Position", "FLOAT_VECTOR") as Field<Vec3>
    const direction = typed(ctx, node, "Ray Direction", "FLOAT_VECTOR") as Field<Vec3>
    const length = typed(ctx, node, "Ray Length", "FLOAT") as Field<number>
    const cast = (index: number, context: FieldContext) => {
      const maxLength = Number(length.evaluate(index, context))
      if (!mesh) return { hit: null, maxLength }
      const d = direction.evaluate(index, context)
      const len = Math.hypot(d[0], d[1], d[2])
      const dir: Vec3 = len > 0 ? [d[0] / len, d[1] / len, d[2] / len] : [0, 0, 0]
      return { hit: raycastMesh(mesh, origin.evaluate(index, context), dir, maxLength), maxLength }
    }
    switch (socketId) {
      case "Is Hit":
        return createField("Is Hit", "bool", (i, c) => cast(i, c).hit !== null)
      case "Hit Position":
        return createField("Hit Position", "vec3", (i, c) => cast(i, c).hit?.position ?? ([0, 0, 0] as Vec3))
      case "Hit Normal":
        return createField("Hit Normal", "vec3", (i, c) => cast(i, c).hit?.normal ?? ([0, 0, 0] as Vec3))
      case "Hit Distance":
        return createField("Hit Distance", "float", (i, c) => {
          const r = cast(i, c)
          return r.hit ? r.hit.distance : r.maxLength
        })
      default: {
        const zero = zeroOf(kind)
        const valueField = typed(ctx, node, "Attribute", type)
        const nearest = String(node.interpolation ?? "INTERPOLATED").toUpperCase() === "NEAREST"
        const cornerValues = mesh ? evaluateOn(valueField, mesh, "corner") : null
        return createField("Raycast Attribute", kind, (i, c) => {
          const hit = cast(i, c).hit
          if (!hit || !mesh || !cornerValues) return zero
          if (nearest) return cornerValues[nearestTriCorner(mesh, hit.tri, hit.position)]
          const w = triangleWeights(mesh, hit.tri, hit.position)
          return mix3(meshTris(mesh).tris[hit.tri].map((corner) => cornerValues[corner]), w, kind, isIntegerType(type))
        })
      }
    }
  })

  register("GEOMETRY_PROXIMITY", (ctx, node, socketId) => {
    const geometry = readGeometry(ctx, node, "Target")
    const target = String(node.target_element ?? "FACES").toUpperCase()
    const position = typed(ctx, node, "Source Position", "FLOAT_VECTOR") as Field<Vec3>
    const groupField = typed(ctx, node, "Group ID", "INT")
    const sampleGroup = typed(ctx, node, "Sample Group ID", "INT") as Field<number>
    const grouped = isLinked(ctx, node, "Group ID")
    const components = geometryComponents(geometry)
    const mesh = components.find((c) => c.kind === "mesh") ?? null
    const cloud = target === "POINTS" ? (components.find((c) => c.kind === "points") ?? null) : null
    const meshDomain: DomainName = target === "POINTS" ? "point" : target === "EDGES" ? "edge" : "face"
    const meshGroups = mesh ? (evaluateOn(groupField, mesh, meshDomain) as number[]) : []
    const cloudGroups = cloud ? (evaluateOn(groupField, cloud, "point") as number[]) : []
    const groups = new Set([...meshGroups, ...cloudGroups])
    void grouped
    const query = perState(() => new Map<number, { position: Vec3; distance: number } | null>())
    const sample = (index: number, context: FieldContext) => {
      const cache = query(context.state)
      const key = index * 8 + ["point", "edge", "face", "corner", "instance"].indexOf(context.domain)
      if (cache.has(key)) return cache.get(key)!
      const group = Number(sampleGroup.evaluate(index, context))
      let result: { position: Vec3; distance: number } | null = null
      if (groups.has(group)) {
        const p = position.evaluate(index, context)
        let best: { position: Vec3; distSq: number } | null = null
        const consider = (hit: { position: Vec3; distSq: number } | null) => {
          if (hit && (!best || hit.distSq < best.distSq)) best = hit
        }
        if (mesh) {
          if (target === "POINTS") consider(nearestPoint(mesh, p, (i) => meshGroups[i] === group))
          else if (target === "EDGES") consider(nearestEdge(mesh, p, (e) => meshGroups[e] === group))
          else consider(nearestTri(mesh, p, (f) => meshGroups[f] === group))
        }
        if (cloud) consider(nearestPoint(cloud, p, (i) => cloudGroups[i] === group))
        const found = best as { position: Vec3; distSq: number } | null
        if (found) result = { position: found.position, distance: Math.sqrt(found.distSq) }
      }
      cache.set(key, result)
      return result
    }
    if (socketId === "Is Valid") return createField("Proximity Valid", "bool", (i, c) => sample(i, c) !== null)
    if (socketId === "Distance") return createField("Proximity Distance", "float", (i, c) => sample(i, c)?.distance ?? 0)
    return createField("Proximity Position", "vec3", (i, c) => sample(i, c)?.position ?? ([0, 0, 0] as Vec3))
  })
}
