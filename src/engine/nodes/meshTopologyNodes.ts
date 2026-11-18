/**
 * Mesh topology field nodes, ported from blender/source/blender/nodes/geometry/nodes
 * (node_geo_mesh_topology_*, node_geo_input_mesh_*, shortest edge paths, edge paths,
 * edges to face groups, face group boundaries).
 */
import { createField, indexField, type Field, type FieldContext } from "../fields"
import { readInput, readLinkedValue, readGeometry } from "../context"
import { evaluateOn, mapComponents, nativeDomainField, type AnyField } from "../attributeAccess"
import { getMeshMaps, type MeshMaps } from "../domainAdapt"
import { meshFaceNormals } from "../meshNormals"
import { createCurves } from "../curves"
import { createEmptyGeoState } from "../geo"
import type { FieldScalar } from "../attributeTypes"
import type { BlenderNode, DomainName, GeoState, NumericArray, Vec3 } from "../types"
import type { NodeContext } from "../context"
import { registerNode } from "./registry"
import { readTypedField } from "./attributeNodes"

const f = Math.fround

function pos(data: NumericArray | undefined, i: number): Vec3 {
  if (!data) return [0, 0, 0]
  return [Number(data[i * 3] ?? 0), Number(data[i * 3 + 1] ?? 0), Number(data[i * 3 + 2] ?? 0)]
}

function modI(i: number, n: number) {
  return ((i % n) + n) % n
}

function intInput(ctx: NodeContext, node: BlenderNode, name: string, fallback?: AnyField): Field<number> {
  const socket = readInput(node, name)
  if (fallback && socket && !socket.links.length) return fallback as Field<number>
  return readTypedField(ctx, node, socket, "INT") as Field<number>
}

function boolInput(ctx: NodeContext, node: BlenderNode, name: string): Field<boolean> {
  return readTypedField(ctx, node, readInput(node, name), "BOOLEAN") as Field<boolean>
}

function floatInput(ctx: NodeContext, node: BlenderNode, name: string): Field<number> {
  return readTypedField(ctx, node, readInput(node, name), "FLOAT") as Field<number>
}

function isLinked(ctx: NodeContext, node: BlenderNode, name: string) {
  return Boolean(readLinkedValue(ctx, readInput(node, name)))
}

/** Mesh field whose value lives on `domain` and is adapted to the evaluation domain. */
function meshField(
  label: string,
  kind: "float" | "bool" | "vec3",
  domain: DomainName,
  compute: (state: GeoState, maps: MeshMaps) => ArrayLike<FieldScalar> | null,
  isInt = false,
): AnyField {
  return nativeDomainField(
    label,
    kind,
    domain,
    (state) => {
      const maps = getMeshMaps(state)
      return maps ? compute(state, maps) : null
    },
    isInt,
  )
}

/** Mesh field that only has values on `domain` (empty elsewhere, like `return {}`). */
function domainOnlyField(label: string, domain: DomainName, compute: (state: GeoState, maps: MeshMaps) => number[]): AnyField {
  const cache = new WeakMap<GeoState, number[]>()
  return createField(label, "float", (index, context) => {
    const state = context.state
    if (!state || context.domain !== domain) return 0
    const maps = getMeshMaps(state)
    if (!maps) return 0
    let values = cache.get(state)
    if (!values) {
      values = compute(state, maps)
      cache.set(state, values)
    }
    return values[index] ?? 0
  })
}

/**
 * EvaluateAtIndexInput(index, value on `domain`): `index` is evaluated in the context,
 * values are read without interpolation; out of range -> 0.
 */
function atIndex(label: string, index: Field<number>, _domain: DomainName, values: (state: GeoState, maps: MeshMaps) => ArrayLike<number>): AnyField {
  const cache = new WeakMap<GeoState, ArrayLike<number>>()
  return createField(label, "float", (i, context) => {
    const state = context.state
    const maps = getMeshMaps(state)
    if (!state || !maps) return 0
    let data = cache.get(state)
    if (!data) {
      data = values(state, maps)
      cache.set(state, data)
    }
    const target = Number(index.evaluate(i, context))
    if (target < 0 || target >= data.length) return 0
    return Number(data[target] ?? 0)
  })
}

/**
 * Corners/edges "of" an element: the element index and sort index are evaluated in the context;
 * the group is optionally stable-sorted by weights evaluated on `weightDomain`.
 */
function sortedGroupField(
  label: string,
  elementIndex: Field<number>,
  sortIndex: Field<number>,
  weights: Field<number> | null,
  weightDomain: DomainName,
  groups: (maps: MeshMaps) => number[][],
): AnyField {
  const cache = new WeakMap<GeoState, { groups: number[][]; weights: number[] | null }>()
  return createField(label, "float", (i, context) => {
    const state = context.state
    const maps = getMeshMaps(state)
    if (!state || !maps) return 0
    let entry = cache.get(state)
    if (!entry) {
      entry = {
        groups: groups(maps),
        weights: weights ? (evaluateOn(weights as AnyField, state, weightDomain) as number[]) : null,
      }
      cache.set(state, entry)
    }
    const element = Number(elementIndex.evaluate(i, context))
    if (element < 0 || element >= entry.groups.length) return 0
    const group = entry.groups[element]
    if (group.length === 0) return 0
    const wrapped = modI(Number(sortIndex.evaluate(i, context)), group.length)
    if (!entry.weights) return group[wrapped]
    const w = entry.weights
    const order = group.map((_, k) => k)
    order.sort((a, b) => (w[group[a]] < w[group[b]] ? -1 : w[group[a]] > w[group[b]] ? 1 : a - b))
    return group[order[wrapped]]
  })
}

function faceRanges(maps: MeshMaps) {
  const out: number[][] = []
  for (let face = 0; face < maps.faceCount; face += 1) {
    const list: number[] = []
    for (let c = maps.faceStart[face]; c < maps.faceStart[face + 1]; c += 1) list.push(c)
    out.push(list)
  }
  return out
}

function faceCornerVerts(maps: MeshMaps, face: number) {
  const out: number[] = []
  for (let c = maps.faceStart[face]; c < maps.faceStart[face + 1]; c += 1) out.push(maps.cornerVert[c])
  return out
}

/** angle_normalized_v3v3 */
function angleNormalized(a: Vec3, b: Vec3) {
  const safeAsin = (x: number) => (x <= -1 ? -Math.PI / 2 : x >= 1 ? Math.PI / 2 : Math.asin(x))
  const d = a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
  if (d >= 0) {
    return f(2 * safeAsin(Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) / 2))
  }
  return f(Math.PI - 2 * safeAsin(Math.hypot(a[0] + b[0], a[1] + b[1], a[2] + b[2]) / 2))
}

/** create_edge_map: the two faces of each edge (-1 missing, -2 non-manifold). */
function edgeFaceMap(maps: MeshMaps) {
  const map = Array.from({ length: maps.edgeCount }, () => [-1, -1])
  for (let face = 0; face < maps.faceCount; face += 1) {
    for (let c = maps.faceStart[face]; c < maps.faceStart[face + 1]; c += 1) {
      const entry = map[maps.cornerEdge[c]]
      if (!entry) continue
      if (entry[0] === -1) entry[0] = face
      else if (entry[1] === -1) entry[1] = face
      else {
        entry[0] = -2
        entry[1] = -2
      }
    }
  }
  return map
}

/** Third vertex of the triangle of `face` (render triangulation) that contains edge (a, b). */
function otherVertOfEdgeTriangle(state: GeoState, maps: MeshMaps, face: number, a: number, b: number) {
  const verts = faceCornerVerts(maps, face)
  const indices = state.topology?.indices
  if (indices && verts.length > 3) {
    let tri = 0
    for (let f2 = 0; f2 < face; f2 += 1) tri += Math.max(0, maps.faceStart[f2 + 1] - maps.faceStart[f2] - 2)
    for (let t = tri; t < tri + verts.length - 2; t += 1) {
      const v = [indices[t * 3], indices[t * 3 + 1], indices[t * 3 + 2]]
      for (let k = 0; k < 3; k += 1) {
        const p = v[k]
        const q = v[(k + 1) % 3]
        if ((p === a && q === b) || (p === b && q === a)) return v[(k + 2) % 3]
      }
    }
  }
  for (let k = 0; k < verts.length; k += 1) {
    const p = verts[k]
    const q = verts[(k + 1) % verts.length]
    if ((p === a && q === b) || (p === b && q === a)) return verts[(k + 2) % verts.length]
  }
  return verts[0]
}

/** AtomicDisjointSet::calc_reduced_ids: ids ordered by first occurrence. */
function reducedIds(count: number, joins: Array<[number, number]>) {
  const parent = Array.from({ length: count }, (_, i) => i)
  const find = (x: number): number => {
    while (parent[x] !== x) {
      parent[x] = parent[parent[x]]
      x = parent[x]
    }
    return x
  }
  for (const [a, b] of joins) {
    const ra = find(a)
    const rb = find(b)
    if (ra !== rb) parent[Math.max(ra, rb)] = Math.min(ra, rb)
  }
  const ids = new Map<number, number>()
  const out: number[] = new Array(count)
  for (let i = 0; i < count; i += 1) {
    const root = find(i)
    if (!ids.has(root)) ids.set(root, ids.size)
    out[i] = ids.get(root)!
  }
  return { ids: out, count: ids.size }
}

function shortestPaths(maps: MeshMaps, endVerts: boolean[], cost: number[]) {
  const next = new Int32Array(maps.vertCount).fill(-1)
  const total = new Float64Array(maps.vertCount).fill(Number.MAX_VALUE)
  const visited = new Uint8Array(maps.vertCount)
  // Binary heap ordered by (cost, vertex) like std::priority_queue<pair<float,int>, greater>.
  const heap: Array<[number, number]> = []
  const less = (a: [number, number], b: [number, number]) => a[0] < b[0] || (a[0] === b[0] && a[1] < b[1])
  const push = (item: [number, number]) => {
    heap.push(item)
    let i = heap.length - 1
    while (i > 0) {
      const p = (i - 1) >> 1
      if (!less(heap[i], heap[p])) break
      ;[heap[i], heap[p]] = [heap[p], heap[i]]
      i = p
    }
  }
  const pop = () => {
    const top = heap[0]
    const last = heap.pop()!
    if (heap.length > 0) {
      heap[0] = last
      let i = 0
      for (;;) {
        const l = i * 2 + 1
        const r = l + 1
        let m = i
        if (l < heap.length && less(heap[l], heap[m])) m = l
        if (r < heap.length && less(heap[r], heap[m])) m = r
        if (m === i) break
        ;[heap[i], heap[m]] = [heap[m], heap[i]]
        i = m
      }
    }
    return top
  }
  endVerts.forEach((end, v) => {
    if (end) {
      total[v] = 0
      push([0, v])
    }
  })
  while (heap.length) {
    const [c, v] = pop()
    if (visited[v]) continue
    visited[v] = 1
    for (const e of maps.vertEdges[v] ?? []) {
      const a = maps.edgeVerts[e * 2]
      const n = a === v ? maps.edgeVerts[e * 2 + 1] : a
      if (visited[n]) continue
      const candidate = f(c + Math.max(0, cost[e] ?? 0))
      if (candidate < total[n]) {
        total[n] = candidate
        next[n] = v
        push([candidate, n])
      }
    }
  }
  return { next, total }
}

export function registerMeshTopologyNodes() {
  const register = registerNode

  // --- Corner / edge / face lookups ------------------------------------------------------

  register(["MESH_TOPOLOGY_CORNERS_OF_FACE", "CORNERS_OF_FACE"], (ctx, node, socketId) => {
    const faceIndex = intInput(ctx, node, "Face Index", indexField as AnyField)
    if (socketId === "Total") {
      return atIndex("Corners of Face Total", faceIndex, "face", (_s, maps) => faceRanges(maps).map((g) => g.length))
    }
    const weights = isLinked(ctx, node, "Weights") ? floatInput(ctx, node, "Weights") : null
    return sortedGroupField("Corner of Face", faceIndex, intInput(ctx, node, "Sort Index"), weights, "corner", faceRanges)
  })

  register(["MESH_TOPOLOGY_CORNERS_OF_VERTEX", "CORNERS_OF_VERTEX"], (ctx, node, socketId) => {
    const vertIndex = intInput(ctx, node, "Vertex Index", indexField as AnyField)
    if (socketId === "Total") {
      return atIndex("Corners of Vertex Total", vertIndex, "point", (_s, maps) => maps.vertCorners.map((g) => g.length))
    }
    const weights = isLinked(ctx, node, "Weights") ? floatInput(ctx, node, "Weights") : null
    return sortedGroupField("Corner of Vertex", vertIndex, intInput(ctx, node, "Sort Index"), weights, "corner", (maps) => maps.vertCorners)
  })

  register(["MESH_TOPOLOGY_CORNERS_OF_EDGE", "CORNERS_OF_EDGE"], (ctx, node, socketId) => {
    const edgeIndex = intInput(ctx, node, "Edge Index", indexField as AnyField)
    if (socketId === "Total") {
      return atIndex("Corners of Edge Total", edgeIndex, "edge", (_s, maps) => maps.edgeCorners.map((g) => g.length))
    }
    const weights = isLinked(ctx, node, "Weights") ? floatInput(ctx, node, "Weights") : null
    return sortedGroupField("Corner of Edge", edgeIndex, intInput(ctx, node, "Sort Index"), weights, "corner", (maps) => maps.edgeCorners)
  })

  register(["MESH_TOPOLOGY_EDGES_OF_VERTEX", "EDGES_OF_VERTEX"], (ctx, node, socketId) => {
    const vertIndex = intInput(ctx, node, "Vertex Index", indexField as AnyField)
    if (socketId === "Total") {
      return atIndex("Edges of Vertex Total", vertIndex, "point", (_s, maps) => maps.vertEdges.map((g) => g.length))
    }
    const weights = isLinked(ctx, node, "Weights") ? floatInput(ctx, node, "Weights") : null
    return sortedGroupField("Edge of Vertex", vertIndex, intInput(ctx, node, "Sort Index"), weights, "edge", (maps) => maps.vertEdges)
  })

  register(["MESH_TOPOLOGY_EDGES_OF_CORNER", "EDGES_OF_CORNER"], (ctx, node, socketId) => {
    const corner = intInput(ctx, node, "Corner Index", indexField as AnyField)
    if (socketId === "Previous Edge Index") {
      return atIndex("Previous Edge of Corner", corner, "corner", (_s, maps) => {
        const out: number[] = []
        for (let c = 0; c < maps.cornerCount; c += 1) {
          const face = maps.cornerFace[c]
          out.push(maps.cornerEdge[c > maps.faceStart[face] ? c - 1 : maps.faceStart[face + 1] - 1])
        }
        return out
      })
    }
    return atIndex("Next Edge of Corner", corner, "corner", (_s, maps) => maps.cornerEdge)
  })

  register(["MESH_TOPOLOGY_FACE_OF_CORNER", "FACE_OF_CORNER"], (ctx, node, socketId) => {
    const corner = intInput(ctx, node, "Corner Index", indexField as AnyField)
    if (socketId === "Index in Face") {
      return atIndex("Index in Face", corner, "corner", (_s, maps) => {
        const out: number[] = []
        for (let c = 0; c < maps.cornerCount; c += 1) out.push(c - maps.faceStart[maps.cornerFace[c]])
        return out
      })
    }
    return atIndex("Face of Corner", corner, "corner", (_s, maps) => maps.cornerFace)
  })

  register(["MESH_TOPOLOGY_VERTEX_OF_CORNER", "VERTEX_OF_CORNER"], (ctx, node) =>
    atIndex("Vertex of Corner", intInput(ctx, node, "Corner Index", indexField as AnyField), "corner", (_s, maps) => maps.cornerVert),
  )

  register("OFFSET_CORNER_IN_FACE", (ctx, node) => {
    const corner = intInput(ctx, node, "Corner Index", indexField as AnyField)
    const offset = intInput(ctx, node, "Offset")
    return createField("Offset Corner in Face", "float", (i, context: FieldContext) => {
      const maps = getMeshMaps(context.state)
      if (!maps) return 0
      const c = Number(corner.evaluate(i, context))
      if (c < 0 || c >= maps.cornerCount) return 0
      const face = maps.cornerFace[c]
      const start = maps.faceStart[face]
      const size = maps.faceStart[face + 1] - start
      return start + modI(c - start + Number(offset.evaluate(i, context)), size)
    })
  })

  // --- Mesh inputs ----------------------------------------------------------------------

  register("INPUT_MESH_EDGE_ANGLE", (_ctx, _node, socketId) => {
    const signed = socketId === "Signed Angle"
    return meshField(signed ? "Signed Angle" : "Unsigned Angle", "float", "edge", (state, maps) => {
      const positions = state.domains.point.attributes.position?.data
      const normals = meshFaceNormals(state)
      const edgeMap = edgeFaceMap(maps)
      const out: number[] = []
      for (let e = 0; e < maps.edgeCount; e += 1) {
        const [f1, f2] = edgeMap[e]
        if (f1 < 0 || f2 < 0) {
          out.push(0)
          continue
        }
        const angle = angleNormalized(normals[f1], normals[f2])
        if (!signed) {
          out.push(angle)
          continue
        }
        const a = maps.edgeVerts[e * 2]
        const b = maps.edgeVerts[e * 2 + 1]
        const pa = pos(positions, a)
        const pb = pos(positions, b)
        const center: Vec3 = [(pa[0] + pb[0]) / 2, (pa[1] + pb[1]) / 2, (pa[2] + pb[2]) / 2]
        const other = pos(positions, otherVertOfEdgeTriangle(state, maps, f2, a, b))
        const t: Vec3 = [other[0] - center[0], other[1] - center[1], other[2] - center[2]]
        const n1 = normals[f1]
        const concavity = n1[0] * t[0] + n1[1] * t[1] + n1[2] * t[2]
        out.push(angle === 0 || angle === 2 * Math.PI || concavity < 0 ? angle : -angle)
      }
      return out
    })
  })

  register("INPUT_MESH_EDGE_NEIGHBORS", () =>
    meshField("Edge Face Count", "float", "edge", (_s, maps) => maps.edgeCorners.map((c) => c.length), true),
  )

  register("INPUT_MESH_EDGE_VERTICES", (_ctx, _node, socketId) => {
    const slot = socketId === "Vertex Index 2" || socketId === "Position 2" ? 1 : 0
    if (socketId.startsWith("Position")) {
      return meshField(`Edge Position ${slot + 1}`, "vec3", "edge", (state, maps) => {
        const positions = state.domains.point.attributes.position?.data
        const out: Vec3[] = []
        for (let e = 0; e < maps.edgeCount; e += 1) out.push(pos(positions, maps.edgeVerts[e * 2 + slot]))
        return out
      })
    }
    return domainOnlyField(`Edge Vertex ${slot + 1}`, "edge", (_s, maps) => {
      const out: number[] = []
      for (let e = 0; e < maps.edgeCount; e += 1) out.push(maps.edgeVerts[e * 2 + slot])
      return out
    })
  })

  register("INPUT_MESH_FACE_AREA", () =>
    meshField("Face Area", "float", "face", (state, maps) => {
      const positions = state.domains.point.attributes.position?.data
      const out: number[] = []
      for (let face = 0; face < maps.faceCount; face += 1) {
        const verts = faceCornerVerts(maps, face).map((v) => pos(positions, v))
        if (verts.length === 3) {
          const [a, b, c] = verts
          const u: Vec3 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]]
          const w: Vec3 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]]
          out.push(f(Math.hypot(u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]) * 0.5))
          continue
        }
        const n: Vec3 = [0, 0, 0]
        let prev = verts[verts.length - 1]
        for (const curr of verts) {
          n[0] += (prev[1] - curr[1]) * (prev[2] + curr[2])
          n[1] += (prev[2] - curr[2]) * (prev[0] + curr[0])
          n[2] += (prev[0] - curr[0]) * (prev[1] + curr[1])
          prev = curr
        }
        out.push(f(Math.hypot(n[0], n[1], n[2]) * 0.5))
      }
      return out
    }),
  )

  register("INPUT_MESH_FACE_NEIGHBORS", (_ctx, _node, socketId) => {
    if (socketId === "Vertex Count") {
      return meshField("Face Vertex Count", "float", "face", (_s, maps) => faceRanges(maps).map((g) => g.length), true)
    }
    return meshField(
      "Face Neighbor Count",
      "float",
      "face",
      (_s, maps) => {
        const edgeFaces = maps.edgeCorners.map((corners) => corners.map((c) => maps.cornerFace[c]))
        const out: number[] = []
        for (let face = 0; face < maps.faceCount; face += 1) {
          const unique = new Set<number>()
          for (let c = maps.faceStart[face]; c < maps.faceStart[face + 1]; c += 1) {
            for (const other of edgeFaces[maps.cornerEdge[c]] ?? []) unique.add(other)
          }
          out.push(unique.size - 1)
        }
        return out
      },
      true,
    )
  })

  register("INPUT_MESH_VERTEX_NEIGHBORS", (_ctx, _node, socketId) =>
    socketId === "Face Count"
      ? domainOnlyField("Vertex Face Count", "point", (_s, maps) => maps.vertCorners.map((c) => c.length))
      : domainOnlyField("Vertex Edge Count", "point", (_s, maps) => {
          const counts = new Array<number>(maps.vertCount).fill(0)
          for (let e = 0; e < maps.edgeCount; e += 1) {
            counts[maps.edgeVerts[e * 2]] += 1
            counts[maps.edgeVerts[e * 2 + 1]] += 1
          }
          return counts
        }),
  )

  const islands = (maps: MeshMaps) => {
    const joins: Array<[number, number]> = []
    for (let e = 0; e < maps.edgeCount; e += 1) joins.push([maps.edgeVerts[e * 2], maps.edgeVerts[e * 2 + 1]])
    return reducedIds(maps.vertCount, joins)
  }

  register("INPUT_MESH_ISLAND", (_ctx, _node, socketId) => {
    if (socketId === "Island Count") {
      return createField("Island Count", "float", (_i, context) => {
        const maps = getMeshMaps(context.state)
        return maps ? islands(maps).count : 0
      })
    }
    return meshField("Island Index", "float", "point", (_s, maps) => islands(maps).ids, true)
  })

  register(["MESH_FACE_IS_PLANAR", "IS_FACE_PLANAR"], (ctx, node) => {
    const threshold = floatInput(ctx, node, "Threshold")
    return meshField("Is Face Planar", "bool", "face", (state, maps) => {
      const positions = state.domains.point.attributes.position?.data
      const normals = meshFaceNormals(state)
      const thresholds = evaluateOn(threshold as AnyField, state, "face").map(Number)
      const out: boolean[] = []
      for (let face = 0; face < maps.faceCount; face += 1) {
        const verts = faceCornerVerts(maps, face)
        if (verts.length <= 3) {
          out.push(true)
          continue
        }
        const n = normals[face]
        let min = Infinity
        let max = -Infinity
        for (const v of verts) {
          const p = pos(positions, v)
          const d = f(n[0] * p[0] + n[1] * p[1] + n[2] * p[2])
          min = Math.min(min, d)
          max = Math.max(max, d)
        }
        out.push(f(max - min) < f(thresholds[face] / 2))
      }
      return out
    })
  })

  // --- Paths ------------------------------------------------------------------------------

  register(["INPUT_SHORTEST_EDGE_PATHS", "SHORTEST_EDGE_PATHS"], (ctx, node, socketId) => {
    const endField = boolInput(ctx, node, "End Vertex")
    const costField = floatInput(ctx, node, "Edge Cost")
    const compute = (state: GeoState, maps: MeshMaps) => {
      const ends = evaluateOn(endField as AnyField, state, "point").map(Boolean)
      const cost = evaluateOn(costField as AnyField, state, "edge").map(Number)
      return { ends, ...shortestPaths(maps, ends, cost) }
    }
    if (socketId === "Total Cost") {
      return meshField("Total Cost", "float", "point", (state, maps) => {
        const { ends, total } = compute(state, maps)
        if (!ends.some(Boolean)) return new Array<number>(maps.vertCount).fill(0)
        return Array.from(total, (v) => (v === Number.MAX_VALUE ? 0 : v))
      })
    }
    return meshField(
      "Next Vertex Index",
      "float",
      "point",
      (state, maps) => {
        const { ends, next } = compute(state, maps)
        if (!ends.some(Boolean)) return Array.from({ length: maps.vertCount }, (_, i) => i)
        return Array.from(next, (v, i) => (v === -1 ? i : v))
      },
      true,
    )
  })

  register("EDGE_PATHS_TO_SELECTION", (ctx, node) => {
    const startField = boolInput(ctx, node, "Start Vertices")
    const nextField = readTypedField(ctx, node, readInput(node, "Next Vertex Index"), "INT")
    return meshField("Edge Paths Selection", "bool", "edge", (state, maps) => {
      const starts = evaluateOn(startField as AnyField, state, "point").map(Boolean)
      const next = evaluateOn(nextField, state, "point").map(Number)
      if (!starts.some(Boolean)) return null
      const selected = new Array<boolean>(maps.vertCount).fill(false)
      starts.forEach((start, vert) => {
        if (!start) return
        for (let current = vert; !selected[current]; current = next[current]) {
          if (current < 0 || current >= maps.vertCount) break
          selected[current] = true
        }
      })
      const out: boolean[] = []
      for (let e = 0; e < maps.edgeCount; e += 1) {
        const a = maps.edgeVerts[e * 2]
        const b = maps.edgeVerts[e * 2 + 1]
        out.push(selected[a] && selected[b] && (a === next[b] || b === next[a]))
      }
      return out
    })
  })

  register("EDGE_PATHS_TO_CURVES", (ctx, node) => {
    const geometry = readGeometry(ctx, node, "Mesh")
    const startField = boolInput(ctx, node, "Start Vertices")
    const nextField = readTypedField(ctx, node, readInput(node, "Next Vertex Index"), "INT")
    return mapComponents(geometry, (component) => {
      const maps = getMeshMaps(component)
      if (!maps) return component.kind === "instances" ? component : createEmptyGeoState(node.name)
      const starts = evaluateOn(startField as AnyField, component, "point").map(Boolean)
      const next = evaluateOn(nextField, component, "point").map(Number)
      const vertIndices: number[] = []
      const counts: number[] = []
      const visited = new Array<boolean>(maps.vertCount).fill(false)
      starts.forEach((start, first) => {
        if (!start) return
        const second = next[first]
        if (first === second || second < 0 || second >= maps.vertCount) return
        const begin = vertIndices.length
        let current = first
        while (!visited[current]) {
          visited[current] = true
          vertIndices.push(current)
          const n = next[current]
          if (n < 0 || n >= maps.vertCount) break
          current = n
        }
        for (let k = begin; k < vertIndices.length; k += 1) visited[vertIndices[k]] = false
        counts.push(vertIndices.length - begin)
      })
      if (vertIndices.length === 0) return createEmptyGeoState(node.name)
      const positions = component.domains.point.attributes.position?.data
      const flat = new Float32Array(vertIndices.length * 3)
      vertIndices.forEach((v, k) => flat.set(pos(positions, v), k * 3))
      const curves = createCurves(node.name, counts.map((count) => ({ count, cyclic: false })), flat)
      for (const [name, attribute] of Object.entries(component.domains.point.attributes)) {
        if (name === "position") continue
        const size = attribute.itemSize
        const Ctor = attribute.data.constructor as new (n: number) => NumericArray
        const data = new Ctor(vertIndices.length * size)
        vertIndices.forEach((v, k) => {
          for (let s = 0; s < size; s += 1) data[k * size + s] = attribute.data[v * size + s]
        })
        curves.domains.point.attributes[name] = { ...attribute, data }
      }
      return curves
    })
  })

  // --- Face groups ----------------------------------------------------------------------------

  register("EDGES_TO_FACE_GROUPS", (ctx, node) => {
    const boundaryField = boolInput(ctx, node, "Boundary Edges")
    return meshField(
      "Face Group ID",
      "float",
      "face",
      (state, maps) => {
        const boundary = evaluateOn(boundaryField as AnyField, state, "edge").map(Boolean)
        const joins: Array<[number, number]> = []
        for (let e = 0; e < maps.edgeCount; e += 1) {
          if (boundary[e]) continue
          const faces = (maps.edgeCorners[e] ?? []).map((c) => maps.cornerFace[c])
          for (let k = 1; k < faces.length; k += 1) joins.push([faces[0], faces[k]])
        }
        return reducedIds(maps.faceCount, joins).ids
      },
      true,
    )
  })

  register(["MESH_FACE_GROUP_BOUNDARIES", "MESH_FACE_SET_BOUNDARIES"], (ctx, node) => {
    const socket = readInput(node, "Face Group ID") ?? readInput(node, "Face Set")
    const linked = Boolean(readLinkedValue(ctx, socket))
    const groupField = readTypedField(ctx, node, socket, "INT")
    return meshField("Face Group Boundaries", "bool", "edge", (state, maps) => {
      if (!linked) return null
      const groups = evaluateOn(groupField, state, "face").map(Number)
      const out = new Array<boolean>(maps.edgeCount).fill(false)
      for (let e = 0; e < maps.edgeCount; e += 1) {
        const faces = (maps.edgeCorners[e] ?? []).map((c) => maps.cornerFace[c])
        out[e] = faces.some((face) => groups[face] !== groups[faces[0]])
      }
      return out
    })
  })
}
