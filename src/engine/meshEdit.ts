/**
 * Topology-editing mesh operators ported from Blender (flip faces, split edges, scale
 * elements, bounding box). Operate on the native n-gon mesh from mesh.ts.
 */
import { buildMesh, createCubeMesh, triangulateFaces } from "./mesh"
import { cornerEdgesOf, gatherDomain } from "./meshOps"
import type { GeoState, GeometryTopology, Vec3 } from "./types"

function faceRange(topology: GeometryTopology, face: number) {
  const start = topology.faceOffsets[face]
  const end =
    face + 1 < topology.faceOffsets.length ? topology.faceOffsets[face + 1] : topology.cornerPointIndices.length
  return [start, end] as const
}

function identity(count: number) {
  return Array.from({ length: count }, (_, i) => i)
}

export function cloneMesh(mesh: GeoState): GeoState {
  const topology = mesh.topology!
  const copy = buildMesh(mesh.label, {
    positions: mesh.domains.point.attributes.position.data,
    edges: topology.edgePointIndices,
    faceOffsets: topology.faceOffsets,
    cornerVerts: topology.cornerPointIndices,
    cornerEdges: cornerEdgesOf(mesh),
  })
  for (const domain of ["point", "edge", "face", "corner"] as const) {
    gatherDomain(copy, mesh, domain, identity(mesh.domains[domain].count))
  }
  copy.metadata = {
    ...mesh.metadata,
    captured: mesh.metadata.captured.slice(),
    sourceNodes: mesh.metadata.sourceNodes.slice(),
  }
  return copy
}

/** BKE mesh_flip_faces: reverse every corner but the first; corner edges shift by one. */
export function flipFacesBlender(mesh: GeoState, selection: boolean[]): GeoState {
  if (mesh.kind !== "mesh" || !mesh.topology) return mesh
  const result = cloneMesh(mesh)
  const topology = result.topology!
  const verts = topology.cornerPointIndices
  const edges = topology.cornerEdgeIndices!
  const cornerAttributes = Object.values(result.domains.corner.attributes)
  for (let face = 0; face < topology.faceOffsets.length; face += 1) {
    if (!selection[face]) continue
    const [start, end] = faceRange(topology, face)
    for (let a = start + 1, b = end - 1; a < b; a += 1, b -= 1) {
      ;[verts[a], verts[b]] = [verts[b], verts[a]]
      ;[edges[a - 1], edges[b]] = [edges[b], edges[a - 1]]
      for (const attribute of cornerAttributes) {
        for (let c = 0; c < attribute.itemSize; c += 1) {
          const ia = a * attribute.itemSize + c
          const ib = b * attribute.itemSize + c
          const tmp = attribute.data[ia]
          attribute.data[ia] = attribute.data[ib]
          attribute.data[ib] = tmp
        }
      }
    }
  }
  topology.indices = triangulateFaces(result.domains.point.attributes.position.data, topology.faceOffsets, verts)
  return result
}

/** Blender's Split Edges: corners around a vertex stay joined only across unsplit edges. */
export function splitEdgesBlender(mesh: GeoState, splitSelection: boolean[]): GeoState {
  if (mesh.kind !== "mesh" || !mesh.topology) return mesh
  const topology = mesh.topology
  const vertCount = mesh.domains.point.count
  const edgeCount = mesh.domains.edge.count
  const cornerCount = topology.cornerPointIndices.length
  const cornerEdges = cornerEdgesOf(mesh)
  const cornerVerts = topology.cornerPointIndices
  const prevCorner = new Uint32Array(cornerCount)
  const nextCorner = new Uint32Array(cornerCount)
  for (let face = 0; face < topology.faceOffsets.length; face += 1) {
    const [start, end] = faceRange(topology, face)
    for (let c = start; c < end; c += 1) {
      prevCorner[c] = c === start ? end - 1 : c - 1
      nextCorner[c] = c + 1 === end ? start : c + 1
    }
  }

  const parent = Int32Array.from({ length: cornerCount }, (_, i) => i)
  const find = (x: number): number => {
    while (parent[x] !== x) {
      parent[x] = parent[parent[x]]
      x = parent[x]
    }
    return x
  }
  const union = (a: number, b: number) => {
    const ra = find(a)
    const rb = find(b)
    if (ra !== rb) parent[Math.max(ra, rb)] = Math.min(ra, rb)
  }
  // Corners at the same vertex that touch the same unsplit edge belong together.
  const edgeVertCorners = new Map<number, number>()
  for (let c = 0; c < cornerCount; c += 1) {
    for (const edge of [cornerEdges[c], cornerEdges[prevCorner[c]]]) {
      if (splitSelection[edge]) continue
      const key = edge * 0x100000000 + cornerVerts[c]
      const first = edgeVertCorners.get(key)
      if (first === undefined) edgeVertCorners.set(key, c)
      else union(first, c)
    }
  }

  // mesh_split_edges.cc: per vertex, corner groups are ordered by their first corner; the
  // last group keeps the original vertex, the others get new vertices in vertex order.
  const vertCorners: number[][] = Array.from({ length: vertCount }, () => [])
  for (let c = 0; c < cornerCount; c += 1) vertCorners[cornerVerts[c]].push(c)
  const vertSources = identity(vertCount)
  const newCornerVerts = new Uint32Array(cornerCount)
  for (let v = 0; v < vertCount; v += 1) {
    const roots: number[] = []
    for (const c of vertCorners[v]) {
      const root = find(c)
      if (!roots.includes(root)) roots.push(root)
    }
    const target = new Map<number, number>()
    roots.forEach((root, g) => {
      if (g === roots.length - 1) {
        target.set(root, v)
      } else {
        target.set(root, vertSources.length)
        vertSources.push(v)
      }
    })
    for (const c of vertCorners[v]) newCornerVerts[c] = target.get(find(c))!
  }

  const edgeSources = identity(edgeCount)
  const newEdges = Array.from(topology.edgePointIndices)
  const edgeUsed = new Uint8Array(edgeCount)
  const newCornerEdges = new Uint32Array(cornerCount)
  for (let c = 0; c < cornerCount; c += 1) {
    const edge = cornerEdges[c]
    const a = newCornerVerts[c]
    const b = newCornerVerts[nextCorner[c]]
    if (!edgeUsed[edge]) {
      edgeUsed[edge] = 1
      newEdges[edge * 2] = a
      newEdges[edge * 2 + 1] = b
      newCornerEdges[c] = edge
    } else if (splitSelection[edge]) {
      newCornerEdges[c] = newEdges.length / 2
      edgeSources.push(edge)
      newEdges.push(a, b)
    } else {
      newCornerEdges[c] = edge
    }
  }

  const positions = mesh.domains.point.attributes.position.data
  const newPositions = new Float32Array(vertSources.length * 3)
  vertSources.forEach((source, i) => newPositions.set(positions.subarray(source * 3, source * 3 + 3), i * 3))
  const result = buildMesh(mesh.label, {
    positions: newPositions,
    edges: newEdges,
    faceOffsets: topology.faceOffsets,
    cornerVerts: newCornerVerts,
    cornerEdges: newCornerEdges,
  })
  gatherDomain(result, mesh, "point", vertSources)
  gatherDomain(result, mesh, "edge", edgeSources)
  gatherDomain(result, mesh, "face", identity(mesh.domains.face.count))
  gatherDomain(result, mesh, "corner", identity(cornerCount))
  result.metadata = { ...mesh.metadata }
  return result
}

/**
 * Scale Elements (face/edge domain). Selected elements sharing vertices form
 * islands; each island scales around the mean of its elements' Center values
 * by the mean of their Scale values.
 */
export function scaleElementsBlender(
  mesh: GeoState,
  domain: "face" | "edge",
  selection: boolean[],
  scales: number[],
  centers: Vec3[],
  axes: Vec3[] | null,
): GeoState {
  if (mesh.kind !== "mesh" || !mesh.topology) return mesh
  const result = cloneMesh(mesh)
  const topology = result.topology!
  const vertCount = result.domains.point.count
  const elemVerts = (elem: number): number[] => {
    if (domain === "edge") return [topology.edgePointIndices[elem * 2], topology.edgePointIndices[elem * 2 + 1]]
    const [start, end] = faceRange(topology, elem)
    return Array.from(topology.cornerPointIndices.subarray(start, end))
  }
  const parent = Int32Array.from({ length: vertCount }, (_, i) => i)
  const find = (x: number): number => {
    while (parent[x] !== x) {
      parent[x] = parent[parent[x]]
      x = parent[x]
    }
    return x
  }
  const count = result.domains[domain].count
  for (let e = 0; e < count; e += 1) {
    if (!selection[e]) continue
    const verts = elemVerts(e)
    for (let i = 1; i < verts.length; i += 1) {
      const a = find(verts[0])
      const b = find(verts[i])
      if (a !== b) parent[Math.max(a, b)] = Math.min(a, b)
    }
  }
  const islands = new Map<number, { elems: number[]; verts: Set<number> }>()
  for (let e = 0; e < count; e += 1) {
    if (!selection[e]) continue
    const verts = elemVerts(e)
    const root = find(verts[0])
    const island = islands.get(root) ?? { elems: [], verts: new Set<number>() }
    island.elems.push(e)
    verts.forEach((v) => island.verts.add(v))
    islands.set(root, island)
  }
  const positions = result.domains.point.attributes.position.data
  for (const { elems, verts } of islands.values()) {
    const n = elems.length
    const scale = elems.reduce((sum, e) => sum + scales[e], 0) / n
    const center: Vec3 = [0, 0, 0]
    for (const e of elems) {
      center[0] += centers[e][0] / n
      center[1] += centers[e][1] / n
      center[2] += centers[e][2] / n
    }
    let axis: Vec3 | null = null
    if (axes) {
      const sum: Vec3 = [0, 0, 0]
      for (const e of elems) {
        sum[0] += axes[e][0]
        sum[1] += axes[e][1]
        sum[2] += axes[e][2]
      }
      const len = Math.hypot(sum[0], sum[1], sum[2]) || 1
      axis = [sum[0] / len, sum[1] / len, sum[2] / len]
    }
    for (const v of verts) {
      const d: Vec3 = [positions[v * 3] - center[0], positions[v * 3 + 1] - center[1], positions[v * 3 + 2] - center[2]]
      if (axis) {
        const along = (d[0] * axis[0] + d[1] * axis[1] + d[2] * axis[2]) * (scale - 1)
        positions[v * 3] = center[0] + d[0] + axis[0] * along
        positions[v * 3 + 1] = center[1] + d[1] + axis[1] * along
        positions[v * 3 + 2] = center[2] + d[2] + axis[2] * along
      } else {
        positions[v * 3] = center[0] + d[0] * scale
        positions[v * 3 + 1] = center[1] + d[1] * scale
        positions[v * 3 + 2] = center[2] + d[2] * scale
      }
    }
  }
  return result
}

/** Bounding Box node: Blender builds create_cuboid_mesh(max - min, 2, 2, 2) at the center. */
export function boundingBoxMesh(label: string, min: Vec3, max: Vec3): GeoState {
  const size: Vec3 = [max[0] - min[0], max[1] - min[1], max[2] - min[2]]
  const mesh = createCubeMesh(label, size, 2, 2, 2)
  const center: Vec3 = [(min[0] + max[0]) / 2, (min[1] + max[1]) / 2, (min[2] + max[2]) / 2]
  const data = mesh.domains.point.attributes.position?.data
  for (let i = 0; data && i < mesh.domains.point.count; i += 1) {
    data[i * 3] += center[0]
    data[i * 3 + 1] += center[1]
    data[i * 3 + 2] += center[2]
  }
  return mesh
}

