/**
 * Blender mesh maps + attribute domain interpolation.
 * Port of blenkernel/intern/mesh_attributes.cc (adapt_mesh_domain_*) with the
 * DefaultMixer semantics of BKE_attribute_math.hh.
 */
import type { AttributeBuffer, DomainName, GeoState, Vec3 } from "./types"

export interface MeshMaps {
  vertCount: number
  edgeCount: number
  faceCount: number
  cornerCount: number
  /** Face corner offsets, length faceCount + 1. */
  faceStart: Uint32Array
  cornerVert: Uint32Array
  cornerEdge: Uint32Array
  cornerFace: Uint32Array
  edgeVerts: Uint32Array
  /** Corners using each vertex, ascending (same face order as Blender's vert_to_face_map). */
  vertCorners: number[][]
  /** Edges using each vertex, ascending. */
  vertEdges: number[][]
  /** Corners whose corner_edge is the edge, ascending. */
  edgeCorners: number[][]
  /** Vertices not used by any edge (Blender's loose_verts). */
  looseVert: Uint8Array
  /** Edges not used by any face (Blender's loose_edges). */
  looseEdge: Uint8Array
}

const mapsCache = new WeakMap<GeoState, MeshMaps>()

function edgeKey(a: number, b: number) {
  return a < b ? a * 0x100000000 + b : b * 0x100000000 + a
}

function deriveCornerEdges(faceStart: Uint32Array, cornerVert: Uint32Array, edgeVerts: Uint32Array) {
  const lookup = new Map<number, number>()
  for (let e = 0; e * 2 + 1 < edgeVerts.length; e += 1) {
    const key = edgeKey(edgeVerts[e * 2], edgeVerts[e * 2 + 1])
    if (!lookup.has(key)) lookup.set(key, e)
  }
  const result = new Uint32Array(cornerVert.length)
  for (let f = 0; f + 1 < faceStart.length; f += 1) {
    const start = faceStart[f]
    const end = faceStart[f + 1]
    for (let c = start; c < end; c += 1) {
      result[c] = lookup.get(edgeKey(cornerVert[c], cornerVert[c + 1 < end ? c + 1 : start])) ?? 0
    }
  }
  return result
}

/** Blender-style mesh topology maps, cached per GeoState. Null for non-mesh geometry. */
export function getMeshMaps(state: GeoState | null | undefined): MeshMaps | null {
  const topology = state?.topology
  if (!state || !topology || state.kind !== "mesh") return null
  const cached = mapsCache.get(state)
  if (cached && cached.cornerVert === topology.cornerPointIndices && cached.edgeVerts === topology.edgePointIndices) {
    return cached
  }

  const vertCount = state.domains.point.count
  const cornerVert = topology.cornerPointIndices
  const cornerCount = cornerVert.length
  const faceCount = topology.faceOffsets.length
  const faceStart = new Uint32Array(faceCount + 1)
  faceStart.set(topology.faceOffsets)
  faceStart[faceCount] = cornerCount
  const edgeVerts = topology.edgePointIndices
  const edgeCount = Math.floor(edgeVerts.length / 2)
  const cornerEdge =
    topology.cornerEdgeIndices && topology.cornerEdgeIndices.length === cornerCount
      ? topology.cornerEdgeIndices
      : deriveCornerEdges(faceStart, cornerVert, edgeVerts)

  const cornerFace = new Uint32Array(cornerCount)
  for (let f = 0; f < faceCount; f += 1) {
    for (let c = faceStart[f]; c < faceStart[f + 1]; c += 1) cornerFace[c] = f
  }
  const vertCorners: number[][] = Array.from({ length: vertCount }, () => [])
  const vertEdges: number[][] = Array.from({ length: vertCount }, () => [])
  const edgeCorners: number[][] = Array.from({ length: edgeCount }, () => [])
  const looseVert = new Uint8Array(vertCount).fill(1)
  const looseEdge = new Uint8Array(edgeCount).fill(1)
  for (let c = 0; c < cornerCount; c += 1) {
    vertCorners[cornerVert[c]]?.push(c)
    const e = cornerEdge[c]
    if (e < edgeCount) {
      edgeCorners[e].push(c)
      looseEdge[e] = 0
    }
  }
  for (let e = 0; e < edgeCount; e += 1) {
    const a = edgeVerts[e * 2]
    const b = edgeVerts[e * 2 + 1]
    vertEdges[a]?.push(e)
    if (b !== a) vertEdges[b]?.push(e)
    looseVert[a] = 0
    looseVert[b] = 0
  }

  const maps: MeshMaps = {
    vertCount,
    edgeCount,
    faceCount,
    cornerCount,
    faceStart,
    cornerVert,
    cornerEdge,
    cornerFace,
    edgeVerts,
    vertCorners,
    vertEdges,
    edgeCorners,
    looseVert,
    looseEdge,
  }
  mapsCache.set(state, maps)
  return maps
}

export function faceCornerNext(maps: MeshMaps, corner: number) {
  const face = maps.cornerFace[corner]
  return corner + 1 < maps.faceStart[face + 1] ? corner + 1 : maps.faceStart[face]
}

export function faceCornerPrev(maps: MeshMaps, corner: number) {
  const face = maps.cornerFace[corner]
  return corner > maps.faceStart[face] ? corner - 1 : maps.faceStart[face + 1] - 1
}

/** "bool" mixes with Blender's boolean rules, "int" rounds (std::round), "float" averages. */
export type MixTag = "bool" | "int" | "float"
export type MeshDomain = "point" | "edge" | "face" | "corner"

export function isMeshDomain(domain: string): domain is MeshDomain {
  return domain === "point" || domain === "edge" || domain === "face" || domain === "corner"
}

/** Half-away-from-zero rounding (C++ std::round). */
export function roundHalfAway(value: number) {
  return value < 0 ? -Math.round(-value) : Math.round(value)
}

function meanOf(contributors: number[][], size: number, tag: MixTag): number[] {
  const out = new Array<number>(size).fill(0)
  if (contributors.length === 0) return out
  for (const value of contributors) {
    for (let k = 0; k < size; k += 1) out[k] += value[k] ?? 0
  }
  const inv = 1 / contributors.length
  for (let k = 0; k < size; k += 1) {
    out[k] *= inv
    if (tag === "int") out[k] = roundHalfAway(out[k])
    else if (tag === "bool") out[k] = out[k] >= 0.5 ? 1 : 0
  }
  return out
}

/**
 * Value of element `index` of domain `to`, interpolated from per-element values on domain
 * `from` (read through `get`). Follows Blender's adapt_mesh_domain_* rules exactly.
 */
export function adaptMeshElement(
  maps: MeshMaps,
  from: MeshDomain,
  to: MeshDomain,
  index: number,
  get: (i: number) => number[],
  size: number,
  tag: MixTag,
): number[] {
  if (from === to) return get(index)
  const isBool = tag === "bool"
  const all = (items: number[]) => [items.every((i) => (get(i)[0] ?? 0) !== 0) ? 1 : 0]
  const any = (items: number[]) => [items.some((i) => (get(i)[0] ?? 0) !== 0) ? 1 : 0]
  const mean = (items: number[]) => meanOf(items.map(get), size, tag)
  const faceCorners = (face: number) => {
    const items: number[] = []
    for (let c = maps.faceStart[face]; c < maps.faceStart[face + 1]; c += 1) items.push(c)
    return items
  }

  if (from === "point" && to === "corner") return get(maps.cornerVert[index])
  if (from === "face" && to === "corner") return get(maps.cornerFace[index])
  if (from === "corner" && to === "point") {
    const corners = maps.vertCorners[index] ?? []
    // Blender 5.1 deselects every vertex without face corners (wire vertices included).
    if (isBool) return corners.length === 0 ? [0] : all(corners)
    // One corner per (vertex, face) pair: the first corner of the vertex in each face.
    const seen = new Set<number>()
    const items: number[] = []
    for (const c of corners) {
      const face = maps.cornerFace[c]
      if (!seen.has(face)) {
        seen.add(face)
        items.push(c)
      }
    }
    return mean(items)
  }
  if (from === "corner" && to === "face") {
    return isBool ? all(faceCorners(index)) : mean(faceCorners(index))
  }
  if (from === "corner" && to === "edge") {
    const items: number[] = []
    for (const c of maps.edgeCorners[index] ?? []) items.push(c, faceCornerNext(maps, c))
    if (isBool) return maps.looseEdge[index] ? [0] : all(items)
    return mean(items)
  }
  if (from === "face" && to === "point") {
    const faces = (maps.vertCorners[index] ?? []).map((c) => maps.cornerFace[c])
    return isBool ? any(faces) : mean(faces)
  }
  if (from === "face" && to === "edge") {
    const faces = (maps.edgeCorners[index] ?? []).map((c) => maps.cornerFace[c])
    return isBool ? any(faces) : mean(faces)
  }
  if (from === "point" && to === "face") {
    const verts = faceCorners(index).map((c) => maps.cornerVert[c])
    return isBool ? all(verts) : mean(verts)
  }
  if (from === "point" && to === "edge") {
    const a = maps.edgeVerts[index * 2]
    const b = maps.edgeVerts[index * 2 + 1]
    if (isBool) return all([a, b])
    const va = get(a)
    const vb = get(b)
    const out: number[] = []
    for (let k = 0; k < size; k += 1) {
      const mixed = 0.5 * (va[k] ?? 0) + 0.5 * (vb[k] ?? 0)
      out.push(tag === "int" ? roundHalfAway(mixed) : mixed)
    }
    return out
  }
  if (from === "edge" && to === "corner") {
    const edges = [maps.cornerEdge[index], maps.cornerEdge[faceCornerPrev(maps, index)]]
    return isBool ? all(edges) : mean(edges)
  }
  if (from === "edge" && to === "point") {
    const edges = maps.vertEdges[index] ?? []
    if (isBool) return any(edges)
    const items: number[] = []
    for (const e of edges) {
      items.push(e)
      if (maps.edgeVerts[e * 2] === maps.edgeVerts[e * 2 + 1]) items.push(e)
    }
    return mean(items)
  }
  if (from === "edge" && to === "face") {
    const edges = faceCorners(index).map((c) => maps.cornerEdge[c])
    return isBool ? all(edges) : mean(edges)
  }
  return new Array<number>(size).fill(0)
}

export type AdaptedValue = boolean | number | number[]

function tagOfBuffer(attribute: AttributeBuffer): MixTag {
  return attribute.kind === "bool" ? "bool" : attribute.kind === "int" ? "int" : "float"
}

/** Interpolates one element of a stored attribute buffer to another mesh domain. */
export function adaptAttributeElement(
  state: GeoState,
  attribute: AttributeBuffer,
  from: DomainName,
  to: DomainName,
  index: number,
): AdaptedValue | null {
  const maps = getMeshMaps(state)
  if (!maps || !isMeshDomain(from) || !isMeshDomain(to)) return null
  const size = attribute.itemSize
  const data = attribute.data
  const get = (i: number) => {
    const out: number[] = []
    for (let k = 0; k < size; k += 1) out.push(Number(data[i * size + k] ?? 0))
    return out
  }
  const tag = tagOfBuffer(attribute)
  const value = adaptMeshElement(maps, from, to, index, get, size, tag)
  if (size === 1) return tag === "bool" ? value[0] !== 0 : value[0]
  return value
}

export type FieldTag = "float" | "int" | "bool" | "vec3"
type FieldScalar = boolean | number | Vec3

/** Interpolates a whole array of field values from one mesh domain to another. */
export function adaptFieldArray(
  state: GeoState,
  values: ArrayLike<FieldScalar>,
  tag: FieldTag,
  from: DomainName,
  to: DomainName,
): FieldScalar[] | null {
  if (from === to) return Array.from(values)
  const maps = getMeshMaps(state)
  if (!maps || !isMeshDomain(from) || !isMeshDomain(to)) return null
  const size = tag === "vec3" ? 3 : 1
  const get =
    tag === "vec3"
      ? (i: number) => {
          const v = values[i] as Vec3 | undefined
          return v ? [v[0], v[1], v[2]] : [0, 0, 0]
        }
      : (i: number) => [Number(values[i] ?? 0)]
  const mix: MixTag = tag === "bool" ? "bool" : tag === "int" ? "int" : "float"
  const count = state.domains[to].count
  const out: FieldScalar[] = new Array(count)
  for (let i = 0; i < count; i += 1) {
    const v = adaptMeshElement(maps, from, to, i, get, size, mix)
    out[i] = tag === "vec3" ? ([v[0], v[1], v[2]] as Vec3) : tag === "bool" ? v[0] !== 0 : v[0]
  }
  return out
}
