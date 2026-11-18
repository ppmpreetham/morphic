/**
 * Mesh operators ported from Blender's geometry nodes (blender/source/blender/nodes/geometry
 * and blender/source/blender/geometry). All work on the native n-gon mesh from mesh.ts.
 */
import {
  RandomNumberGenerator,
  areaTri,
  baryMix,
  cornerTriSeed,
  distributePointId,
  distributeSeed,
  hashFloat3ToFloat,
  meshCornerTris,
  triDensityFromCorners,
  triPointCount,
} from "./blender/noise"
import { quatToEulerXYZ, vecToQuat } from "./blender/rotation"
import { createEmptyGeoState, ensureAttribute } from "./geo"
import { buildMesh } from "./mesh"
import type { DomainName, GeoState, GeometryTopology, NumericArray, Vec3 } from "./types"

const f32 = Math.fround

// ---------------------------------------------------------------------------
// Mesh accessors
// ---------------------------------------------------------------------------

export function facesOf(mesh: GeoState): number[][] {
  const topology = mesh.topology
  if (!topology) return []
  const faces: number[][] = []
  const faceCount = topology.faceOffsets.length
  const cornerCount = topology.cornerPointIndices.length
  for (let face = 0; face < faceCount; face += 1) {
    const start = topology.faceOffsets[face]
    const end = face + 1 < faceCount ? topology.faceOffsets[face + 1] : cornerCount
    faces.push(Array.from(topology.cornerPointIndices.subarray(start, end)))
  }
  return faces
}

export function positionsOf(mesh: GeoState): Vec3[] {
  const data = mesh.domains.point.attributes.position?.data
  const out: Vec3[] = []
  for (let i = 0; i < mesh.domains.point.count; i += 1) {
    out.push(data ? [data[i * 3], data[i * 3 + 1], data[i * 3 + 2]] : [0, 0, 0])
  }
  return out
}

function sub(a: Vec3, b: Vec3): Vec3 {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
function cross(a: Vec3, b: Vec3): Vec3 {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
function normalize(v: Vec3): Vec3 {
  const len = Math.hypot(v[0], v[1], v[2])
  return len > 0 ? [v[0] / len, v[1] / len, v[2] / len] : [0, 0, 0]
}

/** Face normals via Newell's method (Blender's face_normal_calc). */
export function faceNormals(positions: Vec3[], faces: number[][]): Vec3[] {
  return faces.map((face) => {
    if (face.length === 3) {
      return normalize(cross(sub(positions[face[1]], positions[face[0]]), sub(positions[face[2]], positions[face[0]])))
    }
    if (face.length === 4) {
      // Blender uses the cross product of the diagonals for quads.
      const [a, b, c, d] = face.map((index) => positions[index])
      return normalize(cross(sub(c, a), sub(d, b)))
    }
    let n: Vec3 = [0, 0, 0]
    let prev = positions[face[face.length - 1]]
    for (const index of face) {
      const cur = positions[index]
      n = [n[0] + (prev[1] - cur[1]) * (prev[2] + cur[2]), n[1] + (prev[2] - cur[2]) * (prev[0] + cur[0]), n[2] + (prev[0] - cur[0]) * (prev[1] + cur[1])]
      prev = cur
    }
    return normalize(n)
  })
}

/** Vertex normals weighted by corner angle, like Blender's mesh_vert_normals. */
export function vertexNormals(positions: Vec3[], faces: number[][], normalsOfFaces = faceNormals(positions, faces)): Vec3[] {
  const out: Vec3[] = positions.map(() => [0, 0, 0])
  faces.forEach((face, faceIndex) => {
    const n = normalsOfFaces[faceIndex]
    for (let k = 0; k < face.length; k += 1) {
      const prev = positions[face[(k - 1 + face.length) % face.length]]
      const cur = positions[face[k]]
      const next = positions[face[(k + 1) % face.length]]
      const e1 = normalize(sub(prev, cur))
      const e2 = normalize(sub(next, cur))
      const angle = Math.acos(Math.max(-1, Math.min(1, e1[0] * e2[0] + e1[1] * e2[1] + e1[2] * e2[2])))
      const target = out[face[k]]
      target[0] += n[0] * angle
      target[1] += n[1] * angle
      target[2] += n[2] * angle
    }
  })
  return out.map((v, index) => {
    const len = Math.hypot(v[0], v[1], v[2])
    return len > 0 ? [v[0] / len, v[1] / len, v[2] / len] : normalize(positions[index])
  })
}

function meshIsFlat(mesh: GeoState) {
  const sharp = mesh.domains.face.attributes.sharp_face
  if (!sharp) return false
  for (let i = 0; i < mesh.domains.face.count; i += 1) {
    if (!sharp.data[i]) return false
  }
  return true
}

// ---------------------------------------------------------------------------
// Distribute Points on Faces
// ---------------------------------------------------------------------------

export interface DistributeOptions {
  mode: "RANDOM" | "POISSON"
  seed: number
  /** Constant density or per-corner densities (already clamped, 0 for unselected corners). */
  density: number | ArrayLike<number>
  /** POISSON only. */
  distanceMin?: number
  densityMax?: number
  /** POISSON: per-corner density factors (0 for unselected corners). */
  densityFactors?: ArrayLike<number>
  useLegacyNormal?: boolean
}

export function distributePointsOnFacesBlender(mesh: GeoState, options: DistributeOptions): GeoState {
  const label = `${mesh.label} Points`
  if (mesh.kind !== "mesh" || mesh.domains.face.count === 0) {
    return createEmptyGeoState(label)
  }
  const positions = positionsOf(mesh)
  const faces = facesOf(mesh)
  const { cornerTris, triFaces, cornerVerts } = meshCornerTris(positions, faces)

  const points: Vec3[] = []
  const barys: Vec3[] = []
  const tris: number[] = []

  if (options.mode === "POISSON") {
    const seed = distributeSeed(options.seed)
    const densityMax = Math.max(0, options.densityMax ?? 1)
    const counts = cornerTris.map((tri, t) =>
      triPointCount(areaTri(positions[cornerVerts[tri[0]]], positions[cornerVerts[tri[1]]], positions[cornerVerts[tri[2]]]), densityMax, t, seed),
    )
    sample(counts, seed)
    const eliminated = new Array<boolean>(points.length).fill(false)
    const minimum = options.distanceMin ?? 0
    if (minimum > 0) {
      const grid = new Map<string, number[]>()
      const cell = (p: Vec3) => p.map((v) => Math.floor(v / minimum))
      points.forEach((p, index) => {
        const key = cell(p).join(",")
        const bucket = grid.get(key) ?? []
        bucket.push(index)
        grid.set(key, bucket)
      })
      const r2 = minimum * minimum
      for (let i = 0; i < points.length; i += 1) {
        if (eliminated[i]) continue
        const [cx, cy, cz] = cell(points[i])
        for (let dx = -1; dx <= 1; dx += 1)
          for (let dy = -1; dy <= 1; dy += 1)
            for (let dz = -1; dz <= 1; dz += 1) {
              for (const j of grid.get(`${cx + dx},${cy + dy},${cz + dz}`) ?? []) {
                if (j === i) continue
                const d = sub(points[j], points[i])
                if (d[0] * d[0] + d[1] * d[1] + d[2] * d[2] <= r2) eliminated[j] = true
              }
            }
      }
    }
    const factors = options.densityFactors
    for (let i = 0; i < points.length; i += 1) {
      if (eliminated[i]) continue
      const tri = cornerTris[tris[i]]
      const b = barys[i]
      const probability = factors
        ? f32(f32(f32(factors[tri[0]] * b[0]) + f32(factors[tri[1]] * b[1])) + f32(factors[tri[2]] * b[2]))
        : 1
      if (hashFloat3ToFloat(b[0], b[1], b[2]) > probability) eliminated[i] = true
    }
    // Vector::remove_and_reorder from the back, exactly like Blender.
    for (let i = points.length - 1; i >= 0; i -= 1) {
      if (!eliminated[i]) continue
      points[i] = points[points.length - 1]
      barys[i] = barys[barys.length - 1]
      tris[i] = tris[tris.length - 1]
      points.pop()
      barys.pop()
      tris.pop()
    }
  } else {
    const seed = distributeSeed(options.seed)
    const density = options.density
    const counts = cornerTris.map((tri, t) => {
      const d = typeof density === "number" ? Math.max(f32(density), 0) : triDensityFromCorners(density[tri[0]], density[tri[1]], density[tri[2]])
      return triPointCount(areaTri(positions[cornerVerts[tri[0]]], positions[cornerVerts[tri[1]]], positions[cornerVerts[tri[2]]]), d, t, seed)
    })
    sample(counts, seed)
  }

  function sample(counts: number[], seed: number) {
    for (let t = 0; t < cornerTris.length; t += 1) {
      const n = counts[t]
      if (n <= 0) continue
      const tri = cornerTris[t]
      const p0 = positions[cornerVerts[tri[0]]]
      const p1 = positions[cornerVerts[tri[1]]]
      const p2 = positions[cornerVerts[tri[2]]]
      const rng = new RandomNumberGenerator(cornerTriSeed(t, seed))
      rng.skip(1)
      for (let i = 0; i < n; i += 1) {
        const bary = rng.getBarycentricCoordinates() as Vec3
        points.push(baryMix(bary, p0, p1, p2) as Vec3)
        barys.push(bary)
        tris.push(t)
      }
    }
  }

  if (points.length === 0) {
    return createEmptyGeoState(label)
  }

  const state = createEmptyGeoState(label)
  state.kind = "points"
  state.domains.point.count = points.length
  const position = ensureAttribute(state, "point", "position", "vec3")
  const radius = ensureAttribute(state, "point", "radius", "float")
  const id = ensureAttribute(state, "point", "id", "int")
  const normal = ensureAttribute(state, "point", "normal", "vec3")
  const rotation = ensureAttribute(state, "point", "rotation", "vec3")

  const fNormals = faceNormals(positions, faces)
  const useFace = options.useLegacyNormal || meshIsFlat(mesh)
  const vNormals = useFace ? null : vertexNormals(positions, faces, fNormals)

  points.forEach((p, i) => {
    position.data.set(p, i * 3)
    radius.data[i] = 0.05
    const tri = cornerTris[tris[i]]
    id.data[i] = distributePointId(barys[i], tris[i])
    let n: Vec3
    if (options.useLegacyNormal) {
      n = normalize(cross(sub(positions[cornerVerts[tri[1]]], positions[cornerVerts[tri[0]]]), sub(positions[cornerVerts[tri[2]]], positions[cornerVerts[tri[0]]])))
    } else if (vNormals) {
      const b = barys[i]
      const a0 = vNormals[cornerVerts[tri[0]]]
      const a1 = vNormals[cornerVerts[tri[1]]]
      const a2 = vNormals[cornerVerts[tri[2]]]
      n = normalize([a0[0] * b[0] + a1[0] * b[1] + a2[0] * b[2], a0[1] * b[0] + a1[1] * b[1] + a2[1] * b[2], a0[2] * b[0] + a1[2] * b[1] + a2[2] * b[2]])
    } else {
      n = fNormals[triFaces[tris[i]]]
    }
    normal.data.set(n, i * 3)
    rotation.data.set(quatToEulerXYZ(vecToQuat(n, 5, 1)), i * 3)
  })
  state.metadata.sourceNodes.push(label)
  return state
}

// ---------------------------------------------------------------------------
// Attribute helpers
// ---------------------------------------------------------------------------

/** Copies `domain` attributes picking source elements by `indexMap` (new -> old). */
export function gatherDomain(target: GeoState, source: GeoState, domain: DomainName, indexMap: ArrayLike<number>) {
  target.domains[domain].count = indexMap.length
  for (const [name, attribute] of Object.entries(source.domains[domain].attributes)) {
    const itemSize = attribute.itemSize
    const data = new (attribute.data.constructor as { new (n: number): NumericArray })(indexMap.length * itemSize)
    for (let i = 0; i < indexMap.length; i += 1) {
      const from = indexMap[i] * itemSize
      for (let c = 0; c < itemSize; c += 1) data[i * itemSize + c] = attribute.data[from + c]
    }
    target.domains[domain].attributes[name] = { ...attribute, data }
  }
}

function faceRange(topology: GeometryTopology, face: number) {
  const start = topology.faceOffsets[face]
  const end = face + 1 < topology.faceOffsets.length ? topology.faceOffsets[face + 1] : topology.cornerPointIndices.length
  return [start, end] as const
}

export function cornerEdgesOf(mesh: GeoState): Uint32Array {
  const topology = mesh.topology!
  if (topology.cornerEdgeIndices && topology.cornerEdgeIndices.length === topology.cornerPointIndices.length) {
    return topology.cornerEdgeIndices
  }
  const lookup = new Map<number, number>()
  const edges = topology.edgePointIndices
  for (let e = 0; e < edges.length / 2; e += 1) {
    const a = edges[e * 2]
    const b = edges[e * 2 + 1]
    lookup.set(a < b ? a * 0x100000000 + b : b * 0x100000000 + a, e)
  }
  const result = new Uint32Array(topology.cornerPointIndices.length)
  for (let face = 0; face < topology.faceOffsets.length; face += 1) {
    const [start, end] = faceRange(topology, face)
    for (let c = start; c < end; c += 1) {
      const a = topology.cornerPointIndices[c]
      const b = topology.cornerPointIndices[c + 1 < end ? c + 1 : start]
      result[c] = lookup.get(a < b ? a * 0x100000000 + b : b * 0x100000000 + a) ?? 0
    }
  }
  topology.cornerEdgeIndices = result
  return result
}

/**
 * Builds a new mesh from kept vertex/edge/face masks (Blender's mesh_copy_selection
 * family). Element order is preserved; all domain attributes are propagated.
 */
export function meshFromMasks(mesh: GeoState, keepVerts: boolean[], keepEdges: boolean[], keepFaces: boolean[]): GeoState {
  const topology = mesh.topology!
  const vertMap = new Int32Array(keepVerts.length).fill(-1)
  const verts: number[] = []
  keepVerts.forEach((keep, v) => {
    if (keep) {
      vertMap[v] = verts.length
      verts.push(v)
    }
  })
  const edgeMap = new Int32Array(keepEdges.length).fill(-1)
  const edgeList: number[] = []
  const newEdges: number[] = []
  keepEdges.forEach((keep, e) => {
    if (keep) {
      edgeMap[e] = edgeList.length
      edgeList.push(e)
      newEdges.push(vertMap[topology.edgePointIndices[e * 2]], vertMap[topology.edgePointIndices[e * 2 + 1]])
    }
  })
  const cornerEdges = cornerEdgesOf(mesh)
  const faces: number[] = []
  const corners: number[] = []
  const faceSizes: number[] = []
  keepFaces.forEach((keep, f) => {
    if (!keep) return
    faces.push(f)
    const [start, end] = faceRange(topology, f)
    faceSizes.push(end - start)
    for (let c = start; c < end; c += 1) corners.push(c)
  })
  const positions = mesh.domains.point.attributes.position.data
  const newPositions = new Float32Array(verts.length * 3)
  verts.forEach((v, i) => newPositions.set(positions.subarray(v * 3, v * 3 + 3), i * 3))
  const result = buildMesh(mesh.label, {
    positions: newPositions,
    edges: newEdges,
    faceSizes,
    cornerVerts: corners.map((c) => vertMap[topology.cornerPointIndices[c]]),
    cornerEdges: corners.map((c) => edgeMap[cornerEdges[c]]),
  })
  gatherDomain(result, mesh, "point", verts)
  gatherDomain(result, mesh, "edge", edgeList)
  gatherDomain(result, mesh, "face", faces)
  gatherDomain(result, mesh, "corner", corners)
  result.metadata = { ...mesh.metadata, captured: mesh.metadata.captured.slice(), sourceNodes: mesh.metadata.sourceNodes.slice() }
  return result
}

export type DeleteMode = "ALL" | "EDGE_FACE" | "ONLY_FACE"

/** Keeps the selected elements of `domain`. `mode` follows Delete Geometry's modes. */
export function meshCopySelection(mesh: GeoState, keep: boolean[], domain: DomainName, mode: DeleteMode = "ALL"): GeoState {
  const topology = mesh.topology
  if (!topology) return createEmptyGeoState(mesh.label)
  const vertCount = mesh.domains.point.count
  const edgeCount = mesh.domains.edge.count
  const faceCount = mesh.domains.face.count
  const edges = topology.edgePointIndices
  const cornerEdges = cornerEdgesOf(mesh)

  let keepVerts: boolean[]
  let keepEdges: boolean[]
  let keepFaces: boolean[]

  if (domain === "point") {
    keepVerts = keep.slice(0, vertCount)
    keepEdges = Array.from({ length: edgeCount }, (_, e) => keepVerts[edges[e * 2]] && keepVerts[edges[e * 2 + 1]])
    keepFaces = Array.from({ length: faceCount }, (_, f) => {
      const [start, end] = faceRange(topology, f)
      for (let c = start; c < end; c += 1) if (!keepVerts[topology.cornerPointIndices[c]]) return false
      return true
    })
  } else if (domain === "edge") {
    keepEdges = keep.slice(0, edgeCount)
    keepFaces = Array.from({ length: faceCount }, (_, f) => {
      const [start, end] = faceRange(topology, f)
      for (let c = start; c < end; c += 1) if (!keepEdges[cornerEdges[c]]) return false
      return true
    })
    keepVerts = new Array(vertCount).fill(false)
    keepEdges.forEach((k, e) => {
      if (k) {
        keepVerts[edges[e * 2]] = true
        keepVerts[edges[e * 2 + 1]] = true
      }
    })
  } else {
    keepFaces = keep.slice(0, faceCount)
    keepVerts = new Array(vertCount).fill(false)
    keepEdges = new Array(edgeCount).fill(false)
    keepFaces.forEach((k, f) => {
      if (!k) return
      const [start, end] = faceRange(topology, f)
      for (let c = start; c < end; c += 1) {
        keepVerts[topology.cornerPointIndices[c]] = true
        keepEdges[cornerEdges[c]] = true
      }
    })
  }

  if (mode === "EDGE_FACE") {
    keepVerts = new Array(vertCount).fill(true)
  } else if (mode === "ONLY_FACE") {
    keepVerts = new Array(vertCount).fill(true)
    keepEdges = new Array(edgeCount).fill(true)
  }
  if (!keepVerts.some(Boolean)) return createEmptyGeoState(mesh.label)
  return meshFromMasks(mesh, keepVerts, keepEdges, keepFaces)
}
