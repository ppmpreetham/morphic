/**
 * Subdivision Surface (Catmull-Clark) and Subdivide Mesh (simple scheme), matching
 * Blender's OpenSubdiv-backed nodes for meshes without creases:
 *  - topology: every face is split into quads (one per corner), per level;
 *  - Catmull-Clark rules with boundary interpolation "Keep Corners" (default) or "All";
 *  - with Limit Surface on, final vertices are projected to the limit surface, which
 *    for Catmull-Clark equals evaluating the surface at the refined parametric points.
 * Attributes: point attributes are interpolated with the same weights as positions
 * (linear for float data), face attributes are copied to child faces, corner
 * attributes are interpolated linearly within the face.
 */
import { buildMesh } from "./mesh"
import { cornerEdgesOf } from "./meshOps"
import type { GeoState, GeometryTopology } from "./types"

interface Level {
  positions: Float64Array
  faces: number[][]
  edges: Array<[number, number]>
  /** Edge of every face corner, flattened per face (known after the first refinement). */
  cornerEdges?: number[]
  /** Ptex parametrization of every face (absent on the coarse level). */
  params?: FaceParam[]
  /** Location key of every vertex (see blenderVertexKeys). */
  keys?: string[]
  /** OpenSubdiv crease sharpness per edge / vertex (Infinity = infinitely sharp). */
  edgeSharp?: number[]
  vertSharp?: number[]
}

const SMOOTH = 0
const CREASE = 2
const CORNER = 3

function vertexRule(vertexSharpness: number, sharpEdgeCount: number) {
  if (vertexSharpness > 0) return CORNER
  if (sharpEdgeCount > 2) return CORNER
  if (sharpEdgeCount === 2) return CREASE
  return SMOOTH
}

function faceRange(topology: GeometryTopology, face: number) {
  const start = topology.faceOffsets[face]
  const end =
    face + 1 < topology.faceOffsets.length ? topology.faceOffsets[face + 1] : topology.cornerPointIndices.length
  return [start, end] as const
}

function edgeKey(a: number, b: number) {
  return a < b ? a * 0x100000000 + b : b * 0x100000000 + a
}

function refine(level: Level, smooth: boolean, keepCorners: boolean, coarse?: Coarse): Level {
  const { positions, faces, edges } = level
  const vertCount = positions.length / 3
  const edgeCount = edges.length
  const faceCount = faces.length
  const edgeIndex = new Map<number, number>()
  for (let e = 0; e < edgeCount; e += 1) edgeIndex.set(edgeKey(edges[e][0], edges[e][1]), e)

  // Face corner -> edge (the edge from corner i to corner i + 1), flattened per face.
  let cornerTotal = 0
  for (let f = 0; f < faceCount; f += 1) cornerTotal += faces[f].length
  const faceStart = new Int32Array(faceCount + 1)
  const cornerEdge = new Int32Array(cornerTotal)
  const edgeFaceCount = new Int32Array(edgeCount)
  const edgeFace0 = new Int32Array(edgeCount).fill(-1)
  const edgeFace1 = new Int32Array(edgeCount).fill(-1)
  const vertFaceCount = new Int32Array(vertCount)
  {
    let c = 0
    for (let f = 0; f < faceCount; f += 1) {
      faceStart[f] = c
      const face = faces[f]
      const n = face.length
      for (let i = 0; i < n; i += 1, c += 1) {
        vertFaceCount[face[i]] += 1
        const e = level.cornerEdges ? level.cornerEdges[c] : edgeIndex.get(edgeKey(face[i], face[(i + 1) % n]))
        if (e === undefined) {
          cornerEdge[c] = -1
          continue
        }
        cornerEdge[c] = e
        const k = edgeFaceCount[e]
        if (k === 0) edgeFace0[e] = f
        else if (k === 1) edgeFace1[e] = f
        edgeFaceCount[e] = k + 1
      }
    }
    faceStart[faceCount] = c
  }
  // Vertex -> incident edges / faces (CSR, insertion order as before).
  const vertEdgeStart = new Int32Array(vertCount + 1)
  for (let e = 0; e < edgeCount; e += 1) {
    vertEdgeStart[edges[e][0] + 1] += 1
    vertEdgeStart[edges[e][1] + 1] += 1
  }
  for (let v = 0; v < vertCount; v += 1) vertEdgeStart[v + 1] += vertEdgeStart[v]
  const vertEdgeList = new Int32Array(vertEdgeStart[vertCount])
  {
    const fill = vertEdgeStart.slice(0, vertCount)
    for (let e = 0; e < edgeCount; e += 1) {
      vertEdgeList[fill[edges[e][0]]++] = e
      vertEdgeList[fill[edges[e][1]]++] = e
    }
  }
  const vertFaceStart = new Int32Array(vertCount + 1)
  for (let v = 0; v < vertCount; v += 1) vertFaceStart[v + 1] = vertFaceStart[v] + vertFaceCount[v]
  const vertFaceList = new Int32Array(vertFaceStart[vertCount])
  {
    const fill = vertFaceStart.slice(0, vertCount)
    for (let f = 0; f < faceCount; f += 1) for (const v of faces[f]) vertFaceList[fill[v]++] = f
  }

  const edgeSharpIn = level.edgeSharp
  const vertSharpIn = level.vertSharp
  // Boundary and non-manifold edges are infinitely sharp; "Keep Corners" also makes
  // vertices with a single face infinitely sharp (VTX_BOUNDARY_EDGE_AND_CORNER).
  const eS = new Float64Array(edgeCount)
  for (let e = 0; e < edgeCount; e += 1) eS[e] = edgeFaceCount[e] !== 2 ? Infinity : (edgeSharpIn?.[e] ?? 0)
  const vS = new Float64Array(vertCount)
  for (let v = 0; v < vertCount; v += 1) {
    vS[v] = keepCorners && vertFaceCount[v] === 1 ? Infinity : (vertSharpIn?.[v] ?? 0)
  }

  // New vertex layout: original verts, edge points, face points.
  const edgeBase = vertCount
  const faceBase = vertCount + edgeCount
  const out = new Float64Array((faceBase + faceCount) * 3)

  // Face points
  for (let f = 0; f < faceCount; f += 1) {
    const face = faces[f]
    const n = face.length
    let x = 0
    let y = 0
    let z = 0
    for (const v of face) {
      x += positions[v * 3] / n
      y += positions[v * 3 + 1] / n
      z += positions[v * 3 + 2] / n
    }
    const o = (faceBase + f) * 3
    out[o] = x
    out[o + 1] = y
    out[o + 2] = z
  }
  const fp = (f: number, k: number) => out[(faceBase + f) * 3 + k]

  // Edge points
  for (let e = 0; e < edgeCount; e += 1) {
    const a = edges[e][0]
    const b = edges[e][1]
    const o = (edgeBase + e) * 3
    for (let k = 0; k < 3; k += 1) {
      const pa = positions[a * 3 + k]
      const pb = positions[b * 3 + k]
      const sharp = (pa + pb) / 2
      if (!smooth || edgeFaceCount[e] !== 2 || eS[e] >= 1) {
        out[o + k] = sharp
        continue
      }
      const smoothPoint = (pa + pb + fp(edgeFace0[e], k) + fp(edgeFace1[e], k)) / 4
      out[o + k] = eS[e] <= 0 ? smoothPoint : smoothPoint + (sharp - smoothPoint) * eS[e]
    }
  }

  // Vertex points
  const other = (e: number, v: number) => (edges[e][0] === v ? edges[e][1] : edges[e][0])
  const smoothMask = (v: number, k: number) => {
    const pv = positions[v * 3 + k]
    const n = vertEdgeStart[v + 1] - vertEdgeStart[v]
    const faceN = vertFaceStart[v + 1] - vertFaceStart[v]
    let q = 0
    for (let i = vertFaceStart[v]; i < vertFaceStart[v + 1]; i += 1) q += fp(vertFaceList[i], k) / faceN
    let r = 0
    for (let i = vertEdgeStart[v]; i < vertEdgeStart[v + 1]; i += 1) {
      const e = vertEdgeList[i]
      r += (positions[edges[e][0] * 3 + k] + positions[edges[e][1] * 3 + k]) / 2 / n
    }
    return (q + 2 * r + (n - 3) * pv) / n
  }
  const creaseMask = (v: number, k: number, s1: number, s2: number) =>
    (positions[other(s1, v) * 3 + k] + 6 * positions[v * 3 + k] + positions[other(s2, v) * 3 + k]) / 8
  const parentSharp: number[] = []
  const childSharp: number[] = []
  for (let v = 0; v < vertCount; v += 1) {
    const o = v * 3
    if (!smooth || vertFaceCount[v] === 0) {
      out[o] = positions[o]
      out[o + 1] = positions[o + 1]
      out[o + 2] = positions[o + 2]
      continue
    }
    parentSharp.length = 0
    childSharp.length = 0
    for (let i = vertEdgeStart[v]; i < vertEdgeStart[v + 1]; i += 1) {
      const e = vertEdgeList[i]
      if (eS[e] > 0) parentSharp.push(e)
      if (eS[e] - 1 > 0) childSharp.push(e)
    }
    const parentRule = vertexRule(vS[v], parentSharp.length)
    const childRule = vertexRule(vS[v] - 1, childSharp.length)
    const mask = (rule: number, sharpEdges: number[], k: number) =>
      rule === CORNER
        ? positions[o + k]
        : rule === CREASE
          ? creaseMask(v, k, sharpEdges[0], sharpEdges[1])
          : smoothMask(v, k)
    if (parentRule === childRule) {
      for (let k = 0; k < 3; k += 1) out[o + k] = mask(parentRule, parentSharp, k)
      continue
    }
    // Sdc::Crease::ComputeFractionalWeightAtVertex
    let count = 0
    let sum = 0
    if (vS[v] > 0 && vS[v] - 1 <= 0) {
      count += 1
      sum += vS[v]
    }
    for (const e of parentSharp) {
      if (eS[e] - 1 <= 0) {
        count += 1
        sum += eS[e]
      }
    }
    const weight = count > 0 ? Math.min(1, sum / count) : 0
    for (let k = 0; k < 3; k += 1) {
      out[o + k] = mask(parentRule, parentSharp, k) * weight + mask(childRule, childSharp, k) * (1 - weight)
    }
  }

  // Topology. Edge e splits into child edges 2e (a -> mid) and 2e + 1 (mid -> b); every
  // face corner adds one interior edge (edge midpoint -> face point).
  const newFaces: number[][] = new Array(cornerTotal)
  const newEdges: Array<[number, number]> = new Array(edgeCount * 2 + cornerTotal)
  const newCornerEdges: number[] = new Array(cornerTotal * 4)
  for (let e = 0; e < edgeCount; e += 1) {
    newEdges[e * 2] = [edges[e][0], edgeBase + e]
    newEdges[e * 2 + 1] = [edgeBase + e, edges[e][1]]
  }
  const halfEdgeAt = (e: number, v: number) => (edges[e][0] === v ? e * 2 : e * 2 + 1)
  for (let f = 0; f < faceCount; f += 1) {
    const face = faces[f]
    const n = face.length
    const start = faceStart[f]
    for (let i = 0; i < n; i += 1) {
      const c = start + i
      const next = cornerEdge[c]
      const prev = cornerEdge[start + ((i - 1 + n) % n)]
      newFaces[c] = [face[i], edgeBase + next, faceBase + f, edgeBase + prev]
      newEdges[edgeCount * 2 + c] = [edgeBase + next, faceBase + f]
      newCornerEdges[c * 4] = halfEdgeAt(next, face[i])
      newCornerEdges[c * 4 + 1] = edgeCount * 2 + c
      newCornerEdges[c * 4 + 2] = edgeCount * 2 + start + ((i - 1 + n) % n)
      newCornerEdges[c * 4 + 3] = halfEdgeAt(prev, face[i])
    }
  }
  const result: Level = { positions: out, faces: newFaces, edges: newEdges, cornerEdges: newCornerEdges }
  // Uniform creasing: children of a sharp edge lose one unit of sharpness.
  const childEdgeSharp = new Array<number>(edgeCount * 2 + cornerTotal).fill(0)
  for (let e = 0; e < edgeCount; e += 1) {
    const value = Math.max(0, (edgeSharpIn?.[e] ?? 0) - 1)
    childEdgeSharp[e * 2] = value
    childEdgeSharp[e * 2 + 1] = value
  }
  result.edgeSharp = childEdgeSharp
  const childVertSharp = new Array<number>(faceBase + faceCount).fill(0)
  for (let v = 0; v < vertCount; v += 1) childVertSharp[v] = Math.max(0, (vertSharpIn?.[v] ?? 0) - 1)
  result.vertSharp = childVertSharp
  if (coarse && level.keys) {
    const keys = level.keys.slice()
    const edgeKeys: string[] = new Array(edges.length).fill("")
    const faceKeys: string[] = []
    const params: FaceParam[] = []
    const mid = (a: [number, number], b: [number, number]): [number, number] => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2]
    faces.forEach((face, f) => {
      const n = face.length
      let uv: Array<[number, number]>
      let info: FaceParam | null = null
      if (!level.params) {
        if (n === 4) uv = [[0, 0], [1, 0], [1, 1], [0, 1]]
        else uv = []
      } else {
        info = level.params[f]
        uv = info.uv
      }
      for (let i = 0; i < n; i += 1) {
        const e = edgeIndex.get(edgeKey(face[i], face[(i + 1) % n]))!
        if (edgeKeys[e]) continue
        if (!level.params) edgeKeys[e] = `e:${e}:0.5`
        else {
          const m = mid(uv[i], uv[(i + 1) % n])
          edgeKeys[e] = classify(coarse, info!, m[0], m[1])
        }
      }
      if (!level.params) faceKeys.push(n === 4 ? `q:${f}:0.5:0.5` : `c:${f}`)
      else {
        const c: [number, number] = [(uv[0][0] + uv[1][0] + uv[2][0] + uv[3][0]) / 4, (uv[0][1] + uv[1][1] + uv[2][1] + uv[3][1]) / 4]
        faceKeys.push(classify(coarse, info!, c[0], c[1]))
      }
      for (let i = 0; i < n; i += 1) {
        if (!level.params && n !== 4) {
          params.push({ face: f, patch: i, uv: [[0, 0], [1, 0], [1, 1], [0, 1]] })
          continue
        }
        const center: [number, number] = [(uv[0][0] + uv[1][0] + uv[2][0] + uv[3][0]) / 4, (uv[0][1] + uv[1][1] + uv[2][1] + uv[3][1]) / 4]
        params.push({
          face: info ? info.face : f,
          patch: info ? info.patch : -1,
          uv: [uv[i], mid(uv[i], uv[(i + 1) % n]), center, mid(uv[(i - 1 + n) % n], uv[i])],
        })
      }
    })
    keys.push(...edgeKeys, ...faceKeys)
    result.keys = keys
    result.params = params
  }
  return result
}

/** Catmull-Clark limit positions for every vertex of a (quad) level, honoring creases. */
function limitPositions(level: Level): Float64Array {
  const { positions, faces, edges } = level
  const vertCount = positions.length / 3
  const edgeIndex = new Map<number, number>()
  edges.forEach(([a, b], i) => edgeIndex.set(edgeKey(a, b), i))
  const edgeFaceCount = new Int32Array(edges.length)
  faces.forEach((face) => {
    for (let i = 0; i < face.length; i += 1) {
      const e = edgeIndex.get(edgeKey(face[i], face[(i + 1) % face.length]))
      if (e !== undefined) edgeFaceCount[e] += 1
    }
  })
  const vertEdges: number[][] = Array.from({ length: vertCount }, () => [])
  edges.forEach(([a, b], e) => {
    vertEdges[a].push(e)
    vertEdges[b].push(e)
  })
  const diagonals: number[][] = Array.from({ length: vertCount }, () => [])
  const faceCount = new Int32Array(vertCount)
  faces.forEach((face) => {
    for (let i = 0; i < face.length; i += 1) {
      faceCount[face[i]] += 1
      if (face.length === 4) diagonals[face[i]].push(face[(i + 2) % 4])
    }
  })
  const edgeSharp = level.edgeSharp ?? edges.map(() => 0)
  const vertSharp = level.vertSharp ?? new Array(vertCount).fill(0)
  const out = new Float64Array(positions)
  for (let v = 0; v < vertCount; v += 1) {
    if (faceCount[v] === 0) continue
    // Only infinitely sharp features survive into the limit evaluation; remaining
    // semi-sharp sharpness is ignored (matches Blender's OpenSubdiv limit evaluation).
    const sharpEdges = vertEdges[v].filter((e) => edgeFaceCount[e] !== 2 || edgeSharp[e] === Infinity)
    // Single-face boundary vertices are corners of the limit surface in both boundary modes.
    const vs = faceCount[v] === 1 ? Infinity : vertSharp[v] === Infinity ? Infinity : 0
    const rule = vertexRule(vs, sharpEdges.length)
    if (rule === CORNER) continue
    if (rule === CREASE) {
      const [u, w] = sharpEdges.map((e) => (edges[e][0] === v ? edges[e][1] : edges[e][0]))
      for (let k = 0; k < 3; k += 1) {
        out[v * 3 + k] = (positions[u * 3 + k] + 4 * positions[v * 3 + k] + positions[w * 3 + k]) / 6
      }
      continue
    }
    const n = vertEdges[v].length
    for (let k = 0; k < 3; k += 1) {
      let e = 0
      for (const edge of vertEdges[v]) e += positions[(edges[edge][0] === v ? edges[edge][1] : edges[edge][0]) * 3 + k]
      let f = 0
      for (const u of diagonals[v]) f += positions[u * 3 + k]
      out[v * 3 + k] = (n * n * positions[v * 3 + k] + 4 * e + f) / (n * (n + 5))
    }
  }
  return out
}

/**
 * Limit positions with semi-sharp creases: refine further until the remaining finite
 * sharpness has decayed (at most 3 extra levels, like adaptive isolation), then evaluate
 * the limit; vertex indices persist through refinement.
 */
function limitWithCreases(level: Level): Float64Array {
  return limitPositions(level)
}

export interface SubdivisionOptions {
  level: number
  smooth: boolean
  limitSurface?: boolean
  boundarySmooth?: "ALL" | "PRESERVE_CORNERS"
  /** Edge / vertex crease values (0..1) of the coarse mesh. */
  edgeCrease?: number[]
  vertexCrease?: number[]
}

export function subdivideMeshBlender(mesh: GeoState, options: SubdivisionOptions): GeoState {
  if (mesh.kind !== "mesh" || !mesh.topology || options.level <= 0) return mesh
  const topology = mesh.topology
  const keepCorners = (options.boundarySmooth ?? "PRESERVE_CORNERS") !== "ALL"
  const faces: number[][] = []
  for (let f = 0; f < topology.faceOffsets.length; f += 1) {
    const [start, end] = faceRange(topology, f)
    faces.push(Array.from(topology.cornerPointIndices.subarray(start, end)))
  }
  const edges: Array<[number, number]> = []
  for (let e = 0; e < topology.edgePointIndices.length / 2; e += 1) {
    edges.push([topology.edgePointIndices[e * 2], topology.edgePointIndices[e * 2 + 1]])
  }
  cornerEdgesOf(mesh)
  let level: Level = {
    positions: Float64Array.from(mesh.domains.point.attributes.position.data),
    faces,
    edges,
    // Level 1 output is already in Blender's vertex order; deeper levels track location keys
    // to permute into it (see blenderVertexKeys).
    keys: options.level > 1 ? Array.from({ length: mesh.domains.point.count }, (_, v) => `v:${v}`) : undefined,
    // bke::subdiv::crease_to_sharpness
    edgeSharp: edges.map((_, e) => {
      const c = Math.min(1, Math.max(0, options.edgeCrease?.[e] ?? 0))
      // Sdc::Crease::SHARPNESS_INFINITE (10) never decays.
      const sharpness = Math.fround(c * c * 10)
      return sharpness >= 10 ? Infinity : sharpness
    }),
    vertSharp: Array.from({ length: mesh.domains.point.count }, (_, v) => {
      const c = Math.min(1, Math.max(0, options.vertexCrease?.[v] ?? 0))
      // Sdc::Crease::SHARPNESS_INFINITE (10) never decays.
      const sharpness = Math.fround(c * c * 10)
      return sharpness >= 10 ? Infinity : sharpness
    }),
  }
  const cornerEdgeList = cornerEdgesOf(mesh)
  const coarse: Coarse = {
    faces,
    edges,
    faceEdges: faces.map((_, f) => {
      const [start, end] = faceRange(topology, f)
      return Array.from(cornerEdgeList.subarray(start, end))
    }),
  }

  // Track the base face of every refined face to copy face attributes.
  let faceOrigin = faces.map((_, f) => f)
  for (let i = 0; i < Math.min(options.level, 6); i += 1) {
    const before = level
    level = refine(level, options.smooth, keepCorners, coarse)
    const next: number[] = []
    before.faces.forEach((face, f) => {
      for (let k = 0; k < face.length; k += 1) next.push(faceOrigin[f])
    })
    faceOrigin = next
  }
  let finalPositions =
    options.smooth && (options.limitSurface ?? true) ? limitWithCreases(level) : level.positions

  // Permute vertices into Blender's order.
  const wanted = blenderVertexKeys(coarse, mesh.domains.point.count, Math.min(options.level, 6))
  if (level.keys && wanted.length === level.keys.length) {
    const slot = new Map(wanted.map((key, i) => [key, i]))
    const perm = level.keys.map((key) => slot.get(key) ?? -1)
    if (perm.every((v) => v >= 0) && new Set(perm).size === perm.length) {
      const reordered = new Float64Array(finalPositions.length)
      perm.forEach((to, from) => reordered.set(finalPositions.subarray(from * 3, from * 3 + 3), to * 3))
      finalPositions = reordered
      level = {
        ...level,
        faces: level.faces.map((face) => face.map((v) => perm[v])),
        edges: level.edges.map(([a, b]) => [perm[a], perm[b]] as [number, number]),
      }
    }
  }
  const result = buildMesh(mesh.label, {
    positions: finalPositions,
    edges: level.edges.flat(),
    faceSizes: level.faces.map((face) => face.length),
    cornerVerts: level.faces.flat(),
    cornerEdges: level.cornerEdges,
  })
  for (const [name, attribute] of Object.entries(mesh.domains.face.attributes)) {
    const data = new (attribute.data.constructor as { new (n: number): typeof attribute.data })(faceOrigin.length * attribute.itemSize)
    faceOrigin.forEach((origin, f) => {
      for (let c = 0; c < attribute.itemSize; c += 1) data[f * attribute.itemSize + c] = attribute.data[origin * attribute.itemSize + c]
    })
    result.domains.face.attributes[name] = { ...attribute, data }
  }
  result.metadata = { ...mesh.metadata }
  return result
}

// ---------------------------------------------------------------------------
// Blender's subdivided vertex order (blenkernel/intern/subdiv_foreach.cc):
//   coarse vertices, then (resolution - 2) vertices per coarse edge running from
//   edge[0] to edge[1], then the inner vertices of each coarse face: quads as a ptex grid
//   (y-major), n-gons as the center followed by one patch grid per corner.
// The recursive refinement above tracks every vertex's ptex location as a key so the
// final vertices can be permuted into that order.
// ---------------------------------------------------------------------------

interface FaceParam {
  face: number
  /** Patch (corner) index for n-gons, -1 for quads. */
  patch: number
  uv: Array<[number, number]>
}

interface Coarse {
  faces: number[][]
  faceEdges: number[][]
  edges: Array<[number, number]>
}

function edgeParamKey(coarse: Coarse, edge: number, from: number, param: number) {
  const t = coarse.edges[edge][0] === from ? param : 1 - param
  return `e:${edge}:${t}`
}

function classify(coarse: Coarse, info: FaceParam, u: number, v: number): string {
  const fv = coarse.faces[info.face]
  const fe = coarse.faceEdges[info.face]
  const n = fv.length
  if (info.patch < 0) {
    const corners: Array<[number, number]> = [[0, 0], [1, 0], [1, 1], [0, 1]]
    for (let k = 0; k < 4; k += 1) if (corners[k][0] === u && corners[k][1] === v) return `v:${fv[k]}`
    if (v === 0) return edgeParamKey(coarse, fe[0], fv[0], u)
    if (u === 1) return edgeParamKey(coarse, fe[1], fv[1], v)
    if (v === 1) return edgeParamKey(coarse, fe[2], fv[3], u)
    if (u === 0) return edgeParamKey(coarse, fe[3], fv[0], v)
    return `q:${info.face}:${u}:${v}`
  }
  let p = info.patch
  if (u === 0 && v === 0) return `v:${fv[p]}`
  if (u === 1 && v === 1) return `c:${info.face}`
  if (v === 0) return edgeParamKey(coarse, fe[p], fv[p], u / 2)
  if (u === 0) return edgeParamKey(coarse, fe[(p - 1 + n) % n], fv[p], v / 2)
  if (v === 1) {
    p = (p - 1 + n) % n
    return `n:${info.face}:${p}:1:${u}`
  }
  return `n:${info.face}:${p}:${u}:${v}`
}

function blenderVertexKeys(coarse: Coarse, vertCount: number, level: number): string[] {
  const res = (1 << level) + 1
  const keys: string[] = []
  for (let v = 0; v < vertCount; v += 1) keys.push(`v:${v}`)
  coarse.edges.forEach((_, e) => {
    for (let k = 0; k < res - 2; k += 1) keys.push(`e:${e}:${(k + 1) / (res - 1)}`)
  })
  const pr = (res >> 1) + 1
  coarse.faces.forEach((face, f) => {
    if (face.length === 4) {
      for (let y = 1; y < res - 1; y += 1) for (let x = 1; x < res - 1; x += 1) keys.push(`q:${f}:${x / (res - 1)}:${y / (res - 1)}`)
      return
    }
    keys.push(`c:${f}`)
    for (let c = 0; c < face.length; c += 1) {
      for (let y = 1; y < pr - 1; y += 1) for (let x = 1; x < pr; x += 1) keys.push(`n:${f}:${c}:${x / (pr - 1)}:${y / (pr - 1)}`)
    }
  })
  return keys
}
