/**
 * Mesh Boolean (GeometryNodeMeshBoolean) geometry kernel.
 *
 * Solvers (Blender 5.1, geometry/intern/mesh_boolean.cc):
 *  - EXACT: a port of Blender's mesh arrangements boolean with exact rational arithmetic
 *    (blender/meshBooleanExact.ts, meshIntersect.ts, delaunay2d.ts). Shape, element order
 *    and provenance (for attributes) match Blender.
 *  - FLOAT and MANIFOLD: the approximate kernel in this file. Each input face is cut by its
 *    intersection segments into a planar arrangement and every region is classified with
 *    generalized winding numbers. FLOAT reproduces bmesh_intersect's artifacts (segments split
 *    where they cross tessellation diagonals, hole bridges from
 *    `BM_face_split_edgenet_connect_islands`, post-boolean dissolve of diagonal verts); its
 *    element order is approximate (Blender's comes from BMesh mempool internals, and its edge
 *    order is not even deterministic). MANIFOLD gives the manifold topology, but not the
 *    Manifold library's triangulation / element order.
 *
 * Attribute propagation for all solvers lives in meshBooleanAttributes.ts.
 */
import { ShapeUtils, Vector2 } from "three"
import { cloneGeoState } from "./geo"
import { instanceTransforms, splitGeometry } from "./componentOps"
import { buildMesh, transformGeometryInPlace } from "./mesh"
import { buildBooleanOutput, joinOperands, type BooleanProvenance, type JoinedOperands } from "./meshBooleanAttributes"
import { exactBoolean, type ExactOperand } from "./blender/meshBooleanExact"
import { facesOf, positionsOf } from "./meshOps"
import type { GeoState, Vec3 } from "./types"

export type BooleanOperation = "UNION" | "INTERSECT" | "DIFFERENCE"
export type BooleanSolver = "EXACT" | "FLOAT" | "MANIFOLD"
export interface BooleanOptions {
  selfIntersection?: boolean
  holeTolerant?: boolean
  /** Edge attribute receiving the "Intersecting Edges" selection. */
  isectName?: string
}

interface MeshData {
  positions: Vec3[]
  faces: number[][]
  /** Edge (local index) of each face side (corner i -> i + 1). */
  faceEdges: number[][]
  edgeCount: number
}

const f32 = Math.fround

// ---------------------------------------------------------------------------
// Double precision vector helpers
// ---------------------------------------------------------------------------

function sub(a: Vec3, b: Vec3): Vec3 {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
function addScaled(a: Vec3, b: Vec3, s: number): Vec3 {
  return [a[0] + b[0] * s, a[1] + b[1] * s, a[2] + b[2] * s]
}
function dot(a: Vec3, b: Vec3) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
function cross(a: Vec3, b: Vec3): Vec3 {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
function length(a: Vec3) {
  return Math.hypot(a[0], a[1], a[2])
}
function normalized(a: Vec3): Vec3 {
  const l = length(a)
  return l > 0 ? [a[0] / l, a[1] / l, a[2] / l] : [0, 0, 0]
}
function lerp(a: Vec3, b: Vec3, t: number): Vec3 {
  return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
}

function newellNormal(points: Vec3[]): Vec3 {
  const n: Vec3 = [0, 0, 0]
  for (let i = 0; i < points.length; i += 1) {
    const a = points[i]
    const b = points[(i + 1) % points.length]
    n[0] += (a[1] - b[1]) * (a[2] + b[2])
    n[1] += (a[2] - b[2]) * (a[0] + b[0])
    n[2] += (a[0] - b[0]) * (a[1] + b[1])
  }
  return normalized(n)
}

/** `ortho_basis_v3v3_v3` (math_vector.cc), used by `axis_dominant_v3_to_m3`. */
function orthoBasis(n: Vec3, round: (x: number) => number = (x) => x): [Vec3, Vec3] {
  const f = round(round(n[0] * n[0]) + round(n[1] * n[1]))
  if (f > 1.1920928955078125e-7) {
    const d = round(1 / round(Math.sqrt(f)))
    const n1: Vec3 = [round(n[1] * d), round(-n[0] * d), 0]
    const n2: Vec3 = [
      round(-n[2] * n1[1]),
      round(n[2] * n1[0]),
      round(round(n[0] * n1[1]) - round(n[1] * n1[0])),
    ]
    return [n1, n2]
  }
  return [[n[2] < 0 ? -1 : 1, 0, 0], [0, 1, 0]]
}

function edgeKey(a: number, b: number) {
  return a < b ? `${a},${b}` : `${b},${a}`
}

// ---------------------------------------------------------------------------
// Float32 emulation of the bmesh_intersect vertex construction
// ---------------------------------------------------------------------------

function fsub(a: Vec3, b: Vec3): Vec3 {
  return [f32(a[0] - b[0]), f32(a[1] - b[1]), f32(a[2] - b[2])]
}
function fdot(a: Vec3, b: Vec3) {
  return f32(f32(f32(a[0] * b[0]) + f32(a[1] * b[1])) + f32(a[2] * b[2]))
}
function fcross(a: Vec3, b: Vec3): Vec3 {
  return [
    f32(f32(a[1] * b[2]) - f32(a[2] * b[1])),
    f32(f32(a[2] * b[0]) - f32(a[0] * b[2])),
    f32(f32(a[0] * b[1]) - f32(a[1] * b[0])),
  ]
}

/**
 * `isect_line_segment_tri_epsilon_v3` + `interp_v3_v3v3` as used by `intersect_line_tri`
 * (IX_EDGE_TRI case) in bmesh_intersect.cc, evaluated in float32.
 */
function floatEdgeTriPoint(p0: Vec3, p1: Vec3, t0: Vec3, t1: Vec3, t2: Vec3): Vec3 | null {
  const e1 = fsub(t1, t0)
  const e2 = fsub(t2, t0)
  const d = fsub(p1, p0)
  const p = fcross(d, e2)
  const a = fdot(e1, p)
  if (a === 0) return null
  const fi = f32(1 / a)
  const s = fsub(p0, t0)
  const u = f32(fi * fdot(s, p))
  const tolerance = 1e-4
  if (u < -tolerance || u > 1 + tolerance) return null
  const q = fcross(s, e1)
  const v = f32(fi * fdot(d, q))
  if (v < -tolerance || f32(u + v) > 1 + tolerance) return null
  const lambda = f32(fi * fdot(e2, q))
  if (lambda < 0 || lambda > 1) return null
  const sf = f32(1 - lambda)
  return [
    f32(f32(sf * p0[0]) + f32(lambda * p1[0])),
    f32(f32(sf * p0[1]) + f32(lambda * p1[1])),
    f32(f32(sf * p0[2]) + f32(lambda * p1[2])),
  ]
}

/** `BLI_polyfill_beautify_quad_rotate_calc_ex` (lock_degenerate = false), float32. */
function quadRotateBeauty(v1: number[], v2: number[], v3: number[], v4: number[]) {
  const crossTri = (a: number[], b: number[], c: number[]) =>
    f32(f32(f32(a[0] - b[0]) * f32(b[1] - c[1])) + f32(f32(a[1] - b[1]) * f32(c[0] - b[0])))
  const eps = 1e-12
  const a234 = crossTri(v2, v3, v4)
  const a241 = crossTri(v2, v4, v1)
  const a123 = crossTri(v1, v2, v3)
  const a134 = crossTri(v1, v3, v4)
  if (a123 >= 0 !== a134 >= 0) return Number.MAX_VALUE
  if (Math.abs(a123) <= eps || Math.abs(a134) <= eps) return Number.MAX_VALUE
  if (a234 >= 0 !== a241 >= 0) return -Number.MAX_VALUE
  if (Math.abs(a234) <= eps || Math.abs(a241) <= eps) return -Number.MAX_VALUE
  const len = (a: number[], b: number[]) => f32(Math.hypot(a[0] - b[0], a[1] - b[1]))
  const l12 = len(v1, v2)
  const l23 = len(v2, v3)
  const l34 = len(v3, v4)
  const l41 = len(v4, v1)
  const l13 = len(v1, v3)
  const l24 = len(v2, v4)
  const fac24 = f32(f32(Math.abs(a234) / f32(f32(l23 + l34) + l24)) + f32(Math.abs(a241) / f32(f32(l41 + l12) + l24)))
  const fac13 = f32(f32(Math.abs(a123) / f32(f32(l12 + l23) + l13)) + f32(Math.abs(a134) / f32(f32(l34 + l41) + l13)))
  return f32(fac24 - fac13)
}

// ---------------------------------------------------------------------------
// Boolean state
// ---------------------------------------------------------------------------

interface BVert {
  co: Vec3
  mesh: number
  /** Index of the vertex in its input mesh, -1 for intersection vertices. */
  orig: number
  /** FLOAT: vertex created on a tessellation (non-real) edge; dissolved later if possible. */
  dissolve: boolean
}

interface BFace {
  index: number
  mesh: number
  verts: number[]
  /** Joined input edge of each side (corner i -> i + 1). */
  edges: number[]
  n: Vec3
  d: number
  /** Tessellation triangles (vertex ids), FLOAT beauty tessellation or a fan. */
  tris: number[][]
  /** Tessellation edges that are not real mesh edges. */
  diagonals: [number, number][]
  min: Vec3
  max: Vec3
  degenerate: boolean
}

interface Endpoint {
  t: number
  co: Vec3
  vert: number
  edge: [number, number] | null
}

interface Region {
  outer: number[]
  holes: number[][]
  /** True when the region is the unmodified input face. */
  original: boolean
}

interface FaceResult {
  face: BFace
  regions: Region[]
  /** Index of the region that keeps the original face slot (FLOAT output order). */
  firstRegion: number
  ux: Vec3
  uy: Vec3
  /** Edge keys that may not be dissolved when merging triangles (all but diagonals). */
  constrained: Set<string>
}

class BooleanState {
  verts: BVert[] = []
  faces: BFace[] = []
  realEdges = new Set<string>()
  edgeSplits = new Map<string, Set<number>>()
  faceSegs: [number, number][][] = []
  pointCache = new Map<string, number>()
  grid = new Map<string, number[]>()
  tol: number
  cell: number
  floatMode: boolean
  /** EXACT/FLOAT cut faces along tessellation edges; MANIFOLD has no such artifacts. */
  useDiagonals: boolean

  constructor(meshes: MeshData[], floatMode: boolean, useDiagonals: boolean) {
    this.floatMode = floatMode
    this.useDiagonals = useDiagonals
    let extent = 1
    for (const mesh of meshes) {
      for (const p of mesh.positions) extent = Math.max(extent, Math.abs(p[0]), Math.abs(p[1]), Math.abs(p[2]))
    }
    // EXACT works with (near) exact arithmetic; FLOAT mirrors bmesh_intersect epsilons.
    this.tol = (floatMode ? 1e-5 : 1e-9) * extent
    this.cell = this.tol * 4

    // EXACT merges input vertices with identical coordinates (IMeshArena::add_or_find_vert).
    const exactLookup = new Map<string, number>()
    let edgeOffset = 0
    meshes.forEach((mesh, meshIndex) => {
      const local: number[] = []
      mesh.positions.forEach((p, i) => {
        const key = `${p[0]},${p[1]},${p[2]}`
        if (!floatMode) {
          const found = exactLookup.get(key)
          if (found !== undefined) {
            local.push(found)
            return
          }
        }
        const id = this.addVert([p[0], p[1], p[2]], meshIndex, i, false)
        exactLookup.set(key, id)
        local.push(id)
      })
      mesh.faces.forEach((faceVerts, fi) => {
        const verts = faceVerts.map((v) => local[v])
        this.addFace(meshIndex, verts, (mesh.faceEdges[fi] ?? []).map((e) => e + edgeOffset))
      })
      edgeOffset += mesh.edgeCount
    })
    for (const face of this.faces) {
      for (let i = 0; i < face.verts.length; i += 1) {
        this.realEdges.add(edgeKey(face.verts[i], face.verts[(i + 1) % face.verts.length]))
      }
    }
    for (const face of this.faces) this.tessellate(face)
    this.faceSegs = this.faces.map(() => [])
  }

  co(id: number) {
    return this.verts[id].co
  }

  private cellKey(x: number, y: number, z: number) {
    return `${x},${y},${z}`
  }

  addVert(co: Vec3, mesh: number, orig: number, dissolve: boolean) {
    const id = this.verts.length
    this.verts.push({ co, mesh, orig, dissolve })
    const k = this.cellKey(Math.floor(co[0] / this.cell), Math.floor(co[1] / this.cell), Math.floor(co[2] / this.cell))
    const list = this.grid.get(k)
    if (list) list.push(id)
    else this.grid.set(k, [id])
    return id
  }

  findNear(co: Vec3) {
    const cx = Math.floor(co[0] / this.cell)
    const cy = Math.floor(co[1] / this.cell)
    const cz = Math.floor(co[2] / this.cell)
    let best = -1
    let bestDist = this.tol
    for (let dx = -1; dx <= 1; dx += 1) {
      for (let dy = -1; dy <= 1; dy += 1) {
        for (let dz = -1; dz <= 1; dz += 1) {
          const list = this.grid.get(this.cellKey(cx + dx, cy + dy, cz + dz))
          if (!list) continue
          for (const id of list) {
            const dist = length(sub(this.verts[id].co, co))
            if (dist <= bestDist) {
              bestDist = dist
              best = id
            }
          }
        }
      }
    }
    return best
  }

  private addFace(mesh: number, verts: number[], edges: number[]) {
    const pts = verts.map((v) => this.co(v))
    const n = newellNormal(pts)
    const centroid: Vec3 = [0, 0, 0]
    const min: Vec3 = [Infinity, Infinity, Infinity]
    const max: Vec3 = [-Infinity, -Infinity, -Infinity]
    for (const p of pts) {
      for (let c = 0; c < 3; c += 1) {
        centroid[c] += p[c] / pts.length
        min[c] = Math.min(min[c], p[c])
        max[c] = Math.max(max[c], p[c])
      }
    }
    this.faces.push({
      index: this.faces.length,
      mesh,
      verts,
      edges,
      n,
      d: dot(n, centroid),
      tris: [],
      diagonals: [],
      min,
      max,
      degenerate: verts.length < 3 || length(n) === 0,
    })
  }

  /**
   * Face tessellation. FLOAT: `BM_mesh_calc_tessellation_beauty`; EXACT:
   * `polyfill_triangulate_poly` (quads split 0-2 unless concave). N-gons use ear clipping.
   */
  private tessellate(face: BFace) {
    const vs = face.verts
    if (vs.length === 3) {
      face.tris = [vs.slice()]
    } else if (vs.length === 4 && !this.floatMode) {
      // is_quad_flip_first_third: the 0-2 diagonal is unusable when the quad is concave there.
      const [a, b, c, d] = vs.map((id) => this.co(id))
      const n1 = cross(sub(b, a), sub(c, a))
      const n2 = cross(sub(c, a), sub(d, a))
      const flip = dot(n1, n2) <= 0
      face.tris = flip
        ? [
            [vs[0], vs[1], vs[3]],
            [vs[1], vs[2], vs[3]],
          ]
        : [
            [vs[0], vs[1], vs[2]],
            [vs[0], vs[2], vs[3]],
          ]
    } else if (vs.length === 4) {
      const nf: Vec3 = [f32(face.n[0]), f32(face.n[1]), f32(face.n[2])]
      const [n1, n2] = orthoBasis(nf, f32)
      const proj = (id: number) => {
        const c = this.co(id)
        return [fdot(n1, c), fdot(n2, c)]
      }
      const split13 = quadRotateBeauty(proj(vs[0]), proj(vs[1]), proj(vs[2]), proj(vs[3])) < 0
      face.tris = split13
        ? [
            [vs[0], vs[1], vs[2]],
            [vs[0], vs[2], vs[3]],
          ]
        : [
            [vs[0], vs[1], vs[3]],
            [vs[1], vs[2], vs[3]],
          ]
    } else if (!face.degenerate) {
      const [ux, uy] = orthoBasis(face.n)
      const contour = vs.map((id) => new Vector2(dot(ux, this.co(id)), dot(uy, this.co(id))))
      face.tris = ShapeUtils.triangulateShape(contour, []).map((t) => t.map((i) => vs[i]))
    }
    const seen = new Set<string>()
    for (const tri of face.tris) {
      for (let i = 0; i < 3; i += 1) {
        const a = tri[i]
        const b = tri[(i + 1) % 3]
        const key = edgeKey(a, b)
        if (!this.realEdges.has(key) && !seen.has(key)) {
          seen.add(key)
          face.diagonals.push([a, b])
        }
      }
    }
  }

  // -------------------------------------------------------------------------
  // Face/face intersection
  // -------------------------------------------------------------------------

  /** Intervals where the plane (n, d) cuts the polygon of `face`, as parameters along `dir`. */
  private lineIntervals(face: BFace, n: Vec3, d: number, dir: Vec3): [Endpoint, Endpoint][] {
    const vs = face.verts
    const s = vs.map((id) => {
      const v = dot(n, this.co(id)) - d
      return Math.abs(v) <= this.tol ? 0 : v
    })
    const crossings: Endpoint[] = []
    for (let i = 0; i < vs.length; i += 1) {
      const j = (i + 1) % vs.length
      const pa = s[i] >= 0
      const pb = s[j] >= 0
      if (pa === pb) continue
      let ep: Endpoint
      if (s[i] === 0) {
        const co = this.co(vs[i])
        ep = { t: dot(dir, co), co, vert: vs[i], edge: null }
      } else if (s[j] === 0) {
        const co = this.co(vs[j])
        ep = { t: dot(dir, co), co, vert: vs[j], edge: null }
      } else {
        const co = lerp(this.co(vs[i]), this.co(vs[j]), s[i] / (s[i] - s[j]))
        ep = { t: dot(dir, co), co, vert: -1, edge: [vs[i], vs[j]] }
      }
      crossings.push(ep)
    }
    crossings.sort((a, b) => a.t - b.t)
    const out: [Endpoint, Endpoint][] = []
    for (let i = 0; i + 1 < crossings.length; i += 2) out.push([crossings[i], crossings[i + 1]])
    return out
  }

  private containingTri(face: BFace, p: Vec3) {
    let best: number[] | null = null
    let bestScore = -Infinity
    for (const tri of face.tris) {
      const a = this.co(tri[0])
      const b = this.co(tri[1])
      const c = this.co(tri[2])
      const n = cross(sub(b, a), sub(c, a))
      const nn = dot(n, n)
      if (nn === 0) continue
      const w0 = dot(cross(sub(c, b), sub(p, b)), n) / nn
      const w1 = dot(cross(sub(a, c), sub(p, c)), n) / nn
      const w2 = 1 - w0 - w1
      const score = Math.min(w0, w1, w2)
      if (score > bestScore) {
        bestScore = score
        best = tri
      }
    }
    return best
  }

  /** Position of the point where edge (a, b) crosses `other`, matching the solver precision. */
  private edgeFacePoint(a: number, b: number, other: BFace, approx: Vec3): Vec3 {
    if (!this.floatMode) return approx
    const tri = this.containingTri(other, approx)
    if (!tri) return approx
    // bm_isect_edge_tri orders the edge verts by BMesh index.
    const [e0, e1] = a < b ? [a, b] : [b, a]
    const p = floatEdgeTriPoint(this.co(e0), this.co(e1), this.co(tri[0]), this.co(tri[1]), this.co(tri[2]))
    if (!p || length(sub(p, approx)) > this.tol) return approx
    return p
  }

  registerEdgeSplit(edge: [number, number], id: number) {
    if (edge[0] === id || edge[1] === id) return
    const key = edgeKey(edge[0], edge[1])
    if (!this.realEdges.has(key)) return
    let set = this.edgeSplits.get(key)
    if (!set) {
      set = new Set()
      this.edgeSplits.set(key, set)
    }
    set.add(id)
  }

  private resolveEndpoint(epP: Endpoint | null, epQ: Endpoint | null, faceP: BFace, faceQ: BFace) {
    const eps = [epP, epQ].filter((e): e is Endpoint => e !== null)
    const vertexEp = eps.find((e) => e.vert >= 0)
    if (vertexEp) {
      for (const e of eps) if (e.edge) this.registerEdgeSplit(e.edge, vertexEp.vert)
      return vertexEp.vert
    }
    let key: string
    let co: Vec3
    if (epP && epQ) {
      const k1 = edgeKey(epP.edge![0], epP.edge![1])
      const k2 = edgeKey(epQ.edge![0], epQ.edge![1])
      key = k1 < k2 ? `ee:${k1}|${k2}` : `ee:${k2}|${k1}`
      co = epP.co
    } else if (epP) {
      key = `ef:${edgeKey(epP.edge![0], epP.edge![1])}|${faceQ.index}`
      co = this.edgeFacePoint(epP.edge![0], epP.edge![1], faceQ, epP.co)
    } else {
      key = `ef:${edgeKey(epQ!.edge![0], epQ!.edge![1])}|${faceP.index}`
      co = this.edgeFacePoint(epQ!.edge![0], epQ!.edge![1], faceP, epQ!.co)
    }
    let id = this.pointCache.get(key)
    if (id === undefined) {
      id = this.findNear(co)
      if (id < 0) {
        id = this.addVert(this.floatMode ? co : [co[0], co[1], co[2]], -1, -1, false)
      }
      this.pointCache.set(key, id)
    }
    for (const e of eps) if (e.edge) this.registerEdgeSplit(e.edge, id)
    return id
  }

  /** Split a segment where tessellation diagonals of either face cross it. */
  private splitByDiagonals(faceP: BFace, faceQ: BFace, p: number, q: number) {
    const a = this.co(p)
    const b = this.co(q)
    const ab = sub(b, a)
    const len2 = dot(ab, ab)
    const len = Math.sqrt(len2)
    const pts: { s: number; id: number }[] = []
    const test = (face: BFace, other: BFace) => {
      // Intersect in the plane of the diagonal's face (robust for slightly non-planar faces).
      const [ux, uy] = orthoBasis(face.n)
      const pa = [dot(ux, a), dot(uy, a)]
      const pab = [dot(ux, ab), dot(uy, ab)]
      for (const [d0, d1] of face.diagonals) {
        const c0 = this.co(d0)
        const c1 = this.co(d1)
        const q0 = [dot(ux, c0), dot(uy, c0)]
        const qd = [dot(ux, c1) - q0[0], dot(uy, c1) - q0[1]]
        const den = pab[0] * qd[1] - pab[1] * qd[0]
        if (den === 0) continue
        const w = [q0[0] - pa[0], q0[1] - pa[1]]
        const s = (w[0] * qd[1] - w[1] * qd[0]) / den
        const u = (w[0] * pab[1] - w[1] * pab[0]) / den
        const qlen = Math.hypot(qd[0], qd[1])
        if (s * len <= this.tol || (1 - s) * len <= this.tol) continue
        if (u * qlen <= this.tol || (1 - u) * qlen <= this.tol) continue
        const x = addScaled(a, ab, s)
        const key = `ef:${edgeKey(d0, d1)}|${other.index}`
        let id = this.pointCache.get(key)
        if (id === undefined) {
          const co = this.edgeFacePoint(d0, d1, other, x)
          id = this.findNear(co)
          if (id < 0) id = this.addVert(co, -1, -1, true)
          this.pointCache.set(key, id)
        }
        if (id !== p && id !== q) pts.push({ s, id })
      }
    }
    test(faceP, faceQ)
    test(faceQ, faceP)
    pts.sort((x, y) => x.s - y.s)
    const chain = [p]
    for (const pt of pts) if (chain[chain.length - 1] !== pt.id) chain.push(pt.id)
    if (chain[chain.length - 1] !== q) chain.push(q)
    return chain
  }

  intersectPair(faceP: BFace, faceQ: BFace) {
    for (let c = 0; c < 3; c += 1) {
      if (faceP.max[c] < faceQ.min[c] - this.tol || faceQ.max[c] < faceP.min[c] - this.tol) return
    }
    const dirRaw = cross(faceP.n, faceQ.n)
    if (length(dirRaw) < 1e-9) return
    const dir = normalized(dirRaw)
    const ivP = this.lineIntervals(faceP, faceQ.n, faceQ.d, dir)
    if (ivP.length === 0) return
    const ivQ = this.lineIntervals(faceQ, faceP.n, faceP.d, dir)
    for (const [loP, hiP] of ivP) {
      for (const [loQ, hiQ] of ivQ) {
        const lo = Math.max(loP.t, loQ.t)
        const hi = Math.min(hiP.t, hiQ.t)
        if (hi - lo <= this.tol) continue
        const pickLo = Math.abs(loP.t - loQ.t) <= this.tol ? [loP, loQ] : loP.t > loQ.t ? [loP, null] : [null, loQ]
        const pickHi = Math.abs(hiP.t - hiQ.t) <= this.tol ? [hiP, hiQ] : hiP.t < hiQ.t ? [hiP, null] : [null, hiQ]
        const pId = this.resolveEndpoint(pickLo[0], pickLo[1], faceP, faceQ)
        const qId = this.resolveEndpoint(pickHi[0], pickHi[1], faceP, faceQ)
        if (pId === qId) continue
        // Both solvers intersect triangles, so segments are cut where tessellation edges cross.
        const chain = this.useDiagonals ? this.splitByDiagonals(faceP, faceQ, pId, qId) : [pId, qId]
        for (let i = 0; i + 1 < chain.length; i += 1) {
          this.faceSegs[faceP.index].push([chain[i], chain[i + 1]])
          this.faceSegs[faceQ.index].push([chain[i], chain[i + 1]])
        }
      }
    }
  }

  // -------------------------------------------------------------------------
  // Per-face arrangement
  // -------------------------------------------------------------------------

  /** Like onSegment, measured in the plane spanned by (ux, uy). */
  private onSegment2(id: number, a: number, b: number, ux: Vec3, uy: Vec3) {
    if (id === a || id === b) return -1
    const ca = this.co(a)
    const cb = this.co(b)
    const x = this.co(id)
    const pa = [dot(ux, ca), dot(uy, ca)]
    const ab = [dot(ux, cb) - pa[0], dot(uy, cb) - pa[1]]
    const len2 = ab[0] * ab[0] + ab[1] * ab[1]
    if (len2 === 0) return -1
    const px = [dot(ux, x) - pa[0], dot(uy, x) - pa[1]]
    const s = (px[0] * ab[0] + px[1] * ab[1]) / len2
    const len = Math.sqrt(len2)
    if (s * len <= this.tol || (1 - s) * len <= this.tol) return -1
    if (Math.abs(px[0] * ab[1] - px[1] * ab[0]) / len > this.tol) return -1
    return s
  }

  /** Is point `p` on the closed segment (a, b) (within tolerance)? */
  onClosedSegment(p: Vec3, a: number, b: number) {
    const pa = this.co(a)
    const ab = sub(this.co(b), pa)
    const len2 = dot(ab, ab)
    if (len2 === 0) return false
    const s = dot(sub(p, pa), ab) / len2
    const len = Math.sqrt(len2)
    if (s * len < -this.tol || (s - 1) * len > this.tol) return false
    return length(sub(p, addScaled(pa, ab, s))) <= this.tol
  }

  /** Is vertex `id` on the infinite line through a and b (within tolerance)? */
  onLine(id: number, a: number, b: number) {
    if (id === a || id === b) return true
    const pa = this.co(a)
    const ab = sub(this.co(b), pa)
    const len2 = dot(ab, ab)
    if (len2 === 0) return false
    const x = this.co(id)
    const s = dot(sub(x, pa), ab) / len2
    return length(sub(x, addScaled(pa, ab, s))) <= this.tol
  }

  onSegmentParam(id: number, a: number, b: number) {
    return this.onSegment(id, a, b)
  }

  private onSegment(id: number, a: number, b: number) {
    if (id === a || id === b) return -1
    const pa = this.co(a)
    const ab = sub(this.co(b), pa)
    const len2 = dot(ab, ab)
    if (len2 === 0) return -1
    const x = this.co(id)
    const s = dot(sub(x, pa), ab) / len2
    const len = Math.sqrt(len2)
    if (s * len <= this.tol || (1 - s) * len <= this.tol) return -1
    if (length(sub(x, addScaled(pa, ab, s))) > this.tol) return -1
    return s
  }

  faceArrangement(face: BFace, isolated: number[]): FaceResult {
    const [ux, uy] = orthoBasis(face.n)
    const vs = face.verts
    const segs = this.faceSegs[face.index]
    let anySplit = false
    for (let i = 0; i < vs.length; i += 1) {
      if (this.edgeSplits.has(edgeKey(vs[i], vs[(i + 1) % vs.length]))) anySplit = true
    }
    if (face.degenerate || (segs.length === 0 && !anySplit && isolated.length === 0)) {
      return {
        face,
        regions: [{ outer: vs.slice(), holes: [], original: true }],
        firstRegion: 0,
        ux,
        uy,
        constrained: new Set(),
      }
    }

    const nodes = new Set<number>(vs)
    for (const [a, b] of segs) {
      nodes.add(a)
      nodes.add(b)
    }
    for (let i = 0; i < vs.length; i += 1) {
      const split = this.edgeSplits.get(edgeKey(vs[i], vs[(i + 1) % vs.length]))
      if (split) for (const id of split) nodes.add(id)
    }
    for (const id of isolated) nodes.add(id)

    interface AEdge {
      a: number
      b: number
      boundary: boolean
      /** EXACT: piece of a tessellation diagonal (dissolvable when merging). */
      diag?: boolean
    }
    const edges = new Map<string, AEdge>()
    const boundaryDir = new Set<string>()
    const chainEdges = (a: number, b: number, boundary: boolean, diag = false) => {
      const inner: { s: number; id: number }[] = []
      for (const id of nodes) {
        const s = this.onSegment2(id, a, b, ux, uy)
        if (s >= 0) inner.push({ s, id })
      }
      inner.sort((x, y) => x.s - y.s)
      const chain = [a, ...inner.map((x) => x.id), b]
      for (let i = 0; i + 1 < chain.length; i += 1) {
        const u = chain[i]
        const v = chain[i + 1]
        if (u === v) continue
        const key = edgeKey(u, v)
        const existing = edges.get(key)
        if (existing) {
          if (boundary && !existing.boundary) edges.set(key, { a: u, b: v, boundary: true })
          else if (!diag && existing.diag) existing.diag = false
        } else {
          edges.set(key, { a: u, b: v, boundary, diag })
        }
        if (boundary) boundaryDir.add(`${u}>${v}`)
      }
    }
    for (let i = 0; i < vs.length; i += 1) chainEdges(vs[i], vs[(i + 1) % vs.length], true)
    for (const [a, b] of segs) chainEdges(a, b, false)
    // EXACT works on the triangulated input: tessellation diagonals cut the face too and are
    // dissolved again when the triangles are merged back (merge_tris_for_face).
    if (!this.floatMode && this.useDiagonals) for (const [a, b] of face.diagonals) chainEdges(a, b, false, true)

    // Remove dangling (non-boundary) edges: they cannot bound a region.
    for (;;) {
      const degree = new Map<number, number>()
      for (const e of edges.values()) {
        degree.set(e.a, (degree.get(e.a) ?? 0) + 1)
        degree.set(e.b, (degree.get(e.b) ?? 0) + 1)
      }
      let removed = false
      for (const [key, e] of edges) {
        if (!e.boundary && !e.diag && (degree.get(e.a) === 1 || degree.get(e.b) === 1)) {
          edges.delete(key)
          removed = true
        }
      }
      if (!removed) break
    }

    const pos = new Map<number, [number, number]>()
    const projected = (id: number) => {
      let p = pos.get(id)
      if (!p) {
        const c = this.co(id)
        p = [dot(ux, c), dot(uy, c)]
        pos.set(id, p)
      }
      return p
    }

    if (this.floatMode) {
      for (const [a, b] of this.connectIslands(face, [...edges.values()])) {
        edges.set(edgeKey(a, b), { a, b, boundary: false })
      }
    }

    // Planar face traversal.
    const adjacency = new Map<number, { to: number; angle: number }[]>()
    const addHalf = (u: number, v: number) => {
      const pu = projected(u)
      const pv = projected(v)
      const list = adjacency.get(u) ?? []
      list.push({ to: v, angle: Math.atan2(pv[1] - pu[1], pv[0] - pu[0]) })
      adjacency.set(u, list)
    }
    for (const e of edges.values()) {
      addHalf(e.a, e.b)
      addHalf(e.b, e.a)
    }
    for (const list of adjacency.values()) list.sort((x, y) => x.angle - y.angle)
    const visited = new Set<string>()
    const loops: number[][] = []
    for (const [u, list] of adjacency) {
      for (const { to } of list) {
        if (visited.has(`${u}>${to}`)) continue
        const loop: number[] = []
        let cu = u
        let cv = to
        let guard = 0
        while (!visited.has(`${cu}>${cv}`) && guard < 100000) {
          guard += 1
          visited.add(`${cu}>${cv}`)
          loop.push(cu)
          const around = adjacency.get(cv)!
          const idx = around.findIndex((h) => h.to === cu)
          const next = around[(idx - 1 + around.length) % around.length].to
          cu = cv
          cv = next
        }
        loops.push(loop)
      }
    }
    const area = (loop: number[]) => {
      let a = 0
      for (let i = 0; i < loop.length; i += 1) {
        const p = projected(loop[i])
        const q = projected(loop[(i + 1) % loop.length])
        a += p[0] * q[1] - q[0] * p[1]
      }
      return a / 2
    }
    const positive: { loop: number[]; area: number; holes: number[][] }[] = []
    const holes: number[][] = []
    for (const loop of loops) {
      const a = area(loop)
      let outside = false
      for (let i = 0; i < loop.length && !outside; i += 1) {
        if (boundaryDir.has(`${loop[(i + 1) % loop.length]}>${loop[i]}`)) outside = true
      }
      if (outside) continue
      if (a > 0) positive.push({ loop, area: a, holes: [] })
      else if (a < 0) holes.push(loop)
    }
    for (const hole of holes) {
      // A point just outside the hole loop (to the left of its clockwise traversal).
      const p = projected(hole[0])
      const q = projected(hole[1])
      const dx = q[0] - p[0]
      const dy = q[1] - p[1]
      const l = Math.hypot(dx, dy) || 1
      const off = Math.min(this.tol * 10, l * 1e-3)
      const test: [number, number] = [(p[0] + q[0]) / 2 - (dy / l) * off, (p[1] + q[1]) / 2 + (dx / l) * off]
      let best: (typeof positive)[number] | null = null
      for (const region of positive) {
        if (best && region.area >= best.area) continue
        if (pointInLoop(test, region.loop.map(projected))) best = region
      }
      if (best) best.holes.push(hole)
    }
    // Vertices of other operands touching the face interior become point holes (EXACT).
    for (const id of isolated) {
      if (adjacency.has(id)) continue
      const test = projected(id)
      let best: (typeof positive)[number] | null = null
      for (const region of positive) {
        if (best && region.area >= best.area) continue
        if (pointInLoop(test, region.loop.map(projected))) best = region
      }
      if (best) best.holes.push([id])
    }
    const regions: Region[] = positive.map((r) => ({ outer: r.loop, holes: r.holes, original: false }))
    const constrained = new Set<string>()
    for (const [key, e] of edges) if (!e.diag) constrained.add(key)
    // The region adjacent to the first boundary edge keeps the face slot (FLOAT order).
    let firstRegion = 0
    const firstDir = [...boundaryDir].find((k) => k.startsWith(`${vs[0]}>`))
    if (firstDir) {
      const [u, v] = firstDir.split(">").map(Number)
      const found = regions.findIndex((r) => r.outer.some((id, i) => id === u && r.outer[(i + 1) % r.outer.length] === v))
      if (found >= 0) firstRegion = found
    }
    return { face, regions, firstRegion, ux, uy, constrained }
  }

  /**
   * `BM_face_split_edgenet_connect_islands` (bmesh_polygon_edgenet.cc): connect edge-net
   * islands that do not touch the face boundary with bridge edges.
   */
  private connectIslands(face: BFace, edgeList: { a: number; b: number; boundary: boolean }[]): [number, number][] {
    // edge_arr: edge-net first, then the face boundary.
    const net = edgeList.filter((e) => !e.boundary)
    const boundary = edgeList.filter((e) => e.boundary)
    const edgeArr = [...net, ...boundary].map((e) => [e.a, e.b] as [number, number])
    if (net.length === 0) return []
    const incident = new Map<number, number[]>()
    edgeArr.forEach(([a, b], i) => {
      for (const v of [a, b]) {
        const list = incident.get(v) ?? []
        list.push(i)
        incident.set(v, list)
      }
    })
    // Groups, discovered scanning edge_arr backwards (boundary group first).
    const edgeGroup = new Array<number>(edgeArr.length).fill(-1)
    const groups: { edges: number[]; verts: number[] }[] = []
    for (let start = edgeArr.length - 1; start >= 0; start -= 1) {
      if (edgeGroup[start] >= 0) continue
      const gi = groups.length
      const group = { edges: [] as number[], verts: [] as number[] }
      const seenVerts = new Set<number>([edgeArr[start][0]])
      const stack = [edgeArr[start][0]]
      while (stack.length) {
        const v = stack.pop()!
        group.verts.push(v)
        for (const ei of incident.get(v) ?? []) {
          if (edgeGroup[ei] >= 0) continue
          edgeGroup[ei] = gi
          group.edges.unshift(ei)
          const o = edgeArr[ei][0] === v ? edgeArr[ei][1] : edgeArr[ei][0]
          if (!seenVerts.has(o)) {
            seenVerts.add(o)
            stack.push(o)
          }
        }
      }
      groups.push(group)
    }
    if (groups.length < 2) return []

    // axis_dominant_v3_to_m3(face normal), float32.
    const nf = normalized([f32(face.n[0]), f32(face.n[1]), f32(face.n[2])])
    const [n1, n2] = orthoBasis([f32(nf[0]), f32(nf[1]), f32(nf[2])], f32)
    const axisValue = (id: number): [number, number] => {
      const c = this.co(id).map(f32) as Vec3
      return [fdot(n1, c), fdot(n2, c)]
    }
    const cmp = (a: [number, number], b: [number, number]) =>
      a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : a[1] < b[1] ? -1 : a[1] > b[1] ? 1 : 0
    interface Group {
      edges: number[]
      verts: number[]
      min: number
      max: number
      minAxis: [number, number]
      maxAxis: [number, number]
      hasPrevEdge: boolean
    }
    const groupArr: Group[] = groups.map((g) => {
      let min = edgeArr[g.edges[0]][0]
      let max = edgeArr[g.edges[0]][1]
      let minAxis: [number, number] = [Number.MAX_VALUE, Number.MAX_VALUE]
      let maxAxis: [number, number] = [-Number.MAX_VALUE, -Number.MAX_VALUE]
      for (const ei of g.edges) {
        for (const v of edgeArr[ei]) {
          const val = axisValue(v)
          if (cmp(val, minAxis) === -1) {
            min = v
            minAxis = val
          }
          if (cmp(val, maxAxis) === 1) {
            max = v
            maxAxis = val
          }
        }
      }
      return { edges: g.edges, verts: g.verts, min, max, minAxis, maxAxis, hasPrevEdge: false }
    })
    groupArr.sort((a, b) => cmp(a.minAxis, b.minAxis) || cmp(a.maxAxis, b.maxAxis))

    // Relative projected coordinates and vertex -> group table.
    const ref = this.co(face.verts[0]).map(f32) as Vec3
    const co2 = new Map<number, [number, number]>()
    const vertGroup = new Map<number, number>()
    groupArr.forEach((g, gi) => {
      for (const ei of g.edges) {
        for (const v of edgeArr[ei]) {
          if (vertGroup.has(v)) continue
          vertGroup.set(v, gi)
          const rel = fsub(this.co(v).map(f32) as Vec3, ref)
          co2.set(v, [fdot(n1, rel), fdot(n2, rel)])
        }
      }
    })
    const P = (v: number) => co2.get(v)!
    const newEdges: [number, number][] = []
    const blacklisted = new Set<number>()

    const raySeg = (o: [number, number], dir: [number, number], a: [number, number], b: [number, number]) => {
      // isect_ray_seg_v2
      const v0 = [f32(a[0] - o[0]), f32(a[1] - o[1])]
      const v1 = [f32(b[0] - o[0]), f32(b[1] - o[1])]
      const s10 = [f32(v1[0] - v0[0]), f32(v1[1] - v0[1])]
      const det = f32(f32(dir[0] * s10[1]) - f32(dir[1] * s10[0]))
      if (det === 0) return -1
      const v = f32(f32(v0[0] * v1[1]) - f32(v0[1] * v1[0]))
      const p = [f32(f32(dir[0] * v) / det), f32(f32(dir[1] * v) / det)]
      const t = f32(f32(f32(p[0] * dir[0]) + f32(p[1] * dir[1])) / f32(f32(dir[0] * dir[0]) + f32(dir[1] * dir[1])))
      if (!(t >= 0)) return -1
      const h = [f32(v1[0] - p[0]), f32(v1[1] - p[1])]
      const u = f32(f32(f32(s10[0] * h[0]) + f32(s10[1] * h[1])) / f32(f32(s10[0] * s10[0]) + f32(s10[1] * s10[1])))
      if (!(u >= 0 && u <= 1)) return -1
      return t
    }
    const segSeg = (v0: [number, number], v1: [number, number], v2: [number, number], v3: [number, number]) => {
      // isect_seg_seg_v2_point_ex with endpoint_bias 1e-4 (non-collinear case)
      const bias = 1e-4
      const s10 = [v1[0] - v0[0], v1[1] - v0[1]]
      const s32 = [v3[0] - v2[0], v3[1] - v2[1]]
      const s30 = [v3[0] - v0[0], v3[1] - v0[1]]
      const d = s10[0] * s32[1] - s10[1] * s32[0]
      if (d === 0) return null
      const u = (s30[0] * s32[1] - s30[1] * s32[0]) / d
      let v = (s10[0] * s30[1] - s10[1] * s30[0]) / d
      if (u < -bias || u > 1 + bias || v < -bias || v > 1 + bias) return null
      const vi: [number, number] = [v0[0] + s10[0] * u, v0[1] + s10[1] * u]
      v = ((vi[0] - v2[0]) * s32[0] + (vi[1] - v2[1]) * s32[1]) / (s32[0] * s32[0] + s32[1] * s32[1])
      if (v < -bias || v > 1 + bias) return null
      return vi
    }
    const factor2 = (p: [number, number], a: [number, number], b: [number, number]) => {
      const u = [b[0] - a[0], b[1] - a[1]]
      const dd = u[0] * u[0] + u[1] * u[1]
      return dd > 0 ? ((p[0] - a[0]) * u[0] + (p[1] - a[1]) * u[1]) / dd : 0
    }
    const edgeIsectVerts = (e: [number, number], va: number, vb: number) => {
      if (e[0] === va || e[1] === va || e[0] === vb || e[1] === vb) return null
      return segSeg(P(va), P(vb), P(e[0]), P(e[1]))
    }

    const testVert = (curGroup: number, origin: number, other: number) => {
      const o = P(origin)
      const t = P(other)
      const distOrig = Math.hypot(t[0] - o[0], t[1] - o[1])
      let hitDist = distOrig
      let hit: [number, number] | null = null
      for (const e of edgeArr) {
        const isect = edgeIsectVerts(e, origin, other)
        if (!isect) continue
        const distNew = distOrig * factor2(isect, o, t)
        if (distNew < hitDist && distNew > 0 && vertGroup.get(e[0]) !== curGroup) {
          hitDist = distNew
          hit = e
        }
      }
      if (!hit) {
        let tBest = 1
        for (const e of newEdges) {
          const isect = edgeIsectVerts(e, origin, other)
          if (!isect) continue
          const tt = factor2(isect, o, t)
          if (tt < tBest) {
            tBest = tt
            hit = e
          }
        }
      }
      return hit
    }
    const testRay = (curGroup: number, origin: number, dir: [number, number]) => {
      const o = P(origin)
      let best = Number.MAX_VALUE
      let hit: [number, number] | null = null
      for (const e of edgeArr) {
        const dist = raySeg(o, dir, P(e[0]), P(e[1]))
        if (dist < 0 || !(dist < best && dist > 0)) continue
        if (e[0] === origin || e[1] === origin) continue
        if (vertGroup.get(e[0]) === curGroup) continue
        best = dist
        hit = e
      }
      if (hit) {
        for (const e of newEdges) {
          const dist = raySeg(o, dir, P(e[0]), P(e[1]))
          if (dist < 0 || e[0] === origin || e[1] === origin) continue
          if (dist < best) {
            best = dist
            hit = e
          }
        }
      }
      return hit
    }
    const findConnection = (curGroup: number, origin: number, positive: boolean) => {
      const dir: [number, number] = [positive ? 1 : -1, 0]
      let eHit = testRay(curGroup, origin, dir)
      if (!eHit) return -1
      const o = P(origin)
      const stack: number[] = []
      const black: number[] = []
      let other = -1
      let fallback: number
      for (;;) {
        const e: [number, number] = eHit!
        const d0 = (P(e[0])[0] - o[0]) ** 2 + (P(e[0])[1] - o[1]) ** 2
        const d1 = (P(e[1])[0] - o[0]) ** 2 + (P(e[1])[1] - o[1]) ** 2
        const pair = d0 > d1 ? [e[0], e[1]] : [e[1], e[0]]
        for (const v of pair) {
          if (blacklisted.has(v)) continue
          const x = P(v)[0]
          if (positive ? x > o[0] : x < o[0]) {
            stack.push(v)
            black.push(v)
            blacklisted.add(v)
          }
        }
        fallback = other
        other = stack.length ? stack.pop()! : -1
        if (other < 0) break
        eHit = testVert(curGroup, origin, other)
        if (!eHit) break
      }
      if (other < 0) other = fallback
      for (const v of black) blacklisted.delete(v)
      return other
    }

    const existing = new Set(edgeArr.map(([a, b]) => edgeKey(a, b)))
    const addBridge = (a: number, b: number) => {
      const key = edgeKey(a, b)
      if (a === b || existing.has(key)) return
      existing.add(key)
      newEdges.push([a, b])
    }
    for (let gi = 1; gi < groupArr.length; gi += 1) {
      const g = groupArr[gi]
      if (!g.hasPrevEdge) {
        const other = findConnection(gi, g.min, false)
        if (other >= 0) addBridge(g.min, other)
      }
      const other = findConnection(gi, g.max, true)
      if (other >= 0) {
        addBridge(g.max, other)
        groupArr[vertGroup.get(other)!].hasPrevEdge = true
      }
    }
    return newEdges
  }
}

function pointInLoop(p: [number, number], poly: [number, number][]) {
  let inside = false
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i, i += 1) {
    const a = poly[i]
    const b = poly[j]
    if (a[1] > p[1] !== b[1] > p[1] && p[0] < ((b[0] - a[0]) * (p[1] - a[1])) / (b[1] - a[1]) + a[0]) inside = !inside
  }
  return inside
}

// ---------------------------------------------------------------------------
// Region triangulation, interior points and Blender's triangle merging
// ---------------------------------------------------------------------------

function triangulateRegion(region: Region, project: (id: number) => [number, number]) {
  const loops = [region.outer, ...region.holes]
  const ids = loops.flat()
  const contour = region.outer.map((id) => new Vector2(...project(id)))
  const holes = region.holes.map((h) => h.map((id) => new Vector2(...project(id))))
  const tris = ShapeUtils.triangulateShape(contour, holes).map((t) => t.map((i) => ids[i]))
  // Make all triangles counter-clockwise.
  for (const t of tris) {
    const a = project(t[0])
    const b = project(t[1])
    const c = project(t[2])
    if ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]) < 0) {
      const tmp = t[1]
      t[1] = t[2]
      t[2] = tmp
    }
  }
  return tris
}

/** Lawson flips toward a constrained Delaunay triangulation (Blender uses CDT). */
function delaunayFlip(tris: number[][], constrained: Set<string>, project: (id: number) => [number, number]) {
  const inCircle = (a: number, b: number, c: number, d: number) => {
    const pa = project(a)
    const pb = project(b)
    const pc = project(c)
    const pd = project(d)
    const adx = pa[0] - pd[0]
    const ady = pa[1] - pd[1]
    const bdx = pb[0] - pd[0]
    const bdy = pb[1] - pd[1]
    const cdx = pc[0] - pd[0]
    const cdy = pc[1] - pd[1]
    const det =
      (adx * adx + ady * ady) * (bdx * cdy - cdx * bdy) -
      (bdx * bdx + bdy * bdy) * (adx * cdy - cdx * ady) +
      (cdx * cdx + cdy * cdy) * (adx * bdy - bdx * ady)
    return det > 1e-12
  }
  const ccw = (a: number, b: number, c: number) => {
    const pa = project(a)
    const pb = project(b)
    const pc = project(c)
    return (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0]) > 1e-14
  }
  for (let iter = 0; iter < tris.length * tris.length + 10; iter += 1) {
    const owner = new Map<string, number>()
    tris.forEach((t, i) => {
      for (let k = 0; k < 3; k += 1) owner.set(`${t[k]}>${t[(k + 1) % 3]}`, i)
    })
    let flipped = false
    for (let i = 0; i < tris.length && !flipped; i += 1) {
      const t = tris[i]
      for (let k = 0; k < 3; k += 1) {
        const a = t[k]
        const b = t[(k + 1) % 3]
        const c = t[(k + 2) % 3]
        if (constrained.has(edgeKey(a, b))) continue
        const j = owner.get(`${b}>${a}`)
        if (j === undefined) continue
        const u = tris[j]
        const d = u.find((x) => x !== a && x !== b)!
        if (!inCircle(a, b, c, d)) continue
        if (!ccw(c, a, d) || !ccw(d, b, c)) continue
        tris[i] = [c, a, d]
        tris[j] = [d, b, c]
        flipped = true
        break
      }
    }
    if (!flipped) break
  }
}

/** Port of `init_face_merge_state` + `do_dissolve` (blenlib/intern/mesh_boolean.cc). */
function mergeTriangles(tris: number[][], constrained: Set<string>, co: (id: number) => Vec3): number[][] {
  interface MergeEdge {
    lenSq: number
    v1: number
    v2: number
    left: number
    right: number
    dissolvable: boolean
  }
  interface MergeFace {
    vert: number[]
    edge: number[]
    mergeTo: number
  }
  const faces: MergeFace[] = []
  const edges: MergeEdge[] = []
  const edgeMap = new Map<string, number>()
  for (const tri of tris) {
    const f = faces.length
    const mf: MergeFace = { vert: tri.slice(), edge: [], mergeTo: -1 }
    faces.push(mf)
    for (let i = 0; i < 3; i += 1) {
      const va = tri[i]
      const vb = tri[(i + 1) % 3]
      const v1 = Math.min(va, vb)
      const v2 = Math.max(va, vb)
      const key = `${v1},${v2}`
      let me = edgeMap.get(key)
      if (me === undefined) {
        const d = sub(co(v2), co(v1))
        me = edges.length
        edges.push({ lenSq: dot(d, d), v1, v2, left: -1, right: -1, dissolvable: !constrained.has(key) })
        edgeMap.set(key, me)
      }
      const e = edges[me]
      if (e.v1 === va) {
        if (e.left !== -1) e.dissolvable = false
        else e.left = f
      } else if (e.right !== -1) {
        e.dissolvable = false
      } else {
        e.right = f
      }
      mf.edge.push(me)
    }
  }
  const order = edges.map((_, i) => i).filter((i) => edges[i].dissolvable)
  order.sort((a, b) => edges[b].lenSq - edges[a].lenSq || a - b)
  for (const meIndex of order) {
    const me = edges[meIndex]
    if (me.left === -1 || me.right === -1) continue
    const left = faces[me.left]
    const right = faces[me.right]
    // dissolve_leaves_valid_bmesh
    const aStart = left.edge.indexOf(meIndex)
    let ok = true
    for (let i = (aStart + 1) % left.edge.length; ok && i !== aStart; i = (i + 1) % left.edge.length) {
      if (edges[left.edge[i]].right === me.right) ok = false
    }
    for (const av of left.vert) {
      if (!ok) break
      if (av === me.v1 || av === me.v2) continue
      if (right.vert.includes(av)) ok = false
    }
    if (!ok) continue
    // splice_faces
    const bStart = right.edge.indexOf(meIndex)
    const sv: number[] = []
    const se: number[] = []
    for (let ai = 0; ai < aStart; ai += 1) {
      sv.push(left.vert[ai])
      se.push(left.edge[ai])
    }
    for (let bi = (bStart + 1) % right.vert.length; bi !== bStart; bi = (bi + 1) % right.vert.length) {
      sv.push(right.vert[bi])
      se.push(right.edge[bi])
      const e = edges[right.edge[bi]]
      if (right.vert[bi] === e.v1) e.left = me.left
      else e.right = me.left
    }
    for (let ai = aStart + 1; ai < left.vert.length; ai += 1) {
      sv.push(left.vert[ai])
      se.push(left.edge[ai])
    }
    right.mergeTo = me.left
    left.vert = sv
    left.edge = se
    me.left = -1
    me.right = -1
  }
  return faces.filter((f) => f.mergeTo === -1).map((f) => f.vert)
}

// ---------------------------------------------------------------------------
// Classification
// ---------------------------------------------------------------------------

interface WindingTri {
  a: Vec3
  b: Vec3
  c: Vec3
  face: number
}

function solidAngle(p: Vec3, t: WindingTri) {
  const a = sub(t.a, p)
  const b = sub(t.b, p)
  const c = sub(t.c, p)
  const la = length(a)
  const lb = length(b)
  const lc = length(c)
  const det = dot(a, cross(b, c))
  const den = la * lb * lc + dot(a, b) * lc + dot(a, c) * lb + dot(b, c) * la
  return 2 * Math.atan2(det, den)
}

function applyBoolOp(op: BooleanOperation, winding: number[]) {
  switch (op) {
    case "INTERSECT":
      return winding.every((w) => w !== 0)
    case "UNION":
      return winding.some((w) => w !== 0)
    case "DIFFERENCE":
      if (winding[0] === 0) return false
      for (let i = 1; i < winding.length; i += 1) if (winding[i] >= 1) return false
      return true
  }
}

// ---------------------------------------------------------------------------
// Solver driver
// ---------------------------------------------------------------------------

function meshDataOf(mesh: GeoState, flip = false): MeshData | null {
  if (mesh.kind !== "mesh" || !mesh.topology) return null
  const topo = mesh.topology
  const faceCount = mesh.domains.face.count
  const faceEdges: number[][] = []
  for (let f = 0; f < faceCount; f += 1) {
    const s = topo.faceOffsets[f]
    const e = f + 1 < faceCount ? topo.faceOffsets[f + 1] : topo.cornerPointIndices.length
    const list: number[] = []
    for (let c = s; c < e; c += 1) list.push(topo.cornerEdgeIndices ? topo.cornerEdgeIndices[c] : -1)
    faceEdges.push(list)
  }
  let faces = facesOf(mesh)
  if (flip) {
    // meshes_to_imesh: face_vert[flen - i - 1] = v_i, with the side edges following along.
    faces = faces.map((f) => f.slice().reverse())
    for (let f = 0; f < faceEdges.length; f += 1) {
      const e = faceEdges[f]
      const n = e.length
      const flipped = new Array<number>(n)
      for (let i = 0; i < n; i += 1) flipped[i < n - 1 ? n - i - 2 : n - 1] = e[i]
      faceEdges[f] = flipped
    }
  }
  return { positions: positionsOf(mesh), faces, faceEdges, edgeCount: mesh.domains.edge.count }
}

interface OutFace {
  verts: number[]
  /** Input face (BFace index == joined face index) the output face came from. */
  src: number
}

interface KernelOutput {
  state: BooleanState
  faces: OutFace[]
  floatMode: boolean
}

function runBoolean(meshes: MeshData[], op: BooleanOperation, solver: BooleanSolver, useSelf: boolean): KernelOutput {
  const floatMode = solver === "FLOAT"
  const state = new BooleanState(meshes, floatMode, solver !== "MANIFOLD")
  const faces = state.faces
  const nshapes = meshes.length

  // Intersect faces. FLOAT only intersects operand 0 against operand 1.
  for (let i = 0; i < faces.length; i += 1) {
    if (faces[i].degenerate) continue
    for (let j = i + 1; j < faces.length; j += 1) {
      if (faces[j].degenerate) continue
      if (faces[i].mesh === faces[j].mesh) {
        if (!useSelf) continue
        if (faces[i].verts.some((v) => faces[j].verts.includes(v))) continue
      }
      state.intersectPair(faces[i], faces[j])
    }
  }

  // EXACT: vertices of other operands touching a face interior are inserted into it.
  const isolated: number[][] = faces.map(() => [])
  if (solver === "EXACT") {
    for (const face of faces) {
      if (face.degenerate) continue
      const [ux, uy] = orthoBasis(face.n)
      const poly = face.verts.map((id) => [dot(ux, state.co(id)), dot(uy, state.co(id))] as [number, number])
      state.verts.forEach((v, id) => {
        if (v.orig < 0 || face.verts.includes(id)) return
        if (v.mesh === face.mesh && !useSelf) return
        const p = v.co
        for (let c = 0; c < 3; c += 1) if (p[c] < face.min[c] - state.tol || p[c] > face.max[c] + state.tol) return
        if (Math.abs(dot(face.n, p) - face.d) > state.tol) return
        for (let i = 0; i < face.verts.length; i += 1) {
          const a = face.verts[i]
          const b = face.verts[(i + 1) % face.verts.length]
          if (state.onSegmentParam(id, a, b) >= 0) {
            state.registerEdgeSplit([a, b], id)
            return
          }
        }
        if (pointInLoop([dot(ux, p), dot(uy, p)], poly)) isolated[face.index].push(id)
      })
    }
  }
  const results = faces.map((f) => state.faceArrangement(f, isolated[f.index]))

  // Winding-number classification of every region.
  const windingTris: WindingTri[][] = meshes.map(() => [])
  for (const face of faces) {
    if (face.degenerate) continue
    const p0 = state.co(face.verts[0])
    for (let k = 1; k + 1 < face.verts.length; k += 1) {
      windingTris[face.mesh].push({ a: p0, b: state.co(face.verts[k]), c: state.co(face.verts[k + 1]), face: face.index })
    }
  }
  const windingAt = (p: Vec3, shape: number, excludeFace: number) => {
    let sum = 0
    for (const t of windingTris[shape]) if (t.face !== excludeFace) sum += solidAngle(p, t)
    return sum / (4 * Math.PI)
  }

  interface OutRegion {
    region: Region
    keep: boolean
    flip: boolean
  }
  const classified: OutRegion[][] = results.map((res) => {
    const { face, ux, uy } = res
    const project = (id: number): [number, number] => {
      const c = state.co(id)
      return [dot(ux, c), dot(uy, c)]
    }
    return res.regions.map((region) => {
      if (face.degenerate) return { region, keep: false, flip: false }
      const tris = triangulateRegion(region, project)
      let best: number[] | null = null
      let bestArea = 0
      for (const t of tris) {
        const a = project(t[0])
        const b = project(t[1])
        const c = project(t[2])
        const ar = Math.abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
        if (ar > bestArea) {
          bestArea = ar
          best = t
        }
      }
      if (!best) return { region, keep: false, flip: false }
      const c2 = [best.map(project).reduce((s, p) => s + p[0], 0) / 3, best.map(project).reduce((s, p) => s + p[1], 0) / 3]
      const point = addScaled(addScaled(addScaled([0, 0, 0], ux, c2[0]), uy, c2[1]), face.n, face.d)
      const front: number[] = []
      const back: number[] = []
      for (let s = 0; s < nshapes; s += 1) {
        if (s === face.mesh) {
          // Without self intersection an operand is assumed to be a closed, non-overlapping
          // surface: its own winding is 0 in front of the face and 1 behind it.
          const w = useSelf ? windingAt(point, s, face.index) : 0.5
          front.push(Math.round(w - 0.5))
          back.push(Math.round(w + 0.5))
        } else {
          const w = Math.round(windingAt(point, s, -1))
          front.push(w)
          back.push(w)
        }
      }
      const inFront = applyBoolOp(op, front)
      const inBack = applyBoolOp(op, back)
      return { region, keep: inFront !== inBack, flip: inFront }
    })
  })

  const flipLoop = (loop: number[]) => [loop[0], ...loop.slice(1).reverse()]

  if (!floatMode) {
    // EXACT: faces in input face order; regions with holes are split by merging triangles.
    const outFaces: OutFace[] = []
    results.forEach((res, fi) => {
      const project = (id: number): [number, number] => {
        const c = state.co(id)
        return [dot(res.ux, c), dot(res.uy, c)]
      }
      const kept = classified[fi].filter((c) => c.keep)
      if (kept.length === 1 && kept[0].region.original) {
        // Unchanged input face (the "quad recovery" case keeps the original corner order).
        outFaces.push({ verts: kept[0].flip ? flipLoop(kept[0].region.outer) : kept[0].region.outer, src: fi })
        return
      }
      // merge_tris_for_face: triangulate the surviving pieces and greedily dissolve every
      // edge that is neither an input edge nor an intersection edge.
      for (const flip of [false, true]) {
        const tris: number[][] = []
        for (const c of kept) {
          if (c.flip !== flip) continue
          const regionTris = triangulateRegion(c.region, project)
          const loopEdges = new Set<string>()
          for (const loop of [c.region.outer, ...c.region.holes]) {
            for (let i = 0; i < loop.length; i += 1) loopEdges.add(edgeKey(loop[i], loop[(i + 1) % loop.length]))
          }
          delaunayFlip(regionTris, loopEdges, project)
          tris.push(...regionTris)
        }
        if (tris.length === 0) continue
        for (const poly of mergeTriangles(tris, res.constrained, (id) => state.co(id))) {
          outFaces.push({ verts: flip ? flipLoop(poly) : poly, src: fi })
        }
      }
    })
    dissolveExactVerts(outFaces, state)
    return { state, faces: outFaces, floatMode: false }
  }

  // FLOAT: original face slots first, extra regions appended.
  interface FloatFace {
    verts: number[]
    keep: boolean
    src: number
  }
  const slotFaces: FloatFace[] = []
  const extraFaces: FloatFace[] = []
  results.forEach((res, fi) => {
    classified[fi].forEach(({ region, keep, flip }, ri) => {
      let loops = [region.outer]
      if (region.holes.length > 0) {
        const project = (id: number): [number, number] => {
          const c = state.co(id)
          return [dot(res.ux, c), dot(res.uy, c)]
        }
        const tris = triangulateRegion(region, project)
        const constrained = new Set<string>()
        for (const loop of [region.outer, ...region.holes]) {
          for (let i = 0; i < loop.length; i += 1) constrained.add(edgeKey(loop[i], loop[(i + 1) % loop.length]))
        }
        loops = mergeTriangles(tris, constrained, (id) => state.co(id))
      }
      loops.forEach((loop, li) => {
        const ff = { verts: flip ? flipLoop(loop) : loop, keep, src: fi }
        if (ri === res.firstRegion && li === 0) slotFaces.push(ff)
        else extraFaces.push(ff)
      })
    })
  })
  const all = [...slotFaces, ...extraFaces]
  // Post-boolean dissolve of verts created on tessellation edges (BM_mesh_intersect).
  for (let id = state.verts.length - 1; id >= 0; id -= 1) {
    if (!state.verts[id].dissolve) continue
    const neighbors = new Set<number>()
    const using: FloatFace[] = []
    for (const f of all) {
      const k = f.verts.indexOf(id)
      if (k < 0) continue
      using.push(f)
      neighbors.add(f.verts[(k + 1) % f.verts.length])
      neighbors.add(f.verts[(k - 1 + f.verts.length) % f.verts.length])
    }
    if (neighbors.size !== 2) continue
    if (using.some((f) => f.verts.length === 3)) continue
    for (const f of using) f.verts = f.verts.filter((v) => v !== id)
  }
  return { state, faces: all.filter((f) => f.keep).map((f) => ({ verts: f.verts, src: f.src })), floatMode: true }
}

/** `find_dissolve_verts` + `dissolve_verts` (blenlib/intern/mesh_boolean.cc). */
function dissolveExactVerts(faces: OutFace[], state: BooleanState) {
  const neighbors = new Map<number, [number, number]>()
  const blocked = new Set<number>()
  for (const { verts: face } of faces) {
    for (let i = 0; i < face.length; i += 1) {
      const v = face[i]
      if (state.verts[v].orig >= 0 || blocked.has(v)) continue
      const n1 = face[(i + 1) % face.length]
      const n2 = face[(i - 1 + face.length) % face.length]
      const prev = neighbors.get(v)
      if (prev) {
        if (!((n1 === prev[1] && n2 === prev[0]) || (n1 === prev[0] && n2 === prev[1]))) blocked.add(v)
      } else {
        neighbors.set(v, [n1, n2])
      }
    }
  }
  const dissolve = new Set<number>()
  for (const [v, [a, b]] of neighbors) {
    if (blocked.has(v)) continue
    const d1 = normalized(sub(state.co(v), state.co(a)))
    const d2 = normalized(sub(state.co(b), state.co(v)))
    if (Math.abs(dot(d1, d2) - 1) < 1e-4) dissolve.add(v)
  }
  if (dissolve.size === 0) return
  for (const face of faces) face.verts = face.verts.filter((v) => !dissolve.has(v))
  for (let i = faces.length - 1; i >= 0; i -= 1) if (faces[i].verts.length < 3) faces.splice(i, 1)
}

/** Output vertex order. */
function vertexOrder(faces: OutFace[], state: BooleanState, floatMode: boolean): number[] {
  const used: number[] = []
  const seen = new Set<number>()
  for (const face of faces) {
    for (const v of face.verts) {
      if (!seen.has(v)) {
        seen.add(v)
        used.push(v)
      }
    }
  }
  if (floatMode) {
    // BMesh order: input verts (in operand order), then new verts in creation order.
    return used.slice().sort((a, b) => a - b)
  }
  // IMesh::populate_vert: original verts sorted by `orig` (their index local to the input
  // mesh, stable w.r.t. first use), then new verts by creation (`Vert::id`).
  const firstUse = new Map(used.map((v, i) => [v, i]))
  return used.slice().sort((a, b) => {
    const va = state.verts[a]
    const vb = state.verts[b]
    if (va.orig >= 0 && vb.orig >= 0) return va.orig - vb.orig || firstUse.get(a)! - firstUse.get(b)!
    if (va.orig >= 0) return -1
    if (vb.orig >= 0) return 1
    return a - b
  })
}

/** Output geometry plus where every element came from (see meshBooleanAttributes.ts). */
function provenanceOf(out: KernelOutput, vertStart: number[]): BooleanProvenance {
  const { state, faces, floatMode } = out
  const order = vertexOrder(faces, state, floatMode)
  const remap = new Map(order.map((v, i) => [v, i]))
  const onClosed = (id: number, a: number, b: number) => id === a || id === b || state.onSegmentParam(id, a, b) >= 0
  const faceEdgeSrc: number[][] = []
  const faceIsect: boolean[][] = []
  for (const face of faces) {
    const src = state.faces[face.src]
    const n = face.verts.length
    const sides: number[] = []
    const isect: boolean[] = []
    for (let i = 0; i < n; i += 1) {
      const u = face.verts[i]
      const v = face.verts[(i + 1) % n]
      let edge = -1
      for (let k = 0; k < src.verts.length; k += 1) {
        const a = src.verts[k]
        const b = src.verts[(k + 1) % src.verts.length]
        if (onClosed(u, a, b) && onClosed(v, a, b)) {
          edge = src.edges[k] ?? -1
          break
        }
      }
      sides.push(edge)
      // Segments may have been cut at verts that were dissolved again, so test the midpoint.
      const mid = lerp(state.co(u), state.co(v), 0.5)
      isect.push(state.faceSegs[src.index].some(([a, b]) => state.onClosedSegment(mid, a, b) && state.onLine(u, a, b) && state.onLine(v, a, b)))
    }
    faceEdgeSrc.push(sides)
    faceIsect.push(isect)
  }
  return {
    positions: order.map((v) => state.co(v)),
    faces: faces.map((f) => f.verts.map((v) => remap.get(v)!)),
    faceSrc: faces.map((f) => f.src),
    vertSrc: order.map((v) => (state.verts[v].orig >= 0 ? vertStart[state.verts[v].mesh] + state.verts[v].orig : -1)),
    vertOrigLocal: order.map((v) => state.verts[v].orig),
    faceEdgeSrc,
    faceIsect,
    faceNetted: faces.map((f) => floatMode && state.faceSegs[f.src].length > 0),
    edgeSplits: floatMode ? edgeSplitsOf(state, vertStart, remap) : undefined,
  }
}

/**
 * FLOAT: verts inserted into every split input edge, keyed by the joined vertex pair
 * "v1,v2" (ascending), sorted along the edge from the lower joined vertex.
 */
function edgeSplitsOf(state: BooleanState, vertStart: number[], remap: Map<number, number>) {
  const joinedOf = (id: number) => {
    const v = state.verts[id]
    return v.orig >= 0 ? vertStart[v.mesh] + v.orig : -1
  }
  const result = new Map<string, { vert: number; co: Vec3 }[]>()
  for (const [key, ids] of state.edgeSplits) {
    const [a, b] = key.split(",").map(Number)
    const ja = joinedOf(a)
    const jb = joinedOf(b)
    if (ja < 0 || jb < 0) continue
    const [lo, hi] = ja < jb ? [a, b] : [b, a]
    const base = state.co(lo)
    const dir = sub(state.co(hi), base)
    const sorted = [...ids].map((id) => ({ id, t: dot(sub(state.co(id), base), dir) })).sort((x, y) => x.t - y.t)
    result.set(`${Math.min(ja, jb)},${Math.max(ja, jb)}`, sorted.map(({ id }) => ({ vert: remap.get(id) ?? -1, co: state.co(id) })))
  }
  return result
}

/** EXACT solver through the port of Blender's mesh arrangements boolean. */
function exactProvenance(
  meshes: GeoState[],
  flips: boolean[],
  joined: JoinedOperands,
  operation: BooleanOperation,
  useSelf: boolean,
  holeTolerant: boolean,
): BooleanProvenance {
  const operands: ExactOperand[] = meshes.map((mesh, mi) => {
    const data = meshDataOf(mesh)!
    return {
      positions: data.positions.map((p) => [p[0], p[1], p[2]] as [number, number, number]),
      faces: data.faces,
      faceEdges: data.faceEdges.map((edges) => edges.map((e) => e + joined.edgeStart[mi])),
      flip: flips[mi],
    }
  })
  const result = exactBoolean(operands, operation, useSelf, holeTolerant)
  const index = new Map(result.verts.map((v, i) => [v, i]))
  return {
    positions: result.verts.map((v) => [v.co[0], v.co[1], v.co[2]] as Vec3),
    faces: result.faces.map((f) => f.vert.map((v) => index.get(v)!)),
    faceSrc: result.faces.map((f) => f.orig),
    vertSrc: result.verts.map((v) => (v.orig >= 0 && v.mesh >= 0 ? joined.vertStart[v.mesh] + v.orig : -1)),
    vertOrigLocal: result.verts.map((v) => v.orig),
    faceEdgeSrc: result.faces.map((f) => f.edgeOrig.slice()),
    faceIsect: result.faces.map((f) => f.isIntersect.slice()),
  }
}

function usableMesh(mesh: GeoState) {
  return mesh.kind === "mesh" && Boolean(mesh.topology)
}

/** One FLOAT boolean between two operands (BM_mesh_intersect on their concatenation). */
function floatPair(a: GeoState, b: GeoState, operation: BooleanOperation, flipB: boolean): GeoState {
  const joined = joinOperands([a, b], "raw")
  const out = runBoolean([meshDataOf(a)!, meshDataOf(b, flipB)!], operation, "FLOAT", false)
  return buildBooleanOutput(joined, provenanceOf(out, joined.vertStart), "FLOAT")
}

/**
 * Mesh Boolean (geometry::boolean::mesh_boolean). `operands` are the meshes in solver order
 * (for DIFFERENCE the first one is "Mesh 1"), already transformed into the target space.
 * The "Intersecting Edges" selection is stored as the edge attribute `isectName` (EXACT and
 * MANIFOLD only).
 */
export function meshBoolean(
  inputs: BooleanOperand[],
  operation: BooleanOperation,
  solver: BooleanSolver,
  options: BooleanOptions = {},
): GeoState {
  const usable = inputs.filter((op) => usableMesh(op.mesh))
  const { meshes, flips } = prepareOperands(usable, solver)
  if (meshes.length === 0) return buildMesh("Mesh Boolean", { positions: [], faceSizes: [], cornerVerts: [] })
  if (solver === "FLOAT") {
    // mesh_boolean_float: a single operand is returned unchanged; more than two are
    // processed pairwise, feeding each result in as the next first operand.
    if (meshes.length === 1) return cloneGeoState(meshes[0])
    let current = meshes[0]
    for (let i = 1; i < meshes.length; i += 1) current = floatPair(current, meshes[i], operation, flips[i])
    return current
  }
  const joined = joinOperands(meshes, "realize")
  const useSelf = solver === "EXACT" && Boolean(options.selfIntersection)
  if (solver === "EXACT") {
    return buildBooleanOutput(
      joined,
      exactProvenance(meshes, flips, joined, operation, useSelf, Boolean(options.holeTolerant)),
      solver,
      options.isectName,
    )
  }
  const out = runBoolean(
    meshes.map((m, i) => meshDataOf(m, flips[i])!),
    operation,
    solver,
    useSelf,
  )
  return buildBooleanOutput(joined, provenanceOf(out, joined.vertStart), solver, options.isectName)
}

// ---------------------------------------------------------------------------
// Operand collection (node_geo_boolean.cc)
// ---------------------------------------------------------------------------

/** A boolean operand: a mesh and the transform of the instance it came from. */
export interface BooleanOperand {
  mesh: GeoState
  transform?: ArrayLike<number>
}

/**
 * Operands of one geometry of the "Mesh 2" multi-input: its mesh component, then the mesh of
 * every top-level instance (each instance is a separate operand with its transform).
 */
export function mesh2Operands(geometry: GeoState): BooleanOperand[] {
  const set = splitGeometry(geometry)
  const operands: BooleanOperand[] = []
  if (set.mesh) operands.push({ mesh: set.mesh })
  if (set.instances) {
    const transforms = instanceTransforms(set.instances)
    const handles = set.instances.domains.instance.attributes.reference_index
    for (let i = 0; i < set.instances.domains.instance.count; i += 1) {
      const reference = set.instances.references[Number(handles?.data[i] ?? 0)]
      if (!reference) continue
      const mesh = splitGeometry(reference.geometry).mesh
      if (mesh) operands.push({ mesh, transform: Array.from(transforms.subarray(i * 16, i * 16 + 16)) })
    }
  }
  return operands
}

/** clean_transform (geometry/intern/mesh_boolean.cc): snap entries near 0 / +-1. */
function cleanTransform(m: ArrayLike<number>): number[] {
  const fuzz = 1e-6
  return Array.from(m, (f) => (Math.abs(f) <= fuzz ? 0 : Math.abs(f - 1) <= fuzz ? 1 : Math.abs(f + 1) <= fuzz ? -1 : f))
}

function isNegative(m: ArrayLike<number> | undefined) {
  if (!m) return false
  const det =
    m[0] * (m[5] * m[10] - m[9] * m[6]) - m[4] * (m[1] * m[10] - m[9] * m[2]) + m[8] * (m[1] * m[6] - m[5] * m[2])
  return det < 0
}

/** Applies each operand's transform; returns the meshes and which need their faces flipped. */
export function prepareOperands(operands: BooleanOperand[], solver: BooleanSolver) {
  const meshes = operands.map(({ mesh, transform }) => {
    if (!transform) return mesh
    const copy = cloneGeoState(mesh)
    transformGeometryInPlace(copy, solver === "EXACT" ? cleanTransform(transform) : transform)
    return copy
  })
  const negative0 = isNegative(operands[0]?.transform)
  const flips = operands.map(({ transform }) => isNegative(transform) !== negative0)
  return { meshes, flips }
}
