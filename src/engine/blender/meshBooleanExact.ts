/**
 * Blender's exact ("mesh arrangements") boolean: ports of
 *  - geometry/intern/mesh_boolean.cc `meshes_to_imesh` (operand import, vertex merging, flips)
 *  - blenlib/intern/mesh_boolean.cc `boolean_mesh`, `extract_from_in_output_volume_diffs`,
 *    `polymesh_from_trimesh_with_dissolve` (`merge_tris_for_face`, `do_dissolve`,
 *    `find_dissolve_verts`, `dissolve_verts`) and `IMesh::populate_vert`.
 * Triangulation and intersection come from meshIntersect.ts (exact arithmetic).
 *
 * Deviation: cells are not built from patches; for PWN input the in/out state of the space on
 * each side of an output triangle is computed with generalized winding numbers, which gives the
 * same cell windings. The non-PWN raycast paths (hole tolerant) are not ported.
 */
import { mpq3FromNumbers, orient3dExact } from "./mpq"
import { msvcSort } from "./msvcSort"
import {
  IMeshArena,
  NO_INDEX,
  populatePlane,
  triangulatePolymesh,
  trimeshNaryIntersect,
  type Double3,
  type IFace,
  type IVert,
} from "./meshIntersect"

export type ExactBoolOp = "UNION" | "INTERSECT" | "DIFFERENCE"

export interface ExactOperand {
  positions: Double3[]
  faces: number[][]
  /** Joined (concatenated) edge index of each face side. */
  faceEdges: number[][]
  flip: boolean
}

export interface ExactResult {
  verts: IVert[]
  faces: IFace[]
}

// ---------------------------------------------------------------------------
// Classification (winding numbers)
// ---------------------------------------------------------------------------

function solidAngle(p: Double3, a: Double3, b: Double3, c: Double3) {
  const ax = a[0] - p[0]
  const ay = a[1] - p[1]
  const az = a[2] - p[2]
  const bx = b[0] - p[0]
  const by = b[1] - p[1]
  const bz = b[2] - p[2]
  const cx = c[0] - p[0]
  const cy = c[1] - p[1]
  const cz = c[2] - p[2]
  const la = Math.hypot(ax, ay, az)
  const lb = Math.hypot(bx, by, bz)
  const lc = Math.hypot(cx, cy, cz)
  const det = ax * (by * cz - bz * cy) - ay * (bx * cz - bz * cx) + az * (bx * cy - by * cx)
  const den = la * lb * lc + (ax * bx + ay * by + az * bz) * lc + (ax * cx + ay * cy + az * cz) * lb + (bx * cx + by * cy + bz * cz) * la
  return 2 * Math.atan2(det, den)
}

function applyBoolOp(op: ExactBoolOp, winding: number[]) {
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

function classify(tmSi: IFace[], tmIn: IFace[], op: ExactBoolOp, nshapes: number, shapeFn: (orig: number) => number, useSelf: boolean, arena: IMeshArena): IFace[] {
  const shapeTris: Double3[][][] = Array.from({ length: nshapes }, () => [])
  for (const f of tmIn) {
    const s = shapeFn(f.orig)
    if (s >= 0) shapeTris[s].push(f.vert.map((v) => v.co))
  }
  const windingAt = (p: Double3, s: number) => {
    let sum = 0
    for (const [a, b, c] of shapeTris[s]) sum += solidAngle(p, a, b, c)
    return sum / (4 * Math.PI)
  }
  const out: IFace[] = []
  for (const t of tmSi) {
    const s = shapeFn(t.orig)
    const [a, b, c] = t.vert.map((v) => v.co)
    const centroid: Double3 = [(a[0] + b[0] + c[0]) / 3, (a[1] + b[1] + c[1]) / 3, (a[2] + b[2] + c[2]) / 3]
    const n = t.plane ? t.plane.norm : [0, 0, 1]
    const nl = Math.hypot(n[0], n[1], n[2]) || 1
    const scale = Math.max(Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]), Math.hypot(c[0] - a[0], c[1] - a[1], c[2] - a[2]))
    const delta = scale * 1e-4
    const above: number[] = []
    const below: number[] = []
    for (let k = 0; k < nshapes; k += 1) {
      if (k === s) {
        if (useSelf) {
          const off = (sign: number): Double3 => [
            centroid[0] + (sign * delta * n[0]) / nl,
            centroid[1] + (sign * delta * n[1]) / nl,
            centroid[2] + (sign * delta * n[2]) / nl,
          ]
          above.push(Math.round(windingAt(off(1), k)))
          below.push(Math.round(windingAt(off(-1), k)))
        } else {
          above.push(0)
          below.push(1)
        }
      } else {
        const w = Math.round(windingAt(centroid, k))
        above.push(w)
        below.push(w)
      }
    }
    const inAbove = applyBoolOp(op, above)
    const inBelow = applyBoolOp(op, below)
    if (inAbove === inBelow) continue
    if (inAbove) {
      const [v0, v1, v2] = t.vert
      out.push(arena.addFace([v0, v2, v1], t.orig, [t.edgeOrig[2], t.edgeOrig[1], t.edgeOrig[0]], [t.isIntersect[2], t.isIntersect[1], t.isIntersect[0]]))
    } else {
      out.push(t)
    }
  }
  return out
}

// ---------------------------------------------------------------------------
// Non-PWN input: is_pwn / raycast_tris_boolean
// ---------------------------------------------------------------------------

/** is_pwn: every edge must have as many triangles using it in each direction. */
function isPwn(tm: IFace[]) {
  const orient = new Map<string, number>()
  for (const f of tm) {
    for (let i = 0; i < 3; i += 1) {
      const a = f.vert[i]
      const b = f.vert[(i + 1) % 3]
      const key = a.id < b.id ? `${a.id},${b.id}` : `${b.id},${a.id}`
      orient.set(key, (orient.get(key) ?? 0) + (a.id < b.id ? 1 : -1))
    }
  }
  for (const v of orient.values()) if (v !== 0) return false
  return true
}

/** isect_ray_tri_epsilon_v3 (math_geom.cc), float arithmetic. */
function isectRayTriEpsilon(o: number[], d: number[], v0: number[], v1: number[], v2: number[], eps: number) {
  const sub = (a: number[], b: number[]) => [f32(a[0] - b[0]), f32(a[1] - b[1]), f32(a[2] - b[2])]
  const cross = (a: number[], b: number[]) => [
    f32(f32(a[1] * b[2]) - f32(a[2] * b[1])),
    f32(f32(a[2] * b[0]) - f32(a[0] * b[2])),
    f32(f32(a[0] * b[1]) - f32(a[1] * b[0])),
  ]
  const dt = (a: number[], b: number[]) => f32(f32(f32(a[0] * b[0]) + f32(a[1] * b[1])) + f32(a[2] * b[2]))
  const e1 = sub(v1, v0)
  const e2 = sub(v2, v0)
  const p = cross(d, e2)
  const a = dt(e1, p)
  if (a === 0) return false
  const f = f32(1 / a)
  const s = sub(o, v0)
  const u = f32(f * dt(s, p))
  if (u < -eps || u > 1 + eps) return false
  const q = cross(s, e1)
  const v = f32(f * dt(d, q))
  if (v < -eps || f32(u + v) > 1 + eps) return false
  return f32(f * dt(e2, q)) >= 0
}

const f32 = Math.fround

/** raycast_tris_boolean (blenlib/intern/mesh_boolean.cc). */
function raycastTrisBoolean(tm: IFace[], op: ExactBoolOp, nshapes: number, shapeFn: (orig: number) => number, arena: IMeshArena): IFace[] {
  const r1 = f32(0.9987025295199663)
  const ra = f32(0.04993512647599832)
  const rb = f32(0.009987025295199663)
  const rays = [
    [r1, ra, rb],
    [-r1, -ra, -rb],
    [rb, r1, ra],
    [-rb, -r1, -ra],
    [ra, rb, r1],
    [-ra, -rb, -r1],
  ]
  const fcos = tm.map((f) => f.vert.map((v) => v.co.map(f32)))
  const out: IFace[] = []
  for (const tri of tm) {
    const shape = shapeFn(tri.orig)
    const inShape = new Array<number>(nshapes).fill(0)
    if (shape !== -1) {
      const [a, b, c] = tri.vert.map((v) => v.co)
      const test = [a[0] / 3 + b[0] / 3 + c[0] / 3, a[1] / 3 + b[1] / 3 + c[1] / 3, a[2] / 3 + b[2] / 3 + c[2] / 3]
      populatePlane(tri, false)
      const n = tri.plane!.norm
      const nl = Math.hypot(n[0], n[1], n[2])
      const co = test.map((x, i) => f32(x + 1e-5 * (nl > 0 ? n[i] / nl : 0)))
      const coDb = co.map((x) => x) as Double3
      const countInsides = new Array<number>(nshapes).fill(0)
      for (const ray of rays) {
        const parity = new Array<number>(nshapes).fill(0)
        tm.forEach((other, i) => {
          const s = shapeFn(other.orig)
          if (s === -1) return
          const [v0, v1, v2] = fcos[i]
          if (!isectRayTriEpsilon(co, ray, v0, v1, v2, 1.1920928955078125e-7)) return
          parity[s] += orient3dExact(
            mpq3FromNumbers(...other.vert[0].co),
            mpq3FromNumbers(...other.vert[1].co),
            mpq3FromNumbers(...other.vert[2].co),
            mpq3FromNumbers(...coDb),
          )
        })
        for (let j = 0; j < nshapes; j += 1) if (j !== shape && parity[j] > 0) countInsides[j] += 1
      }
      for (let j = 0; j < nshapes; j += 1) inShape[j] = j === shape ? 1 : countInsides[j] / rays.length
    }
    const winding = new Array<number>(nshapes).fill(0)
    for (let other = 0; other < nshapes; other += 1) {
      if (other === shape) continue
      const high = (op === "DIFFERENCE" && shape !== 0) || op === "INTERSECT"
      winding[other] = inShape[other] >= (high ? 0.5 : 0.1) ? 1 : 0
    }
    winding[shape] = 0
    const in0 = applyBoolOp(op, winding)
    winding[shape] = 1
    const in1 = applyBoolOp(op, winding)
    if (in0 === in1) continue
    if (op === "DIFFERENCE" && shape !== 0) {
      const [v0, v1, v2] = tri.vert
      out.push(arena.addFace([v0, v2, v1], tri.orig, [tri.edgeOrig[2], tri.edgeOrig[1], tri.edgeOrig[0]], [tri.isIntersect[2], tri.isIntersect[1], tri.isIntersect[0]]))
    } else {
      out.push(tri)
    }
  }
  return out
}

// ---------------------------------------------------------------------------
// polymesh_from_trimesh_with_dissolve
// ---------------------------------------------------------------------------

interface MergeEdge {
  lenSquared: number
  v1: IVert
  v2: IVert
  leftFace: number
  rightFace: number
  orig: number
  dissolvable: boolean
  isIntersect: boolean
}

interface MergeFace {
  vert: IVert[]
  edge: number[]
  mergeTo: number
  orig: number
}

function findTrisCommonEdge(tri1: IFace, tri2: IFace): [number, number] {
  for (let i = 0; i < 3; i += 1) {
    for (let j = 0; j < 3; j += 1) {
      if (tri1.vert[(i + 1) % 3] === tri2.vert[j] && tri1.vert[i] === tri2.vert[(j + 1) % 3]) return [i, j]
    }
  }
  return [-1, -1]
}

function cyclicEqual(a: IVert[], b: IVert[]) {
  if (a.length !== b.length) return false
  const n = a.length
  for (let s = 0; s < n; s += 1) {
    for (let so = 0; so < n; so += 1) {
      let ok = true
      for (let i = 0; ok && i < n; i += 1) if (a[(s + i) % n] !== b[(so + i) % n]) ok = false
      if (ok) return true
    }
  }
  return false
}

function dot(a: ArrayLike<number>, b: ArrayLike<number>) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

function mergeTrisForFace(tris: IFace[], inFace: IFace, arena: IMeshArena): IFace[] {
  if (tris.length <= 1) return tris.slice()
  const n0 = tris[0].plane!.norm
  const n1 = tris[1].plane!.norm
  if (tris.length === 2 && dot(n0, n1) > 0 && inFace.vert.length === 4) {
    const [tri1, tri2] = tris
    const [e1, e2] = findTrisCommonEdge(tri1, tri2)
    if (e1 !== -1 && tri1.edgeOrig[e1] === NO_INDEX) {
      const i0 = e1
      const i1 = (i0 + 1) % 3
      const i2 = (i0 + 2) % 3
      const j2 = (e2 + 2) % 3
      if (cyclicEqual([tri1.vert[i1], tri1.vert[i2], tri1.vert[i0], tri2.vert[j2]], inFace.vert)) return [inFace]
    }
  }
  const ans: IFace[] = []
  for (const sign of [1, -1]) {
    const norm = [n0[0] * sign, n0[1] * sign, n0[2] * sign]
    const faces: MergeFace[] = []
    const edges: MergeEdge[] = []
    const edgeMap = new Map<string, number>()
    for (const tri of tris) {
      if (dot(norm, tri.plane!.norm) <= 0) continue
      const mf: MergeFace = { vert: tri.vert.slice(), edge: [], mergeTo: -1, orig: tri.orig }
      const f = faces.length
      faces.push(mf)
      for (let i = 0; i < 3; i += 1) {
        const va = mf.vert[i]
        const vb = mf.vert[(i + 1) % 3]
        const [v1, v2] = va.id < vb.id ? [va, vb] : [vb, va]
        const key = `${v1.id},${v2.id}`
        let meIndex = edgeMap.get(key)
        if (meIndex === undefined) {
          const d = [v2.co[0] - v1.co[0], v2.co[1] - v1.co[1], v2.co[2] - v1.co[2]]
          const orig = tri.edgeOrig[i]
          const isIntersect = tri.isIntersect[i]
          edges.push({ lenSquared: dot(d, d), v1, v2, leftFace: -1, rightFace: -1, orig, isIntersect, dissolvable: orig === NO_INDEX && !isIntersect })
          meIndex = edges.length - 1
          edgeMap.set(key, meIndex)
        }
        const me = edges[meIndex]
        if (me.dissolvable && tri.edgeOrig[i] !== NO_INDEX) {
          me.dissolvable = false
          me.orig = tri.edgeOrig[i]
        }
        if (me.dissolvable && tri.isIntersect[i]) {
          me.dissolvable = false
          me.isIntersect = true
        }
        if (me.v1 === mf.vert[i]) {
          if (me.leftFace !== -1) me.dissolvable = false
          else me.leftFace = f
        } else if (me.rightFace !== -1) {
          me.dissolvable = false
        } else {
          me.rightFace = f
        }
        mf.edge.push(meIndex)
      }
    }
    // do_dissolve: longest edges first (std::ranges::sort, stable for small inputs).
    const dissolveEdges = edges.map((_, i) => i).filter((i) => edges[i].dissolvable)
    msvcSort(dissolveEdges, (a, b) => edges[a].lenSquared > edges[b].lenSquared)
    for (const meIndex of dissolveEdges) {
      const me = edges[meIndex]
      if (me.leftFace === -1 || me.rightFace === -1) continue
      const left = faces[me.leftFace]
      const right = faces[me.rightFace]
      // dissolve_leaves_valid_bmesh
      const aStart = left.edge.indexOf(meIndex)
      const alen = left.vert.length
      let ok = true
      for (let ai = (aStart + 1) % alen; ok && ai !== aStart; ai = (ai + 1) % alen) {
        if (edges[left.edge[ai]].rightFace === me.rightFace) ok = false
      }
      for (let ai = 0; ok && ai < alen; ai += 1) {
        const av = left.vert[ai]
        if (av === me.v1 || av === me.v2) continue
        if (right.vert.includes(av)) ok = false
      }
      if (!ok) continue
      // splice_faces
      const bStart = right.edge.indexOf(meIndex)
      const blen = right.vert.length
      const sv: IVert[] = []
      const se: number[] = []
      for (let ai = 0; ai < aStart; ai += 1) {
        sv.push(left.vert[ai])
        se.push(left.edge[ai])
      }
      let bi = bStart + 1
      while (bi !== bStart) {
        if (bi >= blen) {
          bi = 0
          if (bi === bStart) break
        }
        sv.push(right.vert[bi])
        se.push(right.edge[bi])
        const e = edges[right.edge[bi]]
        if (right.vert[bi] === e.v1) e.leftFace = me.leftFace
        else e.rightFace = me.leftFace
        bi += 1
      }
      for (let ai = aStart + 1; ai < alen; ai += 1) {
        sv.push(left.vert[ai])
        se.push(left.edge[ai])
      }
      right.mergeTo = me.leftFace
      left.vert = sv
      left.edge = se
      me.leftFace = -1
      me.rightFace = -1
    }
    for (const mf of faces) {
      if (mf.mergeTo !== -1) continue
      ans.push(
        arena.addFace(
          mf.vert,
          mf.orig,
          mf.edge.map((e) => edges[e].orig),
          mf.edge.map((e) => edges[e].isIntersect),
        ),
      )
    }
  }
  return ans
}

function approxInLine(a: Double3, b: Double3, c: Double3) {
  const v1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]]
  const v2 = [c[0] - b[0], c[1] - b[1], c[2] - b[2]]
  const l1 = Math.hypot(v1[0], v1[1], v1[2])
  const l2 = Math.hypot(v2[0], v2[1], v2[2])
  const cos = l1 > 0 && l2 > 0 ? dot(v1, v2) / (l1 * l2) : 0
  return Math.abs(cos - 1) < 1e-4
}

/** IMesh::populate_vert: first-use order, then sorted by orig (local index) and id. */
export function populateVert(faces: IFace[]): IVert[] {
  const seen = new Map<IVert, number>()
  const verts: IVert[] = []
  for (const f of faces) {
    for (const v of f.vert) {
      if (!seen.has(v)) {
        seen.set(v, verts.length)
        verts.push(v)
      }
    }
  }
  // parallel_sort -> std::sort (MSVC) for small inputs; not stable.
  return msvcSort(verts.slice(), (a, b) => {
    if (a.orig !== NO_INDEX && b.orig !== NO_INDEX) return a.orig < b.orig
    if (a.orig !== NO_INDEX) return true
    if (b.orig !== NO_INDEX) return false
    return a.id < b.id
  })
}

function polymeshFromTrimeshWithDissolve(tmOut: IFace[], imeshIn: IFace[], arena: IMeshArena): IFace[] {
  for (const tri of tmOut) populatePlane(tri, false)
  const faceOutputTris: IFace[][] = imeshIn.map(() => [])
  for (const tri of tmOut) faceOutputTris[tri.orig].push(tri)
  let faces: IFace[] = []
  imeshIn.forEach((inFace, inF) => {
    faces.push(...mergeTrisForFace(faceOutputTris[inF], inFace, arena))
  })
  // find_dissolve_verts
  const order = populateVert(faces)
  const dissolve = new Map<IVert, boolean>()
  for (const v of order) dissolve.set(v, v.orig === NO_INDEX)
  const neighbors = new Map<IVert, [IVert, IVert]>()
  for (const face of faces) {
    const n = face.vert.length
    for (let i = 0; i < n; i += 1) {
      const v = face.vert[i]
      if (!dissolve.get(v)) continue
      const n1 = face.vert[(i + 1) % n]
      const n2 = face.vert[(i + n - 1) % n]
      const prev = neighbors.get(v)
      if (prev) {
        if (!((n1 === prev[1] && n2 === prev[0]) || (n1 === prev[0] && n2 === prev[1]))) dissolve.set(v, false)
      } else {
        neighbors.set(v, [n1, n2])
      }
    }
  }
  let count = 0
  for (const v of order) {
    if (!dissolve.get(v)) continue
    dissolve.set(v, false)
    const nb = neighbors.get(v)
    if (nb && approxInLine(nb[0].co, v.co, nb[1].co)) {
      dissolve.set(v, true)
      count += 1
    }
  }
  if (count > 0) {
    // dissolve_verts / IMesh::erase_face_positions
    const next: IFace[] = []
    for (const face of faces) {
      const erase = face.vert.map((v) => dissolve.get(v) === true)
      const toErase = erase.filter(Boolean).length
      if (toErase === 0) {
        next.push(face)
        continue
      }
      if (face.vert.length - toErase < 3) continue
      const keep = face.vert.map((_, i) => i).filter((i) => !erase[i])
      next.push(
        arena.addFace(
          keep.map((i) => face.vert[i]),
          face.orig,
          keep.map((i) => face.edgeOrig[i]),
          keep.map((i) => face.isIntersect[i]),
        ),
      )
    }
    faces = next
  }
  return faces
}

// ---------------------------------------------------------------------------
// Entry
// ---------------------------------------------------------------------------

/**
 * mesh_boolean_mesh_arr up to the output IMesh: imports the operands (meshes_to_imesh),
 * triangulates, intersects, classifies and rebuilds polygons.
 */
export function exactBoolean(operands: ExactOperand[], op: ExactBoolOp, useSelf: boolean, holeTolerant = false): ExactResult {
  const arena = new IMeshArena()
  const faceStart: number[] = []
  const imeshIn: IFace[] = []
  let faceCount = 0
  operands.forEach((mesh, mi) => {
    faceStart.push(faceCount)
    const verts = mesh.positions.map((p, i) => {
      const c = p.map((x) => (Number.isFinite(x) ? Math.fround(x) : 0))
      return arena.addOrFindVert(mpq3FromNumbers(c[0], c[1], c[2]), i, mi)
    })
    mesh.faces.forEach((face, fi) => {
      const flen = face.length
      const fv: IVert[] = new Array(flen)
      const eo: number[] = new Array(flen)
      for (let i = 0; i < flen; i += 1) {
        const v = verts[face[i]]
        const e = mesh.faceEdges[fi][i]
        if (mesh.flip) {
          fv[flen - i - 1] = v
          eo[i < flen - 1 ? flen - i - 2 : flen - 1] = e
        } else {
          fv[i] = v
          eo[i] = e
        }
      }
      imeshIn.push(arena.addFace(fv, faceCount, eo))
      faceCount += 1
    })
  })
  faceStart.push(faceCount)
  const shapeFn = (orig: number) => {
    for (let i = 0; i + 1 < faceStart.length; i += 1) if (orig < faceStart[i + 1]) return i
    return -1
  }
  const nshapes = operands.length
  const tmIn = triangulatePolymesh(imeshIn, arena)
  if (tmIn.length === 0) return { verts: [], faces: [] }
  const tmSi = trimeshNaryIntersect(tmIn, nshapes, shapeFn, useSelf, arena)
  if (tmSi.length === 0) return { verts: [], faces: [] }
  for (const t of tmSi) populatePlane(t, false)
  // boolean_trimesh: non-PWN input with Hole Tolerant uses per-triangle ray casting. (The
  // non-tolerant raycast_patches_boolean fallback is not ported; winding numbers are used.)
  const tmOut =
    holeTolerant && !isPwn(tmSi) ? raycastTrisBoolean(tmSi, op, nshapes, shapeFn, arena) : classify(tmSi, tmIn, op, nshapes, shapeFn, useSelf, arena)
  const faces = polymeshFromTrimeshWithDissolve(tmOut, imeshIn, arena)
  return { verts: populateVert(faces), faces }
}
