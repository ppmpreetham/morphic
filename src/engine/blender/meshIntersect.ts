/**
 * Exact triangle mesh intersection: a port of Blender's blenlib/intern/mesh_intersect.cc
 * (`IMesh`, `IMeshArena`, `triangulate_polymesh`, `trimesh_nary_intersect`) using exact rational
 * arithmetic (mpq.ts) and the exact constrained Delaunay triangulation (delaunay2d.ts).
 *
 * Element creation order (vertex ids in the arena, output triangle order) follows Blender, since
 * the boolean's output vertex / face order derives from it. Known deviation: blender::Map /
 * VectorSet iteration orders (used when grouping coplanar clusters) are replaced by insertion
 * order.
 */
import { delaunay2dCalc, type CDTResult } from "./delaunay2d"
import {
  Mpq,
  type Mpq2,
  type Mpq3,
  cross3,
  dot3,
  eq3,
  key3,
  sub3,
} from "./mpq"
import { axisDominantV3ToM3Negate, polyfillCalc, projectToM3 } from "./polyfillExact"

export const NO_INDEX = -1
const FLT_EPSILON = 1.1920928955078125e-7

export type Double3 = [number, number, number]

export interface IVert {
  coExact: Mpq3
  co: Double3
  id: number
  /** Index of the vertex in its input mesh (Blender's `Vert::orig`), NO_INDEX if new. */
  orig: number
  /** Input mesh of the vertex (not in Blender; used for attribute propagation). */
  mesh: number
}

export interface IPlane {
  norm: Double3
  d: number
  normExact: Mpq3 | null
  dExact: Mpq | null
}

export interface IFace {
  vert: IVert[]
  id: number
  orig: number
  edgeOrig: number[]
  isIntersect: boolean[]
  plane: IPlane | null
}

export class IMeshArena {
  private vset = new Map<string, IVert>()
  private nextVertId = 0
  private nextFaceId = 0

  addOrFindVert(coExact: Mpq3, orig: number, mesh = -1): IVert {
    const key = key3(coExact)
    const found = this.vset.get(key)
    if (found) return found
    const v: IVert = {
      coExact,
      co: [coExact[0].toNumber(), coExact[1].toNumber(), coExact[2].toNumber()],
      id: this.nextVertId++,
      orig,
      mesh,
    }
    this.vset.set(key, v)
    return v
  }

  addFace(vert: IVert[], orig: number, edgeOrig?: number[], isIntersect?: boolean[]): IFace {
    return {
      vert,
      id: this.nextFaceId++,
      orig,
      edgeOrig: edgeOrig ?? vert.map(() => NO_INDEX),
      isIntersect: isIntersect ?? vert.map(() => false),
      plane: null,
    }
  }
}

// ---------------------------------------------------------------------------
// Planes
// ---------------------------------------------------------------------------

function dsub(a: Double3, b: Double3): Double3 {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
function dcross(a: Double3, b: Double3): Double3 {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
function ddot(a: Double3, b: Double3) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/** Face::populate_plane. */
export function populatePlane(f: IFace, needExact: boolean) {
  if (f.plane !== null && (!needExact || f.plane.normExact !== null)) return
  if (needExact) {
    let n: Mpq3
    if (f.vert.length > 3) {
      // math::cross_poly (Newell's method) on exact coordinates.
      n = [Mpq.ZERO, Mpq.ZERO, Mpq.ZERO]
      const nv = f.vert.length
      let prevCo = f.vert[nv - 1].coExact
      for (let i = 0; i < nv; i += 1) {
        const cur = f.vert[i].coExact
        n = [
          n[0].add(prevCo[1].sub(cur[1]).mul(prevCo[2].add(cur[2]))),
          n[1].add(prevCo[2].sub(cur[2]).mul(prevCo[0].add(cur[0]))),
          n[2].add(prevCo[0].sub(cur[0]).mul(prevCo[1].add(cur[1]))),
        ]
        prevCo = cur
      }
    } else {
      n = cross3(sub3(f.vert[0].coExact, f.vert[2].coExact), sub3(f.vert[1].coExact, f.vert[2].coExact))
    }
    const d = dot3(n, f.vert[0].coExact).neg()
    f.plane = { normExact: n, dExact: d, norm: [n[0].toNumber(), n[1].toNumber(), n[2].toNumber()], d: d.toNumber() }
    return
  }
  let n: Double3
  if (f.vert.length > 3) {
    n = [0, 0, 0]
    const nv = f.vert.length
    let p = f.vert[nv - 1].co
    for (let i = 0; i < nv; i += 1) {
      const c = f.vert[i].co
      n = [n[0] + (p[1] - c[1]) * (p[2] + c[2]), n[1] + (p[2] - c[2]) * (p[0] + c[0]), n[2] + (p[0] - c[0]) * (p[1] + c[1])]
      p = c
    }
  } else {
    n = dcross(dsub(f.vert[0].co, f.vert[2].co), dsub(f.vert[1].co, f.vert[2].co))
  }
  f.plane = { norm: n, d: -ddot(n, f.vert[0].co), normExact: null, dExact: null }
}

/** Plane::make_canonical: key of the canonical plane and its Plane::hash(). */
function canonicalPlane(p: IPlane): { key: string; hash: bigint } {
  const n = p.normExact!
  let d = p.dExact!
  let cn: Mpq3
  if (!n[0].isZero()) {
    cn = [Mpq.ONE, n[1].div(n[0]), n[2].div(n[0])]
    d = d.div(n[0])
  } else if (!n[1].isZero()) {
    cn = [Mpq.ZERO, Mpq.ONE, n[2].div(n[1])]
    d = d.div(n[1])
  } else if (!n[2].isZero()) {
    cn = [Mpq.ZERO, Mpq.ZERO, Mpq.ONE]
    d = d.div(n[2])
  } else {
    cn = n
    d = Mpq.ZERO
  }
  const bits = (x: number) => {
    const view = new DataView(new ArrayBuffer(8))
    view.setFloat64(0, x)
    return view.getBigUint64(0)
  }
  const mix = (v: bigint, a: bigint, b: bigint) => (v >> a) ^ (v >> b) ^ v
  const hash =
    mix(bits(cn[0].toNumber()), 56n, 46n) ^ mix(bits(cn[1].toNumber()), 55n, 45n) ^ mix(bits(cn[2].toNumber()), 54n, 44n) ^ mix(bits(d.toNumber()), 53n, 43n)
  return { key: `${key3(cn)};${d.key()}`, hash }
}

/**
 * Iteration order of a blender::Map (BLI_map.hh) whose keys were inserted in the given order
 * after `reserve(reserveCount)`: power-of-two slot array, max load factor 1/2, Python-style
 * probing, iteration in slot order. (Large key/value types: no inline slots.)
 */
function blenderMapOrder<K>(keys: K[], hashOf: (key: K) => bigint, reserveCount: number): K[] {
  const MASK64 = (1n << 64n) - 1n
  let slots: { key: K; hash: bigint }[] | null[] = [null]
  let usable = 0
  let mask = 0n
  let size = 0
  const pow2 = (n: number) => {
    let p = 1
    while (p < n) p *= 2
    return p
  }
  const place = (arr: ({ key: K; hash: bigint } | null)[], m: bigint, entry: { key: K; hash: bigint }) => {
    let h = entry.hash
    let perturb = entry.hash
    for (;;) {
      const idx = Number(h & m)
      if (arr[idx] === null) {
        arr[idx] = entry
        return
      }
      perturb >>= 5n
      h = (5n * h + 1n + perturb) & MASK64
    }
  }
  const realloc = (minUsable: number) => {
    minUsable = Math.max(minUsable, size * 2)
    const total = Math.max(pow2(minUsable * 2), 1)
    const next: ({ key: K; hash: bigint } | null)[] = new Array(total).fill(null)
    const m = BigInt(total - 1)
    for (const slot of slots as ({ key: K; hash: bigint } | null)[]) if (slot) place(next, m, slot)
    slots = next as { key: K; hash: bigint }[]
    usable = Math.floor(total / 2)
    mask = m
  }
  if (usable < reserveCount) realloc(reserveCount)
  for (const key of keys) {
    if (size >= usable) realloc(size + 1)
    place(slots as ({ key: K; hash: bigint } | null)[], mask, { key, hash: hashOf(key) & MASK64 })
    size += 1
  }
  return (slots as ({ key: K; hash: bigint } | null)[]).filter((s): s is { key: K; hash: bigint } => s !== null).map((s) => s.key)
}

function dominantAxisExact(n: Mpq3) {
  const b = [n[0].abs(), n[1].abs(), n[2].abs()]
  return b[0].gt(b[1]) ? (b[0].gt(b[2]) ? 0 : 2) : b[1].gt(b[2]) ? 1 : 2
}

function dominantAxis(n: Double3) {
  const b = [Math.abs(n[0]), Math.abs(n[1]), Math.abs(n[2])]
  return b[0] > b[1] ? (b[0] > b[2] ? 0 : 2) : b[1] > b[2] ? 1 : 2
}

// ---------------------------------------------------------------------------
// Triangulation of polygon faces (triangulate_polymesh)
// ---------------------------------------------------------------------------

function isQuadFlipFirstThird(v1: Double3, v2: Double3, v3: Double3, v4: Double3) {
  const d12 = dsub(v2, v1)
  const d13 = dsub(v3, v1)
  const d14 = dsub(v4, v1)
  return ddot(dcross(d12, d13), dcross(d14, d13)) > 0
}

const f32 = Math.fround

function polyfillTriangulatePoly(f: IFace, arena: IMeshArena): IFace[] {
  const flen = f.vert.length
  if (!f.plane) populatePlane(f, false)
  const pn = f.plane!.norm
  let no = [f32(pn[0]), f32(pn[1]), f32(pn[2])]
  const lsq = f32(f32(f32(no[0] * no[0]) + f32(no[1] * no[1])) + f32(no[2] * no[2]))
  if (lsq > 1.0e-35) {
    const inv = f32(1 / f32(Math.sqrt(lsq)))
    no = no.map((x) => f32(x * inv))
  } else {
    no = [0, 0, 0]
  }
  const eo = f.edgeOrig
  if (flen === 4) {
    const [v0, v1, v2, v3] = f.vert
    if (isQuadFlipFirstThird(v0.co, v1.co, v2.co, v3.co)) {
      return [
        arena.addFace([v0, v1, v3], f.orig, [eo[0], -1, eo[3]], [false, false, false]),
        arena.addFace([v1, v2, v3], f.orig, [eo[1], eo[2], -1], [false, false, false]),
      ]
    }
    return [
      arena.addFace([v0, v1, v2], f.orig, [eo[0], eo[1], -1], [false, false, false]),
      arena.addFace([v0, v2, v3], f.orig, [-1, eo[2], eo[3]], [false, false, false]),
    ]
  }
  const mat = axisDominantV3ToM3Negate(no as Double3)
  const proj = f.vert.map((v) => projectToM3(mat, [f32(v.co[0]), f32(v.co[1]), f32(v.co[2])]))
  const tris = polyfillCalc(proj, 1)
  return tris.map((tri) => {
    const e: number[] = []
    for (let k = 0; k < 3; k += 1) {
      e.push((tri[k] + 1) % flen === tri[(k + 1) % 3] ? eo[tri[k]] : NO_INDEX)
    }
    return arena.addFace([f.vert[tri[0]], f.vert[tri[1]], f.vert[tri[2]]], f.orig, e, [false, false, false])
  })
}

function exactTriangulatePoly(f: IFace, arena: IMeshArena): IFace[] {
  const flen = f.vert.length
  if (!f.plane) populatePlane(f, false)
  const pn = f.plane!.norm
  const axis = dominantAxis(pn)
  const rev = (axis === 1) !== pn[axis] < 0
  const inVerts: Mpq2[] = new Array(flen)
  for (let i = 0; i < flen; i += 1) {
    const ii = rev ? flen - i - 1 : i
    const c = f.vert[ii].coExact
    const p: Mpq[] = []
    for (let j = 0; j < 3; j += 1) if (j !== axis) p.push(c[j])
    inVerts[ii] = [p[0], p[1]]
  }
  const cdtOut = delaunay2dCalc({ vert: inVerts, edge: [], face: [Array.from({ length: flen }, (_, i) => i)] }, "INSIDE")
  const ans: IFace[] = []
  for (const face of cdtOut.face) {
    const v: IVert[] = []
    for (let i = 0; i < 3; i += 1) {
      const orig = cdtOut.vertOrig[face[i]]
      if (orig.length === 0) return polyfillTriangulatePoly(f, arena)
      v.push(f.vert[orig[0]])
    }
    const foff = cdtOut.faceEdgeOffset
    const eo: number[] = []
    for (let i = 0; i < 3; i += 1) {
      const a = face[i]
      const b = face[(i + 1) % 3]
      const eOut = cdtOut.edge.findIndex(([x, y]) => (x === a && y === b) || (x === b && y === a))
      eo.push(NO_INDEX)
      for (const orig of cdtOut.edgeOrig[eOut] ?? []) {
        if (orig >= foff) {
          eo[i] = f.edgeOrig[orig % foff]
          break
        }
      }
    }
    if (rev) ans.push(arena.addFace([v[0], v[2], v[1]], f.orig, [eo[2], eo[1], eo[0]], [false, false, false]))
    else ans.push(arena.addFace([v[0], v[1], v[2]], f.orig, eo, [false, false, false]))
  }
  return ans
}

function anyDegenerateTrisFast(tris: IFace[]) {
  for (const f of tris) {
    const [v0, v1, v2] = f.vert
    if (v0 === v1 || v0 === v2 || v1 === v2) return true
    const da = dsub(v2.co, v0.co)
    const db = dsub(v2.co, v1.co)
    const la = ddot(da, da)
    const lb = ddot(db, db)
    if (la === 0 || lb === 0) return true
    const dab = dcross(da, db)
    if (ddot(dab, dab) / (la * lb) < 1e-8) return true
  }
  return false
}

export function triangulatePolymesh(faces: IFace[], arena: IMeshArena): IFace[] {
  for (const f of faces) if (!f.plane && f.vert.length >= 4) populatePlane(f, false)
  const out: IFace[] = []
  for (const f of faces) {
    if (f.vert.length === 3) {
      out.push(f)
      continue
    }
    const tris = polyfillTriangulatePoly(f, arena)
    out.push(...(anyDegenerateTrisFast(tris) ? exactTriangulatePoly(f, arena) : tris))
  }
  return out
}

// ---------------------------------------------------------------------------
// Triangle / triangle intersection (Guigue-Devillers, exact)
// ---------------------------------------------------------------------------

const INONE = 0
const IPOINT = 1
const ISEGMENT = 2
const ICOPLANAR = 3

interface ITT {
  kind: number
  p1?: Mpq3
  p2?: Mpq3
  tSource?: number
}

function ttiInterp(a: Mpq3, b: Mpq3, c: Mpq3, n: Mpq3): Mpq3 {
  const ab = sub3(a, b)
  const ac = sub3(a, c)
  const den = dot3(ab, n)
  const alpha = dot3(ac, n).div(den)
  return [a[0].sub(alpha.mul(ab[0])), a[1].sub(alpha.mul(ab[1])), a[2].sub(alpha.mul(ab[2]))]
}

function ttiAbove(a: Mpq3, b: Mpq3, c: Mpq3, ad: Mpq3): number {
  const ba = sub3(b, a)
  const ca = sub3(c, a)
  const n: Mpq3 = [
    ba[1].mul(ca[2]).sub(ba[2].mul(ca[1])),
    ba[2].mul(ca[0]).sub(ba[0].mul(ca[2])),
    ba[0].mul(ca[1]).sub(ba[1].mul(ca[0])),
  ]
  return dot3(ad, n).sign()
}

function ittCanon2(p1: Mpq3, q1: Mpq3, r1: Mpq3, p2: Mpq3, q2: Mpq3, r2: Mpq3, n1: Mpq3, n2: Mpq3): ITT {
  const p1p2 = sub3(p2, p1)
  let i1: Mpq3
  let i2: Mpq3
  if (ttiAbove(p1, q1, r2, p1p2) > 0) {
    if (ttiAbove(p1, r1, r2, p1p2) <= 0) {
      if (ttiAbove(p1, r1, q2, p1p2) > 0) {
        i1 = ttiInterp(p1, r1, p2, n2)
        i2 = ttiInterp(p2, r2, p1, n1)
      } else {
        i1 = ttiInterp(p2, q2, p1, n1)
        i2 = ttiInterp(p2, r2, p1, n1)
      }
    } else {
      return { kind: INONE }
    }
  } else if (ttiAbove(p1, q1, q2, p1p2) < 0) {
    return { kind: INONE }
  } else if (ttiAbove(p1, r1, q2, p1p2) >= 0) {
    i1 = ttiInterp(p1, r1, p2, n2)
    i2 = ttiInterp(p1, q1, p2, n2)
  } else {
    i1 = ttiInterp(p2, q2, p1, n1)
    i2 = ttiInterp(p1, q1, p2, n2)
  }
  if (eq3(i1, i2)) return { kind: IPOINT, p1: i1 }
  return { kind: ISEGMENT, p1: i1, p2: i2 }
}

function ittCanon1(p1: Mpq3, q1: Mpq3, r1: Mpq3, p2: Mpq3, q2: Mpq3, r2: Mpq3, n1: Mpq3, n2: Mpq3, sp2: number, sq2: number, sr2: number): ITT {
  if (sp2 > 0) {
    if (sq2 > 0) return ittCanon2(p1, r1, q1, r2, p2, q2, n1, n2)
    if (sr2 > 0) return ittCanon2(p1, r1, q1, q2, r2, p2, n1, n2)
    return ittCanon2(p1, q1, r1, p2, q2, r2, n1, n2)
  }
  if (sp2 < 0) {
    if (sq2 < 0) return ittCanon2(p1, q1, r1, r2, p2, q2, n1, n2)
    if (sr2 < 0) return ittCanon2(p1, q1, r1, q2, r2, p2, n1, n2)
    return ittCanon2(p1, r1, q1, p2, q2, r2, n1, n2)
  }
  if (sq2 < 0) {
    if (sr2 >= 0) return ittCanon2(p1, r1, q1, q2, r2, p2, n1, n2)
    return ittCanon2(p1, q1, r1, p2, q2, r2, n1, n2)
  }
  if (sq2 > 0) {
    if (sr2 > 0) return ittCanon2(p1, r1, q1, p2, q2, r2, n1, n2)
    return ittCanon2(p1, q1, r1, q2, r2, p2, n1, n2)
  }
  if (sr2 > 0) return ittCanon2(p1, q1, r1, r2, p2, q2, n1, n2)
  if (sr2 < 0) return ittCanon2(p1, r1, q1, r2, p2, q2, n1, n2)
  return { kind: ICOPLANAR }
}

function intersectTriTri(tm: IFace[], t1: number, t2: number): ITT {
  const tri1 = tm[t1]
  const tri2 = tm[t2]
  const [p1, q1, r1] = tri1.vert.map((v) => v.coExact)
  const [p2, q2, r2] = tri2.vert.map((v) => v.coExact)
  const n1 = tri1.plane!.normExact!
  const n2 = tri2.plane!.normExact!
  // filter_plane_side gives the exact sign whenever it is non-zero.
  const sp1 = dot3(sub3(p1, r2), n2).sign()
  const sq1 = dot3(sub3(q1, r2), n2).sign()
  const sr1 = dot3(sub3(r1, r2), n2).sign()
  if (sp1 * sq1 > 0 && sp1 * sr1 > 0) return { kind: INONE }
  const sp2 = dot3(sub3(p2, r1), n1).sign()
  const sq2 = dot3(sub3(q2, r1), n1).sign()
  const sr2 = dot3(sub3(r2, r1), n1).sign()
  if (sp2 * sq2 > 0 && sp2 * sr2 > 0) return { kind: INONE }
  let ans: ITT
  if (sp1 > 0) {
    if (sq1 > 0) ans = ittCanon1(r1, p1, q1, p2, r2, q2, n1, n2, sp2, sr2, sq2)
    else if (sr1 > 0) ans = ittCanon1(q1, r1, p1, p2, r2, q2, n1, n2, sp2, sr2, sq2)
    else ans = ittCanon1(p1, q1, r1, p2, q2, r2, n1, n2, sp2, sq2, sr2)
  } else if (sp1 < 0) {
    if (sq1 < 0) ans = ittCanon1(r1, p1, q1, p2, q2, r2, n1, n2, sp2, sq2, sr2)
    else if (sr1 < 0) ans = ittCanon1(q1, r1, p1, p2, q2, r2, n1, n2, sp2, sq2, sr2)
    else ans = ittCanon1(p1, q1, r1, p2, r2, q2, n1, n2, sp2, sr2, sq2)
  } else if (sq1 < 0) {
    if (sr1 >= 0) ans = ittCanon1(q1, r1, p1, p2, r2, q2, n1, n2, sp2, sr2, sq2)
    else ans = ittCanon1(p1, q1, r1, p2, q2, r2, n1, n2, sp2, sq2, sr2)
  } else if (sq1 > 0) {
    if (sr1 > 0) ans = ittCanon1(p1, q1, r1, p2, r2, q2, n1, n2, sp2, sr2, sq2)
    else ans = ittCanon1(q1, r1, p1, p2, q2, r2, n1, n2, sp2, sq2, sr2)
  } else if (sr1 > 0) {
    ans = ittCanon1(r1, p1, q1, p2, q2, r2, n1, n2, sp2, sq2, sr2)
  } else if (sr1 < 0) {
    ans = ittCanon1(r1, p1, q1, p2, r2, q2, n1, n2, sp2, sr2, sq2)
  } else {
    ans = { kind: ICOPLANAR }
  }
  if (ans.kind === ICOPLANAR) ans.tSource = t2
  return ans
}

// ---------------------------------------------------------------------------
// CDT of a triangle (or coplanar cluster) with its intersections
// ---------------------------------------------------------------------------

interface CDTData {
  tPlane: IPlane
  vert: Mpq2[]
  edge: [number, number][]
  face: number[][]
  inputFace: number[]
  isReversed: boolean[]
  cdtOut: CDTResult
  vertsToEdge: Map<string, number>
  projAxis: number
}

function project3dTo2d(p: Mpq3, axis: number): Mpq2 {
  return axis === 0 ? [p[1], p[2]] : axis === 1 ? [p[0], p[2]] : [p[0], p[1]]
}

function unprojectCdtVert(cd: CDTData, p: Mpq2): Mpq3 {
  const n = cd.tPlane.normExact!
  const d = cd.tPlane.dExact!
  switch (cd.projAxis) {
    case 0:
      return [n[1].mul(p[0]).add(n[2].mul(p[1])).add(d).neg().div(n[0]), p[0], p[1]]
    case 1:
      return [p[0], n[0].mul(p[0]).add(n[2].mul(p[1])).add(d).neg().div(n[1]), p[1]]
    default:
      return [p[0], p[1], n[0].mul(p[0]).add(n[1].mul(p[1])).add(d).neg().div(n[2])]
  }
}

function newCdtData(plane: IPlane): CDTData {
  return {
    tPlane: plane,
    vert: [],
    edge: [],
    face: [],
    inputFace: [],
    isReversed: [],
    cdtOut: { vert: [], edge: [], face: [], vertOrig: [], edgeOrig: [], faceOrig: [], faceEdgeOffset: 0 },
    vertsToEdge: new Map(),
    projAxis: dominantAxisExact(plane.normExact!),
  }
}

function prepareNeedVert(cd: CDTData, p: Mpq3) {
  cd.vert.push(project3dTo2d(p, cd.projAxis))
  return cd.vert.length - 1
}

function prepareNeedEdge(cd: CDTData, p1: Mpq3, p2: Mpq3) {
  const v1 = prepareNeedVert(cd, p1)
  const v2 = prepareNeedVert(cd, p2)
  cd.edge.push([v1, v2])
}

function prepareNeedTri(cd: CDTData, tm: IFace[], t: number) {
  const tri = tm[t]
  const v0 = prepareNeedVert(cd, tri.vert[0].coExact)
  const v1 = prepareNeedVert(cd, tri.vert[1].coExact)
  const v2 = prepareNeedVert(cd, tri.vert[2].coExact)
  const s = tri.plane!.normExact![cd.projAxis].sign()
  const rev = s >= 0 ? cd.projAxis === 1 : cd.projAxis !== 1
  cd.face.push(rev ? [v0, v2, v1] : [v0, v1, v2])
  cd.inputFace.push(t)
  cd.isReversed.push(rev)
}

function prepareCdtInput(tm: IFace[], t: number, itts: ITT[]): CDTData {
  const ans = newCdtData(tm[t].plane!)
  prepareNeedTri(ans, tm, t)
  for (const itt of itts) {
    if (itt.kind === IPOINT) prepareNeedVert(ans, itt.p1!)
    else if (itt.kind === ISEGMENT) prepareNeedEdge(ans, itt.p1!, itt.p2!)
    else if (itt.kind === ICOPLANAR) prepareNeedTri(ans, tm, itt.tSource!)
  }
  return ans
}

function prepareCdtInputForCluster(tm: IFace[], cluster: number[], itts: ITT[]): CDTData {
  const ans = newCdtData(tm[cluster[0]].plane!)
  for (const t of cluster) prepareNeedTri(ans, tm, t)
  for (const itt of itts) {
    if (itt.kind === IPOINT) prepareNeedVert(ans, itt.p1!)
    else if (itt.kind === ISEGMENT) prepareNeedEdge(ans, itt.p1!, itt.p2!)
  }
  return ans
}

function doCdt(cd: CDTData) {
  cd.cdtOut = delaunay2dCalc({ vert: cd.vert, edge: cd.edge, face: cd.face }, "INSIDE")
  if (cd.cdtOut.edge.length >= 15) {
    cd.cdtOut.edge.forEach(([a, b], e) => {
      const key = a <= b ? `${a},${b}` : `${b},${a}`
      if (!cd.vertsToEdge.has(key)) cd.vertsToEdge.set(key, e)
    })
  }
}

function getCdtEdgeOrig(i0: number, i1: number, cd: CDTData, inTm: IFace[]): { orig: number; isect: boolean } {
  const foff = cd.cdtOut.faceEdgeOffset
  const e =
    cd.vertsToEdge.size > 0
      ? (cd.vertsToEdge.get(i0 <= i1 ? `${i0},${i1}` : `${i1},${i0}`) ?? NO_INDEX)
      : cd.cdtOut.edge.findIndex(([a, b]) => (a === i0 && b === i1) || (a === i1 && b === i0))
  if (e === NO_INDEX) return { orig: NO_INDEX, isect: false }
  let faceEorig = NO_INDEX
  let haveNonFaceEorig = false
  for (const origIndex of cd.cdtOut.edgeOrig[e]) {
    if (origIndex >= foff) {
      if (faceEorig === NO_INDEX) {
        const inFaceIndex = Math.floor(origIndex / foff) - 1
        const pos = origIndex % foff
        const facep = inTm[cd.inputFace[inFaceIndex]]
        const isRev = cd.isReversed[inFaceIndex]
        const eorig = isRev ? facep.edgeOrig[2 - pos] : facep.edgeOrig[pos]
        if (eorig !== NO_INDEX) faceEorig = eorig
      }
    } else {
      if (!haveNonFaceEorig) haveNonFaceEorig = true
      if (faceEorig !== NO_INDEX && haveNonFaceEorig) break
    }
  }
  if (faceEorig !== NO_INDEX) return { orig: faceEorig, isect: false }
  if (haveNonFaceEorig) return { orig: NO_INDEX, isect: true }
  return { orig: NO_INDEX, isect: false }
}

function cdtTriAsImeshFace(cdtOutT: number, cdtInT: number, cd: CDTData, tm: IFace[], arena: IMeshArena): IFace {
  const out = cd.cdtOut
  const tOrig = tm[cd.inputFace[cdtInT]].orig
  const [i0, i1, i2] = out.face[cdtOutT]
  const v0 = arena.addOrFindVert(unprojectCdtVert(cd, out.vert[i0]), NO_INDEX)
  const v1 = arena.addOrFindVert(unprojectCdtVert(cd, out.vert[i1]), NO_INDEX)
  const v2 = arena.addOrFindVert(unprojectCdtVert(cd, out.vert[i2]), NO_INDEX)
  let facep: IFace
  if (cd.isReversed[cdtInT]) {
    const e0 = getCdtEdgeOrig(i0, i2, cd, tm)
    const e1 = getCdtEdgeOrig(i2, i1, cd, tm)
    const e2 = getCdtEdgeOrig(i1, i0, cd, tm)
    facep = arena.addFace([v0, v2, v1], tOrig, [e0.orig, e1.orig, e2.orig], [e0.isect, e1.isect, e2.isect])
  } else {
    const e0 = getCdtEdgeOrig(i0, i1, cd, tm)
    const e1 = getCdtEdgeOrig(i1, i2, cd, tm)
    const e2 = getCdtEdgeOrig(i2, i0, cd, tm)
    facep = arena.addFace([v0, v1, v2], tOrig, [e0.orig, e1.orig, e2.orig], [e0.isect, e1.isect, e2.isect])
  }
  populatePlane(facep, false)
  return facep
}

function extractSubdividedTri(cd: CDTData, inTm: IFace[], t: number, arena: IMeshArena): IFace[] {
  let tInCdt = -1
  for (let i = 0; i < cd.inputFace.length; i += 1) if (cd.inputFace[i] === t) tInCdt = i
  if (tInCdt === -1) return []
  const faces: IFace[] = []
  cd.cdtOut.face.forEach((_, f) => {
    if (cd.cdtOut.faceOrig[f].includes(tInCdt)) faces.push(cdtTriAsImeshFace(f, tInCdt, cd, inTm, arena))
  })
  return faces
}

// ---------------------------------------------------------------------------
// Degenerate triangles, bounding boxes, overlaps
// ---------------------------------------------------------------------------

function faceIsDegenerate(f: IFace) {
  const [v0, v1, v2] = f.vert
  if (v0 === v1 || v0 === v2 || v1 === v2) return true
  const ab = cross3(sub3(v2.coExact, v0.coExact), sub3(v2.coExact, v1.coExact))
  return ab[0].isZero() && ab[1].isZero() && ab[2].isZero()
}

interface BBox {
  min: Double3
  max: Double3
}

function calcFaceBoundingBoxes(tm: IFace[]): BBox[] {
  let maxAbs = 0
  const boxes = tm.map((f) => {
    const min: Double3 = [Infinity, Infinity, Infinity]
    const max: Double3 = [-Infinity, -Infinity, -Infinity]
    for (const v of f.vert) {
      for (let i = 0; i < 3; i += 1) {
        // BoundingBox::combine works in float.
        const c = v.co[i]
        min[i] = Math.min(min[i], f32(c))
        max[i] = Math.max(max[i], f32(c))
        maxAbs = Math.max(maxAbs, Math.abs(c))
      }
    }
    return { min, max }
  })
  let pad = maxAbs === 0 ? FLT_EPSILON : 2 * FLT_EPSILON * maxAbs
  pad = f32(pad * 10)
  for (const b of boxes) {
    for (let i = 0; i < 3; i += 1) {
      b.min[i] = f32(b.min[i] - pad)
      b.max[i] = f32(b.max[i] + pad)
    }
  }
  return boxes
}

function bbsMightIntersect(a: BBox, b: BBox) {
  return a.min[0] < b.max[0] && a.min[1] < b.max[1] && a.min[2] < b.max[2] && b.min[0] < a.max[0] && b.min[1] < a.max[1] && b.min[2] < a.max[2]
}

/** BVH leaf boxes (inflated by the tree epsilon FLT_EPSILON) overlap, tree_overlap_test. */
function bvhLeavesOverlap(a: BBox, b: BBox) {
  for (let i = 0; i < 3; i += 1) {
    const amin = f32(a.min[i] - FLT_EPSILON)
    const amax = f32(a.max[i] + FLT_EPSILON)
    const bmin = f32(b.min[i] - FLT_EPSILON)
    const bmax = f32(b.max[i] + FLT_EPSILON)
    if (amin > bmax || bmin > amax) return false
  }
  return true
}

/** TriOverlaps: candidate pairs (indexA, indexB), sorted, as BLI_bvhtree_overlap would give. */
function triOverlaps(tm: IFace[], bb: BBox[], nshapes: number, shapeFn: (orig: number) => number, useSelf: boolean) {
  const shapes = tm.map((f) => shapeFn(f.orig))
  const pairs: [number, number][] = []
  const twoTrees = nshapes === 2 && !useSelf
  const n = tm.length
  // The BVH node boxes are padded by FLT_EPSILON; non-intersecting candidates are harmless
  // (their intersection is INONE), so test the padded triangle boxes directly.
  for (let a = 0; a < n; a += 1) {
    for (let b = 0; b < n; b += 1) {
      if (twoTrees) {
        if (!(shapes[a] === 0 && shapes[b] === 1) && !(shapes[a] === 1 && shapes[b] === 0)) continue
      } else {
        if (shapes[a] === -1 || shapes[b] === -1) continue
        if (nshapes !== 1 && tm[a].orig === tm[b].orig) continue
      }
      // tree_overlap_traverse skips a leaf paired with itself.
      if (a === b) continue
      if (!bvhLeavesOverlap(bb[a], bb[b])) continue
      pairs.push([a, b])
    }
  }
  const first = new Array<number>(n).fill(-1)
  pairs.forEach(([a], i) => {
    if (first[a] === -1) first[a] = i
  })
  return { pairs, first }
}

// ---------------------------------------------------------------------------
// trimesh_nary_intersect
// ---------------------------------------------------------------------------

export function trimeshNaryIntersect(
  tmIn: IFace[],
  nshapes: number,
  shapeFn: (orig: number) => number,
  useSelf: boolean,
  arena: IMeshArena,
): IFace[] {
  const tm = tmIn.some(faceIsDegenerate) ? tmIn.filter((f) => !faceIsDegenerate(f)) : tmIn
  const bb = calcFaceBoundingBoxes(tm)
  const ov = triOverlaps(tm, bb, nshapes, shapeFn, useSelf)
  tm.forEach((f, t) => {
    if (ov.first[t] !== -1) populatePlane(f, true)
  })
  // calc_overlap_itts
  const ittMap = new Map<string, ITT>()
  const pairKey = (a: number, b: number) => (a <= b ? `${a},${b}` : `${b},${a}`)
  for (const [a, b] of ov.pairs) {
    const key = pairKey(a, b)
    if (!ittMap.has(key)) {
      const [x, y] = a <= b ? [a, b] : [b, a]
      ittMap.set(key, intersectTriTri(tm, x, y))
    }
  }
  // find_clusters
  const clusterOf = new Array<number>(tm.length).fill(-1)
  const clusters: number[][] = []
  {
    const maybe: number[] = []
    const seen = new Set<number>()
    // Iterate itt_map in blender::Map slot order.
    const ittKeys = blenderMapOrder([...ittMap.keys()], (key) => {
      const [a, b] = key.split(",").map(Number)
      return BigInt(a) ^ BigInt.asUintN(64, 19349669n * BigInt(b))
    }, ov.pairs.length)
    for (const key of ittKeys) {
      const itt = ittMap.get(key)!
      if (itt.kind !== ICOPLANAR) continue
      for (const t of key.split(",").map(Number)) {
        if (!seen.has(t)) {
          seen.add(t)
          maybe.push(t)
        }
      }
    }
    interface Cl {
      tris: number[]
      bb: BBox
    }
    const combine = (a: BBox, b: BBox): BBox => ({
      min: [Math.min(a.min[0], b.min[0]), Math.min(a.min[1], b.min[1]), Math.min(a.min[2], b.min[2])],
      max: [Math.max(a.max[0], b.max[0]), Math.max(a.max[1], b.max[1]), Math.max(a.max[2], b.max[2])],
    })
    const planeCls = new Map<string, Cl[]>()
    const planeHash = new Map<string, bigint>()
    for (const t of maybe) {
      const canonical = canonicalPlane(tm[t].plane!)
      const pk = canonical.key
      planeHash.set(pk, canonical.hash)
      const curcls = planeCls.get(pk)
      if (!curcls) {
        planeCls.set(pk, [{ tris: [t], bb: bb[t] }])
        continue
      }
      const intCls: Cl[] = []
      const noIntCls: Cl[] = []
      for (const cl of curcls) (bbsMightIntersect(bb[t], cl.bb) ? intCls : noIntCls).push(cl)
      if (intCls.length === 0) curcls.push({ tris: [t], bb: bb[t] })
      else if (intCls.length === 1) {
        intCls[0].tris.push(t)
        intCls[0].bb = combine(intCls[0].bb, bb[t])
      } else {
        const merged: Cl = { tris: [t], bb: bb[t] }
        for (const cl of intCls) {
          for (const tt of cl.tris) {
            merged.tris.push(tt)
            merged.bb = combine(merged.bb, bb[tt])
          }
        }
        planeCls.set(pk, [merged, ...noIntCls])
      }
    }
    const planeOrder = blenderMapOrder([...planeCls.keys()], (k) => planeHash.get(k)!, maybe.length)
    for (const pk of planeOrder) {
      for (const cl of planeCls.get(pk)!) {
        if (cl.tris.length > 1) {
          for (const t of cl.tris) clusterOf[t] = clusters.length
          clusters.push(cl.tris)
        }
      }
    }
  }
  // calc_subdivided_non_cluster_tris
  const triSubdivided: IFace[][] = tm.map(() => [])
  const ranges: { t: number; start: number; len: number }[] = []
  {
    let i0 = 0
    const n = ov.pairs.length
    while (i0 < n) {
      const t = ov.pairs[i0][0]
      let i = i0
      while (i + 1 < n && ov.pairs[i + 1][0] === t) i += 1
      if (clusterOf[t] === -1) {
        const len = i - i0 + 1
        if (!(len === 1 && ov.pairs[i0][1] === t)) ranges.push({ t, start: i0, len })
      }
      i0 = i + 1
    }
  }
  const cdData = ranges.map(({ t, start, len }) => {
    const itts: ITT[] = []
    for (let j = start; j < start + len; j += 1) {
      const itt = ittMap.get(pairKey(t, ov.pairs[j][1]))
      if (itt && itt.kind !== INONE) itts.push(itt)
    }
    if (itts.length === 0) return null
    const cd = prepareCdtInput(tm, t, itts)
    doCdt(cd)
    return cd
  })
  ranges.forEach(({ t }, i) => {
    const cd = cdData[i]
    if (cd && cd.vert.length > 0) triSubdivided[t] = extractSubdividedTri(cd, tm, t, arena)
  })
  tm.forEach((f, t) => {
    if (triSubdivided[t].length === 0 && clusterOf[t] === -1) triSubdivided[t] = [f]
  })
  // Clusters.
  const clusterCd = clusters.map((cl, c) => {
    const itts: ITT[] = []
    for (const t of cl) {
      const firstI = ov.first[t]
      if (firstI === -1) continue
      for (let i = firstI; i < ov.pairs.length && ov.pairs[i][0] === t; i += 1) {
        const tOther = ov.pairs[i][1]
        if (clusterOf[tOther] !== c) {
          const itt = ittMap.get(pairKey(t, tOther))
          if (itt && itt.kind !== INONE && itt.kind !== ICOPLANAR) itts.push(itt)
        }
      }
    }
    const cd = prepareCdtInputForCluster(tm, cl, itts)
    doCdt(cd)
    return cd
  })
  clusters.forEach((cl, c) => {
    const cd = clusterCd[c]
    const faceVec: IFace[][] = cl.map(() => [])
    cd.cdtOut.face.forEach((_, outT) => {
      for (const inT of cd.cdtOut.faceOrig[outT]) faceVec[inT].push(cdtTriAsImeshFace(outT, inT, cd, tm, arena))
    })
    cd.inputFace.forEach((tmT, inT) => {
      triSubdivided[tmT] = faceVec[inT]
    })
  })
  return triSubdivided.flat()
}

