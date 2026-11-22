/**
 * Constrained Delaunay triangulation with exact (rational) arithmetic: a port of the
 * `mpq_class` instantiation of Blender's blenlib/intern/delaunay_2d.cc (`delaunay_2d_calc`),
 * restricted to what the exact mesh boolean uses (epsilon 0, need_ids, CDT_INSIDE / CDT_FULL).
 *
 * The arrangement data structures (SymEdge quad-edge structure, element vectors and their
 * creation order) follow Blender exactly so that output vertex / edge / face order matches.
 * `Set<uint32_t>` input-id sets are kept in insertion order.
 */
import { Mpq, type Mpq2, dot2, eq2, incircleExact, interp2, orient2dExact, sub2 } from "./mpq"

const DBL_EPSILON = 2.220446049250313e-16

interface FatCo {
  exact: Mpq2
  approx: [number, number]
  absApprox: [number, number]
}

function fatCo(exact: Mpq2): FatCo {
  const approx: [number, number] = [exact[0].toNumber(), exact[1].toNumber()]
  return { exact, approx, absApprox: [Math.abs(approx[0]), Math.abs(approx[1])] }
}

interface CDTVert {
  co: FatCo
  symedge: SymEdge | null
  inputIds: Set<number>
  index: number
  mergeToIndex: number
  visitIndex: number
}

interface SymEdge {
  next: SymEdge | null
  rot: SymEdge | null
  vert: CDTVert
  edge: CDTEdge
  face: CDTFace
}

interface CDTEdge {
  inputIds: Set<number>
  symedges: [SymEdge, SymEdge]
}

interface CDTFace {
  symedge: SymEdge | null
  inputIds: Set<number>
  visitIndex: number
  deleted: boolean
  hole: boolean
}

const sym = (se: SymEdge) => se.next!.rot!
const prev = (se: SymEdge) => se.rot!.next!.rot!

// ---------------------------------------------------------------------------
// Filtered predicates (results identical to the exact ones)
// ---------------------------------------------------------------------------

function filteredOrient2d(a: FatCo, b: FatCo, c: FatCo): number {
  const det = (a.approx[0] - c.approx[0]) * (b.approx[1] - c.approx[1]) - (a.approx[1] - c.approx[1]) * (b.approx[0] - c.approx[0])
  const supremum =
    (a.absApprox[0] + c.absApprox[0]) * (b.absApprox[1] + c.absApprox[1]) + (a.absApprox[1] + c.absApprox[1]) * (b.absApprox[0] + c.absApprox[0])
  const errBound = supremum * 6 * DBL_EPSILON
  if (Math.abs(det) > errBound) return det > 0 ? 1 : -1
  return orient2dExact(a.exact, b.exact, c.exact)
}

function filteredIncircle(a: FatCo, b: FatCo, c: FatCo, d: FatCo): number {
  const adx = a.approx[0] - d.approx[0]
  const bdx = b.approx[0] - d.approx[0]
  const cdx = c.approx[0] - d.approx[0]
  const ady = a.approx[1] - d.approx[1]
  const bdy = b.approx[1] - d.approx[1]
  const cdy = c.approx[1] - d.approx[1]
  const bdxcdy = bdx * cdy
  const cdxbdy = cdx * bdy
  const alift = adx * adx + ady * ady
  const cdxady = cdx * ady
  const adxcdy = adx * cdy
  const blift = bdx * bdx + bdy * bdy
  const adxbdy = adx * bdy
  const bdxady = bdx * ady
  const clift = cdx * cdx + cdy * cdy
  const det = alift * (bdxcdy - cdxbdy) + blift * (cdxady - adxcdy) + clift * (adxbdy - bdxady)
  const supAdx = a.absApprox[0] + d.absApprox[0]
  const supBdx = b.absApprox[0] + d.absApprox[0]
  const supCdx = c.absApprox[0] + d.absApprox[0]
  const supAdy = a.absApprox[1] + d.absApprox[1]
  const supBdy = b.absApprox[1] + d.absApprox[1]
  const supCdy = c.absApprox[1] + d.absApprox[1]
  const supAlift = supAdx * supAdx + supAdy * supAdy
  const supBlift = supBdx * supBdx + supBdy * supBdy
  const supClift = supCdx * supCdx + supCdy * supCdy
  const supDet =
    supAlift * (supBdx * supCdy + supCdx * supBdy) + supBlift * (supCdx * supAdy + supAdx * supCdy) + supClift * (supAdx * supBdy + supBdx * supAdy)
  const errBound = supDet * 14 * DBL_EPSILON
  if (Math.abs(det) > errBound) return det < 0 ? -1 : det > 0 ? 1 : 0
  return incircleExact(a.exact, b.exact, c.exact, d.exact)
}

function inLine(a: FatCo, b: FatCo, c: FatCo): boolean {
  const ab = [b.approx[0] - a.approx[0], b.approx[1] - a.approx[1]]
  const bc = [c.approx[0] - b.approx[0], c.approx[1] - b.approx[1]]
  const ac = [c.approx[0] - a.approx[0], c.approx[1] - a.approx[1]]
  const supAb = [b.absApprox[0] + a.absApprox[0], b.absApprox[1] + a.absApprox[1]]
  const supBc = [c.absApprox[0] + b.absApprox[0], c.absApprox[1] + b.absApprox[1]]
  const supAc = [c.absApprox[0] + a.absApprox[0], c.absApprox[1] + a.absApprox[1]]
  const dotAbAc = ab[0] * ac[0] + ab[1] * ac[1]
  let errBound = (supAb[0] * supAc[0] + supAb[1] * supAc[1]) * 6 * DBL_EPSILON
  if (dotAbAc < -errBound) return false
  const dotBcAc = bc[0] * ac[0] + bc[1] * ac[1]
  errBound = (supBc[0] * supAc[0] + supBc[1] * supAc[1]) * 6 * DBL_EPSILON
  if (dotBcAc < -errBound) return false
  const exactAb = sub2(b.exact, a.exact)
  const exactAc = sub2(c.exact, a.exact)
  if (dot2(exactAb, exactAc).sign() < 0) return false
  const exactBc = sub2(c.exact, b.exact)
  return dot2(exactBc, exactAc).sign() >= 0
}

const IsectKind = { None: 0, Exact: 1, Cross: 2, Colinear: 3 } as const
type IsectKind = (typeof IsectKind)[keyof typeof IsectKind]

/** isect_seg_seg for mpq2 (math_vec.cc). */
function isectSegSeg(v1: Mpq2, v2: Mpq2, v3: Mpq2, v4: Mpq2): { kind: IsectKind; lambda: Mpq } {
  const div = v2[0].sub(v1[0]).mul(v4[1].sub(v3[1])).sub(v2[1].sub(v1[1]).mul(v4[0].sub(v3[0])))
  if (div.isZero()) return { kind: IsectKind.Colinear, lambda: Mpq.ZERO }
  const lambda = v1[1].sub(v3[1]).mul(v4[0].sub(v3[0])).sub(v1[0].sub(v3[0]).mul(v4[1].sub(v3[1]))).div(div)
  const mudiv = v1[1].sub(v3[1]).mul(v2[0].sub(v1[0])).sub(v1[0].sub(v3[0]).mul(v2[1].sub(v1[1])))
  const ds = div.sign()
  if (
    lambda.sign() >= 0 &&
    lambda.le(Mpq.ONE) &&
    ((ds > 0 && mudiv.sign() >= 0 && mudiv.le(div)) || (ds < 0 && mudiv.sign() <= 0 && mudiv.ge(div)))
  ) {
    if (lambda.isZero() || lambda.eq(Mpq.ONE) || mudiv.isZero() || mudiv.eq(div)) return { kind: IsectKind.Exact, lambda }
    return { kind: IsectKind.Cross, lambda }
  }
  return { kind: IsectKind.None, lambda }
}

// ---------------------------------------------------------------------------
// Arrangement
// ---------------------------------------------------------------------------

class CDTArrangement {
  verts: CDTVert[] = []
  edges: CDTEdge[] = []
  faces: CDTFace[] = []
  outerFace!: CDTFace

  addVert(pt: Mpq2): CDTVert {
    const v: CDTVert = { co: fatCo(pt), symedge: null, inputIds: new Set(), index: this.verts.length, mergeToIndex: -1, visitIndex: 0 }
    this.verts.push(v)
    return v
  }

  addEdge(v1: CDTVert, v2: CDTVert, fleft: CDTFace, fright: CDTFace): CDTEdge {
    const e = { inputIds: new Set<number>() } as CDTEdge
    const se: SymEdge = { next: null, rot: null, vert: v1, edge: e, face: fleft }
    const sesym: SymEdge = { next: null, rot: null, vert: v2, edge: e, face: fright }
    e.symedges = [se, sesym]
    this.edges.push(e)
    if (v1.symedge === null) v1.symedge = se
    if (v2.symedge === null) v2.symedge = sesym
    return e
  }

  addFace(): CDTFace {
    const f: CDTFace = { symedge: null, inputIds: new Set(), visitIndex: 0, deleted: false, hole: false }
    this.faces.push(f)
    return f
  }

  addDiagonal(s1: SymEdge, s2: SymEdge): CDTEdge {
    const fold = s1.face
    const fnew = this.addFace()
    const s1prev = prev(s1)
    const s1prevsym = sym(s1prev)
    const s2prev = prev(s2)
    const s2prevsym = sym(s2prev)
    const ediag = this.addEdge(s1.vert, s2.vert, fnew, fold)
    const [sdiag, sdiagsym] = ediag.symedges
    sdiag.next = s2
    sdiagsym.next = s1
    s2prev.next = sdiagsym
    s1prev.next = sdiag
    s1.rot = sdiag
    sdiag.rot = s1prevsym
    s2.rot = sdiagsym
    sdiagsym.rot = s2prevsym
    for (let se: SymEdge = s2; se !== sdiag; se = se.next!) se.face = fnew
    for (const id of fold.inputIds) fnew.inputIds.add(id)
    return ediag
  }

  addVertToSymedgeEdge(v: CDTVert, se: SymEdge): CDTEdge {
    const seRot = se.rot!
    const seRotsym = sym(seRot)
    const e = this.addEdge(v, se.vert, se.face, se.face)
    const [newSe, newSeSym] = e.symedges
    newSe.next = se
    newSeSym.next = newSe
    newSe.rot = newSe
    newSeSym.rot = seRot
    se.rot = newSeSym
    seRotsym.next = newSeSym
    return e
  }

  connectSeparateParts(se1: SymEdge, se2: SymEdge): CDTEdge {
    const se1Rot = se1.rot!
    const se1Rotsym = sym(se1Rot)
    const se2Rot = se2.rot!
    const se2Rotsym = sym(se2Rot)
    const e = this.addEdge(se1.vert, se2.vert, this.outerFace, this.outerFace)
    const [newSe, newSeSym] = e.symedges
    newSe.next = se2
    newSeSym.next = se1
    newSe.rot = se1Rot
    newSeSym.rot = se2Rot
    se1.rot = newSe
    se2.rot = newSeSym
    se1Rotsym.next = newSe
    se2Rotsym.next = newSeSym
    return e
  }

  splitEdge(se: SymEdge, lambda: Mpq): CDTEdge {
    const a = se.vert.co.exact
    const b = se.next!.vert.co.exact
    const sesym = sym(se)
    const sesymprev = prev(sesym)
    const sesymprevsym = sym(sesymprev)
    const senext = se.next!
    const v = this.addVert(interp2(a, b, lambda))
    const e = this.addEdge(v, se.next!.vert, se.face, sesym.face)
    sesym.vert = v
    const [newse, newsesym] = e.symedges
    se.next = newse
    newsesym.next = sesym
    newse.next = senext
    newse.rot = sesym
    sesym.rot = newse
    senext.rot = newsesym
    newsesym.rot = sesymprevsym
    sesymprev.next = newsesym
    if (newsesym.vert.symedge === sesym) newsesym.vert.symedge = newsesym
    for (const id of se.edge.inputIds) e.inputIds.add(id)
    return e
  }

  deleteEdge(se: SymEdge) {
    const sesym = sym(se)
    const v1 = se.vert
    const v2 = sesym.vert
    const aface = se.face
    const bface = sesym.face
    const f = se.next!
    const h = prev(se)
    const i = sesym.next!
    const j = prev(sesym)
    const jsym = sym(j)
    const hsym = sym(h)
    const v1Isolated = i === se
    const v2Isolated = f === sesym
    if (!v1Isolated) {
      h.next = i
      i.rot = hsym
    }
    if (!v2Isolated) {
      j.next = f
      f.rot = jsym
    }
    if (!v1Isolated && !v2Isolated && aface !== bface) {
      for (let k: SymEdge = i; k !== f; k = k.next!) k.face = aface
    }
    if (v1Isolated) v1.symedge = null
    else if (v1.symedge === se) v1.symedge = i
    if (v2Isolated) v2.symedge = null
    else if (v2.symedge === sesym) v2.symedge = f
    se.next = se.rot = null
    sesym.next = sesym.rot = null
    if (!v1Isolated && !v2Isolated && aface !== bface) {
      bface.deleted = true
      if (this.outerFace === bface) this.outerFace = aface
    }
  }

  getVertResolveMerge(i: number) {
    let v = this.verts[i]
    if (v.mergeToIndex !== -1) v = this.verts[v.mergeToIndex]
    return v
  }
}

const isConstrainedEdge = (e: CDTEdge) => e.inputIds.size > 0
const isDeletedEdge = (e: CDTEdge) => e.symedges[0].next === null

function findSymedgeBetweenVerts(v1: CDTVert, v2: CDTVert): SymEdge | null {
  let t = v1.symedge!
  const tstart = t
  do {
    if (t.next!.vert === v2) return t
  } while ((t = t.rot!) !== tstart)
  return null
}

function findSymedgeWithFace(v: CDTVert, f: CDTFace): SymEdge | null {
  let t = v.symedge!
  const tstart = t
  do {
    if (t.face === f) return t
  } while ((t = t.rot!) !== tstart)
  return null
}

// ---------------------------------------------------------------------------
// Initial Delaunay triangulation (Guibas-Stolfi divide and conquer)
// ---------------------------------------------------------------------------

interface SiteInfo {
  v: CDTVert
  origIndex: number
}

const vertLeftOfSymedge = (v: CDTVert, se: SymEdge) => filteredOrient2d(v.co, se.vert.co, se.next!.vert.co) > 0
const vertRightOfSymedge = (v: CDTVert, se: SymEdge) => filteredOrient2d(v.co, se.next!.vert.co, se.vert.co) > 0
const dcTriValid = (se: SymEdge, basel: SymEdge, baselSym: SymEdge) => filteredOrient2d(se.next!.vert.co, baselSym.vert.co, basel.vert.co) > 0

function dcTri(cdt: CDTArrangement, sites: SiteInfo[], start: number, end: number): [SymEdge | null, SymEdge | null] {
  const n = end - start
  if (n <= 1) return [null, null]
  if (n <= 3) {
    const v1 = sites[start].v
    const v2 = sites[start + 1].v
    const ea = cdt.addEdge(v1, v2, cdt.outerFace, cdt.outerFace)
    ea.symedges[0].next = ea.symedges[1]
    ea.symedges[1].next = ea.symedges[0]
    ea.symedges[0].rot = ea.symedges[0]
    ea.symedges[1].rot = ea.symedges[1]
    if (n === 2) return [ea.symedges[0], ea.symedges[1]]
    const v3 = sites[start + 2].v
    const eb = cdt.addVertToSymedgeEdge(v3, ea.symedges[1])
    const orient = filteredOrient2d(v1.co, v2.co, v3.co)
    if (orient > 0) {
      cdt.addDiagonal(eb.symedges[0], ea.symedges[0])
      return [ea.symedges[0], eb.symedges[0]]
    }
    if (orient < 0) {
      cdt.addDiagonal(ea.symedges[0], eb.symedges[0])
      return [ea.symedges[0].rot, eb.symedges[0].rot]
    }
    return [ea.symedges[0], eb.symedges[0]]
  }
  const n2 = Math.floor(n / 2)
  let [ldo, ldi] = dcTri(cdt, sites, start, start + n2) as [SymEdge, SymEdge]
  let [rdi, rdo] = dcTri(cdt, sites, start + n2, end) as [SymEdge, SymEdge]
  for (;;) {
    if (vertLeftOfSymedge(rdi.vert, ldi)) ldi = ldi.next!
    else if (vertRightOfSymedge(ldi.vert, rdi)) rdi = sym(rdi).rot!
    else break
  }
  let ebasel = cdt.connectSeparateParts(sym(rdi).next!, ldi)
  let basel = ebasel.symedges[0]
  let baselSym = ebasel.symedges[1]
  if (ldi.vert === ldo.vert) ldo = baselSym
  if (rdi.vert === rdo.vert) rdo = basel
  for (;;) {
    let lcand = baselSym.rot!
    let rcand = baselSym.next!
    if (dcTriValid(lcand, basel, baselSym)) {
      while (filteredIncircle(baselSym.vert.co, basel.vert.co, lcand.next!.vert.co, lcand.rot!.next!.vert.co) > 0) {
        const t = lcand.rot!
        cdt.deleteEdge(sym(lcand))
        lcand = t
      }
    }
    if (dcTriValid(rcand, basel, baselSym)) {
      while (filteredIncircle(baselSym.vert.co, basel.vert.co, rcand.next!.vert.co, sym(rcand).next!.next!.vert.co) > 0) {
        const t = sym(rcand).next!
        cdt.deleteEdge(rcand)
        rcand = t
      }
    }
    const validL = dcTriValid(lcand, basel, baselSym)
    const validR = dcTriValid(rcand, basel, baselSym)
    if (!validL && !validR) break
    if (!validL || (validR && filteredIncircle(lcand.next!.vert.co, lcand.vert.co, rcand.vert.co, rcand.next!.vert.co) > 0)) {
      ebasel = cdt.addDiagonal(rcand.next!, baselSym)
    } else {
      ebasel = cdt.addDiagonal(baselSym.next!, sym(lcand))
    }
    basel = ebasel.symedges[0]
    baselSym = ebasel.symedges[1]
  }
  return [ldo, rdo]
}

function initialTriangulation(cdt: CDTArrangement) {
  const n = cdt.verts.length
  if (n <= 1) return
  const sites: SiteInfo[] = cdt.verts.map((v, i) => ({ v, origIndex: i }))
  sites.sort((a, b) => {
    const ca = a.v.co.exact
    const cb = b.v.co.exact
    return ca[0].cmp(cb[0]) || ca[1].cmp(cb[1]) || a.origIndex - b.origIndex
  })
  // find_site_merges
  for (let i = 0; i < n - 1; i += 1) {
    let j = i + 1
    while (j < n && eq2(sites[j].v.co.exact, sites[i].v.co.exact)) {
      sites[j].v.mergeToIndex = sites[i].origIndex
      j += 1
    }
    if (j - i > 1) i = j - 1
  }
  // dc_triangulate: compress out merged sites.
  const compact = sites.filter((s) => s.v.mergeToIndex < 0)
  if (compact.length === 0) return
  dcTri(cdt, compact, 0, compact.length)
}

function reDelaunayTriangulate(cdt: CDTArrangement, se: SymEdge) {
  if (se.face === cdt.outerFace || sym(se).face === cdt.outerFace) return
  let count = 1
  for (let ss = se.next!; ss !== se; ss = ss.next!) count += 1
  if (count <= 3) return
  const first = se.next!.next!
  const a = se.vert
  const b = se.next!.vert
  let c = first.vert
  let cse = first
  for (let ss = first.next!; ss !== se; ss = ss.next!) {
    const v = ss.vert
    if (filteredIncircle(a.co, b.co, c.co, v.co) > 0) {
      c = v
      cse = ss
    }
  }
  let ebc: CDTEdge | null = null
  let eca: CDTEdge | null = null
  if (!findSymedgeBetweenVerts(b, c)) ebc = cdt.addDiagonal(se.next!, cse)
  if (!findSymedgeBetweenVerts(c, a)) eca = cdt.addDiagonal(cse, se)
  if (ebc) reDelaunayTriangulate(cdt, ebc.symedges[1])
  if (eca) reDelaunayTriangulate(cdt, eca.symedges[1])
}

// ---------------------------------------------------------------------------
// Edge constraints
// ---------------------------------------------------------------------------

const MINUS_ONE = new Mpq(-1n)

interface CrossData {
  lambda: Mpq
  vert: CDTVert | null
  in: SymEdge | null
  out: SymEdge | null
}

const isDeletedCrossing = (cd: CrossData) => cd.lambda.eq(MINUS_ONE)

class CDTState {
  cdt = new CDTArrangement()
  inputVertNum: number
  visitCount = 0
  faceEdgeOffset = 0

  constructor(inputVertNum: number) {
    this.inputVertNum = inputVertNum
    this.cdt.outerFace = this.cdt.addFace()
  }
}

function fillCrossdataForThroughVert(v: CDTVert, cdOut: SymEdge, cd: CrossData, cdNext: CrossData) {
  cdNext.lambda = Mpq.ZERO
  cdNext.vert = v
  cdNext.in = null
  cdNext.out = null
  if (cd.lambda.isZero()) {
    cd.out = cdOut
  } else {
    let se = sym(cd.in!)
    if (se.vert !== v) {
      se = se.next!
      if (se.vert !== v) se = se.next!
    }
    cdNext.in = se
  }
}

function fillCrossdataForIntersect(curco: FatCo, v2: CDTVert, t: SymEdge, cd: CrossData, cdNext: CrossData) {
  const va = t.vert
  const vb = t.next!.vert
  const seVcvb = sym(t.next!)
  const seVcva = t.next!.next!
  const isect = isectSegSeg(va.co.exact, vb.co.exact, curco.exact, v2.co.exact)
  const lambda = isect.lambda
  switch (isect.kind) {
    case IsectKind.Cross:
      Object.assign(cdNext, { lambda, vert: null, in: t, out: null })
      if (cd.lambda.isZero()) cd.out = seVcva
      break
    case IsectKind.Exact:
      if (lambda.isZero()) fillCrossdataForThroughVert(va, seVcva, cd, cdNext)
      else if (lambda.eq(Mpq.ONE)) fillCrossdataForThroughVert(vb, seVcvb, cd, cdNext)
      else {
        Object.assign(cdNext, { lambda, vert: null, in: t, out: null })
        if (cd.lambda.isZero()) cd.out = seVcva
      }
      break
    case IsectKind.None:
      if (lambda.le(new Mpq(1n, 2n))) fillCrossdataForThroughVert(va, seVcva, cd, cdNext)
      else fillCrossdataForThroughVert(vb, seVcvb, cd, cdNext)
      break
    case IsectKind.Colinear: {
      const d2 = (p: [number, number], q: [number, number]) => (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2
      if (d2(va.co.approx, v2.co.approx) <= d2(vb.co.approx, v2.co.approx)) fillCrossdataForThroughVert(va, seVcva, cd, cdNext)
      else fillCrossdataForThroughVert(vb, seVcvb, cd, cdNext)
      break
    }
  }
}

function getNextCrossingFromVert(state: CDTState, cd: CrossData, cdNext: CrossData, v2: CDTVert): boolean {
  const tstart = cd.vert!.symedge!
  let t = tstart
  const vcur = cd.vert!
  do {
    const va = t.next!.vert
    const vb = t.next!.next!.vert
    const orient1 = filteredOrient2d(t.vert.co, va.co, v2.co)
    if (orient1 === 0 && inLine(vcur.co, va.co, v2.co)) {
      fillCrossdataForThroughVert(va, t, cd, cdNext)
      return true
    }
    if (t.face !== state.cdt.outerFace) {
      const orient2 = filteredOrient2d(vcur.co, vb.co, v2.co)
      if (orient1 > 0 && orient2 < 0) {
        t = t.next!
        fillCrossdataForIntersect(vcur.co, v2, t, cd, cdNext)
        return true
      }
    }
  } while ((t = t.rot!) !== tstart)
  return false
}

function getNextCrossingFromEdge(cd: CrossData, cdNext: CrossData, v2: CDTVert) {
  const va = cd.in!.vert
  const vb = cd.in!.next!.vert
  const fatCurco = fatCo(interp2(va.co.exact, vb.co.exact, cd.lambda))
  const seAc = sym(cd.in!).next!
  const vc = seAc.next!.vert
  const orient = filteredOrient2d(fatCurco, v2.co, vc.co)
  if (orient < 0) fillCrossdataForIntersect(fatCurco, v2, seAc.next!, cd, cdNext)
  else if (orient > 0) fillCrossdataForIntersect(fatCurco, v2, seAc, cd, cdNext)
  else Object.assign(cdNext, { lambda: Mpq.ZERO, vert: vc, in: seAc.next!, out: null })
}

function addEdgeConstraint(state: CDTState, v1: CDTVert, v2: CDTVert, inputId: number, rEdges: CDTEdge[] | null) {
  if (v1 === v2) return
  let t = findSymedgeBetweenVerts(v1, v2)
  if (t !== null) {
    t.edge.inputIds.add(inputId)
    if (rEdges) rEdges.push(t.edge)
    return
  }
  const visit = ++state.visitCount
  const crossings: CrossData[] = [{ lambda: Mpq.ZERO, vert: v1, in: null, out: null }]
  let n: number
  while (!((n = crossings.length) > 0 && crossings[n - 1].vert === v2)) {
    crossings.push({ lambda: Mpq.ZERO, vert: null, in: null, out: null })
    const cd = crossings[n - 1]
    const cdNext = crossings[n]
    let ok: boolean
    if (crossings[n - 1].lambda.isZero()) {
      ok = getNextCrossingFromVert(state, cd, cdNext, v2)
    } else {
      getNextCrossingFromEdge(cd, cdNext, v2)
      ok = true
    }
    if (!ok || crossings.length === 100000) return
    if (crossings[n].lambda.isZero()) {
      if (crossings[n].vert!.visitIndex === visit) return
      crossings[n].vert!.visitIndex = visit
    }
  }
  const ncrossings = crossings.length
  for (let i = 2; i < ncrossings; i += 1) {
    const cd = crossings[i]
    if (cd.lambda.isZero()) {
      const v = cd.vert!
      let j: number
      for (j = i - 1; j > 0; j -= 1) {
        const cdPrev = crossings[j]
        if (
          (cdPrev.lambda.isZero() && cdPrev.vert !== v) ||
          (!cdPrev.lambda.isZero() && cdPrev.in!.vert !== v && cdPrev.in!.next!.vert !== v)
        ) {
          break
        }
        cdPrev.lambda = MINUS_ONE
      }
      if (j < i - 1) {
        const cdPrev = crossings[j]
        if (cdPrev.lambda.isZero()) {
          const se = findSymedgeBetweenVerts(cdPrev.vert!, v)
          if (se === null) return
          cdPrev.out = se
          cd.in = null
        } else {
          const se = findSymedgeWithFace(v, sym(cdPrev.in!).face)
          if (se === null) return
          cd.in = se
        }
      }
    }
  }
  for (const cd of crossings) {
    if (!cd.lambda.isZero() && !isDeletedCrossing(cd) && isConstrainedEdge(cd.in!.edge)) {
      const edge = state.cdt.splitEdge(cd.in!, cd.lambda)
      cd.vert = edge.symedges[0].vert
    }
  }
  for (const cd of crossings) {
    if (!cd.lambda.isZero() && !isDeletedCrossing(cd) && !isConstrainedEdge(cd.in!.edge)) {
      state.cdt.deleteEdge(cd.in!)
    }
  }
  let tstart = crossings[0].out!
  for (let i = 1; i < ncrossings; i += 1) {
    const cd = crossings[i]
    if (isDeletedCrossing(cd)) continue
    t = null
    let tnext: SymEdge | null = null
    let edge: CDTEdge
    if (!cd.lambda.isZero()) {
      if (isConstrainedEdge(cd.in!.edge)) {
        t = cd.vert!.symedge!
        tnext = sym(t).next!
      }
    } else {
      t = cd.in
      tnext = cd.out
      if (t === null) {
        let j: number
        let cdPrev = crossings[0]
        for (j = i - 1; j >= 0; j -= 1) {
          cdPrev = crossings[j]
          if (!isDeletedCrossing(cdPrev)) break
        }
        edge = cdPrev.out!.edge
        edge.inputIds.add(inputId)
        if (rEdges) rEdges.push(edge)
      }
    }
    if (t !== null) {
      if (tstart.next!.vert === t.vert) edge = tstart.edge
      else edge = state.cdt.addDiagonal(tstart, t)
      edge.inputIds.add(inputId)
      if (rEdges) rEdges.push(edge)
      reDelaunayTriangulate(state.cdt, edge.symedges[0])
      reDelaunayTriangulate(state.cdt, edge.symedges[1])
    }
    if (i < ncrossings - 1) {
      if (tnext !== null) tstart = tnext
    }
  }
}

function addFaceIds(state: CDTState, faceSymedge: SymEdge, faceId: number, fedgeStart: number, fedgeEnd: number) {
  const visit = ++state.visitCount
  const stack: SymEdge[] = [faceSymedge]
  while (stack.length > 0) {
    let se = stack.pop()!
    const face = se.face
    if (face.visitIndex === visit) continue
    face.visitIndex = visit
    face.inputIds.add(faceId)
    const seStart = se
    for (se = se.next!; se !== seStart; se = se.next!) {
      let inRange = false
      for (const id of se.edge.inputIds) {
        if (id >= fedgeStart && id <= fedgeEnd) {
          inRange = true
          break
        }
      }
      if (!inRange) {
        const seSym = sym(se)
        if (seSym.face.visitIndex !== visit) stack.push(seSym)
      }
    }
  }
}

function addFaceConstraints(state: CDTState, verts: number, faces: number[][]): number {
  let faceSymedge0: SymEdge | null = null
  let maxflen = 0
  for (const f of faces) maxflen = Math.max(maxflen, f.length)
  state.faceEdgeOffset = Math.max(maxflen, state.faceEdgeOffset)
  let facesAdded = 0
  faces.forEach((face, f) => {
    if (face.length <= 2) return
    const fedgeStart = (f + 1) * state.faceEdgeOffset
    for (let i = 0; i < face.length; i += 1) {
      const faceEdgeId = fedgeStart + i
      const iv1 = face[i]
      const iv2 = face[(i + 1) % face.length]
      if (iv1 < 0 || iv1 >= verts || iv2 < 0 || iv2 >= verts) continue
      facesAdded += 1
      const v1 = state.cdt.getVertResolveMerge(iv1)
      const v2 = state.cdt.getVertResolveMerge(iv2)
      const edgeList: CDTEdge[] = []
      addEdgeConstraint(state, v1, v2, faceEdgeId, edgeList)
      if (edgeList.length > 0) {
        const faceEdge = edgeList[0]
        faceSymedge0 = faceEdge.symedges[0]
        if (faceSymedge0.vert !== v1) faceSymedge0 = faceEdge.symedges[1]
      }
    }
    const fedgeEnd = fedgeStart + face.length - 1
    if (faceSymedge0 !== null) {
      addFaceIds(state, faceSymedge0, f, fedgeStart, fedgeEnd)
      addFaceIds(state, faceSymedge0, f, fedgeStart, fedgeEnd)
    }
  })
  return facesAdded
}

function dissolveSymedge(state: CDTState, se: SymEdge) {
  const cdt = state.cdt
  let symse = sym(se)
  if (symse.face === cdt.outerFace) {
    se = sym(se)
    symse = sym(se)
  }
  if (cdt.outerFace.symedge === se || cdt.outerFace.symedge === symse) {
    if (se.next!.next === se) cdt.outerFace.symedge = null
    else cdt.outerFace.symedge = se.next!.next
  } else {
    if (se.face.symedge === se) se.face.symedge = se.next
    if (symse.face.symedge === symse) symse.face.symedge = symse.next
  }
  cdt.deleteEdge(se)
}

function removeOuterEdgesUntilConstraints(state: CDTState) {
  const visit = ++state.visitCount
  state.cdt.outerFace.visitIndex = visit
  const fstack: CDTFace[] = []
  let seStart = state.cdt.outerFace.symedge!
  let se = seStart
  do {
    if (!isConstrainedEdge(se.edge)) {
      const fsym = sym(se).face
      if (fsym.visitIndex !== visit) fstack.push(fsym)
    }
  } while ((se = se.next!) !== seStart)
  while (fstack.length > 0) {
    const toDissolve: SymEdge[] = []
    const f = fstack.pop()!
    if (f.visitIndex === visit) continue
    f.visitIndex = visit
    seStart = se = f.symedge!
    do {
      if (!isConstrainedEdge(se.edge)) {
        const fsym = sym(se).face
        if (fsym.visitIndex !== visit) fstack.push(fsym)
        else toDissolve.unshift(se) // BLI_linklist_prepend
      }
      se = se.next!
    } while (se !== seStart)
    while (toDissolve.length > 0) {
      se = toDissolve.shift()! // BLI_linklist_pop
      if (se.next !== null) dissolveSymedge(state, se)
    }
  }
}

export type CDTOutputType = "FULL" | "INSIDE"

export interface CDTResult {
  vert: Mpq2[]
  edge: [number, number][]
  face: number[][]
  vertOrig: number[][]
  edgeOrig: number[][]
  faceOrig: number[][]
  faceEdgeOffset: number
}

function prepareCdtForOutput(state: CDTState, outputType: CDTOutputType) {
  const cdt = state.cdt
  if (cdt.edges.length === 0) return
  for (const e of cdt.edges) {
    if (!isDeletedEdge(e)) {
      if (e.symedges[0].face.symedge === null) e.symedges[0].face.symedge = e.symedges[0]
      if (e.symedges[1].face.symedge === null) e.symedges[1].face.symedge = e.symedges[1]
    }
  }
  if (outputType === "INSIDE") removeOuterEdgesUntilConstraints(state)
}

function getCdtOutput(state: CDTState, outputType: CDTOutputType): CDTResult {
  prepareCdtForOutput(state, outputType)
  const cdt = state.cdt
  const result: CDTResult = { vert: [], edge: [], face: [], vertOrig: [], edgeOrig: [], faceOrig: [], faceEdgeOffset: state.faceEdgeOffset }
  const vertsSize = cdt.verts.length
  const vertToOutput = new Array<number>(vertsSize)
  let nv = 0
  for (let i = 0; i < vertsSize; i += 1) {
    if (cdt.verts[i].mergeToIndex === -1) vertToOutput[i] = nv++
  }
  if (nv <= 0) return result
  if (nv < vertsSize) {
    for (let i = 0; i < vertsSize; i += 1) {
      const v = cdt.verts[i]
      if (v.mergeToIndex !== -1) {
        if (i < state.inputVertNum) cdt.verts[v.mergeToIndex].inputIds.add(i)
        vertToOutput[i] = vertToOutput[v.mergeToIndex]
      }
    }
  }
  for (let i = 0; i < vertsSize; i += 1) {
    const v = cdt.verts[i]
    if (v.mergeToIndex === -1) {
      result.vert.push(v.co.exact)
      const orig: number[] = []
      if (i < state.inputVertNum) orig.push(i)
      for (const id of v.inputIds) orig.push(id)
      result.vertOrig.push(orig)
    }
  }
  for (const e of cdt.edges) {
    if (isDeletedEdge(e)) continue
    result.edge.push([vertToOutput[e.symedges[0].vert.index], vertToOutput[e.symedges[1].vert.index]])
    result.edgeOrig.push([...e.inputIds])
  }
  for (const f of cdt.faces) {
    if (f.deleted || f === cdt.outerFace) continue
    const verts: number[] = []
    let se = f.symedge!
    const seStart = se
    do {
      verts.push(vertToOutput[se.vert.index])
      se = se.next!
    } while (se !== seStart)
    result.face.push(verts)
    result.faceOrig.push([...f.inputIds])
  }
  return result
}

/** delaunay_2d_calc for mpq_class input (epsilon 0, need_ids = true). */
export function delaunay2dCalc(
  input: { vert: Mpq2[]; edge: [number, number][]; face: number[][] },
  outputType: CDTOutputType,
): CDTResult {
  const nv = input.vert.length
  const state = new CDTState(nv)
  for (let i = 0; i < nv; i += 1) state.cdt.addVert(input.vert[i])
  initialTriangulation(state.cdt)
  // add_edge_constraints
  input.edge.forEach(([iv1, iv2], i) => {
    if (iv1 < 0 || iv1 >= nv || iv2 < 0 || iv2 >= nv) return
    addEdgeConstraint(state, state.cdt.getVertResolveMerge(iv1), state.cdt.getVertResolveMerge(iv2), i, null)
  })
  state.faceEdgeOffset = input.edge.length
  addFaceConstraints(state, nv, input.face)
  return getCdtOutput(state, outputType)
}
