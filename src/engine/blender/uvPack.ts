/**
 * Port of Blender's UV island packer (geometry/intern/uv_pack.cc) plus the blenlib helpers it
 * relies on: BLI_convexhull_2d / BLI_convexhull_aabb_fit_points_2d (convexhull_2d.cc),
 * BLI_box_pack_2d (boxpack_2d.cc) with BLI_qsort_r (sort.cc).
 *
 * Float semantics follow Blender (`float` math rounded with Math.fround, `double` where Blender
 * uses double). Pinning / margin-fraction / merge-overlap paths are not needed by the geometry
 * nodes (they never pin) and are omitted.
 */
import { polyfillBeautify, polyfillCalc } from "./polyfillExact"

const f = Math.fround
const FLT_MAX = 3.4028234663852886e38
const FLT_EPSILON = 1.1920928955078125e-7
const DEG2RAD_F = f(Math.PI / 180)
const deg2radf = (x: number) => f(f(x) * DEG2RAD_F)

export type V2 = [number, number]

export const RotationMethod = { None: 0, AxisAligned: 1, AxisAlignedX: 2, AxisAlignedY: 3, Cardinal: 4, Any: 5 } as const
export type RotationMethod = (typeof RotationMethod)[keyof typeof RotationMethod]

export const ShapeMethod = { Aabb: 0, Convex: 1, Concave: 2 } as const
export type ShapeMethod = (typeof ShapeMethod)[keyof typeof ShapeMethod]

export const MarginMethod = { Scaled: 0, Add: 1, Fraction: 2 } as const
export type MarginMethod = (typeof MarginMethod)[keyof typeof MarginMethod]

export class UVPackIslandParams {
  rotateMethod: RotationMethod = RotationMethod.None
  scaleToFit = true
  margin = f(0.001)
  marginMethod: MarginMethod = MarginMethod.Scaled
  udimBaseOffset: V2 = [0, 0]
  targetExtent = 1
  targetAspectY = 1
  shapeMethod: ShapeMethod = ShapeMethod.Aabb
}

interface Rctf {
  xmin: number
  xmax: number
  ymin: number
  ymax: number
}

const rect = (xmin: number, xmax: number, ymin: number, ymax: number): Rctf => ({ xmin, xmax, ymin, ymax })
const sizeX = (r: Rctf) => f(r.xmax - r.xmin)
const sizeY = (r: Rctf) => f(r.ymax - r.ymin)

interface UVPhi {
  translation: V2
  rotation: number
}
const newPhi = (): UVPhi => ({ translation: [-1, -1], rotation: 0 })
const phiValid = (phi: UVPhi) => phi.translation[0] !== -1
const clonePhi = (phi: UVPhi): UVPhi => ({ translation: [phi.translation[0], phi.translation[1]], rotation: phi.rotation })

/** float `r = mat * v` with Blender's `float[2][2]` layout (column major). */
function mulM2V2(m: number[][], v: readonly number[]): V2 {
  const x = v[0]
  return [f(f(m[0][0] * x) + f(m[1][0] * v[1])), f(f(m[0][1] * x) + f(m[1][1] * v[1]))]
}

/** `mul_v2_m2_add_v2v2`: r = mat * (a + b), evaluated in double precision. */
export function mulV2M2AddV2V2(mat: number[][], a: readonly number[], b: readonly number[]): V2 {
  const x = a[0] + b[0]
  const y = a[1] + b[1]
  return [f(mat[0][0] * x + mat[1][0] * y), f(mat[0][1] * x + mat[1][1] * y)]
}

function angleToMat2(angle: number): number[][] {
  const c = f(Math.cos(angle))
  const s = f(Math.sin(angle))
  return [
    [c, s],
    [-s, c],
  ]
}

function distSignedSquaredToEdge(probe: readonly number[], uva: readonly number[], uvb: readonly number[]): number {
  const ex = f(uvb[0] - uva[0])
  const ey = f(uvb[1] - uva[1])
  const sx = f(probe[0] - uva[0])
  const sy = f(probe[1] - uva[1])
  const els = f(f(ex * ex) + f(ey * ey))
  if (els < f(1e-40)) return f(f(sx * sx) + f(sy * sy))
  const num = f(f(ex * sy) - f(ey * sx))
  const ssq = num >= 0 ? f(num * num) : -f(num * num)
  return f(ssq / els)
}

/* -------------------------------------------------------------------- */
/* Float ULP compare (math_base_inline.cc) */

const ulpBuf = new Float32Array(1)
const ulpU32 = new Uint32Array(ulpBuf.buffer)
function floatBits(x: number): number {
  ulpBuf[0] = x
  return ulpU32[0]
}
function ulpDiffFF(a: number, b: number): number {
  const ia = floatBits(a)
  const ib = floatBits(b)
  const signBit = 0x80000000
  const inf = 0x7f800000
  const aSign = (ia & signBit) >>> 0
  const bSign = (ib & signBit) >>> 0
  const aAbs = (ia & 0x7fffffff) >>> 0
  const bAbs = (ib & 0x7fffffff) >>> 0
  if (aAbs > inf || bAbs > inf) return 0xffffffff
  if (aSign === bSign) return Math.max(aAbs, bAbs) - Math.min(aAbs, bAbs)
  return aAbs + bAbs
}
function compareFFRelative(a: number, b: number, maxDiff: number, maxUlps: number): boolean {
  if (Math.abs(f(a - b)) <= maxDiff) return true
  return ulpDiffFF(a, b) <= maxUlps
}

function aspectScaledExtent(extent: Rctf, params: UVPackIslandParams): number {
  return Math.max(f(sizeX(extent) / params.targetAspectY), sizeY(extent))
}
function aspectScaledArea(extent: Rctf, params: UVPackIslandParams): number {
  return f(f(sizeX(extent) / params.targetAspectY) * sizeY(extent))
}
/** True if `b` is a preferred layout over `a`. */
function isLarger(a: Rctf, b: Rctf, params: UVPackIslandParams): boolean {
  const ea = aspectScaledExtent(a, params)
  const eb = aspectScaledExtent(b, params)
  if (compareFFRelative(ea, eb, FLT_EPSILON, 64)) {
    return aspectScaledArea(b, params) < aspectScaledArea(a, params)
  }
  return eb < ea
}

/* -------------------------------------------------------------------- */
/* convexhull_2d.cc */

function isLeft(p0: readonly number[], p1: readonly number[], p2: readonly number[]): number {
  return f(f(f(p1[0] - p0[0]) * f(p2[1] - p0[1])) - f(f(p2[0] - p0[0]) * f(p1[1] - p0[1])))
}

function hullStackPush(points: readonly V2[], r: number[], top: { v: number }, index: number) {
  while (top.v >= 2 && isLeft(points[r[top.v - 1]], points[index], points[r[top.v]]) >= 0) top.v--
  r[++top.v] = index
}

function convexhullSortedImpl(points: readonly V2[], n: number, r: number[]): number {
  const top = { v: -1 }
  const minmin = 0
  const maxmax = n - 1
  let i: number
  const xmin = points[0][0]
  for (i = 1; i <= maxmax; i++) if (points[i][0] !== xmin) break
  const minmax = i - 1
  if (minmax === maxmax) {
    hullStackPush(points, r, top, minmin)
    if (points[minmax][1] !== points[minmin][1]) hullStackPush(points, r, top, minmax)
    return top.v
  }
  const xmax = points[maxmax][0]
  for (i = maxmax - 1; i >= 0; i--) if (points[i][0] !== xmax) break
  const maxmin = i + 1

  hullStackPush(points, r, top, minmin)
  i = minmax
  while (++i <= maxmin) {
    if (i < maxmin && isLeft(points[minmin], points[maxmin], points[i]) >= 0) continue
    while (top.v > 0) {
      if (isLeft(points[r[top.v - 1]], points[r[top.v]], points[i]) > 0) break
      top.v--
    }
    hullStackPush(points, r, top, i)
  }
  if (maxmax !== maxmin) hullStackPush(points, r, top, maxmax)
  const bot = top.v
  i = maxmin
  while (--i >= minmax) {
    if (i > minmax && isLeft(points[maxmax], points[minmax], points[i]) >= 0) continue
    while (top.v > bot) {
      if (isLeft(points[r[top.v - 1]], points[r[top.v]], points[i]) > 0) break
      top.v--
    }
    if (points[i][0] === points[r[0]][0] && points[i][1] === points[r[0]][1]) return top.v
    hullStackPush(points, r, top, i)
  }
  if (minmax !== minmin && r[0] !== minmin) hullStackPush(points, r, top, minmin)
  return top.v
}

/** `BLI_convexhull_2d`: returns hull point indices (CCW) into `points`. */
export function convexhull2d(points: readonly V2[]): number[] {
  const n = points.length
  if (n < 2) return n === 1 ? [0] : []
  const map = Array.from({ length: n }, (_, k) => k)
  map.sort((ia, ib) => {
    const a = points[ia]
    const b = points[ib]
    if (a[1] !== b[1]) return a[1] < b[1] ? -1 : 1
    if (a[0] !== b[0]) return a[0] < b[0] ? -1 : 1
    return 0
  })
  const sorted = map.map((k) => points[k])
  const r: number[] = new Array(n).fill(0)
  const topIndex = convexhullSortedImpl(sorted, n, r)
  /* convexhull_2d_stack_finalize */
  let bot = 0
  let top = topIndex
  while (top - bot >= 2) {
    if (isLeft(sorted[r[top - 1]], sorted[r[bot]], sorted[r[top]]) >= 0) {
      top--
      continue
    }
    if (isLeft(sorted[r[top]], sorted[r[bot + 1]], sorted[r[bot]]) >= 0) {
      bot++
      continue
    }
    break
  }
  for (let k = bot; k <= top; k++) r[k] = map[r[k]]
  /* Blender returns the count and callers read from index 0. */
  return r.slice(0, top - bot + 1)
}

function sincosCanonical(sc: V2): V2 {
  if (sc[0] < 0) {
    if (sc[1] < 0) return [-sc[0], -sc[1]]
    if (sc[0] === -1 && sc[1] === 0) return [-sc[0], sc[1]]
    return [sc[1], -sc[0]]
  }
  if (sc[1] < 0) return [-sc[1], sc[0]]
  if (sc[0] === 0 && sc[1] === 1) return [sc[1], sc[0]]
  return [sc[0], sc[1]]
}

interface AngleCanonical {
  sincos: V2
  canon: V2
  index: number
}
interface HullAngleStep {
  next: HullAngleStep | null
  angle: AngleCanonical
  index: number
  indexMax: number
}

function hullAngleCmp(a: AngleCanonical, b: AngleCanonical): number {
  if (a.canon[0] < b.canon[0]) return -1
  if (a.canon[0] > b.canon[0]) return 1
  if (a.canon[1] > b.canon[1]) return -1
  if (a.canon[1] < b.canon[1]) return 1
  if (a.index > b.index) return -1
  if (a.index < b.index) return 1
  return 0
}

function normalizeAndLength(dx: number, dy: number): { v: V2; len: number } {
  /* math::normalize_and_get_length (float2): length_squared, sqrt, multiply by 1/len. */
  const lsq = f(f(dx * dx) + f(dy * dy))
  if (lsq > 1e-35) {
    const len = f(Math.sqrt(lsq))
    const inv = f(1 / len)
    return { v: [f(dx * inv), f(dy * inv)], len }
  }
  return { v: [0, 0], len: 0 }
}

function convexhullAabbFitHull2d(hull: readonly V2[]): number {
  const n = hull.length
  const n1 = n - 1
  const axis: HullAngleStep[][] = [0, 1].map(() =>
    [0, 1].map(() => ({ next: null, angle: { sincos: [0, 0] as V2, canon: [0, 0] as V2, index: 0 }, index: 0, indexMax: 0 })),
  )
  const range = [
    [hull[0][0], hull[0][0]],
    [hull[0][1], hull[0][1]],
  ]
  for (let i = 1; i < n; i++) {
    const p = hull[i]
    for (let a = 0; a < 2; a++) {
      if (range[a][0] < p[a]) {
        range[a][0] = p[a]
        axis[a][0].index = i
      }
      if (range[a][1] > p[a]) {
        range[a][1] = p[a]
        axis[a][1].index = i
      }
    }
  }
  for (let a = 0; a < 2; a++) {
    for (let i = 0; i < 2; i++) {
      const iOrig = axis[a][i].index
      let iCurr = iOrig
      let iPrev: number
      while ((iPrev = (iCurr + n1) % n) !== iOrig) {
        const { v: sc, len } = normalizeAndLength(f(hull[iCurr][0] - hull[iPrev][0]), f(hull[iCurr][1] - hull[iPrev][1]))
        if (len !== 0) {
          if (Math.abs(sc[a]) > 0.5) break
          if (sincosCanonical(sc)[0] !== 1) break
        }
        iCurr = iPrev
        axis[a][i].index = iCurr
      }
    }
  }
  axis[0][0].indexMax = axis[1][0].index
  axis[1][0].indexMax = axis[0][1].index
  axis[0][1].indexMax = axis[1][1].index
  axis[1][1].indexMax = axis[0][0].index

  let ordered: HullAngleStep | null = null
  const insertOrdered = (ins: HullAngleStep) => {
    let prev: HullAngleStep | null = null
    let iter = ordered
    while (iter && hullAngleCmp(iter.angle, ins.angle) > 0) {
      prev = iter
      iter = iter.next
    }
    if (prev) prev.next = ins
    else ordered = ins
    ins.next = iter
  }
  const stepOnAxis = (h: HullAngleStep): boolean => {
    while (h.index !== h.indexMax) {
      const iCurr = h.index
      const iNext = (h.index + 1) % n
      const { v: sc, len } = normalizeAndLength(f(hull[iNext][0] - hull[iCurr][0]), f(hull[iNext][1] - hull[iCurr][1]))
      h.index = iNext
      if (len !== 0) {
        h.angle = { sincos: sc, canon: sincosCanonical(sc), index: iCurr }
        return true
      }
    }
    h.index = -1
    return false
  }
  for (let a = 0; a < 2; a++) {
    for (let i = 0; i < 2; i++) {
      axis[a][i].angle.index = axis[a][i].index
      if (stepOnAxis(axis[a][i])) insertOrdered(axis[a][i])
    }
  }

  const rotX = (sc: V2, p: V2) => f(f(sc[0] * p[0]) + f(sc[1] * p[1]))
  const rotY = (sc: V2, p: V2) => f(f(sc[1] * p[0]) - f(sc[0] * p[1]))
  const extent = (ax: number, sign: number, sc: V2, ref: { i: number }): number => {
    const init = ref.i
    let best = init
    let valueBest = ax === 0 ? rotX(sc, hull[best]) : rotY(sc, hull[best])
    for (let count = 1; count < n; count++) {
      const t = (init + count) % n
      const v = ax === 0 ? rotX(sc, hull[t]) : rotY(sc, hull[t])
      if (sign === -1 ? v > valueBest : v < valueBest) break
      valueBest = v
      best = t
    }
    ref.i = best
    return valueBest
  }

  let areaBest = FLT_MAX
  let sincosBest: V2 = [0, 1]
  let indexBest = 2147483647
  const b0min = { i: axis[0][1].angle.index }
  const b0max = { i: axis[0][0].angle.index }
  const b1min = { i: axis[1][0].angle.index }
  const b1max = { i: axis[1][1].angle.index }
  while (ordered) {
    const h: HullAngleStep = ordered
    const c = h.angle.canon
    const x0 = extent(0, -1, c, b0min)
    const x1 = extent(0, 1, c, b0max)
    const y0 = extent(1, -1, c, b1min)
    const y1 = extent(1, 1, c, b1max)
    const area = f(f(x1 - x0) * f(y1 - y0))
    if (area < areaBest || (area === areaBest && h.angle.index < indexBest)) {
      areaBest = area
      sincosBest = h.angle.sincos
      indexBest = h.angle.index
    }
    ordered = h.next
    if (stepOnAxis(h)) insertOrdered(h)
  }
  return areaBest !== FLT_MAX ? f(Math.atan2(sincosBest[0], sincosBest[1])) : 0
}

/** `BLI_convexhull_aabb_fit_points_2d`. */
export function convexhullAabbFitPoints2d(points: readonly V2[]): number {
  const idx = convexhull2d(points)
  if (idx.length > 1) return convexhullAabbFitHull2d(idx.map((k) => points[k]))
  return 0
}

/* -------------------------------------------------------------------- */
/* sort.cc: BLI_qsort_r (FreeBSD qsort) on an index array. */

function qsortR(arr: number[], lo: number, n: number, cmp: (a: number, b: number) => number): void {
  const swap = (i: number, j: number) => {
    const t = arr[i]
    arr[i] = arr[j]
    arr[j] = t
  }
  const vecswap = (i: number, j: number, count: number) => {
    for (let k = 0; k < count; k++) swap(i + k, j + k)
  }
  const med3 = (a: number, b: number, c: number) =>
    cmp(arr[a], arr[b]) < 0
      ? cmp(arr[b], arr[c]) < 0
        ? b
        : cmp(arr[a], arr[c]) < 0
          ? c
          : a
      : cmp(arr[b], arr[c]) > 0
        ? b
        : cmp(arr[a], arr[c]) < 0
          ? a
          : c
  for (;;) {
    let swapCnt = 0
    if (n < 7) {
      for (let pm = lo + 1; pm < lo + n; pm++) {
        for (let pl = pm; pl > lo && cmp(arr[pl - 1], arr[pl]) > 0; pl--) swap(pl, pl - 1)
      }
      return
    }
    let pm = lo + (n >> 1)
    if (n > 7) {
      let pl = lo
      let pn = lo + n - 1
      if (n > 40) {
        const d = n >> 3
        pl = med3(pl, pl + d, pl + 2 * d)
        pm = med3(pm - d, pm, pm + d)
        pn = med3(pn - 2 * d, pn - d, pn)
      }
      pm = med3(pl, pm, pn)
    }
    swap(lo, pm)
    let pa = lo + 1
    let pb = pa
    let pc = lo + n - 1
    let pd = pc
    for (;;) {
      let r: number
      while (pb <= pc && (r = cmp(arr[pb], arr[lo])) <= 0) {
        if (r === 0) {
          swapCnt = 1
          swap(pa, pb)
          pa++
        }
        pb++
      }
      while (pb <= pc && (r = cmp(arr[pc], arr[lo])) >= 0) {
        if (r === 0) {
          swapCnt = 1
          swap(pc, pd)
          pd--
        }
        pc--
      }
      if (pb > pc) break
      swap(pb, pc)
      swapCnt = 1
      pb++
      pc--
    }
    if (swapCnt === 0) {
      for (let q = lo + 1; q < lo + n; q++) {
        for (let pl = q; pl > lo && cmp(arr[pl - 1], arr[pl]) > 0; pl--) swap(pl, pl - 1)
      }
      return
    }
    const pn = lo + n
    let r = Math.min(pa - lo, pb - pa)
    vecswap(lo, pb - r, r)
    r = Math.min(pd - pc, pn - pd - 1)
    vecswap(pb, pn - r, r)
    if ((r = pb - pa) > 1) qsortR(arr, lo, r, cmp)
    if ((r = pd - pc) > 1) {
      lo = pn - r
      n = r
      continue
    }
    return
  }
}

/* -------------------------------------------------------------------- */
/* boxpack_2d.cc */

interface BoxVert {
  x: number
  y: number
  free: number
  used: boolean
  index: number
  bias: number
  trb: BoxPack | null
  blb: BoxPack | null
  brb: BoxPack | null
  tlb: BoxPack | null
  isectCache: Array<BoxPack | null>
}
export interface BoxPack {
  x: number
  y: number
  w: number
  h: number
  v: BoxVert[]
}

const BL = 0
const TR = 1
const TL = 2
const BR = 3
const BLF = 1
const TRF = 2
const TLF = 4
const BRF = 8
const CORNERFLAGS = BLF | TRF | TLF | BRF
const BOX_EPSILON = f(0.0000001)
const EPSILON_MERGE = f(0.00001)
const EPSILON_BIAS = f(0.000001)

function boxXmin(b: BoxPack) {
  return b.v[BL].x
}
function boxXmax(b: BoxPack) {
  return b.v[TR].x
}
function boxYmin(b: BoxPack) {
  return b.v[BL].y
}
function boxYmax(b: BoxPack) {
  return b.v[TR].y
}
function v34x(b: BoxPack) {
  b.v[TL].x = b.v[BL].x
  b.v[BR].x = b.v[TR].x
}
function v34y(b: BoxPack) {
  b.v[TL].y = b.v[TR].y
  b.v[BR].y = b.v[BL].y
}
function setXmin(b: BoxPack, v: number) {
  b.v[TR].x = f(v + b.w)
  b.v[BL].x = v
  v34x(b)
}
function setXmax(b: BoxPack, v: number) {
  b.v[BL].x = f(v - b.w)
  b.v[TR].x = v
  v34x(b)
}
function setYmin(b: BoxPack, v: number) {
  b.v[TR].y = f(v + b.h)
  b.v[BL].y = v
  v34y(b)
}
function setYmax(b: BoxPack, v: number) {
  b.v[BL].y = f(v - b.h)
  b.v[TR].y = v
  v34y(b)
}
function boxIsect(a: BoxPack, b: BoxPack): boolean {
  return !(
    f(boxXmin(a) + BOX_EPSILON) >= boxXmax(b) ||
    f(boxYmin(a) + BOX_EPSILON) >= boxYmax(b) ||
    f(boxXmax(a) - BOX_EPSILON) <= boxXmin(b) ||
    f(boxYmax(a) - BOX_EPSILON) <= boxYmin(b)
  )
}
function vertBiasUpdate(v: BoxVert) {
  v.bias = f(f(v.x * v.y) * EPSILON_BIAS)
}

/** `BLI_box_pack_2d` without box sorting. Returns [tot_x, tot_y]. */
export function boxPack2d(boxes: BoxPack[]): [number, number] {
  const len = boxes.length
  if (!len) return [0, 0]
  const verts: BoxVert[] = []
  const mk = (free: number, which: "trb" | "blb" | "brb" | "tlb", box: BoxPack): BoxVert => {
    const v: BoxVert = { x: 0, y: 0, free, used: false, index: verts.length, bias: 0, trb: null, blb: null, brb: null, tlb: null, isectCache: [null, null, null, null] }
    v[which] = box
    verts.push(v)
    return v
  }
  for (const box of boxes) {
    box.v = []
    box.v[BL] = mk(CORNERFLAGS & ~TRF, "trb", box)
    box.v[TR] = mk(CORNERFLAGS & ~BLF, "blb", box)
    box.v[TL] = mk(CORNERFLAGS & ~BRF, "brb", box)
    box.v[BR] = mk(CORNERFLAGS & ~TLF, "tlb", box)
  }
  const indices: number[] = new Array(3 * len).fill(0)
  let box = boxes[0]
  box.v[BL].free = 0
  box.v[BR].free &= ~(BLF | BRF)
  box.v[TL].free &= ~(BLF | TLF)
  let totX = box.w
  let totY = box.h
  setXmin(box, 0)
  setYmin(box, 0)
  box.x = box.y = 0
  for (let i = 0; i < 4; i++) {
    box.v[i].used = true
    vertBiasUpdate(box.v[i])
  }
  for (let i = 0; i < 3; i++) indices[i] = box.v[i + 1].index
  let packLen = 3

  for (let bi = 1; bi < len; bi++) {
    box = boxes[bi]
    const bw = box.w
    const bh = box.h
    const vertexSort = (i1: number, i2: number): number => {
      const v1 = verts[i1]
      const v2 = verts[i2]
      if (v1.free === 0 && v2.free === 0) return 0
      if (v1.free === 0) return 1
      if (v2.free === 0) return -1
      let a1 = Math.max(f(v1.x + bw), f(v1.y + bh))
      let a2 = Math.max(f(v2.x + bw), f(v2.y + bh))
      a1 = f(a1 + v1.bias)
      a2 = f(a2 + v2.bias)
      if (a1 > a2) return 1
      if (a1 < a2) return -1
      return 0
    }
    qsortR(indices, 0, packLen, vertexSort)
    let i = packLen - 1
    while (i !== 0 && verts[indices[i]].free === 0) i--
    packLen = i + 1

    let isect = true
    for (i = 0; i < packLen && isect; i++) {
      const vert = verts[indices[i]]
      for (let j = 0; j < 4 && isect; j++) {
        if (!(vert.free & (1 << j))) continue
        switch (j) {
          case BL:
            setXmax(box, vert.x)
            setYmax(box, vert.y)
            break
          case TR:
            setXmin(box, vert.x)
            setYmin(box, vert.y)
            break
          case TL:
            setXmax(box, vert.x)
            setYmin(box, vert.y)
            break
          case BR:
            setXmin(box, vert.x)
            setYmax(box, vert.y)
            break
        }
        isect = false
        const cached = vert.isectCache[j]
        if (boxXmin(box) < 0 || boxYmin(box) < 0 || (cached && boxIsect(box, cached))) {
          isect = true
        } else {
          for (let t = 0; t < bi; t++) {
            if (boxIsect(box, boxes[t])) {
              vert.isectCache[j] = boxes[t]
              isect = true
              break
            }
          }
        }
        if (isect) continue

        totX = Math.max(boxXmax(box), totX)
        totY = Math.max(boxYmax(box), totY)
        vert.free &= ~(1 << j)
        switch (j) {
          case TR:
            box.v[BL] = vert
            vert.trb = box
            break
          case TL:
            box.v[BR] = vert
            vert.tlb = box
            break
          case BR:
            box.v[TL] = vert
            vert.brb = box
            break
          case BL:
            box.v[TR] = vert
            vert.blb = box
            break
        }
        if (boxXmin(box) <= 0) {
          box.v[TL].free &= ~(TLF | BLF)
          box.v[BL].free &= ~(TLF | BLF)
        } else if (boxYmin(box) <= 0) {
          box.v[BL].free &= ~(BRF | BLF)
          box.v[BR].free &= ~(BRF | BLF)
        }
        const merge = (aBox: BoxPack, aIdx: number, bBox: BoxPack, bIdx: number, mask: number) => {
          const A = aBox.v[aIdx]
          const B = bBox.v[bIdx]
          if (A.used) {
            A.free &= B.free & ~mask
            bBox.v[bIdx] = A
          } else {
            B.free &= A.free & ~mask
            aBox.v[aIdx] = B
          }
        }
        if (vert.tlb && vert.trb && (box === vert.tlb || box === vert.trb)) {
          if (Math.abs(f(vert.tlb.h - vert.trb.h)) < EPSILON_MERGE) {
            merge(vert.trb, TL, vert.tlb, TR, BLF | BRF)
          } else if (vert.tlb.h > vert.trb.h) {
            vert.trb.v[TL].free &= ~(TLF | BLF)
          } else {
            vert.tlb.v[TR].free &= ~(TRF | BRF)
          }
        } else if (vert.blb && vert.brb && (box === vert.blb || box === vert.brb)) {
          if (Math.abs(f(vert.blb.h - vert.brb.h)) < EPSILON_MERGE) {
            merge(vert.blb, BR, vert.brb, BL, TRF | TLF)
          } else if (vert.blb.h > vert.brb.h) {
            vert.brb.v[BL].free &= ~(TLF | BLF)
          } else {
            vert.blb.v[BR].free &= ~(TRF | BRF)
          }
        }
        if (vert.tlb && vert.blb && (box === vert.tlb || box === vert.blb)) {
          if (Math.abs(f(vert.tlb.w - vert.blb.w)) < EPSILON_MERGE) {
            merge(vert.blb, TL, vert.tlb, BL, TRF | BRF)
          } else if (vert.tlb.w > vert.blb.w) {
            vert.blb.v[TL].free &= ~(TLF | TRF)
          } else {
            vert.tlb.v[BL].free &= ~(BLF | BRF)
          }
        } else if (vert.trb && vert.brb && (box === vert.trb || box === vert.brb)) {
          if (Math.abs(f(vert.trb.w - vert.brb.w)) < EPSILON_MERGE) {
            merge(vert.brb, TR, vert.trb, BR, TLF | BLF)
          } else if (vert.trb.w > vert.brb.w) {
            vert.brb.v[TR].free &= ~(TLF | TRF)
          } else {
            vert.trb.v[BR].free &= ~(BLF | BRF)
          }
        }
        for (let k = 0; k < 4; k++) {
          if (!box.v[k].used) {
            box.v[k].used = true
            vertBiasUpdate(box.v[k])
            indices[packLen++] = box.v[k].index
          }
        }
        box.x = boxXmin(box)
        box.y = boxYmin(box)
      }
    }
  }
  return [totX, totY]
}

/* -------------------------------------------------------------------- */
/* PackIsland */

export class PackIsland {
  aspectY = 1
  pinned = false
  preTranslate: V2 = [0, 0]
  angle = 0
  callerIndex = -31415927
  pivot: V2 = [0, 0]
  halfDiagonal: V2 = [0, 0]
  preRotate = 0
  triangleVertices: V2[] = []

  addTriangle(uv0: readonly number[], uv1: readonly number[], uv2: readonly number[]) {
    const a: V2 = [uv0[0], uv0[1]]
    const b: V2 = [uv1[0], uv1[1]]
    const c: V2 = [uv2[0], uv2[1]]
    if (distSignedSquaredToEdge(uv0, uv1, uv2) < 0) this.triangleVertices.push(a, b, c)
    else this.triangleVertices.push(a, c, b)
  }

  addPolygon(uvs: V2[]) {
    if (uvs.length - 2 === 1) {
      this.addTriangle(uvs[0], uvs[1], uvs[2])
      return
    }
    const tris = polyfillCalc(uvs, 0)
    polyfillBeautify(uvs, tris)
    for (const t of tris) this.addTriangle(uvs[t[0]], uvs[t[1]], uvs[t[2]])
  }

  buildTransformation(scale: number, angle: number): number[][] {
    const c = Math.cos(angle)
    const s = Math.sin(angle)
    return [
      [f(c * scale), f(-s * scale * this.aspectY)],
      [f((s * scale) / this.aspectY), f(c * scale)],
    ]
  }

  buildInverseTransformation(scale: number, angle: number): number[][] {
    const c = Math.cos(angle)
    const s = Math.sin(angle)
    return [
      [f(c / scale), f((s / scale) * this.aspectY)],
      [f(-s / scale / this.aspectY), f(c / scale)],
    ]
  }

  getDiagonalSupport(scale: number, rotation: number, margin: number): V2 {
    const hd = this.halfDiagonal
    if (rotation === deg2radf(-180) || rotation === 0 || rotation === deg2radf(180)) {
      return [f(f(hd[0] * scale) + margin), f(f(hd[1] * scale) + margin)]
    }
    if (rotation === deg2radf(-90) || rotation === deg2radf(90) || rotation === deg2radf(270)) {
      return [f(f(f(hd[1] / this.aspectY) * scale) + margin), f(f(f(hd[0] * this.aspectY) * scale) + margin)]
    }
    const m = this.buildTransformation(scale, rotation)
    const d = mulM2V2(m, hd)
    const sx = Math.abs(d[0])
    const sy = Math.abs(d[1])
    return [f(f(sx + f(sy * f(0.7071))) + margin), f(f(f(sx * f(0.7071)) + sy) + margin)]
  }

  canRotateBeforePack(params: UVPackIslandParams) {
    let rm = params.rotateMethod
    if (rm === RotationMethod.AxisAlignedX || rm === RotationMethod.AxisAlignedY) rm = RotationMethod.AxisAligned
    return canRotateWithMethod(this, rm)
  }
  canRotate(params: UVPackIslandParams) {
    return canRotateWithMethod(this, params.rotateMethod)
  }
  canScale(params: UVPackIslandParams) {
    return params.scaleToFit
  }
  canTranslate() {
    return true
  }

  calculatePreRotation(params: UVPackIslandParams) {
    this.preRotate = 0
    if (params.rotateMethod === RotationMethod.Cardinal) return
    if (!this.canRotateBeforePack(params)) return
    const coords: V2[] = this.triangleVertices.map((p) => [f(p[0] * this.aspectY), p[1]])
    let angle = -convexhullAabbFitPoints2d(coords)
    const mat = angleToMat2(-angle)
    for (let i = 0; i < coords.length; i++) coords[i] = mulM2V2(mat, coords[i])
    let minX = coords[0][0]
    let minY = coords[0][1]
    let maxX = minX
    let maxY = minY
    for (const p of coords) {
      minX = Math.min(minX, p[0])
      maxX = Math.max(maxX, p[0])
      minY = Math.min(minY, p[1])
      maxY = Math.max(maxY, p[1])
    }
    const dx = f(maxX - minX)
    const dy = f(maxY - minY)
    switch (params.rotateMethod) {
      case RotationMethod.AxisAlignedX:
        if (dx < dy) angle = f(angle + deg2radf(90))
        this.preRotate = angleWrap(angle)
        break
      case RotationMethod.AxisAlignedY:
        if (dx > dy) angle = f(angle + deg2radf(90))
        this.preRotate = angleWrap(angle)
        break
      default:
        if (dy < dx) angle = f(angle + deg2radf(90))
        this.preRotate = plusMinus90Angle(angle)
        break
    }
    if (!this.preRotate) return
    const m = this.buildTransformation(1, this.preRotate)
    for (let i = 0; i < this.triangleVertices.length; i++) this.triangleVertices[i] = mulM2V2(m, this.triangleVertices[i])
  }

  finalizeGeometry(params: UVPackIslandParams) {
    this.calculatePreRotation(params)
    if (params.shapeMethod === ShapeMethod.Convex) {
      if (this.triangleVertices.length <= 3) {
        this.calculatePivot()
        return
      }
      const hull = convexhull2d(this.triangleVertices)
      if (hull.length >= 3) {
        const verts = hull.map((k) => this.triangleVertices[k])
        this.triangleVertices = []
        this.addPolygon(verts)
      }
    }
    this.calculatePivot()
  }

  calculatePivot() {
    const tv = this.triangleVertices
    let minX = tv[0][0]
    let minY = tv[0][1]
    let maxX = minX
    let maxY = minY
    for (const p of tv) {
      if (p[0] < minX) minX = p[0]
      if (p[0] > maxX) maxX = p[0]
      if (p[1] < minY) minY = p[1]
      if (p[1] > maxY) maxY = p[1]
    }
    this.pivot = [f(f(minX + maxX) * 0.5), f(f(minY + maxY) * 0.5)]
    this.halfDiagonal = [f(f(maxX - minX) * 0.5), f(f(maxY - minY) * 0.5)]
  }

  place(scale: number, phi: UVPhi) {
    this.angle = f(phi.rotation + this.preRotate)
    let inv = this.buildInverseTransformation(scale, phi.rotation)
    const t = mulM2V2(inv, phi.translation)
    this.preTranslate = [f(t[0] - this.pivot[0]), f(t[1] - this.pivot[1])]
    if (this.preRotate) {
      inv = this.buildInverseTransformation(1, this.preRotate)
      this.preTranslate = mulM2V2(inv, this.preTranslate)
    }
  }
}

function canRotateWithMethod(_island: PackIsland, rm: RotationMethod): boolean {
  return !(rm === RotationMethod.None || rm === RotationMethod.AxisAlignedX || rm === RotationMethod.AxisAlignedY)
}

function angleMatch(a: number, target: number) {
  return Math.abs(f(a - target)) < deg2radf(0.1) ? target : a
}
function angleWrap(a: number) {
  return f(a - Math.floor(f((a + Math.PI / 2) / Math.PI)) * Math.PI)
}
function plusMinus90Angle(a: number) {
  a = angleWrap(a)
  a = angleMatch(a, deg2radf(-90))
  a = angleMatch(a, deg2radf(0))
  a = angleMatch(a, deg2radf(90))
  return a
}

/* -------------------------------------------------------------------- */
/* Packers */

interface AabbIsland {
  uvDiagonal: V2
  index: number
  aspectY: number
}

function packAlpacaTurbo(exclude: number, ex: Rctf, islands: AabbIsland[], aspect: number, phis: UVPhi[]): Rctf {
  let nextU1 = ex.xmax
  let nextV1 = ex.ymax
  let zigzag = nextU1 < f(nextV1 * aspect)
  let u0 = zigzag ? nextU1 : 0
  let v0 = zigzag ? 0 : nextV1
  for (let index = exclude; index < islands.length; index++) {
    const island = islands[index]
    const du = island.uvDiagonal[0]
    const dv = island.uvDiagonal[1]
    const restart = zigzag ? nextV1 < f(v0 + dv) : nextU1 < f(u0 + du)
    if (restart) {
      zigzag = nextU1 < f(nextV1 * aspect)
      u0 = zigzag ? nextU1 : 0
      v0 = zigzag ? 0 : nextV1
    }
    const phi = phis[island.index]
    phi.rotation = 0
    phi.translation = [f(u0 + f(du * 0.5)), f(v0 + f(dv * 0.5))]
    if (zigzag) {
      v0 = f(v0 + dv)
      nextU1 = Math.max(nextU1, f(u0 + du))
      nextV1 = Math.max(nextV1, v0)
    } else {
      u0 = f(u0 + du)
      nextV1 = Math.max(nextV1, f(v0 + dv))
      nextU1 = Math.max(nextU1, u0)
    }
  }
  return rect(0, nextU1, 0, nextV1)
}

interface Hole {
  pos: V2
  diag: V2
  rotate: boolean
}

function updateHoleRotate(h: Hole, u0: number, v0: number, u1: number, v1: number) {
  const holeArea = f(h.diag[0] * h.diag[1])
  const quadArea = f(f(u1 - u0) * f(v1 - v0))
  if (quadArea <= holeArea) return
  h.pos = [u0, v0]
  h.diag = [f(u1 - u0), f(v1 - v0)]
  if (h.diag[1] < h.diag[0]) {
    h.diag = [h.diag[1], h.diag[0]]
    h.rotate = true
  } else {
    h.rotate = false
  }
}

function packAlpacaRotate(exclude: number, ex: Rctf, islands: AabbIsland[], aspect: number, phis: UVPhi[]): Rctf {
  let nextU1 = ex.xmax
  let nextV1 = ex.ymax
  let zigzag = f(nextU1 / aspect) < nextV1
  const hole: Hole = { pos: [0, 0], diag: [0, 0], rotate: false }
  let u0 = zigzag ? nextU1 : 0
  let v0 = zigzag ? 0 : nextV1
  const r90 = deg2radf(90)
  for (let index = exclude; index < islands.length; index++) {
    const island = islands[index]
    const phi = phis[island.index]
    const ia = island.aspectY
    const uvdiagX = f(island.uvDiagonal[0] * ia)
    const minDsm = Math.min(uvdiagX, island.uvDiagonal[1])
    const maxDsm = Math.max(uvdiagX, island.uvDiagonal[1])

    if (minDsm < hole.diag[0] && maxDsm < hole.diag[1]) {
      if (hole.rotate === (minDsm === island.uvDiagonal[0])) {
        phi.rotation = r90
        phi.translation = [f(hole.pos[0] + f(f(island.uvDiagonal[1] * 0.5) / ia)), f(hole.pos[1] + f(f(island.uvDiagonal[0] * 0.5) * ia))]
      } else {
        phi.rotation = 0
        phi.translation = [f(hole.pos[0] + f(island.uvDiagonal[0] * 0.5)), f(hole.pos[1] + f(island.uvDiagonal[1] * 0.5))]
      }
      const p0 = hole.pos[0]
      const p1 = hole.pos[1]
      const p2 = f(hole.pos[0] + f((hole.rotate ? maxDsm : minDsm) / ia))
      const p3 = f(hole.pos[1] + (hole.rotate ? minDsm : maxDsm))
      const p4 = f(hole.pos[0] + (hole.rotate ? hole.diag[1] : hole.diag[0]))
      const p5 = f(hole.pos[1] + (hole.rotate ? hole.diag[0] : hole.diag[1]))
      hole.diag = [0, hole.diag[1]]
      updateHoleRotate(hole, p0, p3, p4, p5)
      updateHoleRotate(hole, p2, p1, p4, p5)
      continue
    }

    const restart = zigzag ? nextV1 < f(v0 + minDsm) : nextU1 < f(u0 + f(minDsm / ia))
    if (restart) {
      updateHoleRotate(hole, u0, v0, nextU1, nextV1)
      zigzag = f(nextU1 / aspect) < nextV1
      u0 = zigzag ? nextU1 : 0
      v0 = zigzag ? 0 : nextV1
    }
    if (zigzag === (minDsm === uvdiagX)) {
      phi.rotation = r90
      phi.translation = [f(u0 + f(f(island.uvDiagonal[1] * 0.5) / ia)), f(v0 + f(f(island.uvDiagonal[0] * 0.5) * ia))]
    } else {
      phi.rotation = 0
      phi.translation = [f(u0 + f(island.uvDiagonal[0] * 0.5)), f(v0 + f(island.uvDiagonal[1] * 0.5))]
    }
    if (zigzag) {
      v0 = f(v0 + minDsm)
      nextU1 = Math.max(nextU1, f(u0 + f(maxDsm / ia)))
      nextV1 = Math.max(nextV1, v0)
    } else {
      u0 = f(u0 + f(minDsm / ia))
      nextV1 = Math.max(nextV1, f(v0 + maxDsm))
      nextU1 = Math.max(nextU1, u0)
    }
  }
  return rect(0, nextU1, 0, nextV1)
}

function packFast(exclude: number, ex: Rctf, aabbs: AabbIsland[], rotate: boolean, aspect: number, phis: UVPhi[]): Rctf {
  return rotate ? packAlpacaRotate(exclude, ex, aabbs, aspect, phis) : packAlpacaTurbo(exclude, ex, aabbs, aspect, phis)
}

function packGobel(aabbs: AabbIsland[], scale: number, m: number, phis: UVPhi[]) {
  const s05 = f(Math.sqrt(0.5))
  for (let i = 0; i < aabbs.length; i++) {
    const phi = phis[aabbs[i].index]
    phi.rotation = 0
    if (i === 0) {
      phi.translation = [f(0.5 * scale), f(0.5 * scale)]
      continue
    }
    const xx = (i - 1) % m
    const yy = Math.trunc((i - 1) / m)
    let tx = f(f(xx + 0.5) * scale)
    let ty = f(f(yy + 0.5) * scale)
    if (xx >= yy) tx = f(tx + f(f(1 + s05) * scale))
    else ty = f(ty + f(s05 * scale))
    if (i === m * (m + 1) + 1) {
      tx = f(tx + f(f(m + s05) * scale))
      ty = f(ty - scale)
    } else if (i > m * (m + 1) + 1) {
      phi.rotation = deg2radf(45)
      tx = f(f(f(f(f(i - m * (m + 1)) - 1.5) * f(Math.cos(phi.rotation))) + 1) * scale)
      ty = tx
    }
    phi.translation = [tx, ty]
  }
}

const OPTIMAL_TABLES: Array<{ count: number; maxExtent: number; table: number[] }> = [
  {
    count: 11,
    maxExtent: 3.8770999999999999907629,
    table: [
      2.6238700165660708840676, 2.4365065643739085565755, 0.70130710554829878145, 1.9596047386700836678841,
      1.6885655318806973568257, 0.70130710554829878145, 1.9364970731945949644626, 3.1724566890997589752033,
      0.70130710554829878145, 1.2722458068219282267819, 2.4245322476118422727609, 0.70130710554829878145,
      3.1724918301381124230431, 1.536261617698265524723, 0.70130710554829878145, 3.3770999999999999907629,
      3.3770999999999999907629, 0, 0.5, 1.5, 0, 2.5325444557069398676674, 0.5, 0, 0.5, 3.3770999999999999907629, 0,
      1.5, 0.5, 0, 0.5, 0.5, 0,
    ],
  },
  {
    count: 18,
    maxExtent: 4.8228756555322949139963,
    table: [
      2.4700161985907582717914, 2.4335783708246112588824, 0.42403103949074028022892, 1.3528594569415370862941,
      2.3892972847076845432923, 0.42403103949074028022892, 2.0585783708246108147932, 1.5221405430584633577951,
      0.42403103949074028022892, 1.7642972847076845432923, 3.3007351124738324443797, 0.42403103949074028022892,
      3.3228756555322949139963, 1.5, 0, 3.3228756555322949139963, 3.3228756555322949139963, 0, 0.5, 1.5, 0,
      2.3228756555322949139963, 4.3228756555322949139963, 0, 0.5, 3.3228756555322949139963, 0, 1.5, 0.5, 0,
      3.3228756555322949139963, 0.5, 0, 3.3228756555322949139963, 4.3228756555322949139963, 0, 4.3228756555322949139963,
      1.5, 0, 4.3228756555322949139963, 3.3228756555322949139963, 0, 0.5, 0.5, 0, 0.5, 4.3228756555322949139963, 0,
      4.3228756555322949139963, 0.5, 0, 4.3228756555322949139963, 4.3228756555322949139963, 0,
    ],
  },
  {
    count: 19,
    maxExtent: 4.8856180831641271566923,
    table: [
      2.1785113019775792508881, 1.9428090415820631342569, 0.78539816339744827899949, 1.4714045207910317891731,
      2.6499158227686105959719, 0.78539816339744827899949, 2.9428090415820640224354, 2.7071067811865479058042,
      0.78539816339744827899949, 2.2357022603955165607204, 3.4142135623730953675192, 0.78539816339744827899949,
      1.4428090415820635783462, 1.2642977396044836613243, 0.78539816339744827899949, 3.3856180831641271566923, 1.5, 0,
      0.73570226039551600560884, 1.9714045207910311230393, 0.78539816339744827899949, 3.6213203435596432733234,
      3.4428090415820635783462, 0.78539816339744827899949, 2.9142135623730958116084, 4.1499158227686105959719,
      0.78539816339744827899949, 2.3856180831641271566923, 0.5, 0, 0.5, 3.3856180831641271566923, 0, 1.5,
      4.3856180831641271566923, 0, 4.3856180831641271566923, 2.5, 0, 3.3856180831641271566923, 0.5, 0,
      4.3856180831641271566923, 1.5, 0, 0.5, 0.5, 0, 0.5, 4.3856180831641271566923, 0, 4.3856180831641271566923, 0.5, 0,
      4.3856180831641271566923, 4.3856180831641271566923, 0,
    ],
  },
  {
    count: 26,
    maxExtent: 5.6213203435596419410558,
    table: [
      2.3106601717798209705279, 2.8106601717798214146171, 0.78539816339744827899949, 1.6035533905932735088129,
      2.1035533905932739529021, 0.78539816339744827899949, 3.0177669529663684322429, 2.1035533905932739529021,
      0.78539816339744827899949, 2.3106601717798209705279, 1.3964466094067264911871, 0.78539816339744827899949,
      1.6035533905932735088129, 3.5177669529663688763321, 0.78539816339744827899949, 0.89644660940672593607559,
      2.8106601717798214146171, 0.78539816339744827899949, 3.0177669529663684322429, 3.5177669529663688763321,
      0.78539816339744827899949, 3.7248737341529158939579, 2.8106601717798214146171, 0.78539816339744827899949,
      2.3106601717798209705279, 4.2248737341529167821363, 0.78539816339744827899949, 0.5, 1.5, 0, 1.5, 0.5, 0,
      3.1213203435596419410558, 0.5, 0, 4.1213203435596419410558, 1.5, 0, 0.5, 4.1213203435596419410558, 0, 0.5, 0.5, 0,
      4.1213203435596419410558, 4.1213203435596419410558, 0, 4.1213203435596419410558, 0.5, 0, 1.5,
      5.1213203435596419410558, 0, 3.1213203435596419410558, 5.1213203435596419410558, 0, 5.1213203435596419410558, 2.5,
      0, 5.1213203435596419410558, 1.5, 0, 0.5, 5.1213203435596419410558, 0, 4.1213203435596419410558,
      5.1213203435596419410558, 0, 5.1213203435596419410558, 4.1213203435596419410558, 0, 5.1213203435596419410558, 0.5,
      0, 5.1213203435596419410558, 5.1213203435596419410558, 0,
    ],
  },
]

function packOptimal(aabbs: AabbIsland[], params: UVPackIslandParams, phis: UVPhi[], extentRef: { r: Rctf }) {
  if (params.shapeMethod === ShapeMethod.Aabb) return
  if (params.targetAspectY !== 1) return
  if (params.rotateMethod !== RotationMethod.Any) return
  let largeUv = 0
  for (const a of aabbs) {
    largeUv = Math.max(largeUv, a.uvDiagonal[0])
    largeUv = Math.max(largeUv, a.uvDiagonal[1])
  }
  let count = aabbs.length
  for (const t of OPTIMAL_TABLES) {
    if (t.count < count) continue
    const ext = f(largeUv * f(t.maxExtent))
    const extent = rect(0, ext, 0, ext)
    if (isLarger(extent, extentRef.r, params)) continue
    extentRef.r = extent
    for (let i = 0; i < count; i++) {
      const phi = phis[aabbs[i].index]
      phi.translation = [f(f(t.table[i * 3]) * largeUv), f(f(t.table[i * 3 + 1]) * largeUv)]
      phi.rotation = f(t.table[i * 3 + 2])
    }
  }
  if (count === 37) count = 38
  if (count === 50) count = 52
  if (count === 51) count = 52
  if (count === 65) count = 67
  if (count === 66) count = 67
  for (let a = 1; a < 20; a++) {
    const n = a * a + a + 3 + Math.floor(f(f(a - 1) * f(Math.SQRT2)))
    if (count === n) {
      const maxUv = f(largeUv * f(f(a + 1) + f(Math.sqrt(0.5))))
      const extent = rect(0, maxUv, 0, maxUv)
      if (isLarger(extentRef.r, extent, params)) {
        extentRef.r = extent
        packGobel(aabbs, largeUv, a, phis)
      }
      return
    }
  }
}

function packBoxPack2d(aabbs: AabbIsland[], params: UVPackIslandParams, phis: UVPhi[], extentRef: { r: Rctf }) {
  const boxes: BoxPack[] = aabbs.map((a) => ({ x: 0, y: 0, w: f(a.uvDiagonal[0] / params.targetAspectY), h: a.uvDiagonal[1], v: [] }))
  const [rawU, maxV] = boxPack2d(boxes)
  const maxU = f(rawU * params.targetAspectY)
  const extent = rect(0, maxU, 0, maxV)
  if (isLarger(extentRef.r, extent, params)) {
    extentRef.r = extent
    for (let i = 0; i < aabbs.length; i++) {
      const box = boxes[i]
      const phi = phis[aabbs[i].index]
      phi.rotation = 0
      phi.translation = [f(f(box.x + f(box.w * 0.5)) * params.targetAspectY), f(box.y + f(box.h * 0.5))]
    }
  }
}

/* -------------------------------------------------------------------- */
/* xatlas packer */

function signedDistanceFatTriangle(probe: V2, uv0: V2, uv1: V2, uv2: V2): number {
  const d01 = distSignedSquaredToEdge(probe, uv0, uv1)
  const d12 = distSignedSquaredToEdge(probe, uv1, uv2)
  const d20 = distSignedSquaredToEdge(probe, uv2, uv0)
  let r = Math.max(d01, d12, d20)
  if (r < 0) return -f(Math.sqrt(-r))
  const lsq = (a: V2) => {
    const dx = f(probe[0] - a[0])
    const dy = f(probe[1] - a[1])
    return f(f(dx * dx) + f(dy * dy))
  }
  r = Math.min(r, lsq(uv0))
  r = Math.min(r, lsq(uv1))
  r = Math.min(r, lsq(uv2))
  return f(Math.sqrt(r))
}

class Occupancy {
  bitmapRadix = 800
  bitmapScaleReciprocal = 1
  bitmap: Float32Array
  witness: V2 = [-1, -1]
  witnessDistance = 0
  triangleHint = 0
  readonly terminal = 1048576

  constructor(initialScale: number) {
    this.bitmap = new Float32Array(this.bitmapRadix * this.bitmapRadix)
    this.increaseScale()
    this.bitmapScaleReciprocal = f(this.bitmapRadix / initialScale)
  }

  increaseScale() {
    this.bitmapScaleReciprocal = f(this.bitmapScaleReciprocal * 0.5)
    this.clear()
  }

  clear() {
    this.bitmap.fill(this.terminal)
    this.witness = [-1, -1]
    this.witnessDistance = 0
    this.triangleHint = 0
  }

  traceTriangle(uv0: V2, uv1: V2, uv2: V2, margin: number, write: boolean): number {
    const x0 = Math.min(uv0[0], uv1[0], uv2[0])
    const y0 = Math.min(uv0[1], uv1[1], uv2[1])
    const x1 = Math.max(uv0[0], uv1[0], uv2[0])
    const y1 = Math.max(uv0[1], uv1[1], uv2[1])
    const spread = write ? f(margin * 2) : 0
    const rcp = this.bitmapScaleReciprocal
    const radix = this.bitmapRadix
    const ix0 = Math.max(Math.trunc(Math.floor(f(f(x0 - spread) * rcp))), 0)
    const iy0 = Math.max(Math.trunc(Math.floor(f(f(y0 - spread) * rcp))), 0)
    const ix1 = Math.min(Math.trunc(Math.floor(f(f(f(x1 + spread) * rcp) + 2))), radix)
    const iy1 = Math.min(Math.trunc(Math.floor(f(f(f(y1 + spread) * rcp) + 2))), radix)
    const s0: V2 = [f(uv0[0] * rcp), f(uv0[1] * rcp)]
    const s1: V2 = [f(uv1[0] * rcp), f(uv1[1] * rcp)]
    const s2: V2 = [f(uv2[0] * rcp), f(uv2[1] * rcp)]
    let epsilon = f(0.7071)
    epsilon = Math.max(epsilon, f(f(2 * margin) * rcp))
    if (!write) {
      const w = this.witness
      if (ix0 <= w[0] && w[0] < ix1 && iy0 <= w[1] && w[1] < iy1) {
        const distance = signedDistanceFatTriangle(w, s0, s1, s2)
        const extent = f(f(epsilon - distance) - this.witnessDistance)
        if (extent > f(-0.1)) return Math.max(0, extent)
      }
    }
    const bitmap = this.bitmap
    for (let y = iy1 - 1; y >= iy0; y--) {
      for (let x = ix1 - 1; x >= ix0; x--) {
        const k = y * radix + x
        const hot = bitmap[k]
        if (!write && hot > epsilon) continue
        const probe: V2 = [x, y]
        const distance = signedDistanceFatTriangle(probe, s0, s1, s2)
        if (write) {
          bitmap[k] = Math.min(distance, hot)
          continue
        }
        const extent = f(f(epsilon - distance) - hot)
        if (extent > 0) {
          this.witness = probe
          this.witnessDistance = hot
          return extent
        }
      }
    }
    return -1
  }

  traceIsland(island: PackIsland, phi: UVPhi, scale: number, margin: number, write: boolean): number {
    const ds = island.getDiagonalSupport(scale, phi.rotation, margin)
    if (!write) {
      if (phi.translation[0] < ds[0] || phi.translation[1] < ds[1]) return this.terminal
    }
    const m = island.buildTransformation(scale, phi.rotation)
    const pt = mulM2V2(m, island.pivot)
    const dx = f(phi.translation[0] - pt[0])
    const dy = f(phi.translation[1] - pt[1])
    const tv = island.triangleVertices
    const count = tv.length
    for (let i = 0; i < count; i += 3) {
      const j = (i + this.triangleHint) % count
      const a = mulM2V2(m, tv[j])
      const b = mulM2V2(m, tv[j + 1])
      const c = mulM2V2(m, tv[j + 2])
      const extent = this.traceTriangle(
        [f(a[0] + dx), f(a[1] + dy)],
        [f(b[0] + dx), f(b[1] + dy)],
        [f(c[0] + dx), f(c[1] + dy)],
        margin,
        write,
      )
      if (!write && extent >= 0) {
        this.triangleHint = j
        return extent
      }
    }
    return -1
  }
}

function findBestFit(island: PackIsland, scanLine: number, occ: Occupancy, scale: number, angle90: number, margin: number, aspect: number): UVPhi {
  const bitmapScale = f(1 / occ.bitmapScaleReciprocal)
  const sq = f(Math.sqrt(aspect))
  const scanX = Math.trunc(f(scanLine * sq))
  const scanY = Math.trunc(f(scanLine / sq))
  const phi = newPhi()
  phi.rotation = deg2radf(angle90 * 90)
  const support = island.getDiagonalSupport(scale, phi.rotation, 0)
  let t = Math.trunc(Math.ceil(f(f(f(2 * support[0]) + margin) * occ.bitmapScaleReciprocal)))
  while (t < scanX) {
    phi.translation = [f(f(t * bitmapScale) - support[0]), f(f(scanY * bitmapScale) - support[1])]
    const extent = occ.traceIsland(island, phi, scale, margin, false)
    if (extent < 0) return phi
    t = t + Math.max(1, Math.trunc(extent))
  }
  t = Math.trunc(Math.ceil(f(f(f(2 * support[1]) + margin) * occ.bitmapScaleReciprocal)))
  while (t <= scanY) {
    phi.translation = [f(f(scanX * bitmapScale) - support[0]), f(f(t * bitmapScale) - support[1])]
    const extent = occ.traceIsland(island, phi, scale, margin, false)
    if (extent < 0) return phi
    t = t + Math.max(1, Math.trunc(extent))
  }
  return newPhi()
}

function guessInitialScale(islands: PackIsland[], scale: number, margin: number): number {
  let sum = f(1e-40)
  for (const island of islands) {
    sum = f(sum + f(f(f(f(island.halfDiagonal[0] * 2) * scale)) + f(2 * margin)))
    sum = f(sum + f(f(f(f(island.halfDiagonal[1] * 2) * scale)) + f(2 * margin)))
  }
  return f(f(Math.sqrt(sum)) / 6)
}

class SquareFinder {
  bestQuad = 0
  bestAngle = 0
  bestBounds: Rctf = rect(0, 0, 0, 0)
  points: V2[] = []
  indices: number[] = []
  readonly margin: number
  readonly params: UVPackIslandParams
  constructor(margin: number, params: UVPackIslandParams) {
    this.margin = margin
    this.params = params
  }

  update(angle: number): number {
    const dx = f(Math.cos(angle))
    const dy = f(Math.sin(angle))
    const b = rect(FLT_MAX, -FLT_MAX, FLT_MAX, -FLT_MAX)
    for (const k of this.indices) {
      const p = this.points[k]
      const u = f(f(p[0] * dx) + f(p[1] * dy))
      const v = f(f(-p[0] * dy) + f(p[1] * dx))
      if (u < b.xmin) b.xmin = u
      if (u > b.xmax) b.xmax = u
      if (v < b.ymin) b.ymin = v
      if (v > b.ymax) b.ymax = v
    }
    b.xmin = f(b.xmin - this.margin)
    b.ymin = f(b.ymin - this.margin)
    b.xmax = f(b.xmax + this.margin)
    b.ymax = f(b.ymax + this.margin)
    const quad = aspectScaledExtent(b, this.params)
    if (this.bestQuad > quad) {
      this.bestQuad = quad
      this.bestAngle = f(angle)
      this.bestBounds = b
    }
    return quad
  }

  updateRecursive(a0: number, q0: number, a1: number, q1: number) {
    const mid = f(f(a0 + a1) * 0.5)
    const qmid = this.update(mid)
    const sep = f(a1 - a0)
    if (sep < deg2radf(0.002)) return
    const search = deg2radf(10) < sep
    if (search || q0 <= q1) this.updateRecursive(a0, q0, mid, qmid)
    if (search || q1 <= q0) this.updateRecursive(mid, qmid, a1, q1)
  }
}

function rotateInsideSquare(
  indices: AabbIsland[],
  islands: PackIsland[],
  params: UVPackIslandParams,
  scale: number,
  margin: number,
  phis: UVPhi[],
  extentRef: { r: Rctf },
): boolean {
  if (indices.length === 0) return false
  if (params.rotateMethod !== RotationMethod.Any) return false
  if (params.shapeMethod === ShapeMethod.Aabb && indices.length > 1) return false
  const finder = new SquareFinder(margin, params)
  finder.bestQuad = f(aspectScaledExtent(extentRef.r, params) * f(0.999))
  for (const ai of indices) {
    const island = islands[ai.index]
    if (island.aspectY !== 1) return false
    const islandScale = island.canScale(params) ? scale : 1
    const m = island.buildTransformation(islandScale, phis[ai.index].rotation)
    const pt = mulM2V2(m, island.pivot)
    const dx = f(phis[ai.index].translation[0] - pt[0])
    const dy = f(phis[ai.index].translation[1] - pt[1])
    for (const tv of island.triangleVertices) {
      const p = mulM2V2(m, tv)
      finder.points.push([f(p[0] + dx), f(p[1] + dy)])
    }
  }
  finder.indices = convexhull2d(finder.points)
  const q180 = finder.update(deg2radf(-180))
  finder.updateRecursive(deg2radf(-180), q180, deg2radf(180), q180)
  if (finder.bestAngle === 0) return false
  for (const ai of indices) {
    const island = islands[ai.index]
    const m = island.buildTransformation(1, finder.bestAngle)
    const phi = phis[ai.index]
    phi.rotation = f(phi.rotation + finder.bestAngle)
    const t = mulM2V2(m, phi.translation)
    phi.translation = [f(t[0] - finder.bestBounds.xmin), f(t[1] - finder.bestBounds.ymin)]
  }
  extentRef.r = rect(0, sizeX(finder.bestBounds), 0, sizeY(finder.bestBounds))
  return true
}

function packXatlas(
  indices: AabbIsland[],
  islands: PackIsland[],
  scale: number,
  margin: number,
  params: UVPackIslandParams,
  rPhis: UVPhi[],
  rExtent: { r: Rctf },
): number {
  if (params.shapeMethod === ShapeMethod.Aabb) return 0
  const phis: UVPhi[] = rPhis.map(() => newPhi())
  const occ = new Occupancy(guessInitialScale(islands, scale, margin))
  const extentRef = { r: rect(0, 0, 0, 0) }
  const squareMilestone = Math.trunc(Math.sqrt(indices.length) / 4 + 2)
  let scanLine = 0
  let traced = 0
  let i = 0
  let placedCanRotate = true
  const scanLimit = occ.bitmapRadix * f(Math.sqrt(Math.min(params.targetAspectY, f(1 / params.targetAspectY))))
  while (i < indices.length) {
    while (traced < i) {
      const idx = indices[traced].index
      const isl = islands[idx]
      occ.traceIsland(isl, phis[idx], isl.canScale(params) ? scale : 1, margin, true)
      traced++
    }
    const island = islands[indices[i].index]
    const islandScale = island.canScale(params) ? scale : 1
    let max90 = 1
    if (island.canRotate(params)) {
      if (i && i < 50) max90 = 4
    } else {
      placedCanRotate = false
    }
    let phi = newPhi()
    for (let k = 0; k < max90; k++) {
      phi = findBestFit(island, scanLine, occ, islandScale, k, margin, params.targetAspectY)
      if (phiValid(phi)) break
    }
    if (!phiValid(phi)) {
      if (i < 10) scanLine++
      else scanLine += 2
      if (scanLine < scanLimit) continue
      scanLine = 0
      occ.increaseScale()
      traced = 0
      continue
    }
    phis[indices[i].index] = phi
    i++
    if (i === squareMilestone && placedCanRotate) {
      if (rotateInsideSquare(indices.slice(0, i), islands, params, scale, margin, phis, extentRef)) {
        scanLine = 0
        traced = 0
        occ.clear()
        continue
      }
    }
    const ds = island.getDiagonalSupport(islandScale, phi.rotation, margin)
    const trX = f(ds[0] + phi.translation[0])
    const trY = f(ds[1] + phi.translation[1])
    extentRef.r.xmax = Math.max(trX, extentRef.r.xmax)
    extentRef.r.ymax = Math.max(trY, extentRef.r.ymax)
    if (!isLarger(rExtent.r, extentRef.r, params)) {
      if (i >= squareMilestone) return 0
    }
    if (i < 128 || (i & 31) === 16) scanLine = 0
    else scanLine = Math.max(0, scanLine - 25)
  }
  if (!isLarger(rExtent.r, extentRef.r, params)) return 0
  rExtent.r = extentRef.r
  for (let j = 0; j < i; j++) {
    const idx = indices[j].index
    rPhis[idx] = clonePhi(phis[idx])
  }
  return i
}

function packScaleMargin(islands: PackIsland[], scale: number, margin: number, params: UVPackIslandParams, phis: UVPhi[]): number {
  const allCanRotate = islands.every((island) => island.canRotate(params))
  let aabbs: AabbIsland[] = islands.map((island, i) => {
    const s = island.canScale(params) ? scale : 1
    return {
      index: i,
      uvDiagonal: [f(f(f(island.halfDiagonal[0] * 2) * s) + f(2 * margin)), f(f(f(island.halfDiagonal[1] * 2) * s) + f(2 * margin))] as V2,
      aspectY: island.aspectY,
    }
  })
  if (allCanRotate) {
    const less = (a: AabbIsland, b: AabbIsland) => {
      let au = f(a.uvDiagonal[0] * a.aspectY)
      let av = a.uvDiagonal[1]
      let bu = f(b.uvDiagonal[0] * b.aspectY)
      let bv = b.uvDiagonal[1]
      if (au > av) [au, av] = [av, au]
      if (bu > bv) [bu, bv] = [bv, bu]
      const du = f(au - bu)
      let dv = f(av - bv)
      dv = f(dv + f(du * f(0.05)))
      if (dv === 0) return du > 0
      return dv > 0
    }
    aabbs = stableSort(aabbs, less)
  } else {
    aabbs = stableSort(aabbs, (a, b) => f(b.uvDiagonal[0] * b.uvDiagonal[1]) < f(a.uvDiagonal[0] * a.uvDiagonal[1]))
  }
  const lockedBounds = rect(0, 0, 0, 0)
  const lockedCount = 0
  const alpacaCutoff = Math.max(1024, lockedCount)
  let slow = aabbs.slice(0, Math.min(alpacaCutoff, islands.length))
  const extentRef = { r: packFast(lockedCount, lockedBounds, slow, allCanRotate, params.targetAspectY, phis) }
  const fastExtent = { ...extentRef.r }
  packOptimal(slow, params, phis, extentRef)
  packBoxPack2d(slow, params, phis, extentRef)
  const maxXatlas = packXatlas(slow, islands, scale, margin, params, phis, extentRef)
  if (maxXatlas) slow = aabbs.slice(0, maxXatlas)
  if (allCanRotate && aabbs.length > slow.length) {
    rotateInsideSquare(slow, islands, params, scale, margin, phis, extentRef)
  }
  let extent = extentRef.r
  const e = extent
  if (
    Math.abs(f(e.xmin - fastExtent.xmin)) <= 0 &&
    Math.abs(f(e.xmax - fastExtent.xmax)) <= 0 &&
    Math.abs(f(e.ymin - fastExtent.ymin)) <= 0 &&
    Math.abs(f(e.ymax - fastExtent.ymax)) <= 0
  ) {
    slow = slow.slice(0, lockedCount)
    extent = lockedBounds
  }
  const finalExtent = packFast(slow.length, extent, aabbs, allCanRotate, params.targetAspectY, phis)
  return aspectScaledExtent(finalExtent, params)
}

function stableSort<T>(items: T[], less: (a: T, b: T) => boolean): T[] {
  /* std::stable_sort (merge sort) with a strict "less" predicate. */
  const arr = items.slice()
  const tmp = new Array<T>(arr.length)
  const sortRange = (lo: number, hi: number) => {
    if (hi - lo < 2) return
    const mid = (lo + hi) >> 1
    sortRange(lo, mid)
    sortRange(mid, hi)
    let i = lo
    let j = mid
    let k = lo
    while (i < mid && j < hi) {
      if (less(arr[j], arr[i])) tmp[k++] = arr[j++]
      else tmp[k++] = arr[i++]
    }
    while (i < mid) tmp[k++] = arr[i++]
    while (j < hi) tmp[k++] = arr[j++]
    for (let q = lo; q < hi; q++) arr[q] = tmp[q]
  }
  sortRange(0, arr.length)
  return arr
}

function calcMarginFromAabbLengthSum(islands: PackIsland[], params: UVPackIslandParams): number {
  let sum = 0
  for (const island of islands) {
    const w = f(island.halfDiagonal[0] * 2)
    const h = f(island.halfDiagonal[1] * 2)
    sum += f(Math.sqrt(f(w * h)))
  }
  return f(params.margin * sum * 0.1)
}

/** `pack_islands`: returns the scale applied to every island (`place_` is applied as a side effect). */
export function packIslands(islands: PackIsland[], params: UVPackIslandParams): number {
  if (islands.length === 0) return 1
  for (const island of islands) island.finalizeGeometry(params)
  let margin = params.margin
  if (params.marginMethod === MarginMethod.Scaled) margin = calcMarginFromAabbLengthSum(islands, params)
  const phis: UVPhi[] = islands.map(() => newPhi())
  const scale = 1
  const maxUv = packScaleMargin(islands, scale, margin, params, phis)
  const result = maxUv > 1e-14 ? f(params.targetExtent / maxUv) : 1
  for (let i = 0; i < islands.length; i++) islands[i].place(scale, phis[i])
  return result
}
