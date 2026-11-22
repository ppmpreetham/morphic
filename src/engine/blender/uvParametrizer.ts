/**
 * Port of Blender's UV parametrizer (geometry/intern/uv_parametrizer.cc) as used by the
 * geometry nodes UV Unwrap and Pack UV Islands nodes: construction with Blender's PHash list
 * ordering, chart splitting, hole filling, ABF++ (angle based), LSCM (conformal) with automatic
 * pinning, minimum area rotation, area averaging, packing (uv_pack.cc) and flushing.
 *
 * Pins / live unwrap / stretch / SLIM paths are not used by the nodes and are omitted.
 * `float` math is emulated with Math.fround; the sparse solves run in double like Eigen.
 */
import { LinearSolver } from "./linearSolver"
import { axisDominantV3ToM3Negate, polyfillBeautify, polyfillCalc, projectToM3 } from "./polyfillExact"
import { mulV2M2AddV2V2, PackIsland, packIslands, UVPackIslandParams } from "./uvPack"

const f = Math.fround
const F_PI = f(Math.PI)

/* Flags */
const PVERT_PIN = 1
const PVERT_INTERIOR = 4
const PVERT_SPLIT = 16
const PEDGE_SEAM = 1
const PEDGE_VERTEX_SPLIT = 2
const PEDGE_PIN = 4
const PEDGE_DONE = 16
const PEDGE_FILLED = 32
const PFACE_CONNECTED = 1
const PFACE_FILLED = 2

interface PVert {
  nextlink: PVert | null
  key: number
  id: number
  edge: PEdge
  co: [number, number, number]
  uv: [number, number]
  flag: number
}

interface PEdge {
  nextlink: PEdge | null
  key: number
  id: number
  heap: HeapNode<PEdge> | null
  vert: PVert
  pair: PEdge | null
  next: PEdge
  face: PFace
  origUv: number
  flag: number
}

interface PFace {
  nextlink: PFace | null
  key: number
  chart: number
  id: number
  edge: PEdge
  flag: number
}

interface PChart {
  verts: PVert | null
  edges: PEdge | null
  faces: PFace | null
  nverts: number
  nedges: number
  nfaces: number
  nboundaries: number
  areaUv: number
  area3d: number
  origin: [number, number]
  context: LinearSolver | null
  abfAlpha: Float32Array | null
  pin1: PVert | null
  pin2: PVert | null
  hasPins: boolean
}

const newChart = (): PChart => ({
  verts: null,
  edges: null,
  faces: null,
  nverts: 0,
  nedges: 0,
  nfaces: 0,
  nboundaries: 0,
  areaUv: 0,
  area3d: 0,
  origin: [0, 0],
  context: null,
  abfAlpha: null,
  pin1: null,
  pin2: null,
  hasPins: false,
})

/* -------------------------------------------------------------------- */
/* BLI_heap (same sift / tie behaviour) */

interface HeapNode<T> {
  value: number
  index: number
  ptr: T
}

class MinHeap<T> {
  tree: HeapNode<T>[] = []
  private swap(i: number, j: number) {
    const t = this.tree
    const a = t[i]
    const b = t[j]
    a.index = j
    t[j] = a
    b.index = i
    t[i] = b
  }
  private down(i: number) {
    const t = this.tree
    const size = t.length
    for (;;) {
      const l = 2 * i + 1
      const r = 2 * i + 2
      let s = i
      if (l < size && t[l].value < t[s].value) s = l
      if (r < size && t[r].value < t[s].value) s = r
      if (s === i) break
      this.swap(i, s)
      i = s
    }
  }
  private up(i: number) {
    const t = this.tree
    while (i > 0) {
      const p = (i - 1) >> 1
      if (t[p].value < t[i].value) break
      this.swap(p, i)
      i = p
    }
  }
  insert(value: number, ptr: T): HeapNode<T> {
    const node = { value: f(value), index: this.tree.length, ptr }
    this.tree.push(node)
    this.up(node.index)
    return node
  }
  popMin(): T {
    const t = this.tree
    const ptr = t[0].ptr
    const size = t.length - 1
    if (size) {
      this.swap(0, size)
      t.pop()
      this.down(0)
    } else {
      t.pop()
    }
    return ptr
  }
  remove(node: HeapNode<T>) {
    let i = node.index
    while (i > 0) {
      const p = (i - 1) >> 1
      this.swap(p, i)
      i = p
    }
    this.popMin()
  }
}

/* -------------------------------------------------------------------- */
/* PHash */

const PHASH_SIZES = [
  1, 3, 5, 11, 17, 37, 67, 131, 257, 521, 1031, 2053, 4099, 8209, 16411, 32771, 65537, 131101, 262147, 524309, 1048583,
  2097169, 4194319, 8388617, 16777259, 33554467, 67108879, 134217757, 268435459,
]

interface HashLink<T> {
  nextlink: T | null
  key: number
}

class PHash<T extends HashLink<T>> {
  size = 0
  cursizeId = 0
  cursize: number
  buckets: Array<T | null>
  private head: { get: () => T | null; set: (v: T | null) => void }
  constructor(head: { get: () => T | null; set: (v: T | null) => void }, sizehint: number) {
    this.head = head
    while (PHASH_SIZES[this.cursizeId] < sizehint) this.cursizeId++
    this.cursize = PHASH_SIZES[this.cursizeId]
    this.buckets = new Array(this.cursize).fill(null)
  }
  private hash(key: number) {
    return key % this.cursize
  }
  insert(link: T) {
    const size = this.cursize
    const h = this.hash(link.key)
    const lookup = this.buckets[h]
    if (!lookup) {
      this.buckets[h] = link
      link.nextlink = this.head.get()
      this.head.set(link)
    } else {
      link.nextlink = lookup.nextlink
      lookup.nextlink = link
    }
    this.size++
    if (this.size > size * 3) {
      const first = this.head.get()
      this.cursize = PHASH_SIZES[++this.cursizeId]
      this.buckets = new Array(this.cursize).fill(null)
      this.size = 0
      this.head.set(null)
      let next: T | null
      for (let l = first; l; l = next) {
        next = l.nextlink
        this.insert(l)
      }
    }
  }
  lookup(key: number): T | null {
    const h = this.hash(key)
    for (let l = this.buckets[h]; l; l = l.nextlink) {
      if (l.key === key) return l
      if (this.hash(l.key) !== h) return null
    }
    return null
  }
  next(key: number, link: T): T | null {
    const h = this.hash(key)
    for (let l = link.nextlink; l; l = l.nextlink) {
      if (l.key === key) return l
      if (this.hash(l.key) !== h) return null
    }
    return null
  }
}

/** XOR of two non-negative integers that may exceed 32 bits (uintptr_t semantics). */
function xor53(a: number, b: number): number {
  const ah = Math.floor(a / 4294967296)
  const bh = Math.floor(b / 4294967296)
  const lo = ((a >>> 0) ^ (b >>> 0)) >>> 0
  return ((ah ^ bh) >>> 0) * 4294967296 + lo
}
const phashEdge = (v1: number, v2: number) => (v1 < v2 ? xor53(v1 * 39, v2 * 31) : xor53(v1 * 31, v2 * 39))

/* -------------------------------------------------------------------- */
/* float math helpers (BLI_math) */

type V3 = readonly number[]

function lenV3V3(a: V3, b: V3) {
  const x = f(a[0] - b[0])
  const y = f(a[1] - b[1])
  const z = f(a[2] - b[2])
  return f(Math.sqrt(f(f(f(x * x) + f(y * y)) + f(z * z))))
}
function normalizeV3(v: number[]): number {
  const d = f(f(f(v[0] * v[0]) + f(v[1] * v[1])) + f(v[2] * v[2]))
  if (d > 1.0e-35) {
    const l = f(Math.sqrt(d))
    const m = f(1 / l)
    v[0] = f(v[0] * m)
    v[1] = f(v[1] * m)
    v[2] = f(v[2] * m)
    return l
  }
  v[0] = v[1] = v[2] = 0
  return 0
}
function normalizeV2(v: number[]): number {
  const d = f(f(v[0] * v[0]) + f(v[1] * v[1]))
  if (d > 1.0e-35) {
    const l = f(Math.sqrt(d))
    const m = f(1 / l)
    v[0] = f(v[0] * m)
    v[1] = f(v[1] * m)
    return l
  }
  v[0] = v[1] = 0
  return 0
}
const safeAsinf = (a: number) => f(Math.asin(Math.min(1, Math.max(-1, a))))
function angleNormalizedV3V3(a: number[], b: number[]) {
  const dot = f(f(f(a[0] * b[0]) + f(a[1] * b[1])) + f(a[2] * b[2]))
  if (dot >= 0) return f(2 * safeAsinf(f(lenV3V3(a, b) / 2)))
  return f(F_PI - f(2 * safeAsinf(f(lenV3V3(a, [-b[0], -b[1], -b[2]]) / 2))))
}
function angleV3V3V3(a: V3, b: V3, c: V3) {
  const v1 = [f(b[0] - a[0]), f(b[1] - a[1]), f(b[2] - a[2])]
  const v2 = [f(b[0] - c[0]), f(b[1] - c[1]), f(b[2] - c[2])]
  normalizeV3(v1)
  normalizeV3(v2)
  return angleNormalizedV3V3(v1, v2)
}
function lenV2V2(a: readonly number[], b: readonly number[]) {
  const x = f(a[0] - b[0])
  const y = f(a[1] - b[1])
  return f(Math.sqrt(f(f(x * x) + f(y * y))))
}
function angleV2V2V2(a: readonly number[], b: readonly number[], c: readonly number[]) {
  const v1 = [f(b[0] - a[0]), f(b[1] - a[1])]
  const v2 = [f(b[0] - c[0]), f(b[1] - c[1])]
  normalizeV2(v1)
  normalizeV2(v2)
  const dot = f(f(v1[0] * v2[0]) + f(v1[1] * v2[1]))
  if (dot >= 0) return f(2 * safeAsinf(f(lenV2V2(v1, v2) / 2)))
  return f(F_PI - f(2 * safeAsinf(f(lenV2V2(v1, [-v2[0], -v2[1]]) / 2))))
}
function areaTriV3(v1: V3, v2: V3, v3: V3) {
  const n1 = [f(v1[0] - v2[0]), f(v1[1] - v2[1]), f(v1[2] - v2[2])]
  const n2 = [f(v2[0] - v3[0]), f(v2[1] - v3[1]), f(v2[2] - v3[2])]
  const x = f(f(n1[1] * n2[2]) - f(n1[2] * n2[1]))
  const y = f(f(n1[2] * n2[0]) - f(n1[0] * n2[2]))
  const z = f(f(n1[0] * n2[1]) - f(n1[1] * n2[0]))
  return f(f(Math.sqrt(f(f(f(x * x) + f(y * y)) + f(z * z)))) * 0.5)
}
function pAreaSigned(v1: readonly number[], v2: readonly number[], v3: readonly number[]) {
  return f(0.5 * f(f(f(v2[0] - v1[0]) * f(v3[1] - v1[1])) - f(f(v3[0] - v1[0]) * f(v2[1] - v1[1]))))
}

/* -------------------------------------------------------------------- */
/* Topology utilities */

const wheelEdgeNext = (e: PEdge) => e.next.next.pair
const wheelEdgePrev = (e: PEdge) => (e.pair ? e.pair.next : null)
const boundaryEdgeNext = (e: PEdge) => e.next.vert.edge
function boundaryEdgePrev(e: PEdge): PEdge {
  let we: PEdge | null = e
  let last: PEdge
  do {
    last = we!
    we = wheelEdgeNext(we!)
  } while (we && we !== e)
  return last.next.next
}
const vertInterior = (v: PVert) => v.edge.pair !== null
const faceArea = (fc: PFace) => areaTriV3(fc.edge.vert.co, fc.edge.next.vert.co, fc.edge.next.next.vert.co)
const faceUvAreaSigned = (fc: PFace) => pAreaSigned(fc.edge.vert.uv, fc.edge.next.vert.uv, fc.edge.next.next.vert.uv)
const edgeLength = (e: PEdge) => lenV3V3(e.vert.co, e.next.vert.co)

function fixLargeAngle(vFix: V3, v1: V3, v2: V3, a: number[], iFix: number, i1: number, i2: number) {
  const maxAngle = 179 * (Math.PI / 180)
  const fixAmount = a[iFix] - maxAngle
  if (fixAmount < 0) return
  const d1 = lenV3V3(vFix, v1)
  const d2 = lenV3V3(vFix, v2)
  const sum = d1 + d2
  const weight = sum > f(1e-20) ? d2 / sum : 0.5
  a[iFix] -= fixAmount
  a[i1] += fixAmount * weight
  a[i2] += fixAmount * (1 - weight)
}

function triangleAngles(v1: V3, v2: V3, v3: V3): number[] {
  const a = [angleV3V3V3(v3, v1, v2), angleV3V3V3(v1, v2, v3), angleV3V3V3(v2, v3, v1)]
  fixLargeAngle(v1, v2, v3, a, 0, 1, 2)
  fixLargeAngle(v2, v3, v1, a, 1, 2, 0)
  fixLargeAngle(v3, v1, v2, a, 2, 0, 1)
  const lim = f(0.001)
  return [Math.max(a[0], lim), Math.max(a[1], lim), Math.max(a[2], lim)]
}
const faceAngles = (fc: PFace) => triangleAngles(fc.edge.vert.co, fc.edge.next.vert.co, fc.edge.next.next.vert.co)

/* -------------------------------------------------------------------- */
/* Handle */

export class ParamHandle {
  uvs: Float32Array
  aspectY = 1
  construction: PChart = newChart()
  hashVerts: PHash<PVert>
  hashEdges: PHash<PEdge>
  hashFaces: PHash<PFace>
  charts: PChart[] = []

  /** `uvs` holds 2 floats per corner; edges reference corners by index. */
  constructor(uvs: Float32Array) {
    this.uvs = uvs
    const c = this.construction
    this.hashVerts = new PHash<PVert>({ get: () => c.verts, set: (v) => (c.verts = v) }, 1)
    this.hashEdges = new PHash<PEdge>({ get: () => c.edges, set: (v) => (c.edges = v) }, 1)
    this.hashFaces = new PHash<PFace>({ get: () => c.faces, set: (v) => (c.faces = v) }, 1)
  }

  private vertLookup(key: number, co: V3, e: PEdge): PVert {
    const found = this.hashVerts.lookup(key)
    if (found) return found
    const v: PVert = {
      nextlink: null,
      key,
      id: 0,
      edge: e,
      co: [Number.isFinite(co[0]) ? f(co[0]) : 0, Number.isFinite(co[1]) ? f(co[1]) : 0, Number.isFinite(co[2]) ? f(co[2]) : 0],
      uv: [0, 0],
      flag: 0,
    }
    this.hashVerts.insert(v)
    return v
  }

  private faceAddRaw(): PFace {
    const fc = { nextlink: null, key: 0, chart: 0, id: 0, edge: null as unknown as PEdge, flag: 0 } as PFace
    const mk = (): PEdge =>
      ({ nextlink: null, key: 0, id: 0, heap: null, vert: null as unknown as PVert, pair: null, next: null as unknown as PEdge, face: fc, origUv: -1, flag: 0 }) as PEdge
    const e1 = mk()
    const e2 = mk()
    const e3 = mk()
    fc.edge = e1
    e1.next = e2
    e2.next = e3
    e3.next = e1
    return fc
  }

  private faceAddConstruct(key: number, vkeys: number[], co: V3[], uv: number[], i1: number, i2: number, i3: number) {
    const fc = this.faceAddRaw()
    const e1 = fc.edge
    const e2 = e1.next
    const e3 = e2.next
    e1.vert = this.vertLookup(vkeys[i1], co[i1], e1)
    e2.vert = this.vertLookup(vkeys[i2], co[i2], e2)
    e3.vert = this.vertLookup(vkeys[i3], co[i3], e3)
    e1.origUv = uv[i1]
    e2.origUv = uv[i2]
    e3.origUv = uv[i3]
    fc.key = key
    this.hashFaces.insert(fc)
    e1.key = phashEdge(vkeys[i1], vkeys[i2])
    e2.key = phashEdge(vkeys[i2], vkeys[i3])
    e3.key = phashEdge(vkeys[i3], vkeys[i1])
    this.hashEdges.insert(e1)
    this.hashEdges.insert(e2)
    this.hashEdges.insert(e3)
  }

  private faceExists(vkeys: number[], i1: number, i2: number, i3: number): boolean {
    const key = phashEdge(vkeys[i1], vkeys[i2])
    let e = this.hashEdges.lookup(key)
    while (e) {
      if (e.vert.key === vkeys[i1] && e.next.vert.key === vkeys[i2]) {
        if (e.next.next.vert.key === vkeys[i3]) return true
      } else if (e.vert.key === vkeys[i2] && e.next.vert.key === vkeys[i1]) {
        if (e.next.next.vert.key === vkeys[i3]) return true
      }
      e = this.hashEdges.next(key, e)
    }
    return false
  }

  private addNgon(key: number, vkeys: number[], co: V3[], uv: number[]) {
    const n = vkeys.length
    const normal = [0, 0, 0]
    let prev = co[n - 1]
    for (let j = 0; j < n; j++) {
      const cur = co[j]
      normal[0] = f(normal[0] + f(f(prev[1] - cur[1]) * f(prev[2] + cur[2])))
      normal[1] = f(normal[1] + f(f(prev[2] - cur[2]) * f(prev[0] + cur[0])))
      normal[2] = f(normal[2] + f(f(prev[0] - cur[0]) * f(prev[1] + cur[1])))
      prev = cur
    }
    if (normalizeV3(normal) === 0) normal[2] = 1
    const m = axisDominantV3ToM3Negate(normal)
    const proj = co.map((p) => projectToM3(m, p))
    const tris = polyfillCalc(proj, 1)
    polyfillBeautify(proj, tris)
    for (const t of tris) {
      this.faceAdd(key, [vkeys[t[0]], vkeys[t[1]], vkeys[t[2]]], [co[t[0]], co[t[1]], co[t[2]]], [uv[t[0]], uv[t[1]], uv[t[2]]])
    }
  }

  /** `uv_parametrizer_face_add`: `uv` are corner indices into `uvs`. */
  faceAdd(key: number, vkeys: number[], co: V3[], uv: number[]) {
    const nverts = vkeys.length
    if (nverts > 3) {
      const permute = Array.from({ length: nverts }, (_, i) => i)
      for (let i = nverts - 1; i >= 0; ) {
        const pm = permute.length
        const i0 = permute[i]
        const i1 = permute[(i + 1) % pm]
        const i2 = permute[(i + 2) % pm]
        if (!this.faceExists(vkeys, i0, i1, i2)) {
          i--
          continue
        }
        const iprev = permute[(i + pm - 1) % pm]
        this.faceAddConstruct(key, vkeys, co, uv, iprev, i0, i1)
        permute.splice(i, 1)
        if (permute.length === 3) break
      }
      if (permute.length !== nverts) {
        this.addNgon(
          key,
          permute.map((j) => vkeys[j]),
          permute.map((j) => co[j]),
          permute.map((j) => uv[j]),
        )
        return
      }
      this.addNgon(key, vkeys, co, uv)
    } else if (!this.faceExists(vkeys, 0, 1, 2)) {
      this.faceAddConstruct(key, vkeys, co, uv, 0, 1, 2)
    }
  }

  edgeSetSeam(v0: number, v1: number) {
    const key = phashEdge(v0, v1)
    let e = this.hashEdges.lookup(key)
    while (e) {
      if ((e.vert.key === v0 && e.next.vert.key === v1) || (e.vert.key === v1 && e.next.vert.key === v0)) {
        e.flag |= PEDGE_SEAM
        return
      }
      e = this.hashEdges.next(key, e)
    }
  }

  /* ---- construct end ---- */

  private implicitSeam(e: PEdge, ep: PEdge): boolean {
    const uvs = this.uvs
    const uv1 = e.origUv
    const uv2 = e.next.origUv
    let p1: number
    let p2: number
    if (e.vert.key === ep.vert.key) {
      p1 = ep.origUv
      p2 = ep.next.origUv
    } else {
      p1 = ep.next.origUv
      p2 = ep.origUv
    }
    const lim = f(0.00001)
    if (Math.abs(f(uvs[uv1 * 2] - uvs[p1 * 2])) > lim || Math.abs(f(uvs[uv1 * 2 + 1] - uvs[p1 * 2 + 1])) > lim) {
      e.flag |= PEDGE_SEAM
      ep.flag |= PEDGE_SEAM
      return true
    }
    if (Math.abs(f(uvs[uv2 * 2] - uvs[p2 * 2])) > lim || Math.abs(f(uvs[uv2 * 2 + 1] - uvs[p2 * 2 + 1])) > lim) {
      e.flag |= PEDGE_SEAM
      ep.flag |= PEDGE_SEAM
      return true
    }
    return false
  }

  private edgeHasPair(e: PEdge, fromUvs: boolean): PEdge | null {
    const k1 = e.vert.key
    const k2 = e.next.vert.key
    if (e.flag & PEDGE_SEAM) return null
    const key = phashEdge(k1, k2)
    let pe = this.hashEdges.lookup(key)
    let pair: PEdge | null = null
    while (pe) {
      if (pe !== e) {
        const a = pe.vert.key
        const b = pe.next.vert.key
        if ((a === k1 && b === k2) || (a === k2 && b === k1)) {
          if (pe.flag & PEDGE_SEAM || pair || (fromUvs && this.implicitSeam(e, pe))) return null
          pair = pe
        }
      }
      pe = this.hashEdges.next(key, pe)
    }
    if (pair && e.vert === pair.vert) {
      if (pair.next.pair || pair.next.next.pair) return null
    }
    return pair
  }

  private connectPairs(fromUvs: boolean): number {
    const stack: PEdge[] = []
    let ncharts = 0
    const connect = (e: PEdge): boolean => {
      if (!e.pair) {
        const pair = this.edgeHasPair(e, fromUvs)
        if (pair) {
          if (e.vert === pair.vert) faceFlip(pair.face)
          e.pair = pair
          pair.pair = e
          if (!(pair.face.flag & PFACE_CONNECTED)) stack.push(pair)
        }
      }
      return e.pair !== null
    }
    for (let first = this.construction.faces; first; first = first.nextlink) {
      if (first.flag & PFACE_CONNECTED) continue
      stack.push(first.edge)
      while (stack.length) {
        const e = stack.pop()!
        const e1 = e.next
        const e2 = e1.next
        const fc = e.face
        fc.flag |= PFACE_CONNECTED
        fc.chart = ncharts
        if (!connect(e)) e.vert.edge = e
        if (!connect(e1)) e1.vert.edge = e1
        if (!connect(e2)) e2.vert.edge = e2
      }
      ncharts++
    }
    return ncharts
  }

  private splitVert(chart: PChart, e: PEdge) {
    let v = e.vert
    let copy = true
    if (e.flag & PEDGE_PIN) chart.hasPins = true
    if (e.flag & PEDGE_VERTEX_SPLIT) return
    let lastwe: PEdge = e
    for (let we = wheelEdgePrev(e); we && we !== e; we = wheelEdgePrev(we)) lastwe = we
    for (let we: PEdge | null = lastwe; we; we = wheelEdgeNext(we)) {
      if (we.flag & PEDGE_VERTEX_SPLIT) break
      we.flag |= PEDGE_VERTEX_SPLIT
      if (we === v.edge) {
        copy = false
        v.nextlink = chart.verts
        chart.verts = v
        chart.nverts++
      }
    }
    if (copy) {
      v.flag |= PVERT_SPLIT
      v = { nextlink: null, key: v.key, id: v.id, edge: v.edge, co: [v.co[0], v.co[1], v.co[2]], uv: [v.uv[0], v.uv[1]], flag: v.flag }
      v.flag |= PVERT_SPLIT
      v.nextlink = chart.verts
      chart.verts = v
      chart.nverts++
      v.edge = lastwe
      let we: PEdge | null = lastwe
      do {
        we!.vert = v
        we = wheelEdgeNext(we!)
      } while (we && we !== lastwe)
    }
  }

  private splitCharts(ncharts: number): PChart[] {
    const charts = Array.from({ length: ncharts }, newChart)
    let fc = this.construction.faces
    while (fc) {
      const e1 = fc.edge
      const e2 = e1.next
      const e3 = e2.next
      const nextf: PFace | null = fc.nextlink
      const ch = charts[fc.chart]
      fc.nextlink = ch.faces
      ch.faces = fc
      e1.nextlink = ch.edges
      ch.edges = e1
      e2.nextlink = ch.edges
      ch.edges = e2
      e3.nextlink = ch.edges
      ch.edges = e3
      ch.nfaces++
      ch.nedges += 3
      this.splitVert(ch, e1)
      this.splitVert(ch, e2)
      this.splitVert(ch, e3)
      fc = nextf
    }
    return charts
  }

  private vertLoadUvs(v: PVert) {
    const uvs = this.uvs
    let n = 0
    let u = 0
    let w = 0
    let e: PEdge | null = v.edge
    do {
      if (e!.origUv >= 0) {
        u = f(u + f(uvs[e!.origUv * 2] * this.aspectY))
        w = f(w + uvs[e!.origUv * 2 + 1])
        n++
      }
      e = wheelEdgeNext(e!)
    } while (e && e !== v.edge)
    v.uv = n > 0 ? [f(u / n), f(w / n)] : [0, 0]
  }

  constructEnd(fillHoles: boolean, topologyFromUvs: boolean) {
    const ncharts = this.connectPairs(topologyFromUvs)
    const all = this.splitCharts(ncharts)
    this.charts = []
    for (const chart of all) {
      const outer = chartBoundaries(chart, true)
      if (!topologyFromUvs && chart.nboundaries === 0) continue
      this.charts.push(chart)
      if (fillHoles && chart.nboundaries > 1) chartFillBoundaries(chart, outer)
      for (let v = chart.verts; v; v = v.nextlink) this.vertLoadUvs(v)
    }
  }

  /* ---- solve ---- */

  lscm(abf: boolean) {
    for (const chart of this.charts) {
      chartLscmBegin(chart, abf)
      const ok = chartLscmSolve(chart)
      if (ok && !chart.hasPins) chartRotateMinimumArea(chart)
      chart.context = null
      chart.abfAlpha = null
      chart.pin1 = chart.pin2 = null
    }
  }

  /** `uv_parametrizer_average(handle, ignore_pinned=true, scale_uv=false, shear=false)`. */
  average() {
    if (this.charts.length === 0) return
    let tot3d = 0
    let totUv = 0
    for (const chart of this.charts) {
      const [mn, mx] = chartUvBbox(chart)
      chart.origin = [f(f(mn[0] + mx[0]) * 0.5), f(f(mn[1] + mx[1]) * 0.5)]
      chart.area3d = 0
      chart.areaUv = 0
      for (let fc = chart.faces; fc; fc = fc.nextlink) {
        chart.area3d = f(chart.area3d + faceArea(fc))
        chart.areaUv = f(chart.areaUv + Math.abs(faceUvAreaSigned(fc)))
      }
      tot3d = f(tot3d + chart.area3d)
      totUv = f(totUv + chart.areaUv)
    }
    if (tot3d === 0 || totUv === 0) return
    const totFac = f(tot3d / totUv)
    for (const chart of this.charts) {
      if (chart.area3d !== 0 && chart.areaUv !== 0) {
        const fac = f(chart.area3d / chart.areaUv)
        chartUvScale(chart, f(Math.sqrt(f(fac / totFac))))
        const [mn, mx] = chartUvBbox(chart)
        const tx = f(chart.origin[0] - f(f(mn[0] + mx[0]) * 0.5))
        const ty = f(chart.origin[1] - f(f(mn[1] + mx[1]) * 0.5))
        for (let v = chart.verts; v; v = v.nextlink) v.uv = [f(v.uv[0] + tx), f(v.uv[1] + ty)]
      }
    }
  }

  pack(params: UVPackIslandParams) {
    if (this.charts.length === 0) return
    const islands: PackIsland[] = []
    this.charts.forEach((chart, i) => {
      const island = new PackIsland()
      island.callerIndex = i
      island.aspectY = this.aspectY
      island.pinned = chart.hasPins
      for (let fc = chart.faces; fc; fc = fc.nextlink) {
        island.addTriangle(fc.edge.vert.uv, fc.edge.next.vert.uv, fc.edge.next.next.vert.uv)
      }
      islands.push(island)
    })
    const scale = packIslands(islands, params)
    for (const island of islands) {
      const chart = this.charts[island.callerIndex]
      const m = island.buildTransformation(island.canScale(params) ? scale : 1, island.angle)
      for (let v = chart.verts; v; v = v.nextlink) {
        const r = mulV2M2AddV2V2(m, v.uv, island.preTranslate)
        v.uv = [f(r[0] + params.udimBaseOffset[0]), f(r[1] + params.udimBaseOffset[1])]
      }
    }
  }

  flush() {
    const uvs = this.uvs
    for (const chart of this.charts) {
      for (let e = chart.edges; e; e = e.nextlink) {
        if (e.origUv < 0) continue
        uvs[e.origUv * 2] = f(e.vert.uv[0] / this.aspectY)
        uvs[e.origUv * 2 + 1] = e.vert.uv[1]
      }
    }
  }
}

function faceFlip(fc: PFace) {
  const e1 = fc.edge
  const e2 = e1.next
  const e3 = e2.next
  const v1 = e1.vert
  const v2 = e2.vert
  const v3 = e3.vert
  const f1 = e1.flag
  const f2 = e2.flag
  const f3 = e3.flag
  const o1 = e1.origUv
  const o2 = e2.origUv
  const o3 = e3.origUv
  e1.vert = v2
  e1.next = e3
  e1.origUv = o2
  e1.flag = (f1 & ~PEDGE_PIN) | (f2 & PEDGE_PIN)
  e2.vert = v3
  e2.next = e1
  e2.origUv = o3
  e2.flag = (f2 & ~PEDGE_PIN) | (f3 & PEDGE_PIN)
  e3.vert = v1
  e3.next = e2
  e3.origUv = o1
  e3.flag = (f3 & ~PEDGE_PIN) | (f1 & PEDGE_PIN)
}

function chartBoundaries(chart: PChart, wantOuter: boolean): PEdge | null {
  let maxlen = -1
  let outer: PEdge | null = null
  chart.nboundaries = 0
  for (let e = chart.edges; e; e = e.nextlink) {
    if (e.pair || e.flag & PEDGE_DONE) continue
    chart.nboundaries++
    let len = 0
    let be = e
    do {
      be.flag |= PEDGE_DONE
      len = f(len + edgeLength(be))
      be = be.next.vert.edge
    } while (be !== e)
    if (wantOuter && len > maxlen) {
      outer = e
      maxlen = len
    }
  }
  for (let e = chart.edges; e; e = e.nextlink) e.flag &= ~PEDGE_DONE
  return outer
}

function edgeBoundaryAngle(e: PEdge): number {
  const v = e.vert
  let angle = F_PI
  let we: PEdge | null = v.edge
  do {
    angle = f(angle - angleV3V3V3(we!.next.vert.co, v.co, we!.next.next.vert.co))
    we = we!.next.next.pair
  } while (we && we !== v.edge)
  return angle
}

function faceAddFill(chart: PChart, v1: PVert, v2: PVert, v3: PVert): PFace {
  const fc = { nextlink: null, key: 0, chart: 0, id: 0, edge: null as unknown as PEdge, flag: 0 } as PFace
  const mk = (v: PVert): PEdge =>
    ({ nextlink: null, key: 0, id: 0, heap: null, vert: v, pair: null, next: null as unknown as PEdge, face: fc, origUv: -1, flag: 0 }) as PEdge
  const e1 = mk(v1)
  const e2 = mk(v2)
  const e3 = mk(v3)
  fc.edge = e1
  e1.next = e2
  e2.next = e3
  e3.next = e1
  fc.nextlink = chart.faces
  chart.faces = fc
  e1.nextlink = chart.edges
  chart.edges = e1
  e2.nextlink = chart.edges
  chart.edges = e2
  e3.nextlink = chart.edges
  chart.edges = e3
  chart.nfaces++
  chart.nedges += 3
  return fc
}

function chartFillBoundary(chart: PChart, be: PEdge, nedges: number) {
  const heap = new MinHeap<PEdge>()
  let e = be
  do {
    e.heap = heap.insert(edgeBoundaryAngle(e), e)
    e = boundaryEdgeNext(e)
  } while (e !== be)
  if (nedges === 2) {
    e = be.next.vert.edge
    e.pair = be
    be.pair = e
    heap.remove(e.heap!)
    heap.remove(be.heap!)
    return
  }
  while (nedges > 2) {
    e = heap.popMin()
    const e1 = boundaryEdgePrev(e)
    const e2 = boundaryEdgeNext(e)
    heap.remove(e1.heap!)
    heap.remove(e2.heap!)
    e.heap = e1.heap = e2.heap = null
    e.flag |= PEDGE_FILLED
    e1.flag |= PEDGE_FILLED
    const fc = faceAddFill(chart, e.vert, e1.vert, e2.vert)
    fc.flag |= PFACE_FILLED
    const ne = fc.edge.next.next
    const ne1 = fc.edge
    const ne2 = fc.edge.next
    ne.flag = ne1.flag = ne2.flag = PEDGE_FILLED
    e.pair = ne
    ne.pair = e
    e1.pair = ne1
    ne1.pair = e1
    ne.vert = e2.vert
    ne1.vert = e.vert
    ne2.vert = e1.vert
    if (nedges === 3) {
      e2.pair = ne2
      ne2.pair = e2
    } else {
      ne2.vert.edge = ne2
      ne2.heap = heap.insert(edgeBoundaryAngle(ne2), ne2)
      e2.heap = heap.insert(edgeBoundaryAngle(e2), e2)
    }
    nedges--
  }
}

function chartFillBoundaries(chart: PChart, outer: PEdge | null) {
  for (let e = chart.edges; e; e = e.nextlink) {
    if (e.pair || e.flag & PEDGE_FILLED) continue
    let nedges = 0
    let be = e
    do {
      be.flag |= PEDGE_FILLED
      be = be.next.vert.edge
      nedges++
    } while (be !== e)
    if (e !== outer) chartFillBoundary(chart, e, nedges)
  }
}

function chartUvBbox(chart: PChart): [[number, number], [number, number]] {
  const mn: [number, number] = [3.4028234663852886e38, 3.4028234663852886e38]
  const mx: [number, number] = [-3.4028234663852886e38, -3.4028234663852886e38]
  for (let v = chart.verts; v; v = v.nextlink) {
    if (v.uv[0] < mn[0]) mn[0] = v.uv[0]
    if (v.uv[0] > mx[0]) mx[0] = v.uv[0]
    if (v.uv[1] < mn[1]) mn[1] = v.uv[1]
    if (v.uv[1] > mx[1]) mx[1] = v.uv[1]
  }
  return [mn, mx]
}

function chartUvScale(chart: PChart, scale: number) {
  if (scale === 1) return
  for (let v = chart.verts; v; v = v.nextlink) v.uv = [f(v.uv[0] * scale), f(v.uv[1] * scale)]
}

/* -------------------------------------------------------------------- */
/* ABF++ */

const ABF_MAX_ITER = 20

interface AbfSystem {
  ninterior: number
  nfaces: number
  nangles: number
  alpha: Float32Array
  beta: Float32Array
  sine: Float32Array
  cosine: Float32Array
  weight: Float32Array
  bAlpha: Float32Array
  bTriangle: Float32Array
  bInterior: Float32Array
  lambdaTriangle: Float32Array
  lambdaPlanar: Float32Array
  lambdaLength: Float32Array
  J2dt: Float32Array
  bstar: Float32Array
  dstar: Float32Array
}

function abfComputeSines(sys: AbfSystem) {
  for (let i = 0; i < sys.nangles; i++) {
    sys.sine[i] = Math.sin(sys.alpha[i])
    sys.cosine[i] = Math.cos(sys.alpha[i])
  }
}

function abfSinProduct(sys: AbfSystem, v: PVert, aid: number): number {
  let sin1 = 1
  let sin2 = 1
  let e: PEdge | null = v.edge
  do {
    const e1 = e!.next
    const e2 = e1.next
    if (aid === e1.id) {
      sin1 = f(sin1 * sys.cosine[e1.id])
      sin2 = 0
    } else {
      sin1 = f(sin1 * sys.sine[e1.id])
    }
    if (aid === e2.id) {
      sin1 = 0
      sin2 = f(sin2 * sys.cosine[e2.id])
    } else {
      sin2 = f(sin2 * sys.sine[e2.id])
    }
    e = e!.next.next.pair
  } while (e && e !== v.edge)
  return f(sin1 - sin2)
}

function abfGradAlpha(sys: AbfSystem, fc: PFace, e: PEdge): number {
  const v = e.vert
  const v1 = e.next.vert
  const v2 = e.next.next.vert
  let d = f(f(sys.alpha[e.id] - sys.beta[e.id]) * sys.weight[e.id])
  d = f(d + sys.lambdaTriangle[fc.id])
  if (v.flag & PVERT_INTERIOR) d = f(d + sys.lambdaPlanar[v.id])
  if (v1.flag & PVERT_INTERIOR) d = f(d + f(sys.lambdaLength[v1.id] * abfSinProduct(sys, v1, e.id)))
  if (v2.flag & PVERT_INTERIOR) d = f(d + f(sys.lambdaLength[v2.id] * abfSinProduct(sys, v2, e.id)))
  return d
}

function abfComputeGradient(sys: AbfSystem, chart: PChart): number {
  let norm = 0
  for (let fc = chart.faces; fc; fc = fc.nextlink) {
    const e1 = fc.edge
    const e2 = e1.next
    const e3 = e2.next
    const g1 = abfGradAlpha(sys, fc, e1)
    const g2 = abfGradAlpha(sys, fc, e2)
    const g3 = abfGradAlpha(sys, fc, e3)
    sys.bAlpha[e1.id] = -g1
    sys.bAlpha[e2.id] = -g2
    sys.bAlpha[e3.id] = -g3
    norm = f(norm + f(f(f(g1 * g1) + f(g2 * g2)) + f(g3 * g3)))
    const gt = f(f(f(sys.alpha[e1.id] + sys.alpha[e2.id]) + sys.alpha[e3.id]) - F_PI)
    sys.bTriangle[fc.id] = -gt
    norm = f(norm + f(gt * gt))
  }
  for (let v = chart.verts; v; v = v.nextlink) {
    if (!(v.flag & PVERT_INTERIOR)) continue
    let gplanar = f(-2 * Math.PI)
    let e: PEdge | null = v.edge
    do {
      gplanar = f(gplanar + sys.alpha[e!.id])
      e = e!.next.next.pair
    } while (e && e !== v.edge)
    sys.bInterior[v.id] = -gplanar
    norm = f(norm + f(gplanar * gplanar))
    const glength = abfSinProduct(sys, v, -1)
    sys.bInterior[sys.ninterior + v.id] = -glength
    norm = f(norm + f(glength * glength))
  }
  return norm
}

function abfAdjustAlpha(sys: AbfSystem, id: number, dlambda1: number, pre: number) {
  const dalpha = f(sys.bAlpha[id] - dlambda1)
  let alpha = sys.alpha[id]
  alpha = f(alpha + f(f(dalpha / sys.weight[id]) - pre))
  sys.alpha[id] = Math.min(Math.max(alpha, 0), F_PI)
}

function abfMatrixInvert(sys: AbfSystem, chart: PChart): boolean {
  const ninterior = sys.ninterior
  const nvar = 2 * ninterior
  const ctx = new LinearSolver(0, nvar, false)
  for (let i = 0; i < nvar; i++) ctx.rightHandSideAdd(i, sys.bInterior[i])
  for (let fc = chart.faces; fc; fc = fc.nextlink) {
    const e1 = fc.edge
    const e2 = e1.next
    const e3 = e2.next
    const v1 = e1.vert
    const v2 = e2.vert
    const v3 = e3.vert
    const wi1 = f(1 / sys.weight[e1.id])
    const wi2 = f(1 / sys.weight[e2.id])
    const wi3 = f(1 / sys.weight[e3.id])
    let b = f(sys.bAlpha[e1.id] * wi1)
    b = f(b + f(sys.bAlpha[e2.id] * wi2))
    b = f(b + f(sys.bAlpha[e3.id] * wi3))
    b = f(b - sys.bTriangle[fc.id])
    const si = f(1 / f(f(wi1 + wi2) + wi3))
    const beta = [f(f(b * si) - sys.bAlpha[e1.id]), f(f(b * si) - sys.bAlpha[e2.id]), f(f(b * si) - sys.bAlpha[e3.id])]
    sys.bstar[fc.id] = b
    sys.dstar[fc.id] = si
    const W = [
      [f(si - sys.weight[e1.id]), si, si],
      [si, f(si - sys.weight[e2.id]), si],
      [si, si, f(si - sys.weight[e3.id])],
    ]
    const vid = [-1, -1, -1, -1, -1, -1]
    const j2 = [
      [0, 0, 0],
      [0, 0, 0],
      [0, 0, 0],
    ]
    const row1 = [0, 0, 0, 0, 0, 0]
    const row2 = [0, 0, 0, 0, 0, 0]
    const row3 = [0, 0, 0, 0, 0, 0]
    const J = sys.J2dt
    if (v1.flag & PVERT_INTERIOR) {
      vid[0] = v1.id
      vid[3] = ninterior + v1.id
      J[e1.id * 3] = j2[0][0] = wi1
      J[e2.id * 3] = j2[1][0] = f(abfSinProduct(sys, v1, e2.id) * wi2)
      J[e3.id * 3] = j2[2][0] = f(abfSinProduct(sys, v1, e3.id) * wi3)
      ctx.rightHandSideAdd(v1.id, f(j2[0][0] * beta[0]))
      ctx.rightHandSideAdd(ninterior + v1.id, f(f(j2[1][0] * beta[1]) + f(j2[2][0] * beta[2])))
      row1[0] = f(j2[0][0] * W[0][0])
      row2[0] = f(j2[0][0] * W[1][0])
      row3[0] = f(j2[0][0] * W[2][0])
      row1[3] = f(f(j2[1][0] * W[0][1]) + f(j2[2][0] * W[0][2]))
      row2[3] = f(f(j2[1][0] * W[1][1]) + f(j2[2][0] * W[1][2]))
      row3[3] = f(f(j2[1][0] * W[2][1]) + f(j2[2][0] * W[2][2]))
    }
    if (v2.flag & PVERT_INTERIOR) {
      vid[1] = v2.id
      vid[4] = ninterior + v2.id
      J[e1.id * 3 + 1] = j2[0][1] = f(abfSinProduct(sys, v2, e1.id) * wi1)
      J[e2.id * 3 + 1] = j2[1][1] = wi2
      J[e3.id * 3 + 1] = j2[2][1] = f(abfSinProduct(sys, v2, e3.id) * wi3)
      ctx.rightHandSideAdd(v2.id, f(j2[1][1] * beta[1]))
      ctx.rightHandSideAdd(ninterior + v2.id, f(f(j2[0][1] * beta[0]) + f(j2[2][1] * beta[2])))
      row1[1] = f(j2[1][1] * W[0][1])
      row2[1] = f(j2[1][1] * W[1][1])
      row3[1] = f(j2[1][1] * W[2][1])
      row1[4] = f(f(j2[0][1] * W[0][0]) + f(j2[2][1] * W[0][2]))
      row2[4] = f(f(j2[0][1] * W[1][0]) + f(j2[2][1] * W[1][2]))
      row3[4] = f(f(j2[0][1] * W[2][0]) + f(j2[2][1] * W[2][2]))
    }
    if (v3.flag & PVERT_INTERIOR) {
      vid[2] = v3.id
      vid[5] = ninterior + v3.id
      J[e1.id * 3 + 2] = j2[0][2] = f(abfSinProduct(sys, v3, e1.id) * wi1)
      J[e2.id * 3 + 2] = j2[1][2] = f(abfSinProduct(sys, v3, e2.id) * wi2)
      J[e3.id * 3 + 2] = j2[2][2] = wi3
      ctx.rightHandSideAdd(v3.id, f(j2[2][2] * beta[2]))
      ctx.rightHandSideAdd(ninterior + v3.id, f(f(j2[0][2] * beta[0]) + f(j2[1][2] * beta[1])))
      row1[2] = f(j2[2][2] * W[0][2])
      row2[2] = f(j2[2][2] * W[1][2])
      row3[2] = f(j2[2][2] * W[2][2])
      row1[5] = f(f(j2[0][2] * W[0][0]) + f(j2[1][2] * W[0][1]))
      row2[5] = f(f(j2[0][2] * W[1][0]) + f(j2[1][2] * W[1][1]))
      row3[5] = f(f(j2[0][2] * W[2][0]) + f(j2[1][2] * W[2][1]))
    }
    for (let i = 0; i < 3; i++) {
      const r = vid[i]
      if (r === -1) continue
      for (let j = 0; j < 6; j++) {
        const c = vid[j]
        if (c === -1) continue
        ctx.matrixAdd(i === 0 ? r : r + ninterior, c, f(j2[0][i] * row1[j]))
        ctx.matrixAdd(i === 1 ? r : r + ninterior, c, f(j2[1][i] * row2[j]))
        ctx.matrixAdd(i === 2 ? r : r + ninterior, c, f(j2[2][i] * row3[j]))
      }
    }
  }
  if (!ctx.solve()) return false
  for (let fc = chart.faces; fc; fc = fc.nextlink) {
    const e1 = fc.edge
    const e2 = e1.next
    const e3 = e2.next
    const v1 = e1.vert
    const v2 = e2.vert
    const v3 = e3.vert
    const pre = [0, 0, 0]
    const J = sys.J2dt
    if (v1.flag & PVERT_INTERIOR) {
      const x = f(ctx.variableGet(v1.id))
      const x2 = f(ctx.variableGet(ninterior + v1.id))
      pre[0] = f(pre[0] + f(J[e1.id * 3] * x))
      pre[1] = f(pre[1] + f(J[e2.id * 3] * x2))
      pre[2] = f(pre[2] + f(J[e3.id * 3] * x2))
    }
    if (v2.flag & PVERT_INTERIOR) {
      const x = f(ctx.variableGet(v2.id))
      const x2 = f(ctx.variableGet(ninterior + v2.id))
      pre[0] = f(pre[0] + f(J[e1.id * 3 + 1] * x2))
      pre[1] = f(pre[1] + f(J[e2.id * 3 + 1] * x))
      pre[2] = f(pre[2] + f(J[e3.id * 3 + 1] * x2))
    }
    if (v3.flag & PVERT_INTERIOR) {
      const x = f(ctx.variableGet(v3.id))
      const x2 = f(ctx.variableGet(ninterior + v3.id))
      pre[0] = f(pre[0] + f(J[e1.id * 3 + 2] * x2))
      pre[1] = f(pre[1] + f(J[e2.id * 3 + 2] * x2))
      pre[2] = f(pre[2] + f(J[e3.id * 3 + 2] * x))
    }
    let dl = f(f(pre[0] + pre[1]) + pre[2])
    dl = f(sys.dstar[fc.id] * f(sys.bstar[fc.id] - dl))
    sys.lambdaTriangle[fc.id] = f(sys.lambdaTriangle[fc.id] + dl)
    abfAdjustAlpha(sys, e1.id, dl, pre[0])
    abfAdjustAlpha(sys, e2.id, dl, pre[1])
    abfAdjustAlpha(sys, e3.id, dl, pre[2])
  }
  for (let i = 0; i < ninterior; i++) {
    sys.lambdaPlanar[i] = f(sys.lambdaPlanar[i] + f(ctx.variableGet(i)))
    sys.lambdaLength[i] = f(sys.lambdaLength[i] + f(ctx.variableGet(ninterior + i)))
  }
  return true
}

function chartAbfSolve(chart: PChart): boolean {
  const limit = chart.nfaces > 100 ? 1 : f(0.001)
  let ninterior = 0
  let nfaces = 0
  let nangles = 0
  for (let v = chart.verts; v; v = v.nextlink) {
    if (vertInterior(v)) {
      v.flag |= PVERT_INTERIOR
      v.id = ninterior++
    } else {
      v.flag &= ~PVERT_INTERIOR
    }
  }
  for (let fc = chart.faces; fc; fc = fc.nextlink) {
    fc.id = nfaces++
    fc.edge.id = nangles++
    fc.edge.next.id = nangles++
    fc.edge.next.next.id = nangles++
  }
  const sys: AbfSystem = {
    ninterior,
    nfaces,
    nangles,
    alpha: new Float32Array(nangles),
    beta: new Float32Array(nangles),
    sine: new Float32Array(nangles),
    cosine: new Float32Array(nangles),
    weight: new Float32Array(nangles),
    bAlpha: new Float32Array(nangles),
    bTriangle: new Float32Array(nfaces),
    bInterior: new Float32Array(2 * ninterior),
    lambdaTriangle: new Float32Array(nfaces),
    lambdaPlanar: new Float32Array(ninterior),
    lambdaLength: new Float32Array(ninterior).fill(1),
    J2dt: new Float32Array(nangles * 3),
    bstar: new Float32Array(nfaces),
    dstar: new Float32Array(nfaces),
  }
  for (let fc = chart.faces; fc; fc = fc.nextlink) {
    const a = faceAngles(fc)
    const es = [fc.edge, fc.edge.next, fc.edge.next.next]
    for (let k = 0; k < 3; k++) {
      sys.alpha[es[k].id] = sys.beta[es[k].id] = a[k]
      sys.weight[es[k].id] = 2 / (a[k] * a[k])
    }
  }
  for (let v = chart.verts; v; v = v.nextlink) {
    if (!(v.flag & PVERT_INTERIOR)) continue
    let anglesum = 0
    let e: PEdge | null = v.edge
    do {
      anglesum = f(anglesum + sys.beta[e!.id])
      e = e!.next.next.pair
    } while (e && e !== v.edge)
    const scale = anglesum === 0 ? 0 : f(f(2 * F_PI) / anglesum)
    e = v.edge
    do {
      sys.beta[e!.id] = sys.alpha[e!.id] = f(sys.beta[e!.id] * scale)
      e = e!.next.next.pair
    } while (e && e !== v.edge)
  }
  if (sys.ninterior > 0) {
    abfComputeSines(sys)
    let i: number
    for (i = 0; i < ABF_MAX_ITER; i++) {
      const norm = abfComputeGradient(sys, chart)
      if (norm < limit) break
      if (!abfMatrixInvert(sys, chart)) return false
      abfComputeSines(sys)
    }
    if (i === ABF_MAX_ITER) return false
  }
  chart.abfAlpha = Float32Array.from(sys.alpha)
  return true
}

/* -------------------------------------------------------------------- */
/* LSCM */

function chartPinPositions(chart: PChart, pins: { p1: PVert | null; p2: PVert | null }) {
  if (!pins.p1 || !pins.p2 || pins.p1 === pins.p2) {
    const fc = chart.faces!
    pins.p1 = fc.edge.vert
    pins.p2 = fc.edge.next.vert
    pins.p1.uv = [0, 0.5]
    pins.p2.uv = [1, 0.5]
    return
  }
  const p1 = pins.p1
  const p2 = pins.p2
  const sub = [Math.abs(f(p1.co[0] - p2.co[0])), Math.abs(f(p1.co[1] - p2.co[1])), Math.abs(f(p1.co[2] - p2.co[2]))]
  let dirx: number
  let diry: number
  if (sub[0] > sub[1] && sub[0] > sub[2]) {
    dirx = 0
    diry = sub[1] > sub[2] ? 1 : 2
  } else if (sub[1] > sub[0] && sub[1] > sub[2]) {
    dirx = 1
    diry = sub[0] > sub[2] ? 0 : 2
  } else {
    dirx = 2
    diry = sub[0] > sub[1] ? 0 : 1
  }
  const diru = dirx === 2 ? 1 : 0
  const dirv = dirx === 2 ? 0 : 1
  p1.uv[diru] = p1.co[dirx]
  p1.uv[dirv] = p1.co[diry]
  p2.uv[diru] = p2.co[dirx]
  p2.uv[dirv] = p2.co[diry]
}

function chartSymmetryPins(chart: PChart, outer: PEdge, pins: { p1: PVert | null; p2: PVert | null }): boolean {
  let maxe1: PEdge | null = null
  let maxe2: PEdge | null = null
  let cure: PEdge | null = null
  let firste1: PEdge | null = null
  let firste2: PEdge | null = null
  let maxlen = 0
  let curlen = 0
  let totlen = 0
  let firstlen = 0
  let be = outer
  let lastbe = boundaryEdgePrev(be)
  do {
    const len = edgeLength(be)
    totlen = f(totlen + len)
    const nextbe = boundaryEdgeNext(be)
    if (be.vert.flag & PVERT_SPLIT || lastbe.vert.flag & nextbe.vert.flag & PVERT_SPLIT) {
      if (!cure) {
        if (be === outer) firste1 = be
        cure = be
      } else {
        curlen = f(curlen + edgeLength(lastbe))
      }
    } else if (cure) {
      if (curlen > maxlen) {
        maxlen = curlen
        maxe1 = cure
        maxe2 = lastbe
      }
      if (firste1 === cure) {
        firstlen = curlen
        firste2 = lastbe
      }
      curlen = 0
      cure = null
    }
    lastbe = be
    be = nextbe
  } while (be !== outer)
  if (cure && cure !== outer) {
    firstlen = f(firstlen + f(curlen + edgeLength(be)))
    if (firstlen > maxlen) {
      maxlen = firstlen
      maxe1 = cure
      maxe2 = firste2
    }
  }
  if (!maxe1 || !maxe2 || maxlen < f(0.5 * totlen)) return false

  let be1: PEdge = maxe1
  let be2: PEdge = maxe2
  let len1 = 0
  let len2 = 0
  do {
    if (len1 < len2) {
      len1 = f(len1 + edgeLength(be1))
      be1 = boundaryEdgeNext(be1)
    } else {
      be2 = boundaryEdgePrev(be2)
      len2 = f(len2 + edgeLength(be2))
    }
  } while (be1 !== be2)
  pins.p1 = be1.vert

  be1 = maxe1
  be2 = maxe2
  len1 = 0
  len2 = 0
  do {
    if (len1 < len2) {
      be1 = boundaryEdgePrev(be1)
      len1 = f(len1 + edgeLength(be1))
    } else {
      len2 = f(len2 + edgeLength(be2))
      be2 = boundaryEdgeNext(be2)
    }
  } while (be1 !== be2)
  pins.p2 = be1.vert
  chartPinPositions(chart, pins)
  const a = pins.p1!.co
  const b = pins.p2!.co
  return !(a[0] === b[0] && a[1] === b[1] && a[2] === b[2])
}

function chartExtremaVerts(chart: PChart, pins: { p1: PVert | null; p2: PVert | null }) {
  const minv = [f(1e20), f(1e20), f(1e20)]
  const maxv = [f(-1e20), f(-1e20), f(-1e20)]
  const minvert: Array<PVert | null> = [null, null, null]
  const maxvert: Array<PVert | null> = [null, null, null]
  for (let v = chart.verts; v; v = v.nextlink) {
    for (let i = 0; i < 3; i++) {
      if (v.co[i] < minv[i]) {
        minv[i] = v.co[i]
        minvert[i] = v
      }
      if (v.co[i] > maxv[i]) {
        maxv[i] = v.co[i]
        maxvert[i] = v
      }
    }
  }
  let dir = 0
  let dirlen = -1
  for (let i = 0; i < 3; i++) {
    const d = f(maxv[i] - minv[i])
    if (d > dirlen) {
      dir = i
      dirlen = d
    }
  }
  pins.p1 = minvert[dir]
  pins.p2 = maxvert[dir]
  chartPinPositions(chart, pins)
}

function chartLscmBegin(chart: PChart, abf: boolean) {
  if (abf) chartAbfSolve(chart)
  let id = 0
  for (let v = chart.verts; v; v = v.nextlink) v.id = id++
  const outer = chartBoundaries(chart, true)
  const pins: { p1: PVert | null; p2: PVert | null } = { p1: null, p2: null }
  if (!(outer && chartSymmetryPins(chart, outer, pins))) chartExtremaVerts(chart, pins)
  chart.pin1 = pins.p1
  chart.pin2 = pins.p2
  chart.context = new LinearSolver(2 * chart.nfaces, 2 * chart.nverts, true)
}

function chartLscmSolve(chart: PChart): boolean {
  const ctx = chart.context!
  const pin1 = chart.pin1!
  const pin2 = chart.pin2!
  ctx.variableLock(2 * pin1.id)
  ctx.variableLock(2 * pin1.id + 1)
  ctx.variableLock(2 * pin2.id)
  ctx.variableLock(2 * pin2.id + 1)
  ctx.variableSet(2 * pin1.id, pin1.uv[0])
  ctx.variableSet(2 * pin1.id + 1, pin1.uv[1])
  ctx.variableSet(2 * pin2.id, pin2.uv[0])
  ctx.variableSet(2 * pin2.id + 1, pin2.uv[1])

  let up = 0
  let down = 0
  for (let fc = chart.faces; fc; fc = fc.nextlink) {
    const v1 = fc.edge.vert
    const v2 = fc.edge.next.vert
    const v3 = fc.edge.next.next.vert
    if (v1.flag & PVERT_PIN && v2.flag & PVERT_PIN && v3.flag & PVERT_PIN) {
      const area = faceUvAreaSigned(fc)
      if (area > 0) up = f(up + area)
      else down = f(down - area)
    }
  }
  const flip = down > up
  const alpha = chart.abfAlpha
  let ai = 0
  let row = 0
  for (let fc = chart.faces; fc; fc = fc.nextlink) {
    let v1 = fc.edge.vert
    let v2 = fc.edge.next.vert
    let v3 = fc.edge.next.next.vert
    let a1: number
    let a2: number
    let a3: number
    if (alpha) {
      a1 = alpha[ai++]
      a2 = alpha[ai++]
      a3 = alpha[ai++]
    } else {
      ;[a1, a2, a3] = faceAngles(fc)
    }
    if (flip) {
      ;[a2, a3] = [a3, a2]
      ;[v2, v3] = [v3, v2]
    }
    let s1 = Math.sin(a1)
    let s2 = Math.sin(a2)
    let s3 = Math.sin(a3)
    const smax = Math.max(s1, s2, s3)
    const shift = () => {
      ;[v1, v2, v3] = [v3, v1, v2]
      ;[a1, a2, a3] = [a3, a1, a2]
      ;[s1, s2, s3] = [s3, s1, s2]
    }
    if (s3 !== smax) {
      shift()
      if (s2 === smax) shift()
    }
    const ratio = s3 === 0 ? 1 : s2 / s3
    const cosine = Math.cos(a1) * ratio
    const sine = s1 * ratio
    ctx.matrixAdd(row, 2 * v1.id, cosine - 1)
    ctx.matrixAdd(row, 2 * v1.id + 1, -sine)
    ctx.matrixAdd(row, 2 * v2.id, -cosine)
    ctx.matrixAdd(row, 2 * v2.id + 1, sine)
    ctx.matrixAdd(row, 2 * v3.id, 1)
    row++
    ctx.matrixAdd(row, 2 * v1.id, sine)
    ctx.matrixAdd(row, 2 * v1.id + 1, cosine - 1)
    ctx.matrixAdd(row, 2 * v2.id, -sine)
    ctx.matrixAdd(row, 2 * v2.id + 1, -cosine)
    ctx.matrixAdd(row, 2 * v3.id + 1, 1)
    row++
  }
  if (ctx.solve()) {
    for (let v = chart.verts; v; v = v.nextlink) v.uv = [f(ctx.variableGet(2 * v.id)), f(ctx.variableGet(2 * v.id + 1))]
    return true
  }
  for (let v = chart.verts; v; v = v.nextlink) v.uv = [0, 0]
  return false
}

/* -------------------------------------------------------------------- */
/* Minimum area rotation */

function chartConvexHull(chart: PChart): { points: PVert[]; right: number } | null {
  const be = chartBoundaries(chart, true)
  if (!be) return null
  const pts: PVert[] = []
  let e = be
  do {
    pts.push(e.vert)
    e = boundaryEdgeNext(e)
  } while (e !== be)
  pts.sort((a, b) => (a.uv[0] < b.uv[0] ? -1 : a.uv[0] === b.uv[0] ? (a.uv[1] < b.uv[1] ? -1 : a.uv[1] === b.uv[1] ? 0 : 1) : 1))
  const U: PVert[] = []
  const L: PVert[] = []
  for (const p of pts) {
    while (U.length > 1 && pAreaSigned(U[U.length - 2].uv, p.uv, U[U.length - 1].uv) <= 0) U.pop()
    while (L.length > 1 && pAreaSigned(L[L.length - 2].uv, p.uv, L[L.length - 1].uv) >= 0) L.pop()
    U.push(p)
    L.push(p)
  }
  const out = U.slice()
  for (let i = L.length - 2; i > 0; i--) out.push(L[i])
  return { points: out, right: U.length - 1 }
}

function intersectLine2dDir(v1: readonly number[], dir1: readonly number[], v2: readonly number[], dir2: readonly number[]): number[] | null {
  const div = f(f(dir2[0] * dir1[1]) - f(dir2[1] * dir1[0]))
  if (div === 0) return null
  const l = f(f(f(f(v1[1] - v2[1]) * dir1[0]) - f(f(v1[0] - v2[0]) * dir1[1])) / div)
  return [f(v1[0] + f(l * dir2[0])), f(v1[1] + f(l * dir2[1]))]
}

function rectangleArea(p1: number[], dir: number[], p2: number[], p3: number[], p4: number[]): number {
  const ortho = [dir[1], -dir[0]]
  const c1 = intersectLine2dDir(p1, dir, p2, ortho)
  if (!c1) return 1e10
  const c2 = intersectLine2dDir(p1, dir, p4, ortho)
  if (!c2) return 1e10
  const c3 = intersectLine2dDir(p3, dir, p4, ortho)
  if (!c3) return 1e10
  return f(lenV2V2(c1, c2) * lenV2V2(c2, c3))
}

function chartMinimumAreaAngle(chart: PChart): number {
  const hull = chartConvexHull(chart)
  if (!hull) return 0
  const { points, right } = hull
  const n = points.length
  const angles = new Float32Array(n)
  let iMin = 0
  let iMax = 0
  let miny = f(1e10)
  let maxy = f(-1e10)
  for (let i = 0; i < n; i++) {
    const p1 = i === 0 ? points[n - 1] : points[i - 1]
    const p2 = points[i]
    const p3 = i === n - 1 ? points[0] : points[i + 1]
    angles[i] = f(F_PI - angleV2V2V2(p1.uv, p2.uv, p3.uv))
    if (points[i].uv[1] < miny) {
      miny = points[i].uv[1]
      iMin = i
    }
    if (points[i].uv[1] > maxy) {
      maxy = points[i].uv[1]
      iMax = i
    }
  }
  const idx = [0, iMax, right, iMin]
  const a = [0, 0, 0, 0]
  const pv = (k: number) => points[k].uv
  a[0] = angleV2V2V2(pv((idx[0] + 1) % n), pv(idx[0]), [pv(idx[0])[0], f(pv(idx[0])[1] + 1)])
  a[1] = angleV2V2V2(pv((idx[1] + 1) % n), pv(idx[1]), [f(pv(idx[1])[0] + 1), pv(idx[1])[1]])
  a[2] = angleV2V2V2(pv((idx[2] + 1) % n), pv(idx[2]), [pv(idx[2])[0], f(pv(idx[2])[1] - 1)])
  a[3] = angleV2V2V2(pv((idx[3] + 1) % n), pv(idx[3]), [f(pv(idx[3])[0] - 1), pv(idx[3])[1]])
  let rotated = 0
  let minarea = f(1e10)
  let minangle = 0
  const halfPi = f(Math.PI / 2)
  while (rotated <= halfPi) {
    let im = 0
    let mina = f(1e10)
    for (let i = 0; i < 4; i++) {
      if (a[i] < mina) {
        mina = a[i]
        im = i
      }
    }
    rotated = f(rotated + mina)
    const nextidx = (idx[im] + 1) % n
    a[im] = angles[nextidx]
    a[(im + 1) % 4] = f(a[(im + 1) % 4] - mina)
    a[(im + 2) % 4] = f(a[(im + 2) % 4] - mina)
    a[(im + 3) % 4] = f(a[(im + 3) % 4] - mina)
    const p1 = points[idx[im]].uv
    const p1n = points[nextidx].uv
    const p2 = points[idx[(im + 1) % 4]].uv
    const p3 = points[idx[(im + 2) % 4]].uv
    const p4 = points[idx[(im + 3) % 4]].uv
    let len = lenV2V2(p1, p1n)
    if (len > 0) {
      len = f(1 / len)
      const v = [f(f(p1n[0] - p1[0]) * len), f(f(p1n[1] - p1[1]) * len)]
      const area = rectangleArea(p1, v, p2, p3, p4)
      if (area < minarea) {
        minarea = area
        minangle = rotated
      }
    }
    idx[im] = nextidx
  }
  if (minangle > f(Math.PI / 4)) minangle = f(minangle - halfPi)
  return minangle
}

function chartRotateMinimumArea(chart: PChart) {
  const angle = chartMinimumAreaAngle(chart)
  const s = f(Math.sin(angle))
  const c = f(Math.cos(angle))
  for (let v = chart.verts; v; v = v.nextlink) {
    const u = v.uv[0]
    const w = v.uv[1]
    v.uv = [f(f(c * u) - f(s * w)), f(f(s * u) + f(c * w))]
  }
}
