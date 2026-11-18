/**
 * Port of BLI_polyfill_calc (blenlib/intern/polyfill_2d.cc, USE_CLIP_EVEN + USE_CLIP_SWEEP +
 * USE_CONVEX_SKIP; the kd-tree is replaced by the equivalent brute-force containment test)
 * and the n-gon branch of mesh_calc_tessellation_for_face (mesh_tessellate.cc).
 */
const f = Math.fround

const CONCAVE = -1
const TANGENTIAL = 0
const CONVEX = 1

interface PolyIndex {
  next: PolyIndex
  prev: PolyIndex
  index: number
  sign: number
}

function signum(a: number) {
  return a > 0 ? CONVEX : a === 0 ? TANGENTIAL : CONCAVE
}

function areaAlt2x(v1: number[], v2: number[], v3: number[]) {
  const d2x = f(v2[0] - v1[0])
  const d2y = f(v2[1] - v1[1])
  const d3x = f(v3[0] - v1[0])
  const d3y = f(v3[1] - v1[1])
  return f(f(d2x * d3y) - f(d3x * d2y))
}

function spanSign(v1: number[], v2: number[], v3: number[]) {
  return signum(areaAlt2x(v3, v2, v1))
}

/** Triangulates a 2D polygon (coords_sign = 1). Returns triangles of local vertex indices. */
export function polyfill2d(coords: number[][]): Array<[number, number, number]> {
  const n = coords.length
  const tris: Array<[number, number, number]> = []
  if (n < 3) return tris
  const indices: PolyIndex[] = coords.map((_, i) => ({ index: i, sign: 0 }) as PolyIndex)
  for (let i = 0; i < n; i += 1) {
    indices[i].next = indices[(i + 1) % n]
    indices[i].prev = indices[(i - 1 + n) % n]
  }
  let head = indices[0]
  let count = n
  let concave = 0
  const calcSign = (pi: PolyIndex) => {
    pi.sign = spanSign(coords[pi.prev.index], coords[pi.index], coords[pi.next.index])
  }
  for (const pi of indices) {
    calcSign(pi)
    if (pi.sign !== CONVEX) concave += 1
  }

  const earTipCheck = (tip: PolyIndex, accept: number) => {
    if (concave === 0) return true
    if (tip.sign !== accept) return false
    const v1 = coords[tip.prev.index]
    const v2 = coords[tip.index]
    const v3 = coords[tip.next.index]
    let checked = 0
    for (let cur = tip.next.next; cur !== tip.prev; cur = cur.next) {
      if (cur.sign !== CONVEX) {
        const v = coords[cur.index]
        if (spanSign(v3, v1, v) !== CONCAVE && spanSign(v1, v2, v) !== CONCAVE && spanSign(v2, v3, v) !== CONCAVE) {
          return false
        }
        checked += 1
        if (checked === concave) break
      }
    }
    return true
  }

  const earTipFind = (init: PolyIndex, reverse: boolean) => {
    for (let accept = CONVEX; accept >= TANGENTIAL; accept -= 1) {
      let ear = init
      for (let i = count; i > 0; i -= 1) {
        if (earTipCheck(ear, accept)) return ear
        ear = reverse ? ear.prev : ear.next
      }
    }
    let ear = init
    for (let i = count; i > 0; i -= 1) {
      if (ear.sign !== CONCAVE) return ear
      ear = ear.next
    }
    return ear
  }

  let earInit = head
  let reverse = false
  while (count > 3) {
    const ear = earTipFind(earInit, reverse)
    if (ear.sign !== CONVEX) concave -= 1
    const prev = ear.prev
    const next = ear.next
    tris.push([ear.prev.index, ear.index, ear.next.index])
    next.prev = prev
    prev.next = next
    if (head === ear) head = next
    count -= 1

    const signPrev = prev.sign
    const signNext = next.sign
    if (signPrev !== CONVEX) {
      calcSign(prev)
      if (prev.sign === CONVEX) concave -= 1
    }
    if (signNext !== CONVEX) {
      calcSign(next)
      if (next.sign === CONVEX) concave -= 1
    }
    earInit = reverse ? prev.prev : next.next
    if (earInit.sign !== CONVEX) {
      earInit = reverse ? earInit.prev : earInit.next
      reverse = !reverse
    }
  }
  if (count === 3) {
    tris.push([head.index, head.next.index, head.next.next.index])
  }
  return tris
}

/** N-gon tessellation of mesh_calc_tessellation_for_face (local corner indices). */
export function tessellateNgon(points: number[][]): Array<[number, number, number]> {
  const size = points.length
  const normal = [0, 0, 0]
  let prev = points[size - 1]
  for (const curr of points) {
    normal[0] += (prev[1] - curr[1]) * (prev[2] + curr[2])
    normal[1] += (prev[2] - curr[2]) * (prev[0] + curr[0])
    normal[2] += (prev[0] - curr[0]) * (prev[1] + curr[1])
    prev = curr
  }
  const len = Math.hypot(normal[0], normal[1], normal[2])
  const nrm = len > 0 ? normal.map((v) => f(v / len)) : [0, 0, 1]
  // axis_dominant_v3_to_m3_negate: rows (n1, n2) from ortho_basis(-normal).
  const n = [-nrm[0], -nrm[1], -nrm[2]]
  const lenSq = f(n[0] * n[0] + n[1] * n[1])
  let n1: number[]
  let n2: number[]
  if (lenSq > 1.1920929e-7) {
    const d = f(1 / Math.sqrt(lenSq))
    n1 = [f(n[1] * d), f(-n[0] * d), 0]
    n2 = [f(-n[2] * n1[1]), f(n[2] * n1[0]), f(n[0] * n1[1] - n[1] * n1[0])]
  } else {
    n1 = [n[2] < 0 ? -1 : 1, 0, 0]
    n2 = [0, 1, 0]
  }
  const projected = points.map((p) => [
    f(n1[0] * p[0] + n1[1] * p[1] + n1[2] * p[2]),
    f(n2[0] * p[0] + n2[1] * p[1] + n2[2] * p[2]),
  ])
  return polyfill2d(projected)
}
