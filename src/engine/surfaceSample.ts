/**
 * Mesh surface queries used by the sampling nodes (nearest element, nearest surface point,
 * ray casts, reverse UV lookup). Mirrors Blender's BVH callbacks (bvhutils.cc) with brute-force
 * searches over the same primitives (mesh corner triangles, edges, vertices).
 */
import { meshCornerTris } from "./blender/noise"
import { getMeshMaps } from "./domainAdapt"
import { tessellateNgon } from "./blender/polyfill"
import type { GeoState, NumericArray, Vec3 } from "./types"

export interface MeshTris {
  /** Corner indices of each triangle. */
  tris: Array<[number, number, number]>
  triFaces: number[]
}

const trisCache = new WeakMap<GeoState, MeshTris>()

/** Mesh::corner_tris() (exact for triangles and quads; n-gons use the engine's triangulation). */
export function meshTris(state: GeoState): MeshTris {
  const cached = trisCache.get(state)
  if (cached) return cached
  const maps = getMeshMaps(state)
  const out: MeshTris = { tris: [], triFaces: [] }
  if (maps) {
    const positions = state.domains.point.attributes.position?.data
    const vertPositions: number[][] = []
    for (let v = 0; v < maps.vertCount; v += 1) vertPositions.push(vertPos(positions, v))
    const faces: number[][] = []
    for (let f = 0; f < maps.faceCount; f += 1) {
      const list: number[] = []
      for (let c = maps.faceStart[f]; c < maps.faceStart[f + 1]; c += 1) list.push(maps.cornerVert[c])
      faces.push(list)
    }
    const small = meshCornerTris(vertPositions, faces)
    let si = 0
    for (let f = 0; f < maps.faceCount; f += 1) {
      const size = maps.faceStart[f + 1] - maps.faceStart[f]
      while (si < small.triFaces.length && small.triFaces[si] === f) {
        if (size <= 4) {
          const t = small.cornerTris[si]
          out.tris.push([t[0], t[1], t[2]])
          out.triFaces.push(f)
        }
        si += 1
      }
      if (size > 4) {
        const start = maps.faceStart[f]
        for (const t of tessellateNgon(faces[f].map((v) => vertPositions[v]))) {
          out.tris.push([start + t[0], start + t[1], start + t[2]])
          out.triFaces.push(f)
        }
      }
    }
  }
  trisCache.set(state, out)
  return out
}

export function vertPos(data: NumericArray | undefined, i: number): Vec3 {
  if (!data) return [0, 0, 0]
  return [Number(data[i * 3] ?? 0), Number(data[i * 3 + 1] ?? 0), Number(data[i * 3 + 2] ?? 0)]
}

const sub = (a: Vec3, b: Vec3): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
const dot = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
const cross = (a: Vec3, b: Vec3): Vec3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
const madd = (a: Vec3, b: Vec3, s: number): Vec3 => [a[0] + b[0] * s, a[1] + b[1] * s, a[2] + b[2] * s]
export const distSq = (a: Vec3, b: Vec3) => (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2

/** closest_on_tri_to_point_v3 (Real-Time Collision Detection 5.1.5). */
export function closestOnTri(p: Vec3, a: Vec3, b: Vec3, c: Vec3): Vec3 {
  const ab = sub(b, a)
  const ac = sub(c, a)
  const ap = sub(p, a)
  const d1 = dot(ab, ap)
  const d2 = dot(ac, ap)
  if (d1 <= 0 && d2 <= 0) return a
  const bp = sub(p, b)
  const d3 = dot(ab, bp)
  const d4 = dot(ac, bp)
  if (d3 >= 0 && d4 <= d3) return b
  const vc = d1 * d4 - d3 * d2
  if (vc <= 0 && d1 >= 0 && d3 <= 0) return madd(a, ab, d1 / (d1 - d3))
  const cp = sub(p, c)
  const d5 = dot(ab, cp)
  const d6 = dot(ac, cp)
  if (d6 >= 0 && d5 <= d6) return c
  const vb = d5 * d2 - d1 * d6
  if (vb <= 0 && d2 >= 0 && d6 <= 0) return madd(a, ac, d2 / (d2 - d6))
  const va = d3 * d6 - d5 * d4
  if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) {
    return madd(b, sub(c, b), (d4 - d3) / (d4 - d3 + (d5 - d6)))
  }
  const denom = 1 / (va + vb + vc)
  const v = vb * denom
  const w = vc * denom
  return madd(madd(a, ab, v), ac, w)
}

export function closestOnSegment(p: Vec3, a: Vec3, b: Vec3): Vec3 {
  const ab = sub(b, a)
  const len = dot(ab, ab)
  if (len === 0) return a
  const t = Math.min(1, Math.max(0, dot(sub(p, a), ab) / len))
  return madd(a, ab, t)
}

/** interp_weights_tri_v3: barycentric weights of `p` (projected) in triangle (a, b, c). */
export function triWeights(p: Vec3, a: Vec3, b: Vec3, c: Vec3): Vec3 {
  const n = cross(sub(b, a), sub(c, a))
  const w0 = dot(n, cross(sub(b, p), sub(c, p)))
  const w1 = dot(n, cross(sub(c, p), sub(a, p)))
  const w2 = dot(n, cross(sub(a, p), sub(b, p)))
  const total = w0 + w1 + w2
  if (total === 0) return [1 / 3, 1 / 3, 1 / 3]
  return [w0 / total, w1 / total, w2 / total]
}

/** isect_ray_tri_epsilon_v3 (two-sided Moller-Trumbore); returns the ray distance or -1. */
export function rayTri(origin: Vec3, dir: Vec3, v0: Vec3, v1: Vec3, v2: Vec3): number {
  const eps = 1.1920929e-7
  const e1 = sub(v1, v0)
  const e2 = sub(v2, v0)
  const p = cross(dir, e2)
  const a = dot(e1, p)
  if (a === 0) return -1
  const f = 1 / a
  const s = sub(origin, v0)
  const u = f * dot(s, p)
  if (u < -eps || u > 1 + eps) return -1
  const q = cross(s, e1)
  const v = f * dot(dir, q)
  if (v < -eps || u + v > 1 + eps) return -1
  const t = f * dot(e2, q)
  return t >= 0 ? t : -1
}

/** normal_tri_v3 */
export function triNormal(v1: Vec3, v2: Vec3, v3: Vec3): Vec3 {
  const n = cross(sub(v1, v2), sub(v2, v3))
  const len = Math.hypot(n[0], n[1], n[2])
  return len > 0 ? [n[0] / len, n[1] / len, n[2] / len] : [0, 0, 0]
}

export interface NearestHit {
  index: number
  position: Vec3
  distSq: number
}

/** Nearest triangle of the given subset (all when `subset` is null). */
export function nearestTri(state: GeoState, p: Vec3, faceFilter?: (face: number) => boolean): NearestHit | null {
  const { tris, triFaces } = meshTris(state)
  const maps = getMeshMaps(state)!
  const positions = state.domains.point.attributes.position?.data
  let best: NearestHit | null = null
  for (let t = 0; t < tris.length; t += 1) {
    if (faceFilter && !faceFilter(triFaces[t])) continue
    const [c0, c1, c2] = tris[t]
    const q = closestOnTri(p, vertPos(positions, maps.cornerVert[c0]), vertPos(positions, maps.cornerVert[c1]), vertPos(positions, maps.cornerVert[c2]))
    const d = distSq(p, q)
    if (!best || d < best.distSq) best = { index: t, position: q, distSq: d }
  }
  return best
}

export function nearestEdge(state: GeoState, p: Vec3, filter?: (edge: number) => boolean): NearestHit | null {
  const maps = getMeshMaps(state)
  if (!maps) return null
  const positions = state.domains.point.attributes.position?.data
  let best: NearestHit | null = null
  for (let e = 0; e < maps.edgeCount; e += 1) {
    if (filter && !filter(e)) continue
    const q = closestOnSegment(p, vertPos(positions, maps.edgeVerts[e * 2]), vertPos(positions, maps.edgeVerts[e * 2 + 1]))
    const d = distSq(p, q)
    if (!best || d < best.distSq) best = { index: e, position: q, distSq: d }
  }
  return best
}

export function nearestPoint(state: GeoState, p: Vec3, filter?: (point: number) => boolean): NearestHit | null {
  const positions = state.domains.point.attributes.position?.data
  let best: NearestHit | null = null
  for (let i = 0; i < state.domains.point.count; i += 1) {
    if (filter && !filter(i)) continue
    const q = vertPos(positions, i)
    const d = distSq(p, q)
    if (!best || d < best.distSq) best = { index: i, position: q, distSq: d }
  }
  return best
}

export interface RayHit {
  tri: number
  distance: number
  position: Vec3
  normal: Vec3
}

export function raycastMesh(state: GeoState, origin: Vec3, dir: Vec3, maxDistance: number): RayHit | null {
  const { tris } = meshTris(state)
  const maps = getMeshMaps(state)
  if (!maps) return null
  const positions = state.domains.point.attributes.position?.data
  let best: RayHit | null = null
  let limit = maxDistance
  for (let t = 0; t < tris.length; t += 1) {
    const v = tris[t].map((c) => vertPos(positions, maps.cornerVert[c])) as [Vec3, Vec3, Vec3]
    const d = rayTri(origin, dir, v[0], v[1], v[2])
    if (d >= 0 && d < limit) {
      limit = d
      best = { tri: t, distance: d, position: madd(origin, dir, d), normal: triNormal(v[0], v[1], v[2]) }
    }
  }
  return best
}

/** Barycentric weights of `p` in triangle `tri` of the mesh. */
export function triangleWeights(state: GeoState, tri: number, p: Vec3): Vec3 {
  const maps = getMeshMaps(state)!
  const positions = state.domains.point.attributes.position?.data
  const corners = meshTris(state).tris[tri]
  const v = corners.map((c) => vertPos(positions, maps.cornerVert[c])) as [Vec3, Vec3, Vec3]
  return triWeights(p, v[0], v[1], v[2])
}

/** Corner of triangle `tri` nearest to `p` (sample_nearest_corner). */
export function nearestTriCorner(state: GeoState, tri: number, p: Vec3): number {
  const maps = getMeshMaps(state)!
  const positions = state.domains.point.attributes.position?.data
  const corners = meshTris(state).tris[tri]
  let best = corners[0]
  let bestD = Infinity
  for (const c of corners) {
    const d = distSq(p, vertPos(positions, maps.cornerVert[c]))
    if (d < bestD) {
      bestD = d
      best = c
    }
  }
  return best
}
