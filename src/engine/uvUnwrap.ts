/**
 * UV Unwrap (node_geo_uv_unwrap.cc) approximation.
 *
 * Blender runs its parametrizer (ABF/LSCM/SLIM via geometry::uv_parametrizer_*), averages island
 * scale by 3D area and packs islands with margin and free rotation. This port:
 *   - splits selected faces into islands across seam edges,
 *   - flattens each island by projecting onto its area-weighted plane (exact for planar islands,
 *     an approximation of the conformal/angle-based solution for curved ones),
 *   - rotates each island to its minimum-area bounding rectangle,
 *   - keeps 3D scale (uv_parametrizer_average), shelf-packs the island boxes and scales the
 *     result into the unit square (the packing margin is ignored).
 */
import { cornerEdgesOf } from "./meshOps"
import type { GeoState, Vec3 } from "./types"

function faceRange(mesh: GeoState, face: number): [number, number] {
  const t = mesh.topology!
  const start = t.faceOffsets[face]
  const end = face + 1 < t.faceOffsets.length ? t.faceOffsets[face + 1] : t.cornerPointIndices.length
  return [start, end]
}

function hull2d(points: Array<[number, number]>): Array<[number, number]> {
  const pts = points.slice().sort((a, b) => (a[0] === b[0] ? a[1] - b[1] : a[0] - b[0]))
  const cross = (o: number[], a: number[], b: number[]) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
  const build = (list: Array<[number, number]>) => {
    const out: Array<[number, number]> = []
    for (const p of list) {
      while (out.length >= 2 && cross(out[out.length - 2], out[out.length - 1], p) <= 1e-12) out.pop()
      out.push(p)
    }
    return out
  }
  const lower = build(pts)
  const upper = build(pts.slice().reverse())
  return [...lower.slice(0, -1), ...upper.slice(0, -1)]
}

/** Returns per-corner UVs (x, y, 0) for the mesh. Unselected faces get (0, 0). */
export function unwrapUVs(mesh: GeoState, faceSelection: boolean[], seams: boolean[]): Float32Array {
  const topology = mesh.topology!
  const faceCount = topology.faceOffsets.length
  const cornerCount = topology.cornerPointIndices.length
  const out = new Float32Array(cornerCount * 3)
  const pos = mesh.domains.point.attributes.position.data
  const p = (v: number): Vec3 => [pos[v * 3], pos[v * 3 + 1], pos[v * 3 + 2]]
  const cornerEdges = cornerEdgesOf(mesh)

  // Islands: faces connected through non-seam edges.
  const parent = Array.from({ length: faceCount }, (_, i) => i)
  const find = (x: number): number => (parent[x] === x ? x : (parent[x] = find(parent[x])))
  const edgeFace = new Map<number, number>()
  for (let f = 0; f < faceCount; f += 1) {
    if (!faceSelection[f]) continue
    const [start, end] = faceRange(mesh, f)
    for (let c = start; c < end; c += 1) {
      const e = cornerEdges[c]
      if (seams[e]) continue
      const other = edgeFace.get(e)
      if (other === undefined) edgeFace.set(e, f)
      else parent[find(f)] = find(other)
    }
  }
  const islands = new Map<number, number[]>()
  for (let f = 0; f < faceCount; f += 1) {
    if (!faceSelection[f]) continue
    const root = find(f)
    if (!islands.has(root)) islands.set(root, [])
    islands.get(root)!.push(f)
  }

  interface Island {
    corners: number[]
    uv: Array<[number, number]>
    width: number
    height: number
  }
  const placed: Island[] = []
  for (const faces of islands.values()) {
    const normal: Vec3 = [0, 0, 0]
    let origin: Vec3 | null = null
    const corners: number[] = []
    for (const f of faces) {
      const [start, end] = faceRange(mesh, f)
      const verts = Array.from(topology.cornerPointIndices.subarray(start, end))
      for (let k = 0; k < verts.length; k += 1) {
        const a = p(verts[k])
        const b = p(verts[(k + 1) % verts.length])
        normal[0] += (a[1] - b[1]) * (a[2] + b[2])
        normal[1] += (a[2] - b[2]) * (a[0] + b[0])
        normal[2] += (a[0] - b[0]) * (a[1] + b[1])
      }
      origin = origin ?? p(verts[0])
      for (let c = start; c < end; c += 1) corners.push(c)
    }
    const len = Math.hypot(...normal) || 1
    const n: Vec3 = [normal[0] / len, normal[1] / len, normal[2] / len]
    const ref: Vec3 = Math.abs(n[2]) < 0.9 ? [0, 0, 1] : [1, 0, 0]
    let e1: Vec3 = [ref[1] * n[2] - ref[2] * n[1], ref[2] * n[0] - ref[0] * n[2], ref[0] * n[1] - ref[1] * n[0]]
    const l1 = Math.hypot(...e1) || 1
    e1 = [e1[0] / l1, e1[1] / l1, e1[2] / l1]
    const e2: Vec3 = [n[1] * e1[2] - n[2] * e1[1], n[2] * e1[0] - n[0] * e1[2], n[0] * e1[1] - n[1] * e1[0]]
    const o = origin ?? [0, 0, 0]
    let uv = corners.map((c) => {
      const q = p(topology.cornerPointIndices[c])
      const d = [q[0] - o[0], q[1] - o[1], q[2] - o[2]]
      return [d[0] * e1[0] + d[1] * e1[1] + d[2] * e1[2], d[0] * e2[0] + d[1] * e2[1] + d[2] * e2[2]] as [number, number]
    })
    // Minimum-area bounding rectangle (free rotation while packing).
    const hull = hull2d(uv)
    let best = { area: Infinity, angle: 0 }
    for (let i = 0; i < hull.length; i += 1) {
      const a = hull[i]
      const b = hull[(i + 1) % hull.length]
      const angle = Math.atan2(b[1] - a[1], b[0] - a[0])
      const c = Math.cos(-angle)
      const s = Math.sin(-angle)
      let minX = Infinity
      let maxX = -Infinity
      let minY = Infinity
      let maxY = -Infinity
      for (const q of hull) {
        const x = q[0] * c - q[1] * s
        const y = q[0] * s + q[1] * c
        minX = Math.min(minX, x)
        maxX = Math.max(maxX, x)
        minY = Math.min(minY, y)
        maxY = Math.max(maxY, y)
      }
      const area = (maxX - minX) * (maxY - minY)
      if (area < best.area - 1e-9) best = { area, angle }
    }
    const c = Math.cos(-best.angle)
    const s = Math.sin(-best.angle)
    uv = uv.map((q) => [q[0] * c - q[1] * s, q[0] * s + q[1] * c] as [number, number])
    const minX = Math.min(...uv.map((q) => q[0]))
    const minY = Math.min(...uv.map((q) => q[1]))
    uv = uv.map((q) => [q[0] - minX, q[1] - minY] as [number, number])
    placed.push({
      corners,
      uv,
      width: Math.max(...uv.map((q) => q[0])),
      height: Math.max(...uv.map((q) => q[1])),
    })
  }
  if (placed.length === 0) return out

  // Shelf packing of the island boxes.
  const totalArea = placed.reduce((sum, island) => sum + island.width * island.height, 0)
  const rowWidth = Math.max(Math.sqrt(totalArea), ...placed.map((island) => island.width))
  const order = placed.slice().sort((a, b) => b.height - a.height)
  let x = 0
  let y = 0
  let rowHeight = 0
  let extentX = 0
  let extentY = 0
  const offsets = new Map<Island, [number, number]>()
  for (const island of order) {
    if (x > 0 && x + island.width > rowWidth + 1e-9) {
      y += rowHeight
      x = 0
      rowHeight = 0
    }
    offsets.set(island, [x, y])
    x += island.width
    rowHeight = Math.max(rowHeight, island.height)
    extentX = Math.max(extentX, x)
    extentY = Math.max(extentY, y + island.height)
  }
  const scale = 1 / Math.max(extentX, extentY, 1e-12)
  for (const island of placed) {
    const [ox, oy] = offsets.get(island)!
    island.corners.forEach((corner, k) => {
      out[corner * 3] = (island.uv[k][0] + ox) * scale
      out[corner * 3 + 1] = (island.uv[k][1] + oy) * scale
    })
  }
  return out
}
