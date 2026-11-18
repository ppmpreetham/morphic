/**
 * Merge by Distance, Dual Mesh and Convex Hull, following Blender's node semantics.
 */
import { Vector3 } from "three"
import { ConvexHull } from "three/examples/jsm/math/ConvexHull.js"
import { createEmptyGeoState } from "./geo"
import { buildMesh, geometryComponents, realizeAll } from "./mesh"
import { facesOf, gatherDomain, positionsOf } from "./meshOps"
import type { GeoState, Vec3 } from "./types"

/**
 * BLI_kdtree_3d_calc_duplicates_fast semantics: walk vertices in index order; each
 * still-unassigned vertex claims every unassigned vertex within `distance`.
 * Returns the cluster target (lowest index) for every vertex.
 */
function clusterByDistance(positions: Vec3[], selection: boolean[], distance: number): Int32Array {
  const target = Int32Array.from({ length: positions.length }, (_, i) => i)
  const assigned = new Uint8Array(positions.length)
  if (distance <= 0) return target
  const cell = (p: Vec3) => p.map((v) => Math.floor(v / distance))
  const grid = new Map<string, number[]>()
  positions.forEach((p, i) => {
    if (!selection[i]) return
    const key = cell(p).join(",")
    const bucket = grid.get(key)
    if (bucket) bucket.push(i)
    else grid.set(key, [i])
  })
  const d2 = distance * distance
  for (let i = 0; i < positions.length; i += 1) {
    if (!selection[i] || assigned[i]) continue
    assigned[i] = 1
    const [cx, cy, cz] = cell(positions[i])
    for (let dx = -1; dx <= 1; dx += 1)
      for (let dy = -1; dy <= 1; dy += 1)
        for (let dz = -1; dz <= 1; dz += 1)
          for (const j of grid.get(`${cx + dx},${cy + dy},${cz + dz}`) ?? []) {
            if (assigned[j]) continue
            const p = positions[j]
            const q = positions[i]
            if ((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 + (p[2] - q[2]) ** 2 <= d2) {
              assigned[j] = 1
              target[j] = i
            }
          }
  }
  return target
}

export function mergeByDistanceBlender(geometry: GeoState, selection: boolean[], distance: number): GeoState {
  if (geometry.kind !== "mesh" && geometry.kind !== "points") return geometry
  const positions = positionsOf(geometry)
  const target = clusterByDistance(positions, selection, distance)

  // Surviving vertices keep index order; merged positions are cluster centroids.
  const newIndex = new Int32Array(positions.length).fill(-1)
  const survivors: number[] = []
  positions.forEach((_, i) => {
    if (target[i] === i) {
      newIndex[i] = survivors.length
      survivors.push(i)
    }
  })
  const sums = survivors.map(() => [0, 0, 0, 0])
  positions.forEach((p, i) => {
    const s = sums[newIndex[target[i]]]
    s[0] += p[0]
    s[1] += p[1]
    s[2] += p[2]
    s[3] += 1
  })
  const merged = new Float32Array(survivors.length * 3)
  sums.forEach(([x, y, z, n], i) => merged.set([x / n, y / n, z / n], i * 3))
  const remap = (v: number) => newIndex[target[v]]

  if (geometry.kind === "points") {
    const result = createEmptyGeoState(geometry.label)
    result.kind = "points"
    gatherDomain(result, geometry, "point", survivors)
    result.domains.point.attributes.position.data.set(merged)
    return result
  }

  const topology = geometry.topology!
  const edgeSeen = new Set<number>()
  const edges: number[] = []
  const edgeSources: number[] = []
  for (let e = 0; e < topology.edgePointIndices.length / 2; e += 1) {
    const a = remap(topology.edgePointIndices[e * 2])
    const b = remap(topology.edgePointIndices[e * 2 + 1])
    const key = a < b ? a * 0x100000000 + b : b * 0x100000000 + a
    if (a === b || edgeSeen.has(key)) continue
    edgeSeen.add(key)
    edges.push(a, b)
    edgeSources.push(e)
  }
  const faceSizes: number[] = []
  const cornerVerts: number[] = []
  const faceSources: number[] = []
  const cornerSources: number[] = []
  facesOf(geometry).forEach((face, f) => {
    const start = topology.faceOffsets[f]
    const verts: number[] = []
    const corners: number[] = []
    face.forEach((v, k) => {
      const mapped = remap(v)
      if (verts.length > 0 && verts[verts.length - 1] === mapped) return
      verts.push(mapped)
      corners.push(start + k)
    })
    while (verts.length > 1 && verts[0] === verts[verts.length - 1]) {
      verts.pop()
      corners.pop()
    }
    if (new Set(verts).size < 3) return
    faceSizes.push(verts.length)
    cornerVerts.push(...verts)
    faceSources.push(f)
    cornerSources.push(...corners)
  })
  const result = buildMesh(geometry.label, { positions: merged, edges, faceSizes, cornerVerts })
  gatherDomain(result, geometry, "point", survivors)
  result.domains.point.attributes.position.data.set(merged)
  if (result.domains.edge.count === edgeSources.length) gatherDomain(result, geometry, "edge", edgeSources)
  gatherDomain(result, geometry, "face", faceSources)
  gatherDomain(result, geometry, "corner", cornerSources)
  result.metadata = { ...geometry.metadata }
  return result
}

/**
 * Dual Mesh: one vertex per face (its center), one face per interior vertex built
 * by walking the faces around it, one edge per interior edge.
 */
export function dualMeshBlender(mesh: GeoState): GeoState {
  if (mesh.kind !== "mesh" || !mesh.topology) return mesh
  const positions = positionsOf(mesh)
  const faces = facesOf(mesh)
  const centers = faces.map((face) => {
    const c: Vec3 = [0, 0, 0]
    for (const v of face) for (let k = 0; k < 3; k += 1) c[k] += positions[v][k] / face.length
    return c
  })
  // Directed half-edge a->b -> face containing it.
  const halfEdgeFace = new Map<string, number>()
  faces.forEach((face, f) => {
    for (let i = 0; i < face.length; i += 1) halfEdgeFace.set(`${face[i]}>${face[(i + 1) % face.length]}`, f)
  })
  const vertFaces: number[][] = positions.map(() => [])
  faces.forEach((face, f) => face.forEach((v) => vertFaces[v].push(f)))

  const faceSizes: number[] = []
  const cornerVerts: number[] = []
  positions.forEach((_, v) => {
    const incident = vertFaces[v]
    if (incident.length < 3) return
    // Walk around v: in face f, take the edge (prev -> v); the next face is the one
    // containing the opposite half-edge (v -> prev).
    const ring: number[] = []
    let face = incident[0]
    for (let guard = 0; guard <= incident.length; guard += 1) {
      ring.push(face)
      const verts = faces[face]
      const i = verts.indexOf(v)
      const prev = verts[(i - 1 + verts.length) % verts.length]
      const next = halfEdgeFace.get(`${v}>${prev}`)
      if (next === undefined) return // boundary vertex: no dual face
      if (next === incident[0]) break
      face = next
    }
    if (ring.length !== incident.length) return
    faceSizes.push(ring.length)
    cornerVerts.push(...ring.reverse())
  })
  return buildMesh(`${mesh.label} Dual`, { positions: centers.flat(), faceSizes, cornerVerts })
}

/** Convex Hull of all positions of every component (triangulated, like BMesh's hull). */
export function convexHullBlender(geometry: GeoState): GeoState {
  const points: Vec3[] = []
  for (const component of geometryComponents(realizeAll(geometry))) {
    points.push(...positionsOf(component))
  }
  return convexHullFromPoints(points, `${geometry.label} Hull`)
}

/** Planar point sets: Bullet's hull is the 2D hull as two opposite faces. */
function planarHull(points: Vec3[], label: string): GeoState | null {
  const a = points[0]
  let normal: Vec3 | null = null
  for (let i = 1; i < points.length && !normal; i += 1) {
    for (let j = i + 1; j < points.length && !normal; j += 1) {
      const u: Vec3 = [points[i][0] - a[0], points[i][1] - a[1], points[i][2] - a[2]]
      const v: Vec3 = [points[j][0] - a[0], points[j][1] - a[1], points[j][2] - a[2]]
      const n: Vec3 = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]
      const len = Math.hypot(n[0], n[1], n[2])
      if (len > 1e-6) normal = [n[0] / len, n[1] / len, n[2] / len]
    }
  }
  if (!normal) return null
  const n = normal
  const scale = Math.max(1e-6, ...points.map((p) => Math.hypot(p[0] - a[0], p[1] - a[1], p[2] - a[2])))
  for (const p of points) {
    if (Math.abs((p[0] - a[0]) * n[0] + (p[1] - a[1]) * n[1] + (p[2] - a[2]) * n[2]) > 1e-5 * scale) return null
  }
  const ref: Vec3 = Math.abs(n[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0]
  const e1raw: Vec3 = [n[1] * ref[2] - n[2] * ref[1], n[2] * ref[0] - n[0] * ref[2], n[0] * ref[1] - n[1] * ref[0]]
  const l1 = Math.hypot(...e1raw)
  const e1: Vec3 = [e1raw[0] / l1, e1raw[1] / l1, e1raw[2] / l1]
  const e2: Vec3 = [n[1] * e1[2] - n[2] * e1[1], n[2] * e1[0] - n[0] * e1[2], n[0] * e1[1] - n[1] * e1[0]]
  type P = { i: number; x: number; y: number }
  const uv: P[] = points.map((p, i) => {
    const d = [p[0] - a[0], p[1] - a[1], p[2] - a[2]]
    return { i, x: d[0] * e1[0] + d[1] * e1[1] + d[2] * e1[2], y: d[0] * e2[0] + d[1] * e2[1] + d[2] * e2[2] }
  })
  uv.sort((p, q) => (p.x === q.x ? p.y - q.y : p.x - q.x))
  const crossZ = (o: P, p: P, q: P) => (p.x - o.x) * (q.y - o.y) - (p.y - o.y) * (q.x - o.x)
  const eps = 1e-9 * scale * scale
  const chain = (list: P[]) => {
    const out: P[] = []
    for (const p of list) {
      while (out.length >= 2 && crossZ(out[out.length - 2], out[out.length - 1], p) <= eps) out.pop()
      out.push(p)
    }
    return out
  }
  const lower = chain(uv)
  const upper = chain(uv.slice().reverse())
  const ring = [...lower.slice(0, -1), ...upper.slice(0, -1)].map((p) => p.i)
  if (ring.length < 3) return null
  const positions = ring.flatMap((i) => points[i])
  const front = ring.map((_, k) => k)
  const back = front.slice().reverse()
  return buildMesh(label, { positions, faceSizes: [front.length, back.length], cornerVerts: [...front, ...back] })
}

/** Bullet-style convex hull of a point set (non-planar sets use three's quickhull). */
export function convexHullFromPoints(points: Vec3[], label: string): GeoState {
  if (points.length < 4) return createEmptyGeoState(label)
  const planar = planarHull(points, label)
  if (planar) return planar
  const geometry = { label: label.replace(/ Hull$/, "") }
  const hull = new ConvexHull().setFromPoints(points.map((p) => new Vector3(...p)))
  const indexOf = new Map<Vector3, number>()
  const positions: number[] = []
  const cornerVerts: number[] = []
  for (const face of hull.faces) {
    let edge = face.edge
    const tri: number[] = []
    do {
      const point = edge.head().point
      let index = indexOf.get(point)
      if (index === undefined) {
        index = positions.length / 3
        indexOf.set(point, index)
        positions.push(point.x, point.y, point.z)
      }
      tri.push(index)
      edge = edge.next
    } while (edge !== face.edge)
    for (let k = 1; k + 1 < tri.length; k += 1) cornerVerts.push(tri[0], tri[k], tri[k + 1])
  }
  return buildMesh(`${geometry.label} Hull`, {
    positions,
    faceSizes: new Array(cornerVerts.length / 3).fill(3),
    cornerVerts,
  })
}

// ---------------------------------------------------------------------------
// KD-tree duplicates (BLI_kdtree.hh: kdtree_balance + kdtree_calc_duplicates_fast)
// ---------------------------------------------------------------------------

interface KdNode {
  index: number
  co: Vec3
  d: number
  left: number
  right: number
}

function kdBalance(nodes: KdNode[], start: number, len: number, axis: number): number {
  if (len <= 0) return -1
  if (len === 1) return start
  let left = 0
  let right = len - 1
  const median = Math.floor(len / 2)
  const at = (k: number) => nodes[start + k]
  const swap = (a: number, b: number) => {
    const t = nodes[start + a]
    nodes[start + a] = nodes[start + b]
    nodes[start + b] = t
  }
  while (right > left) {
    const co = at(right).co[axis]
    let i = left - 1
    let j = right
    for (;;) {
      while (at(++i).co[axis] < co) {
        /* pass */
      }
      while (at(--j).co[axis] > co && j > left) {
        /* pass */
      }
      if (i >= j) break
      swap(i, j)
    }
    swap(i, right)
    if (i >= median) right = i - 1
    if (i <= median) left = i + 1
  }
  const node = at(median)
  node.d = axis
  const next = (axis + 1) % 3
  node.left = kdBalance(nodes, start, median, next)
  node.right = kdBalance(nodes, start + median + 1, len - (median + 1), next)
  return start + median
}

/**
 * kdtree_calc_duplicates_fast over `positions` (tree indices are positions' indices).
 * Returns duplicates[i] = target index, i (kept target) or -1 (untouched).
 */
export function kdtreeCalcDuplicatesFast(positions: Vec3[], range: number, useIndexOrder: boolean): Int32Array {
  const f = Math.fround
  const nodes: KdNode[] = positions.map((p, index) => ({ index, co: [f(p[0]), f(p[1]), f(p[2])], d: 0, left: -1, right: -1 }))
  const root = kdBalance(nodes, 0, nodes.length, 0)
  const duplicates = new Int32Array(positions.length).fill(-1)
  const rangeSq = f(range * range)
  let found = 0
  const search = (searchIndex: number, co: Vec3, i: number) => {
    const node = nodes[i]
    if (co[node.d] + range <= node.co[node.d]) {
      if (node.left !== -1) search(searchIndex, co, node.left)
    } else if (co[node.d] - range >= node.co[node.d]) {
      if (node.right !== -1) search(searchIndex, co, node.right)
    } else {
      if (searchIndex !== node.index && duplicates[node.index] === -1) {
        const dx = node.co[0] - co[0]
        const dy = node.co[1] - co[1]
        const dz = node.co[2] - co[2]
        if (f(dx * dx + dy * dy + dz * dz) <= rangeSq) {
          duplicates[node.index] = searchIndex
          found += 1
        }
      }
      if (node.left !== -1) search(searchIndex, co, node.left)
      if (node.right !== -1) search(searchIndex, co, node.right)
    }
  }
  if (root < 0) return duplicates
  const order = useIndexOrder ? nodes.slice().sort((a, b) => a.index - b.index) : nodes
  for (const node of order) {
    const index = node.index
    if (duplicates[index] === -1 || duplicates[index] === index) {
      const before = found
      search(index, node.co, root)
      if (found !== before) duplicates[index] = index
    }
  }
  return duplicates
}

/** geometry::point_merge_by_distance: merged attributes are averaged over each group. */
export function mergePointCloudByDistance(points: GeoState, selection: boolean[], distance: number): GeoState {
  const positions = positionsOf(points)
  const selected: number[] = []
  selection.forEach((s, i) => {
    if (s) selected.push(i)
  })
  const dup = kdtreeCalcDuplicatesFast(selected.map((i) => positions[i]), distance, false)
  const mergeIndices = positions.map((_, i) => i)
  selected.forEach((src, pos) => {
    if (dup[pos] !== -1) mergeIndices[src] = selected[dup[pos]]
  })
  let merged = 0
  const srcToDst = new Int32Array(positions.length)
  for (let i = 0; i < positions.length; i += 1) {
    srcToDst[i] = i - merged
    if (mergeIndices[i] !== i) merged += 1
  }
  const dstSize = positions.length - merged
  const groups: number[][] = Array.from({ length: dstSize }, () => [])
  for (let i = 0; i < positions.length; i += 1) groups[srcToDst[mergeIndices[i]]].push(i)
  const result = createEmptyGeoState(points.label)
  result.kind = "points"
  result.metadata = { ...points.metadata, captured: points.metadata.captured.slice(), sourceNodes: points.metadata.sourceNodes.slice() }
  result.domains.point.count = dstSize
  for (const [name, attribute] of Object.entries(points.domains.point.attributes)) {
    const size = attribute.itemSize
    const data = new (attribute.data.constructor as { new (n: number): Float32Array })(dstSize * size)
    groups.forEach((group, g) => {
      if (name === "id" || attribute.kind === "bool") {
        for (let c = 0; c < size; c += 1) data[g * size + c] = attribute.data[group[0] * size + c]
        if (attribute.kind === "bool" && name !== "id") data[g] = group.some((i) => attribute.data[i]) ? 1 : 0
        return
      }
      for (let c = 0; c < size; c += 1) {
        let sum = 0
        for (const i of group) sum += Number(attribute.data[i * size + c])
        const mean = sum / group.length
        data[g * size + c] = attribute.kind === "int" ? Math.round(mean) : mean
      }
    })
    result.domains.point.attributes[name] = { ...attribute, data }
  }
  return result
}
