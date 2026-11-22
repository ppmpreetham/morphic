/**
 * Float-exact vertex positions of Blender's Ico Sphere primitive (bmo_create_icosphere_exec):
 * the base icosahedron scaled by `radius / 200`, then bmo_subdivide_edges_exec with
 * `cuts = 2^(s-1) - 1`, grid fill and `use_sphere`:
 * - BM_edge_split places the cuts of a base edge by a chain of float lerps starting at the
 *   edge's `v1` (edge orientation comes from the order the base faces created the edges);
 * - alter_co moves every cut vertex and the base corners onto the sphere (normalize_v3_length
 *   in float), and these sphere positions are copied back before the grid fill runs;
 * - tri_3edge_subdivide places inner vertices by the same lerp chain along rows that run from
 *   the c2->c0 edge to the c2->c1 edge (between already-normalized cut positions), then
 *   normalizes them as well.
 * Positions are addressed by lattice coordinate (base face, i along c0->c1, j along c0->c2).
 */

const f = Math.fround

type V3 = [number, number, number]

/** Repeated BM_edge_split(e, e->v1, fac) with subdivide_edge_num factors. */
function lerpChain(from: V3, to: V3, totalCuts: number): V3[] {
  const out: V3[] = [from]
  let current = from
  for (let cur = 0; cur < totalCuts; cur += 1) {
    const fac = f(1 / (totalCuts + 1 - cur))
    current = [
      f(current[0] + f(f(to[0] - current[0]) * fac)),
      f(current[1] + f(f(to[1] - current[1]) * fac)),
      f(current[2] + f(f(to[2] - current[2]) * fac)),
    ]
    out.push(current)
  }
  out.push(to)
  return out
}

/** normalize_v3_length (float). */
function normalizeLength(a: V3, unitLength: number): V3 {
  let d = f(f(f(a[0] * a[0]) + f(a[1] * a[1])) + f(a[2] * a[2]))
  if (!(d > 1.0e-35)) return [0, 0, 0]
  d = f(Math.sqrt(d))
  const s = f(unitLength / d)
  return [f(a[0] * s), f(a[1] * s), f(a[2] * s)]
}

/**
 * Final positions of the base corners and of lattice point (i, j) of base face `face`
 * (`n = 2^(s-1)` divisions per base edge). `icoVerts` / `icoFaces` are bmo_primitive.cc's
 * icovert / icoface tables.
 */
export function icoSpherePositioner(
  icoVerts: ReadonlyArray<readonly number[]>,
  icoFaces: ReadonlyArray<readonly number[]>,
  radius: number,
  subdivisions: number,
) {
  const rad = f(radius)
  const radDiv = f(rad / 200)
  const n = subdivisions > 1 ? 1 << (subdivisions - 1) : 1
  const sphere = subdivisions > 1
  const base = icoVerts.map((v) => [f(radDiv * f(v[0])), f(radDiv * f(v[1])), f(radDiv * f(v[2]))] as V3)
  const finish = (p: V3): V3 => (sphere ? normalizeLength(p, rad) : [p[0], p[1], p[2]])

  // BM_edges_from_verts_ensure creates edge (v[prev], v[i]) with prev starting at the last vertex.
  const edgeV1 = new Map<string, number>()
  for (const face of icoFaces) {
    for (let i = 0, prev = face.length - 1; i < face.length; prev = i, i += 1) {
      const key = face[prev] < face[i] ? `${face[prev]},${face[i]}` : `${face[i]},${face[prev]}`
      if (!edgeV1.has(key)) edgeV1.set(key, face[prev])
    }
  }
  const edgeChains = new Map<string, V3[]>()
  /** Flat (pre-sphere) point `step` divisions from base vertex `from` toward `to`. */
  const edgePoint = (from: number, to: number, step: number): V3 => {
    const key = from < to ? `${from},${to}` : `${to},${from}`
    const v1 = edgeV1.get(key)!
    const v2 = v1 === from ? to : from
    let chain = edgeChains.get(key)
    if (!chain) {
      chain = lerpChain(base[v1], base[v2], n - 1)
      edgeChains.set(key, chain)
    }
    return chain[v1 === from ? step : n - step]
  }
  const rowChains = new Map<string, V3[]>()
  const flatPoint = (face: readonly number[], i: number, j: number): V3 => {
    const [c0, c1, c2] = face
    if (i === 0) return edgePoint(c0, c2, j)
    if (j === 0) return edgePoint(c0, c1, i)
    if (i + j === n) return edgePoint(c1, c2, j)
    // Row r = n - j (counted from apex c2), from its c2->c0 end toward its c2->c1 end.
    const r = n - j
    const key = `${face.join(",")}:${r}`
    let chain = rowChains.get(key)
    if (!chain) {
      chain = lerpChain(finish(edgePoint(c2, c0, r)), finish(edgePoint(c2, c1, r)), r - 1)
      rowChains.set(key, chain)
    }
    return chain[i]
  }
  return {
    corner: (vertex: number) => finish(base[vertex]),
    point: (face: readonly number[], i: number, j: number) => finish(flatPoint(face, i, j)),
  }
}
