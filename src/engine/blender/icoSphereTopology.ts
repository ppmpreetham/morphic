/**
 * Topology of Blender's Ico Sphere primitive (bmo_create_icosphere_exec followed by
 * bmo_subdivide_edges_exec with grid fill, then BM_mesh_bm_to_me), reproduced by simulating
 * the BMesh operations combinatorially so vertex, edge, face and corner order match Blender.
 *
 * Every vertex is tracked by its lattice coordinate (base face, i, j) with `n` divisions per
 * base edge: weight n-i-j on base corner 0, i on corner 1 and j on corner 2. Positions and
 * UVs are derived from those coordinates by the caller.
 */

/** bmo_primitive.cc icoface. */
export const ICO_BASE_FACES: ReadonlyArray<readonly [number, number, number]> = [
  [0, 1, 2], [1, 0, 5], [0, 2, 3], [0, 3, 4], [0, 4, 5], [1, 5, 10], [2, 1, 6],
  [3, 2, 7], [4, 3, 8], [5, 4, 9], [1, 10, 6], [2, 6, 7], [3, 7, 8], [4, 8, 9],
  [5, 9, 10], [6, 10, 11], [7, 6, 11], [8, 7, 11], [9, 8, 11], [10, 9, 11],
]

export interface IcoTopology {
  /** Lattice divisions per base edge. */
  n: number
  /** Per vertex: base face, i, j. */
  vertFace: number[]
  vertI: number[]
  vertJ: number[]
  edges: number[]
  faceSizes: number[]
  /** Base face each final face lies in. */
  faceBase: number[]
  cornerVerts: number[]
  cornerEdges: number[]
}

export function icoSphereTopology(subdivisions: number): IcoTopology {
  const n = subdivisions > 1 ? 1 << (subdivisions - 1) : 1
  const numcuts = n - 1

  // Vertices.
  const vertFace: number[] = []
  const vertI: number[] = []
  const vertJ: number[] = []
  const vertLoops: number[][] = []
  const newVert = (face: number, i: number, j: number) => {
    vertFace.push(face)
    vertI.push(i)
    vertJ.push(j)
    vertLoops.push([])
    return vertFace.length - 1
  }
  // Edges.
  const edgeV1: number[] = []
  const edgeV2: number[] = []
  const edgeLoops: number[][] = []
  const newEdge = (a: number, b: number) => {
    edgeV1.push(a)
    edgeV2.push(b)
    edgeLoops.push([])
    return edgeV1.length - 1
  }
  // Loops.
  const loopV: number[] = []
  const loopE: number[] = []
  const loopF: number[] = []
  const loopNext: number[] = []
  const loopPrev: number[] = []
  const newLoop = (v: number, e: number, f: number) => {
    loopV.push(v)
    loopE.push(e)
    loopF.push(f)
    loopNext.push(-1)
    loopPrev.push(-1)
    const l = loopV.length - 1
    vertLoops[v].push(l)
    return l
  }
  // Faces.
  const faceFirst: number[] = []
  const faceLen: number[] = []
  const faceBase: number[] = []

  /** Weight of base vertex `base` in vertex `v`. */
  const weight = (v: number, base: number) => {
    const face = ICO_BASE_FACES[vertFace[v]]
    if (face[0] === base) return n - vertI[v] - vertJ[v]
    if (face[1] === base) return vertI[v]
    if (face[2] === base) return vertJ[v]
    return 0
  }
  /** Lattice coordinate (i, j) of vertex `v` inside base face `face`. */
  const coordIn = (v: number, face: number): [number, number] => {
    const f = ICO_BASE_FACES[face]
    return [weight(v, f[1]), weight(v, f[2])]
  }

  // bmo_create_icosphere_exec: 12 verts, 20 faces (BM_face_create_quad_tri creates edges).
  for (let a = 0; a < 12; a += 1) {
    const face = ICO_BASE_FACES.findIndex((f) => f.includes(a))
    const corner = ICO_BASE_FACES[face].indexOf(a)
    newVert(face, corner === 1 ? n : 0, corner === 2 ? n : 0)
  }
  const edgeLookup = new Map<string, number>()
  ICO_BASE_FACES.forEach((verts, faceIndex) => {
    const f = faceIndex
    faceBase.push(faceIndex)
    // BM_edges_from_verts_ensure: edges (v[prev], v[i]) with prev starting at the last vertex.
    const faceEdges: number[] = new Array(3)
    for (let i = 0, prev = 2; i < 3; prev = i, i += 1) {
      const a = verts[prev]
      const b = verts[i]
      const key = a < b ? `${a},${b}` : `${b},${a}`
      let e = edgeLookup.get(key)
      if (e === undefined) {
        e = newEdge(a, b)
        edgeLookup.set(key, e)
      }
      faceEdges[prev] = e
    }
    const loops: number[] = []
    for (let k = 0; k < 3; k += 1) {
      const a = verts[k]
      const e = faceEdges[k]
      const l = newLoop(a, e, f)
      edgeLoops[e].push(l)
      loops.push(l)
    }
    for (let k = 0; k < 3; k += 1) {
      loopNext[loops[k]] = loops[(k + 1) % 3]
      loopPrev[loops[k]] = loops[(k + 2) % 3]
    }
    faceFirst.push(loops[0])
    faceLen.push(3)
  })

  if (numcuts > 0) {
    /** BM_edge_split(bm, e, e->v1, ...): new vertex at `coord`, returns it. */
    const splitEdge = (e: number, face: number, i: number, j: number) => {
      const tv = edgeV1[e]
      const vNew = newVert(face, i, j)
      const eNew = newEdge(tv, vNew)
      edgeV1[e] = vNew
      const radial = edgeLoops[e]
      const keep: number[] = []
      const moved: number[] = []
      for (const l of radial) {
        const f = loopF[l]
        faceLen[f] += 1
        const lNew = newLoop(vNew, -1, f)
        loopPrev[lNew] = l
        loopNext[lNew] = loopNext[l]
        loopNext[l] = lNew
        loopPrev[loopNext[lNew]] = lNew
        if (loopV[l] === tv) {
          loopE[lNew] = e
          loopE[l] = eNew
          keep.push(lNew)
          moved.push(l)
        } else {
          loopE[lNew] = eNew
          loopE[l] = e
          keep.push(l)
          moved.push(lNew)
        }
      }
      edgeLoops[e] = keep
      edgeLoops[eNew] = moved
      return vNew
    }

    /** Point at step/segs from vertex a towards b, in base face `face` coordinates. */
    const between = (a: number, b: number, step: number, segs: number, face: number): [number, number] => {
      const [ai, aj] = coordIn(a, face)
      const [bi, bj] = coordIn(b, face)
      return [ai + ((bi - ai) * step) / segs, aj + ((bj - aj) * step) / segs]
    }
    const faceOfEdge = (e: number) => faceBase[loopF[edgeLoops[e][0]]]

    // Patterns are recorded per face first (start = first loop's vertex).
    const starts = faceFirst.map((l) => loopV[l])
    const baseFaceCount = faceFirst.length

    // bm_subdivide_multicut on every marked edge, in edge order.
    const baseEdgeCount = edgeV1.length
    for (let e = 0; e < baseEdgeCount; e += 1) {
      const v1 = edgeV1[e]
      const v2 = edgeV2[e]
      const face = faceOfEdge(e)
      for (let c = 0; c < numcuts; c += 1) {
        const [i, j] = between(v1, v2, c + 1, numcuts + 1, face)
        splitEdge(e, face, i, j)
      }
    }

    const faceContains = (f: number, v: number) => {
      let l = faceFirst[f]
      for (let k = 0; k < faceLen[f]; k += 1) {
        if (loopV[l] === v) return l
        l = loopNext[l]
      }
      return -1
    }

    /** bmesh_kernel_split_face_make_edge. */
    const splitFace = (f: number, lV1: number, lV2: number) => {
      const v1 = loopV[lV1]
      const v2 = loopV[lV2]
      const e = newEdge(v1, v2)
      faceFirst.push(-1)
      faceLen.push(0)
      faceBase.push(faceBase[f])
      const f2 = faceFirst.length - 1
      const lF1 = newLoop(v2, e, f)
      const lF2 = newLoop(v1, e, f2)
      loopPrev[lF1] = loopPrev[lV2]
      loopPrev[lF2] = loopPrev[lV1]
      loopNext[loopPrev[lV2]] = lF1
      loopNext[loopPrev[lV1]] = lF2
      loopNext[lF1] = lV1
      loopNext[lF2] = lV2
      loopPrev[lV1] = lF1
      loopPrev[lV2] = lF2

      let firstInF1 = false
      let it = lF1
      do {
        if (it === faceFirst[f]) firstInF1 = true
        it = loopNext[it]
      } while (it !== lF1)
      const first = faceFirst[f]
      if (firstInF1) {
        if (loopPrev[first] === lF1) faceFirst[f2] = loopPrev[lF2]
        else if (loopNext[first] === lF1) faceFirst[f2] = loopNext[lF2]
        else faceFirst[f2] = lF2
      } else {
        faceFirst[f2] = first
        if (loopPrev[first] === lF2) faceFirst[f] = loopPrev[lF1]
        else if (loopNext[first] === lF2) faceFirst[f] = loopNext[lF1]
        else faceFirst[f] = lF1
      }
      let len2 = 0
      it = faceFirst[f2]
      do {
        loopF[it] = f2
        len2 += 1
        it = loopNext[it]
      } while (it !== faceFirst[f2])
      edgeLoops[e].push(lF1, lF2)
      faceLen[f2] = len2
      let len1 = 0
      it = faceFirst[f]
      do {
        len1 += 1
        it = loopNext[it]
      } while (it !== faceFirst[f])
      faceLen[f] = len1
      return e
    }

    /** connect_smallest_face (BM_vert_pair_share_face_by_len + BM_face_split). */
    const connect = (va: number, vb: number) => {
      let best = -1
      let la = -1
      let lb = -1
      for (const l of vertLoops[va]) {
        const f = loopF[l]
        if (best < 0 || faceLen[f] < faceLen[best]) {
          const other = faceContains(f, vb)
          if (other >= 0) {
            best = f
            la = l
            lb = other
          }
        }
      }
      return splitFace(best, la, lb)
    }

    // Faces are processed in reverse (facedata is a stack).
    for (let f = baseFaceCount - 1; f >= 0; f -= 1) {
      const len = faceLen[f]
      const verts: number[] = new Array(len)
      let a = 0
      let l = faceFirst[f]
      for (let j = 0; j < len; j += 1) {
        if (loopV[l] === starts[f]) {
          a = j + 1
          break
        }
        l = loopNext[l]
      }
      l = faceFirst[f]
      for (let j = 0; j < len; j += 1) {
        verts[(j - a + len) % len] = loopV[l]
        l = loopNext[l]
      }
      // tri_3edge_subdivide
      const lines: number[][] = new Array(numcuts + 2)
      lines[0] = [verts[numcuts * 2 + 1]]
      const last: number[] = new Array(numcuts + 2)
      for (let i = 0; i < numcuts; i += 1) last[i + 1] = verts[i]
      last[0] = verts[numcuts * 3 + 2]
      last[numcuts + 1] = verts[numcuts]
      lines[numcuts + 1] = last
      for (let i = 0; i < numcuts; i += 1) {
        const row: number[] = new Array(i + 2)
        const va = verts[numcuts * 2 + 2 + i]
        const vb = verts[numcuts + numcuts - i]
        const e = connect(va, vb)
        row[0] = va
        row[i + 1] = vb
        for (let j = 0; j < i; j += 1) {
          const [ci, cj] = between(va, vb, j + 1, i + 1, f)
          row[j + 1] = splitEdge(e, f, ci, cj)
        }
        lines[i + 1] = row
      }
      for (let i = 1; i <= numcuts; i += 1) {
        for (let j = 0; j < i; j += 1) {
          connect(lines[i][j], lines[i + 1][j + 1])
          connect(lines[i][j + 1], lines[i + 1][j + 1])
        }
      }
    }
  }

  const edges: number[] = []
  for (let e = 0; e < edgeV1.length; e += 1) edges.push(edgeV1[e], edgeV2[e])
  const cornerVerts: number[] = []
  const cornerEdges: number[] = []
  for (let f = 0; f < faceFirst.length; f += 1) {
    let l = faceFirst[f]
    for (let k = 0; k < faceLen[f]; k += 1) {
      cornerVerts.push(loopV[l])
      cornerEdges.push(loopE[l])
      l = loopNext[l]
    }
  }
  return {
    n,
    vertFace,
    vertI,
    vertJ,
    edges,
    faceSizes: faceLen.slice(),
    faceBase,
    cornerVerts,
    cornerEdges,
  }
}

/** Lattice coordinate (i, j) of vertex `v` of `topo` inside base face `face`. */
export function icoCoordIn(topo: IcoTopology, v: number, face: number): [number, number] {
  const src = ICO_BASE_FACES[topo.vertFace[v]]
  const n = topo.n
  const w = (base: number) => {
    if (src[0] === base) return n - topo.vertI[v] - topo.vertJ[v]
    if (src[1] === base) return topo.vertI[v]
    if (src[2] === base) return topo.vertJ[v]
    return 0
  }
  const dst = ICO_BASE_FACES[face]
  return [w(dst[1]), w(dst[2])]
}
