/**
 * UV tangents as computed by Blender's UV Tangent node (node_geo_uv_tangent.cc):
 * - EXACT: bke::mesh::calc_uv_tangents (blenkernel/intern/mesh_tangent.cc) running Blender's
 *   MikkTSpace port (intern/mikktspace/mikktspace.hh), single threaded code path.
 * - FAST: calc_uv_tangents_simple.
 * float math emulated with Math.fround.
 */
import { axisDominantV3ToM3Negate, polyfillCalc, projectToM3 } from "./polyfillExact"

const f = Math.fround
type F3 = [number, number, number]

export interface TangentMesh {
  positions: ArrayLike<number>
  faceOffsets: ArrayLike<number>
  cornerVerts: ArrayLike<number>
  /** Corner normals (3 per corner). */
  cornerNormals: ArrayLike<number>
  /** UVs, 2 per corner. */
  uvs: ArrayLike<number>
}

/* -------------------------------------------------------------------- */
/* Mesh::corner_tris() */

function isQuadFlipFirstThird(v1: F3, v2: F3, v3: F3, v4: F3): boolean {
  const d12 = [f(v2[0] - v1[0]), f(v2[1] - v1[1]), f(v2[2] - v1[2])]
  const d13 = [f(v3[0] - v1[0]), f(v3[1] - v1[1]), f(v3[2] - v1[2])]
  const d14 = [f(v4[0] - v1[0]), f(v4[1] - v1[1]), f(v4[2] - v1[2])]
  const ax = f(f(d12[1] * d13[2]) - f(d12[2] * d13[1]))
  const ay = f(f(d12[2] * d13[0]) - f(d12[0] * d13[2]))
  const az = f(f(d12[0] * d13[1]) - f(d12[1] * d13[0]))
  const bx = f(f(d14[1] * d13[2]) - f(d14[2] * d13[1]))
  const by = f(f(d14[2] * d13[0]) - f(d14[0] * d13[2]))
  const bz = f(f(d14[0] * d13[1]) - f(d14[1] * d13[0]))
  return f(f(f(ax * bx) + f(ay * by)) + f(az * bz)) > 0
}

export function cornerTris(positions: ArrayLike<number>, faceOffsets: ArrayLike<number>, cornerVerts: ArrayLike<number>) {
  const tris: number[][] = []
  const triFaces: number[] = []
  const faceCount = faceOffsets.length
  const pos = (c: number): F3 => {
    const v = cornerVerts[c]
    return [f(positions[v * 3]), f(positions[v * 3 + 1]), f(positions[v * 3 + 2])]
  }
  for (let fi = 0; fi < faceCount; fi++) {
    const start = faceOffsets[fi]
    const end = fi + 1 < faceCount ? faceOffsets[fi + 1] : cornerVerts.length
    const size = end - start
    if (size === 3) {
      tris.push([start, start + 1, start + 2])
      triFaces.push(fi)
    } else if (size === 4) {
      const a = [start, start + 1, start + 2]
      const b = [start, start + 2, start + 3]
      if (isQuadFlipFirstThird(pos(a[0]), pos(a[1]), pos(a[2]), pos(b[2]))) {
        a[2] = b[2]
        b[0] = a[1]
      }
      tris.push(a, b)
      triFaces.push(fi, fi)
    } else if (size > 4) {
      const normal = [0, 0, 0]
      let prev = pos(end - 1)
      for (let c = start; c < end; c++) {
        const cur = pos(c)
        normal[0] = f(normal[0] + f(f(prev[1] - cur[1]) * f(prev[2] + cur[2])))
        normal[1] = f(normal[1] + f(f(prev[2] - cur[2]) * f(prev[0] + cur[0])))
        normal[2] = f(normal[2] + f(f(prev[0] - cur[0]) * f(prev[1] + cur[1])))
        prev = cur
      }
      const d = f(f(f(normal[0] * normal[0]) + f(normal[1] * normal[1])) + f(normal[2] * normal[2]))
      if (d > 1e-35) {
        const inv = f(1 / f(Math.sqrt(d)))
        normal[0] = f(normal[0] * inv)
        normal[1] = f(normal[1] * inv)
        normal[2] = f(normal[2] * inv)
      } else {
        normal[0] = normal[1] = 0
        normal[2] = 1
      }
      const m = axisDominantV3ToM3Negate(normal)
      const proj: Array<[number, number]> = []
      for (let c = start; c < end; c++) proj.push(projectToM3(m, pos(c)))
      for (const t of polyfillCalc(proj, 1)) {
        tris.push([start + t[0], start + t[1], start + t[2]])
        triFaces.push(fi)
      }
    }
  }
  return { tris, triFaces }
}

/* -------------------------------------------------------------------- */
/* float3 helpers */

const sub = (a: F3, b: F3): F3 => [f(a[0] - b[0]), f(a[1] - b[1]), f(a[2] - b[2])]
const add = (a: F3, b: F3): F3 => [f(a[0] + b[0]), f(a[1] + b[1]), f(a[2] + b[2])]
const scale = (a: F3, s: number): F3 => [f(a[0] * s), f(a[1] * s), f(a[2] * s)]
const dot = (a: F3, b: F3) => f(f(f(a[0] * b[0]) + f(a[1] * b[1])) + f(a[2] * b[2]))
const lenSq = (a: F3) => dot(a, a)
const eq = (a: F3, b: F3) => a[0] === b[0] && a[1] === b[1] && a[2] === b[2]
function normalize(a: F3): F3 {
  const len = f(Math.sqrt(lenSq(a)))
  return len !== 0 ? scale(a, f(1 / len)) : a
}
const project = (n: F3, v: F3) => normalize(sub(v, scale(n, dot(n, v))))
const FLT_MIN = 1.1754943508222875e-38
const notZero = (x: number) => Math.abs(x) > FLT_MIN

function fastAcosf(x: number): number {
  const a0 = Math.abs(x)
  const m = a0 < 1 ? f(1 - f(1 - a0)) : 1
  const a = f(
    f(Math.sqrt(f(1 - m))) *
      f(f(1.5707963267) + f(m * f(f(-0.213300989) + f(m * f(f(0.077980478) + f(m * f(-0.02164095))))))),
  )
  return x < 0 ? f(f(Math.PI) - a) : a
}

const fbuf = new Float32Array(1)
const ubuf = new Uint32Array(fbuf.buffer)
function floatAsUint(x: number) {
  fbuf[0] = x
  return ubuf[0]
}
const rotl = (x: number, k: number) => ((x << k) | (x >>> (32 - k))) >>> 0
function hashUint3(kx: number, ky: number, kz: number): number {
  let a = (0xdeadbeef + (2 << 2) + 13) >>> 0
  let b = a
  let c = a
  c = (c + kz) >>> 0
  b = (b + ky) >>> 0
  a = (a + kx) >>> 0
  c = ((c ^ b) - rotl(b, 14)) >>> 0
  a = ((a ^ c) - rotl(c, 11)) >>> 0
  b = ((b ^ a) - rotl(a, 25)) >>> 0
  c = ((c ^ b) - rotl(b, 16)) >>> 0
  return c
}

/* -------------------------------------------------------------------- */
/* MikkTSpace */

const UNSET = 0xffffffff

interface Triangle {
  neighbor: number[]
  group: number[]
  vertices: number[]
  tangent: F3
  faceIdx: number
  tSpaceIdx: number
  faceVertex: number[]
  markDegenerate: boolean
  quadOneDegenTri: boolean
  groupWithAny: boolean
  orientPreserving: boolean
}
interface Group {
  tangent: F3
  vertexRepresentative: number
  orientPreserving: boolean
}
interface TSpace {
  tangent: F3
  counter: number
  orientPreserving: boolean
}

const pack = (face: number, vert: number) => face * 4 + (vert & 3)
const unpack = (i: number): [number, number] => [Math.floor(i / 4), i & 3]

/** Returns tangents (x, y, z, sign) per corner. */
export function calcUvTangentsExact(mesh: TangentMesh): Float32Array {
  const { positions, faceOffsets, cornerVerts, cornerNormals, uvs } = mesh
  const cornerCount = cornerVerts.length
  const out = new Float32Array(cornerCount * 4)
  const { tris, triFaces } = cornerTris(positions, faceOffsets, cornerVerts)
  if (tris.length === 0) return out
  const faceCount = faceOffsets.length
  const faceSize = (fi: number) => (fi + 1 < faceCount ? faceOffsets[fi + 1] : cornerCount) - faceOffsets[fi]

  /* face_as_quad_map */
  let quadMap: number[] | null = null
  let numFaces = tris.length
  if (tris.length !== faceCount) {
    quadMap = []
    for (let j = 0; j < tris.length; j++) {
      quadMap.push(j)
      if (faceSize(triFaces[j]) === 4) j++
    }
    numFaces = quadMap.length
  }
  const numVertsOfFace = (fnum: number) => {
    if (quadMap && faceSize(triFaces[quadMap[fnum]]) === 4) return 4
    return 3
  }
  const getLoop = (fnum: number, v: number): number => {
    if (quadMap) {
      const t = quadMap[fnum]
      const fi = triFaces[t]
      if (faceSize(fi) === 4) return faceOffsets[fi] + v
      return tris[t][v]
    }
    return tris[fnum][v]
  }
  const posOf = (fnum: number, v: number): F3 => {
    const c = cornerVerts[getLoop(fnum, v)]
    return [f(positions[c * 3]), f(positions[c * 3 + 1]), f(positions[c * 3 + 2])]
  }
  const texOf = (fnum: number, v: number): F3 => {
    const l = getLoop(fnum, v)
    return [f(uvs[l * 2]), f(uvs[l * 2 + 1]), 1]
  }
  const nrmOf = (fnum: number, v: number): F3 => {
    const l = getLoop(fnum, v)
    return [f(cornerNormals[l * 3]), f(cornerNormals[l * 3 + 1]), f(cornerNormals[l * 3 + 2])]
  }
  const getPosition = (id: number) => posOf(...unpack(id))
  const getNormal = (id: number) => nrmOf(...unpack(id))
  const getTex = (id: number) => texOf(...unpack(id))

  /* generateInitialVerticesIndexList */
  const triangles: Triangle[] = []
  let nrTSpaces = 0
  const mkTri = (faceIdx: number, tSpaceIdx: number): Triangle => ({
    neighbor: [UNSET, UNSET, UNSET],
    group: [UNSET, UNSET, UNSET],
    vertices: [0, 0, 0],
    tangent: [0, 0, 0],
    faceIdx,
    tSpaceIdx,
    faceVertex: [0, 0, 0],
    markDegenerate: false,
    quadOneDegenTri: false,
    groupWithAny: true,
    orientPreserving: false,
  })
  const setVerts = (t: Triangle, i0: number, i1: number, i2: number) => {
    t.faceVertex = [i0, i1, i2]
    t.vertices = [pack(t.faceIdx, i0), pack(t.faceIdx, i1), pack(t.faceIdx, i2)]
  }
  for (let fnum = 0; fnum < numFaces; fnum++) {
    const verts = numVertsOfFace(fnum)
    const triA = mkTri(fnum, nrTSpaces)
    triangles.push(triA)
    if (verts === 3) {
      setVerts(triA, 0, 1, 2)
    } else {
      const triB = mkTri(fnum, nrTSpaces)
      triangles.push(triB)
      let d02 = lenSq(sub(texOf(fnum, 2), texOf(fnum, 0)))
      let d13 = lenSq(sub(texOf(fnum, 3), texOf(fnum, 1)))
      let diag02: boolean
      if (d02 !== d13) {
        diag02 = d02 < d13
      } else {
        d02 = lenSq(sub(posOf(fnum, 2), posOf(fnum, 0)))
        d13 = lenSq(sub(posOf(fnum, 3), posOf(fnum, 1)))
        diag02 = !(d13 < d02)
      }
      if (diag02) {
        setVerts(triA, 0, 1, 2)
        setVerts(triB, 0, 2, 3)
      } else {
        setVerts(triA, 0, 1, 3)
        setVerts(triB, 1, 2, 3)
      }
    }
    nrTSpaces += verts
  }
  let nrTriangles = triangles.length

  /* generateSharedVerticesIndexList */
  const weld = new Map<string, number>()
  for (const t of triangles) {
    for (let i = 0; i < 3; i++) {
      const id = t.vertices[i]
      const p = getPosition(id)
      const n = getNormal(id)
      const tx = getTex(id)
      const key = [...p, ...n, ...tx].map(floatAsUint).join(",")
      const existing = weld.get(key)
      if (existing === undefined) weld.set(key, id)
      else t.vertices[i] = existing
    }
  }

  /* degenPrologue */
  const totalTriangles = nrTriangles
  let degen = 0
  for (const t of triangles) {
    const p0 = getPosition(t.vertices[0])
    const p1 = getPosition(t.vertices[1])
    const p2 = getPosition(t.vertices[2])
    if (eq(p0, p1) || eq(p0, p2) || eq(p1, p2)) {
      t.markDegenerate = true
      degen++
    }
  }
  nrTriangles -= degen
  let tris2 = triangles
  if (degen) {
    for (let t = 0; t + 1 < totalTriangles; t++) {
      const a = triangles[t]
      const b = triangles[t + 1]
      if (a.faceIdx !== b.faceIdx) continue
      if (a.markDegenerate !== b.markDegenerate) {
        a.quadOneDegenTri = true
        b.quadOneDegenTri = true
      }
    }
    tris2 = [...triangles.filter((t) => !t.markDegenerate), ...triangles.filter((t) => t.markDegenerate)]
  }
  const T = tris2
  let tSpaces: TSpace[] = Array.from({ length: nrTSpaces }, () => ({ tangent: [1, 0, 0] as F3, counter: 0, orientPreserving: false }))

  if (nrTriangles > 0) {
    /* initTriangle */
    for (let t = 0; t < nrTriangles; t++) {
      const tri = T[t]
      const v1 = getPosition(tri.vertices[0])
      const v2 = getPosition(tri.vertices[1])
      const v3 = getPosition(tri.vertices[2])
      const t1 = getTex(tri.vertices[0])
      const t2 = getTex(tri.vertices[1])
      const t3 = getTex(tri.vertices[2])
      const t21x = f(t2[0] - t1[0])
      const t31x = f(t3[0] - t1[0])
      const t21y = f(t2[1] - t1[1])
      const t31y = f(t3[1] - t1[1])
      const d1 = sub(v2, v1)
      const d2 = sub(v3, v1)
      const signedArea = f(f(t21x * t31y) - f(t21y * t31x))
      const vOs = sub(scale(d1, t31y), scale(d2, t21y))
      const vOt = add(scale(d1, -t31x), scale(d2, t21x))
      tri.orientPreserving = signedArea > 0
      if (notZero(signedArea)) {
        const lOs = lenSq(vOs)
        const lOt = lenSq(vOt)
        const fS = tri.orientPreserving ? 1 : -1
        if (notZero(lOs)) tri.tangent = scale(vOs, f(fS / f(Math.sqrt(lOs))))
        if (notZero(lOs) && notZero(lOt)) tri.groupWithAny = false
      }
    }
    const texArea = (t: number) => {
      const t1 = getTex(T[t].vertices[0])
      const t2 = getTex(T[t].vertices[1])
      const t3 = getTex(T[t].vertices[2])
      return Math.abs(f(f(f(t2[0] - t1[0]) * f(t3[1] - t1[1])) - f(f(t2[1] - t1[1]) * f(t3[0] - t1[0]))))
    }
    for (let t = 0; t + 1 < nrTriangles; t++) {
      const a = T[t]
      const b = T[t + 1]
      if (a.faceIdx !== b.faceIdx) continue
      if (!(a.markDegenerate || b.markDegenerate) && a.orientPreserving !== b.orientPreserving) {
        let first = false
        if (b.groupWithAny) first = true
        else if (texArea(t) >= texArea(t + 1)) first = true
        const t0 = first ? t : t + 1
        const t1 = first ? t + 1 : t
        T[t1].orientPreserving = T[t0].orientPreserving
      }
    }

    /* buildNeighbors */
    const entries: Array<{ key: number; data: number }> = []
    for (let t = 0; t < nrTriangles; t++) {
      for (let i = 0; i < 3; i++) {
        const i0 = T[t].vertices[i]
        const i1 = T[t].vertices[i !== 2 ? i + 1 : 0]
        entries.push({ key: hashUint3(Math.max(i0, i1) >>> 0, Math.min(i0, i1) >>> 0, 0), data: pack(t, i) })
      }
    }
    entries.sort((a, b) => a.key - b.key)
    for (let i = 0; i < entries.length; i++) {
      const a = entries[i]
      const [tA, iA] = unpack(a.data)
      const triA = T[tA]
      if (triA.neighbor[iA] !== UNSET) continue
      const i0A = triA.vertices[iA]
      const i1A = triA.vertices[iA !== 2 ? iA + 1 : 0]
      for (let j = i + 1; j < entries.length; j++) {
        const b = entries[j]
        if (b.key !== a.key) break
        const [tB, iB] = unpack(b.data)
        const triB = T[tB]
        if (triB.neighbor[iB] !== UNSET) continue
        const i1B = triB.vertices[iB]
        const i0B = triB.vertices[iB !== 2 ? iB + 1 : 0]
        if (i0A === i0B && i1A === i1B) {
          triA.neighbor[iA] = tB
          triB.neighbor[iB] = tA
          break
        }
      }
    }

    /* build4RuleGroups */
    const groups: Group[] = []
    const assignRecur = (t: number, groupId: number) => {
      if (t === UNSET) return
      const tri = T[t]
      const group = groups[groupId]
      const rep = group.vertexRepresentative
      let i = 3
      if (tri.vertices[0] === rep) i = 0
      else if (tri.vertices[1] === rep) i = 1
      else if (tri.vertices[2] === rep) i = 2
      if (i === 3) return
      if (tri.group[i] !== UNSET) return
      if (tri.groupWithAny && tri.group[0] === UNSET && tri.group[1] === UNSET && tri.group[2] === UNSET) {
        tri.orientPreserving = group.orientPreserving
      }
      if (tri.orientPreserving !== group.orientPreserving) return
      tri.group[i] = groupId
      assignRecur(tri.neighbor[i], groupId)
      assignRecur(tri.neighbor[i > 0 ? i - 1 : 2], groupId)
    }
    for (let t = 0; t < nrTriangles; t++) {
      const tri = T[t]
      for (let i = 0; i < 3; i++) {
        if (tri.groupWithAny || tri.group[i] !== UNSET) continue
        const id = groups.length
        tri.group[i] = id
        groups.push({ tangent: [0, 0, 0], vertexRepresentative: tri.vertices[i], orientPreserving: tri.orientPreserving })
        assignRecur(tri.neighbor[i], id)
        assignRecur(tri.neighbor[i > 0 ? i - 1 : 2], id)
      }
    }

    /* generateTSpaces */
    for (let t = 0; t < nrTriangles; t++) {
      const tri = T[t]
      if (tri.groupWithAny) continue
      const n = tri.vertices.map(getNormal) as F3[]
      const p = tri.vertices.map(getPosition) as F3[]
      const fCos = [
        dot(project(n[0], sub(p[1], p[0])), project(n[0], sub(p[2], p[0]))),
        dot(project(n[1], sub(p[2], p[1])), project(n[1], sub(p[0], p[1]))),
        dot(project(n[2], sub(p[0], p[2])), project(n[2], sub(p[1], p[2]))),
      ]
      for (let i = 0; i < 3; i++) {
        const g = tri.group[i]
        if (g === UNSET) continue
        const tangent = scale(project(n[i], tri.tangent), fastAcosf(Math.min(1, Math.max(-1, fCos[i]))))
        groups[g].tangent = add(groups[g].tangent, tangent)
      }
    }
    for (const g of groups) g.tangent = normalize(g.tangent)
    for (let t = 0; t < nrTriangles; t++) {
      const tri = T[t]
      for (let i = 0; i < 3; i++) {
        const g = tri.group[i]
        if (g === UNSET) continue
        const group = groups[g]
        const ts = tSpaces[tri.tSpaceIdx + tri.faceVertex[i]]
        if (ts.counter === 0) ts.tangent = group.tangent
        else if (!eq(ts.tangent, group.tangent)) ts.tangent = normalize(add(ts.tangent, group.tangent))
        ts.counter++
        ts.orientPreserving = group.orientPreserving
      }
    }

    /* degenEpilogue */
    if (nrTriangles !== totalTriangles) {
      const good = new Map<number, number>()
      for (let t = 0; t < nrTriangles; t++) {
        for (let i = 0; i < 3; i++) if (!good.has(T[t].vertices[i])) good.set(T[t].vertices[i], pack(t, i))
      }
      for (let t = nrTriangles; t < totalTriangles; t++) {
        if (T[t].quadOneDegenTri) continue
        for (let i = 0; i < 3; i++) {
          const entry = good.get(T[t].vertices[i])
          if (entry === undefined) continue
          const [tSrc, iSrc] = unpack(entry)
          const src = tSpaces[T[tSrc].tSpaceIdx + T[tSrc].faceVertex[iSrc]]
          tSpaces[T[t].tSpaceIdx + T[t].faceVertex[i]] = { ...src }
        }
      }
      for (let t = 0; t < nrTriangles; t++) {
        const tri = T[t]
        if (!tri.quadOneDegenTri) continue
        const flag = (1 << tri.faceVertex[0]) | (1 << tri.faceVertex[1]) | (1 << tri.faceVertex[2])
        let missing = 0
        if ((flag & 2) === 0) missing = 1
        else if ((flag & 4) === 0) missing = 2
        else if ((flag & 8) === 0) missing = 3
        const dstP = posOf(tri.faceIdx, missing)
        for (let i = 0; i < 3; i++) {
          if (eq(posOf(tri.faceIdx, tri.faceVertex[i]), dstP)) {
            tSpaces[tri.tSpaceIdx + missing] = { ...tSpaces[tri.tSpaceIdx + tri.faceVertex[i]] }
            break
          }
        }
      }
    }
  } else {
    tSpaces = Array.from({ length: nrTSpaces }, () => ({ tangent: [1, 0, 0] as F3, counter: 0, orientPreserving: false }))
  }

  let index = 0
  for (let fnum = 0; fnum < numFaces; fnum++) {
    const verts = numVertsOfFace(fnum)
    for (let i = 0; i < verts; i++) {
      const ts = tSpaces[index++]
      const l = getLoop(fnum, i)
      out[l * 4] = ts.tangent[0]
      out[l * 4 + 1] = ts.tangent[1]
      out[l * 4 + 2] = ts.tangent[2]
      out[l * 4 + 3] = ts.orientPreserving ? 1 : -1
    }
  }
  return out
}

/** `calc_uv_tangents_simple` (FAST method). Returns 3 floats per corner. */
export function calcUvTangentsFast(mesh: Omit<TangentMesh, "cornerNormals">): Float32Array {
  const { positions, faceOffsets, cornerVerts, uvs } = mesh
  const cornerCount = cornerVerts.length
  const out = new Float32Array(cornerCount * 3)
  const { tris } = cornerTris(positions, faceOffsets, cornerVerts)
  const P = (c: number): F3 => {
    const v = cornerVerts[c]
    return [f(positions[v * 3]), f(positions[v * 3 + 1]), f(positions[v * 3 + 2])]
  }
  for (const tri of tris) {
    const p1 = P(tri[0])
    const p2 = P(tri[1])
    const p3 = P(tri[2])
    const x1 = f(p2[0] - p1[0])
    const x2 = f(p3[0] - p1[0])
    const y1 = f(p2[1] - p1[1])
    const y2 = f(p3[1] - p1[1])
    const z1 = f(p2[2] - p1[2])
    const z2 = f(p3[2] - p1[2])
    const s1 = f(uvs[tri[1] * 2] - uvs[tri[0] * 2])
    const s2 = f(uvs[tri[2] * 2] - uvs[tri[0] * 2])
    const t1 = f(uvs[tri[1] * 2 + 1] - uvs[tri[0] * 2 + 1])
    const t2 = f(uvs[tri[2] * 2 + 1] - uvs[tri[0] * 2 + 1])
    const det = f(f(s1 * t2) - f(s2 * t1))
    const r = det !== 0 ? f(1 / det) : 0
    const tan = [
      f(f(f(t2 * x1) - f(t1 * x2)) * r),
      f(f(f(t2 * y1) - f(t1 * y2)) * r),
      f(f(f(t2 * z1) - f(t1 * z2)) * r),
    ]
    for (const c of tri) {
      out[c * 3] = tan[0]
      out[c * 3 + 1] = tan[1]
      out[c * 3 + 2] = tan[2]
    }
  }
  /* vert_to_corner_map: corners of each vertex in ascending order. */
  const vertCount = positions.length / 3
  const byVert: number[][] = Array.from({ length: vertCount }, () => [])
  for (let c = 0; c < cornerCount; c++) byVert[cornerVerts[c]].push(c)
  for (const corners of byVert) {
    const shared: Array<{ uv: [number, number]; corners: number[]; sum: F3 }> = []
    for (const c of corners) {
      const uv: [number, number] = [f(uvs[c * 2]), f(uvs[c * 2 + 1])]
      const t: F3 = [out[c * 3], out[c * 3 + 1], out[c * 3 + 2]]
      let found = false
      for (const s of shared) {
        if (f(Math.abs(f(uv[0] - s.uv[0])) + Math.abs(f(uv[1] - s.uv[1]))) < f(0.00001)) {
          s.corners.push(c)
          s.sum = add(s.sum, t)
          found = true
          break
        }
      }
      if (!found) shared.push({ uv, corners: [c], sum: t })
    }
    for (const s of shared) {
      const len = f(Math.sqrt(lenSq(s.sum)))
      const n: F3 = len !== 0 ? scale(s.sum, f(1 / len)) : [0, 0, 0]
      for (const c of s.corners) {
        out[c * 3] = n[0]
        out[c * 3 + 1] = n[1]
        out[c * 3 + 2] = n[2]
      }
    }
  }
  return out
}
