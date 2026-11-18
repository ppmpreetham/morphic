/**
 * Mesh normals exactly like Blender (blenkernel/intern/mesh_normals.cc):
 * face normals (Newell / quad / tri), angle-weighted vertex normals, edge normals from
 * vertex normals and corner normals from smooth fans (sharp_face / sharp_edge aware).
 */
import { getMeshMaps, type MeshMaps } from "./domainAdapt"
import type { GeoState, NumericArray, Vec3 } from "./types"

const f = Math.fround

interface NormalCache {
  positions: NumericArray | undefined
  face?: Vec3[]
  vert?: Vec3[]
  edge?: Vec3[]
  corner?: Vec3[]
}

const cache = new WeakMap<GeoState, NormalCache>()

function entry(state: GeoState): NormalCache {
  const positions = state.domains.point.attributes.position?.data
  let e = cache.get(state)
  if (!e || e.positions !== positions) {
    e = { positions }
    cache.set(state, e)
  }
  return e
}

function pos(data: NumericArray | undefined, i: number): Vec3 {
  if (!data) return [0, 0, 0]
  return [Number(data[i * 3] ?? 0), Number(data[i * 3 + 1] ?? 0), Number(data[i * 3 + 2] ?? 0)]
}

function normalize(v: Vec3): Vec3 {
  const len = Math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
  if (len <= 1e-35) return [0, 0, 0]
  return [f(v[0] / len), f(v[1] / len), f(v[2] / len)]
}

/** math::safe_acos_approx */
export function safeAcosApprox(x: number) {
  const fx = Math.abs(x)
  const m = fx < 1 ? 1 - (1 - fx) : 1
  const a = Math.sqrt(1 - m) * (1.5707963267 + m * (-0.213300989 + m * (0.077980478 + m * -0.02164095)))
  return x < 0 ? Math.PI - a : a
}

function faceNormalCalc(data: NumericArray | undefined, verts: number[]): Vec3 {
  let n: Vec3
  if (verts.length === 4) {
    const v1 = pos(data, verts[0])
    const v2 = pos(data, verts[1])
    const v3 = pos(data, verts[2])
    const v4 = pos(data, verts[3])
    const n1: Vec3 = [v1[0] - v3[0], v1[1] - v3[1], v1[2] - v3[2]]
    const n2: Vec3 = [v2[0] - v4[0], v2[1] - v4[1], v2[2] - v4[2]]
    n = normalize([n1[1] * n2[2] - n1[2] * n2[1], n1[2] * n2[0] - n1[0] * n2[2], n1[0] * n2[1] - n1[1] * n2[0]])
  } else if (verts.length === 3) {
    const v1 = pos(data, verts[0])
    const v2 = pos(data, verts[1])
    const v3 = pos(data, verts[2])
    const n1: Vec3 = [v1[0] - v2[0], v1[1] - v2[1], v1[2] - v2[2]]
    const n2: Vec3 = [v2[0] - v3[0], v2[1] - v3[1], v2[2] - v3[2]]
    n = normalize([n1[1] * n2[2] - n1[2] * n2[1], n1[2] * n2[0] - n1[0] * n2[2], n1[0] * n2[1] - n1[1] * n2[0]])
  } else {
    const acc: Vec3 = [0, 0, 0]
    let prev = pos(data, verts[verts.length - 1])
    for (const v of verts) {
      const curr = pos(data, v)
      acc[0] += (prev[1] - curr[1]) * (prev[2] + curr[2])
      acc[1] += (prev[2] - curr[2]) * (prev[0] + curr[0])
      acc[2] += (prev[0] - curr[0]) * (prev[1] + curr[1])
      prev = curr
    }
    n = normalize(acc)
    if (n[0] === 0 && n[1] === 0 && n[2] === 0) n = [0, 0, 1]
  }
  if (n[0] === 0 && n[1] === 0 && n[2] === 0) n = [0, 0, 1]
  return n
}

function faceVerts(maps: MeshMaps, face: number) {
  const out: number[] = []
  for (let c = maps.faceStart[face]; c < maps.faceStart[face + 1]; c += 1) out.push(maps.cornerVert[c])
  return out
}

export function meshFaceNormals(state: GeoState): Vec3[] {
  const e = entry(state)
  if (e.face) return e.face
  const maps = getMeshMaps(state)
  const out: Vec3[] = []
  if (maps) {
    for (let face = 0; face < maps.faceCount; face += 1) out.push(faceNormalCalc(e.positions, faceVerts(maps, face)))
  }
  e.face = out
  return out
}

/** Corner of `vert` in `face` (face_find_corner_from_vert) and its neighbours. */
function cornerInFace(maps: MeshMaps, face: number, vert: number) {
  for (let c = maps.faceStart[face]; c < maps.faceStart[face + 1]; c += 1) {
    if (maps.cornerVert[c] === vert) return c
  }
  return maps.faceStart[face]
}

function prevCorner(maps: MeshMaps, face: number, c: number) {
  return c > maps.faceStart[face] ? c - 1 : maps.faceStart[face + 1] - 1
}

function nextCorner(maps: MeshMaps, face: number, c: number) {
  return c + 1 < maps.faceStart[face + 1] ? c + 1 : maps.faceStart[face]
}

function sub(a: Vec3, b: Vec3): Vec3 {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

function dot(a: Vec3, b: Vec3) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/** Faces around a vertex, one entry per corner (Blender's vert_to_face_map). */
function vertFaces(maps: MeshMaps, vert: number) {
  return (maps.vertCorners[vert] ?? []).map((c) => maps.cornerFace[c])
}

export function meshVertNormals(state: GeoState): Vec3[] {
  const e = entry(state)
  if (e.vert) return e.vert
  const maps = getMeshMaps(state)
  const out: Vec3[] = []
  if (maps) {
    const faceNormals = meshFaceNormals(state)
    for (let vert = 0; vert < maps.vertCount; vert += 1) {
      const p = pos(e.positions, vert)
      const faces = vertFaces(maps, vert)
      if (faces.length === 0) {
        out.push(normalize(p))
        continue
      }
      const acc: Vec3 = [0, 0, 0]
      for (const face of faces) {
        const c = cornerInFace(maps, face, vert)
        const prev = pos(e.positions, maps.cornerVert[prevCorner(maps, face, c)])
        const next = pos(e.positions, maps.cornerVert[nextCorner(maps, face, c)])
        const factor = safeAcosApprox(dot(normalize(sub(prev, p)), normalize(sub(next, p))))
        const n = faceNormals[face]
        acc[0] += n[0] * factor
        acc[1] += n[1] * factor
        acc[2] += n[2] * factor
      }
      out.push(normalize(acc))
    }
  }
  e.vert = out
  return out
}

export function meshEdgeNormals(state: GeoState): Vec3[] {
  const e = entry(state)
  if (e.edge) return e.edge
  const maps = getMeshMaps(state)
  const out: Vec3[] = []
  if (maps) {
    const vn = meshVertNormals(state)
    for (let edge = 0; edge < maps.edgeCount; edge += 1) {
      const a = vn[maps.edgeVerts[edge * 2]] ?? [0, 0, 0]
      const b = vn[maps.edgeVerts[edge * 2 + 1]] ?? [0, 0, 0]
      out.push(normalize([(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5, (a[2] + b[2]) * 0.5]))
    }
  }
  e.edge = out
  return out
}

function boolAttr(state: GeoState, domain: "face" | "edge", name: string, count: number): boolean[] | null {
  const attribute = state.domains[domain].attributes[name]
  if (!attribute) return null
  const out: boolean[] = []
  for (let i = 0; i < count; i += 1) out.push(Number(attribute.data[i * attribute.itemSize] ?? 0) !== 0)
  return out
}

/** Mesh::normals_domain() (support_sharp_face = false). */
export function meshNormalsDomain(state: GeoState): "point" | "face" | "corner" {
  const maps = getMeshMaps(state)
  if (!maps || maps.faceCount === 0) return "point"
  const sharpFaces = boolAttr(state, "face", "sharp_face", maps.faceCount)
  const sharpEdges = boolAttr(state, "edge", "sharp_edge", maps.edgeCount)
  const faceAll = sharpFaces !== null && sharpFaces.length > 0 && sharpFaces.every(Boolean)
  const faceNone = sharpFaces === null || !sharpFaces.some(Boolean)
  if (faceAll) return "face"
  const edgeAll = sharpEdges !== null && sharpEdges.length > 0 && sharpEdges.every(Boolean)
  const edgeNone = sharpEdges === null || !sharpEdges.some(Boolean)
  if (edgeAll) return "face"
  if (edgeNone && faceNone) return "point"
  return "corner"
}

export function meshCornerNormals(state: GeoState): Vec3[] {
  const e = entry(state)
  if (e.corner) return e.corner
  const maps = getMeshMaps(state)
  const out: Vec3[] = []
  if (!maps) {
    e.corner = out
    return out
  }
  const domain = meshNormalsDomain(state)
  if (domain === "point") {
    const vn = meshVertNormals(state)
    for (let c = 0; c < maps.cornerCount; c += 1) out.push(vn[maps.cornerVert[c]])
    e.corner = out
    return out
  }
  const faceNormals = meshFaceNormals(state)
  if (domain === "face") {
    for (let c = 0; c < maps.cornerCount; c += 1) out.push(faceNormals[maps.cornerFace[c]])
    e.corner = out
    return out
  }

  const sharpFaces = boolAttr(state, "face", "sharp_face", maps.faceCount)
  const sharpEdges = boolAttr(state, "edge", "sharp_edge", maps.edgeCount)
  for (let c = 0; c < maps.cornerCount; c += 1) out.push([0, 0, 0])

  for (let vert = 0; vert < maps.vertCount; vert += 1) {
    const faces = vertFaces(maps, vert)
    if (faces.length === 0) continue
    const p = pos(e.positions, vert)
    interface Info {
      face: number
      corner: number
      cornerPrev: number
      cornerNext: number
      edgePrev: number
      edgeNext: number
    }
    const localEdgeOfVert = new Map<number, number>()
    const localEdgeVert: number[] = []
    const localEdge = (other: number) => {
      let index = localEdgeOfVert.get(other)
      if (index === undefined) {
        index = localEdgeVert.length
        localEdgeOfVert.set(other, index)
        localEdgeVert.push(other)
      }
      return index
    }
    const infos: Info[] = faces.map((face) => {
      const corner = cornerInFace(maps, face, vert)
      const cornerPrev = prevCorner(maps, face, corner)
      const cornerNext = nextCorner(maps, face, corner)
      return {
        face,
        corner,
        cornerPrev,
        cornerNext,
        edgePrev: localEdge(maps.cornerVert[cornerPrev]),
        edgeNext: localEdge(maps.cornerVert[cornerNext]),
      }
    })
    // Edge states: undefined (uninitialized), {one}, {two}, "sharp".
    type EdgeInfo = { kind: "one"; corner: number; towards: boolean } | { kind: "two"; a: number; b: number } | { kind: "sharp" } | undefined
    const edgeInfos: EdgeInfo[] = new Array(localEdgeVert.length).fill(undefined)
    const addCorner = (local: number, corner: number, other: number, towards: boolean, edge: number) => {
      const info = edgeInfos[edge]
      if (info === undefined) {
        if (sharpEdges && sharpEdges[maps.cornerEdge[towards ? other : corner]]) {
          edgeInfos[edge] = { kind: "sharp" }
          return
        }
        edgeInfos[edge] = { kind: "one", corner: local, towards }
      } else if (info.kind === "one") {
        edgeInfos[edge] = info.towards === towards ? { kind: "sharp" } : { kind: "two", a: info.corner, b: local }
      } else {
        edgeInfos[edge] = { kind: "sharp" }
      }
    }
    infos.forEach((info, local) => {
      if (sharpFaces && sharpFaces[info.face]) {
        edgeInfos[info.edgePrev] = { kind: "sharp" }
        edgeInfos[info.edgeNext] = { kind: "sharp" }
        return
      }
      addCorner(local, info.corner, info.cornerPrev, true, info.edgePrev)
      addCorner(local, info.corner, info.cornerNext, false, info.edgeNext)
    })
    const edgeDirs = localEdgeVert.map((other) => normalize(sub(pos(e.positions, other), p)))

    const visited = new Array<boolean>(infos.length).fill(false)
    for (let start = 0; start < infos.length; start += 1) {
      if (visited[start]) continue
      const fan: number[] = [start]
      let cyclic = false
      let current = start
      let edge = infos[current].edgeNext
      for (;;) {
        const info = edgeInfos[edge]
        if (!info || info.kind !== "two") break
        current = info.a === current ? info.b : info.a
        if (current === start) {
          cyclic = true
          break
        }
        fan.push(current)
        edge = infos[current].edgeNext
      }
      if (!cyclic) {
        current = start
        edge = infos[current].edgePrev
        for (;;) {
          const info = edgeInfos[edge]
          if (!info || info.kind !== "two") break
          current = info.a === current ? info.b : info.a
          fan.push(current)
          edge = infos[current].edgePrev
        }
      }
      let normal: Vec3
      if (fan.length === 1) {
        normal = faceNormals[infos[fan[0]].face]
      } else {
        const acc: Vec3 = [0, 0, 0]
        for (const local of fan) {
          const info = infos[local]
          const factor = safeAcosApprox(dot(edgeDirs[info.edgePrev], edgeDirs[info.edgeNext]))
          const n = faceNormals[info.face]
          acc[0] += n[0] * factor
          acc[1] += n[1] * factor
          acc[2] += n[2] * factor
        }
        normal = normalize(acc)
      }
      for (const local of fan) {
        visited[local] = true
        out[infos[local].corner] = normal
      }
    }
  }
  e.corner = out
  return out
}
