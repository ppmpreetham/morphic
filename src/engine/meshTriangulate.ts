/**
 * Triangulate node core, ported from blender/source/blender/geometry/intern/mesh_triangulate.cc.
 * N-gons use the exact BLI_polyfill_calc / BLI_polyfill_beautify port.
 */
import { buildMesh } from "./mesh"
import { faceNormals, gatherDomain } from "./meshOps"
import {
  axisDominantV3ToM3Negate,
  edgeCalcRotateBeautyArea,
  isQuadFlipV3,
  polyfillBeautify,
  polyfillCalc,
  projectToM3,
} from "./blender/polyfillExact"
import type { GeoState, GeometryTopology, Vec3 } from "./types"

function faceRange(topology: GeometryTopology, face: number) {
  const start = topology.faceOffsets[face]
  const end = face + 1 < topology.faceOffsets.length ? topology.faceOffsets[face + 1] : topology.cornerPointIndices.length
  return [start, end] as const
}

function identity(count: number) {
  return Array.from({ length: count }, (_, i) => i)
}

// ---------------------------------------------------------------------------
// Triangulate (geometry/intern/mesh_triangulate.cc)
// ---------------------------------------------------------------------------

export type QuadMethod = "BEAUTY" | "FIXED" | "FIXED_ALTERNATE" | "SHORTEST_DIAGONAL" | "LONGEST_DIAGONAL"
export type NgonMethod = "BEAUTY" | "CLIP"

function dist2(a: Vec3, b: Vec3) {
  return Math.fround(Math.fround((a[0] - b[0]) ** 2) + Math.fround((a[1] - b[1]) ** 2) + Math.fround((a[2] - b[2]) ** 2))
}

/** True for Edge_0_2 (split along corners 0-2), false for Edge_1_3. */
function quadUses02(p: Vec3[], method: QuadMethod): boolean {
  switch (method) {
    case "FIXED":
      return true
    case "FIXED_ALTERNATE":
      return false
    case "SHORTEST_DIAGONAL":
      return dist2(p[0], p[2]) < dist2(p[1], p[3])
    case "LONGEST_DIAGONAL":
      return dist2(p[0], p[2]) > dist2(p[1], p[3])
    default: {
      const flip = isQuadFlipV3(p[1], p[2], p[3], p[0])
      if (flip & 1) return true
      if (flip & 2) return false
      return edgeCalcRotateBeautyArea(p[1], p[2], p[3], p[0], false) > 0
    }
  }
}

export function triangulateBlender(mesh: GeoState, selection: boolean[], quadMethod: QuadMethod, ngonMethod: NgonMethod): GeoState {
  const topology = mesh.topology!
  const positionData = mesh.domains.point.attributes.position.data
  const pos = (v: number): Vec3 => [positionData[v * 3], positionData[v * 3 + 1], positionData[v * 3 + 2]]
  const faceCount = topology.faceOffsets.length
  const quads: number[] = []
  const ngons: number[] = []
  for (let f = 0; f < faceCount; f += 1) {
    if (!selection[f]) continue
    const [start, end] = faceRange(topology, f)
    if (end - start === 4) quads.push(f)
    else if (end - start > 4) ngons.push(f)
  }
  if (quads.length === 0 && ngons.length === 0) return mesh

  const triCorners: number[][] = []
  const triFaces: number[] = []
  for (const f of ngons) {
    const [start, end] = faceRange(topology, f)
    const verts = Array.from(topology.cornerPointIndices.subarray(start, end))
    const normal = faceNormals(verts.map(pos), [verts.map((_, i) => i)])[0]
    const m = axisDominantV3ToM3Negate(normal)
    const proj = verts.map((v) => projectToM3(m, pos(v)))
    const tris = polyfillCalc(proj, 1)
    if (ngonMethod === "BEAUTY") polyfillBeautify(proj, tris)
    for (const tri of tris) {
      triCorners.push(tri.map((k: number) => start + k))
      triFaces.push(f)
    }
  }
  for (const f of quads) {
    const [start] = faceRange(topology, f)
    const p = [0, 1, 2, 3].map((k) => pos(topology.cornerPointIndices[start + k]))
    const map = quadUses02(p, quadMethod) ? [2, 0, 1, 0, 2, 3] : [1, 3, 0, 3, 1, 2]
    triCorners.push(map.slice(0, 3).map((k) => start + k), map.slice(3).map((k) => start + k))
    triFaces.push(f, f)
  }
  const affected = new Set([...quads, ...ngons])
  const cornerMap: number[] = []
  const faceMap: number[] = []
  const sizes: number[] = []
  triCorners.forEach((tri, i) => {
    cornerMap.push(...tri)
    faceMap.push(triFaces[i])
    sizes.push(3)
  })
  for (let f = 0; f < faceCount; f += 1) {
    if (affected.has(f)) continue
    const [start, end] = faceRange(topology, f)
    for (let c = start; c < end; c += 1) cornerMap.push(c)
    faceMap.push(f)
    sizes.push(end - start)
  }
  const result = buildMesh(mesh.label, {
    positions: positionData,
    edges: topology.edgePointIndices,
    faceSizes: sizes,
    cornerVerts: cornerMap.map((c) => topology.cornerPointIndices[c]),
  })
  gatherDomain(result, mesh, "point", identity(mesh.domains.point.count))
  const edgeCount = result.domains.edge.count
  gatherDomain(result, mesh, "edge", identity(mesh.domains.edge.count))
  result.domains.edge.count = edgeCount
  for (const [name, attribute] of Object.entries(result.domains.edge.attributes)) {
    const data = new (attribute.data.constructor as { new (n: number): typeof attribute.data })(edgeCount * attribute.itemSize)
    data.set(attribute.data.subarray(0, Math.min(attribute.data.length, data.length)))
    result.domains.edge.attributes[name] = { ...attribute, data }
  }
  gatherDomain(result, mesh, "face", faceMap)
  gatherDomain(result, mesh, "corner", cornerMap)
  result.metadata = { ...mesh.metadata, captured: mesh.metadata.captured.slice(), sourceNodes: mesh.metadata.sourceNodes.slice() }
  return result
}
