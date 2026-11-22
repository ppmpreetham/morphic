/**
 * UV Unwrap (node_geo_uv_unwrap.cc) and Pack UV Islands (node_geo_uv_pack_islands.cc), driving
 * the ported Blender parametrizer (blender/uvParametrizer.ts) and packer (blender/uvPack.ts)
 * exactly like the node code does.
 */
import { ParamHandle } from "./blender/uvParametrizer"
import { RotationMethod, ShapeMethod, UVPackIslandParams } from "./blender/uvPack"
import type { GeoState, Vec3 } from "./types"

const f = Math.fround

export type UnwrapMethod = "ANGLE_BASED" | "CONFORMAL" | "MINIMUM_STRETCH"

export interface UnwrapOptions {
  method?: UnwrapMethod
  fillHoles?: boolean
  margin?: number
}

function addFaces(handle: ParamHandle, mesh: GeoState, faceSelection: boolean[]) {
  const t = mesh.topology!
  const pos = mesh.domains.point.attributes.position.data
  const faceCount = t.faceOffsets.length
  for (let face = 0; face < faceCount; face++) {
    if (!faceSelection[face]) continue
    const start = t.faceOffsets[face]
    const end = face + 1 < faceCount ? t.faceOffsets[face + 1] : t.cornerPointIndices.length
    const vkeys: number[] = []
    const co: Vec3[] = []
    const uv: number[] = []
    for (let c = start; c < end; c++) {
      const v = t.cornerPointIndices[c]
      vkeys.push(v)
      co.push([f(pos[v * 3]), f(pos[v * 3 + 1]), f(pos[v * 3 + 2])])
      uv.push(c)
    }
    handle.faceAdd(face, vkeys, co, uv)
  }
}

/** Returns per-corner UVs (x, y, 0). Corners of unselected faces / failed charts stay (0, 0). */
export function unwrapUVs(mesh: GeoState, faceSelection: boolean[], seams: boolean[], options: UnwrapOptions = {}): Float32Array {
  const t = mesh.topology!
  const cornerCount = t.cornerPointIndices.length
  const out = new Float32Array(cornerCount * 3)
  if (!faceSelection.some(Boolean)) return out
  const uvs = new Float32Array(cornerCount * 2)
  const handle = new ParamHandle(uvs)
  addFaces(handle, mesh, faceSelection)
  const edges = t.edgePointIndices
  for (let e = 0; e < seams.length; e++) {
    if (seams[e]) handle.edgeSetSeam(edges[e * 2], edges[e * 2 + 1])
  }
  const params = new UVPackIslandParams()
  params.margin = f(options.margin ?? 0.001)
  params.rotateMethod = RotationMethod.Any
  handle.constructEnd(options.fillHoles ?? true, false)
  handle.lscm((options.method ?? "ANGLE_BASED") === "ANGLE_BASED")
  handle.average()
  handle.pack(params)
  handle.flush()
  for (let c = 0; c < cornerCount; c++) {
    out[c * 3] = uvs[c * 2]
    out[c * 3 + 1] = uvs[c * 2 + 1]
  }
  return out
}

export interface PackOptions {
  rotate: boolean
  margin: number
  shape: "AABB" | "CONVEX" | "CONCAVE"
  bottomLeft: readonly number[]
  topRight: readonly number[]
}

/** Pack UV Islands: `uvIn` holds 3 floats per corner; returns the packed copy (3 per corner). */
export function packUVs(mesh: GeoState, faceSelection: boolean[], uvIn: ArrayLike<number>, options: PackOptions): Float32Array {
  const t = mesh.topology!
  const cornerCount = t.cornerPointIndices.length
  const out = new Float32Array(cornerCount * 3)
  for (let i = 0; i < cornerCount * 3; i++) out[i] = uvIn[i]
  if (!faceSelection.some(Boolean)) return out
  const uvs = new Float32Array(cornerCount * 2)
  for (let c = 0; c < cornerCount; c++) {
    uvs[c * 2] = uvIn[c * 3]
    uvs[c * 2 + 1] = uvIn[c * 3 + 1]
  }
  const handle = new ParamHandle(uvs)
  addFaces(handle, mesh, faceSelection)
  handle.constructEnd(true, true)
  const params = new UVPackIslandParams()
  params.shapeMethod = options.shape === "CONVEX" ? ShapeMethod.Convex : options.shape === "CONCAVE" ? ShapeMethod.Concave : ShapeMethod.Aabb
  params.rotateMethod = options.rotate ? RotationMethod.Any : RotationMethod.None
  params.margin = f(options.margin)
  const [bx, by] = [f(options.bottomLeft[0]), f(options.bottomLeft[1])]
  const [tx, ty] = [f(options.topRight[0]), f(options.topRight[1])]
  if (tx > bx && ty > by) {
    params.udimBaseOffset = [bx, by]
    params.targetExtent = f(ty - by)
    params.targetAspectY = f(f(tx - bx) / f(ty - by))
  }
  handle.pack(params)
  handle.flush()
  for (let c = 0; c < cornerCount; c++) {
    out[c * 3] = uvs[c * 2]
    out[c * 3 + 1] = uvs[c * 2 + 1]
  }
  return out
}
