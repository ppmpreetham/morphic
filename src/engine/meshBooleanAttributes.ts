/**
 * Mesh Boolean attribute propagation, ported from Blender 5.1:
 *  - geometry/intern/mesh_boolean.cc: `imesh_to_mesh`, `copy_or_interp_loop_attributes`,
 *    `interpolate_corner_attributes`, `gather_attributes_with_check` (EXACT solver)
 *  - geometry/intern/mesh_boolean_manifold.cc: `meshgl_to_mesh`, `OutToInMaps`,
 *    `get_intersecting_edges` (MANIFOLD solver)
 *  - bmesh/tools/bmesh_intersect.cc + bmesh_polygon_edgenet.cc + `BM_edge_split` (FLOAT
 *    solver: BMesh custom-data behavior of split edges, new verts and edge-net faces)
 *  - geometry/intern/realize_instances.cc material index remapping of the joined mesh.
 *
 * The boolean kernel (meshBoolean.ts) reports, for every output element, where it came from;
 * this module turns that provenance into output attributes the way each solver does.
 */
import { buildMesh } from "./mesh"
import { meshMaterials } from "./componentOps"
import { axisDominantV3ToM3, projectToM3 } from "./blender/polyfillExact"
import type { AttributeBuffer, GeoState, NumericArray, Vec3 } from "./types"

export type AttributeSolver = "EXACT" | "FLOAT" | "MANIFOLD"

/** Where each output element came from (indices are into the joined input mesh). */
export interface BooleanProvenance {
  positions: Vec3[]
  faces: number[][]
  /** Input face (joined index) of every output face. */
  faceSrc: number[]
  /** Joined input vertex of each output vertex, -1 for new vertices. */
  vertSrc: number[]
  /** EXACT only: `Vert::orig` (the vertex index local to its input mesh), -1 for new. */
  vertOrigLocal?: number[]
  /** Input edge (joined index) of each face side (corner i -> i + 1), -1 when new. */
  faceEdgeSrc: number[][]
  /** EXACT: face sides that are intersection edges (`Face::is_intersect`). */
  faceIsect?: boolean[][]
  /**
   * FLOAT: the output face was rebuilt by BM_face_split_edgenet (its input face received
   * intersection edges), so its loops are new BMesh loops.
   */
  faceNetted?: boolean[]
  /**
   * FLOAT: verts inserted into split input edges, keyed by the joined vertex pair "lo,hi" and
   * sorted from the lower joined vertex (`vert` is the output vertex, -1 if not kept).
   */
  edgeSplits?: Map<string, { vert: number; co: Vec3 }[]>
}

/** Joined operand mesh plus per-operand element offsets (MeshOffsets). */
export interface JoinedOperands {
  mesh: GeoState
  vertStart: number[]
  faceStart: number[]
  edgeStart: number[]
}

// ---------------------------------------------------------------------------
// Joining operands
// ---------------------------------------------------------------------------

function newLike(data: NumericArray, length: number): NumericArray {
  const Ctor = data.constructor as new (n: number) => NumericArray
  return new Ctor(length)
}

const KIND_RANK: Record<string, number> = { bool: 0, int: 1, float: 2, vec2: 3, vec3: 4, vec4: 5, mat4: 6 }

/**
 * Concatenates the operands (Blender's `join_meshes_with_transforms` / BMesh concatenation).
 * `materialMode` "realize" remaps material indices like realize_instances (EXACT, MANIFOLD);
 * "raw" keeps them (FLOAT, where BMesh keeps each face's mat_nr).
 */
export function joinOperands(operands: GeoState[], materialMode: "realize" | "raw"): JoinedOperands {
  const vertStart = [0]
  const faceStart = [0]
  const edgeStart = [0]
  const positions: number[] = []
  const faceSizes: number[] = []
  const cornerVerts: number[] = []
  const cornerEdges: number[] = []
  const edges: number[] = []
  for (const op of operands) {
    const v0 = vertStart[vertStart.length - 1]
    const e0 = edgeStart[edgeStart.length - 1]
    const topo = op.topology
    const pos = op.domains.point.attributes.position?.data
    for (let i = 0; i < op.domains.point.count * 3; i += 1) positions.push(Number(pos?.[i] ?? 0))
    if (topo) {
      const fc = op.domains.face.count
      for (let f = 0; f < fc; f += 1) {
        const s = topo.faceOffsets[f]
        const e = f + 1 < fc ? topo.faceOffsets[f + 1] : topo.cornerPointIndices.length
        faceSizes.push(e - s)
      }
      for (let c = 0; c < topo.cornerPointIndices.length; c += 1) {
        cornerVerts.push(topo.cornerPointIndices[c] + v0)
        cornerEdges.push((topo.cornerEdgeIndices?.[c] ?? 0) + e0)
      }
      for (let i = 0; i < topo.edgePointIndices.length; i += 1) edges.push(topo.edgePointIndices[i] + v0)
    }
    vertStart.push(v0 + op.domains.point.count)
    faceStart.push(faceStart[faceStart.length - 1] + op.domains.face.count)
    edgeStart.push(e0 + op.domains.edge.count)
  }
  const mesh = buildMesh("Boolean Operands", { positions, faceSizes, cornerVerts, edges, cornerEdges })
  for (const domain of ["point", "edge", "face", "corner"] as const) {
    const kinds = new Map<string, AttributeBuffer>()
    for (const op of operands) {
      for (const [name, attribute] of Object.entries(op.domains[domain].attributes)) {
        if (domain === "point" && name === "position") continue
        const previous = kinds.get(name)
        if (!previous || KIND_RANK[attribute.kind] > KIND_RANK[previous.kind]) kinds.set(name, attribute)
      }
    }
    const total = mesh.domains[domain].count
    for (const [name, proto] of kinds) {
      const itemSize = proto.itemSize
      const data = newLike(proto.data, total * itemSize)
      let offset = 0
      for (const op of operands) {
        const count = op.domains[domain].count
        const source = op.domains[domain].attributes[name]
        if (source) {
          for (let i = 0; i < count; i += 1) {
            for (let c = 0; c < itemSize; c += 1) {
              const v = source.itemSize === 1 ? source.data[i] : c < source.itemSize ? source.data[i * source.itemSize + c] : 0
              data[(offset + i) * itemSize + c] = Number(v)
            }
          }
        }
        offset += count
      }
      mesh.domains[domain].attributes[name] = { ...proto, name, itemSize, data }
    }
  }
  if (materialMode === "realize") applyRealizeMaterials(mesh, operands, faceStart)
  return { mesh, vertStart, faceStart, edgeStart }
}

/** realize_instances.cc: material slots merged into one ordered set, indices remapped. */
function applyRealizeMaterials(mesh: GeoState, operands: GeoState[], faceStart: number[]) {
  const all: string[] = []
  const maps = operands.map((op) => {
    const slots = meshMaterials(op)
    return (slots.length > 0 ? slots : [""]).map((name) => {
      let index = all.indexOf(name)
      if (index < 0) {
        index = all.length
        all.push(name)
      }
      return index
    })
  })
  const anyIndex = operands.some((op) => op.domains.face.attributes.material_index)
  if (!anyIndex && all.length <= 1) {
    delete mesh.domains.face.attributes.material_index
    return
  }
  const data = new Int32Array(mesh.domains.face.count)
  operands.forEach((op, i) => {
    const src = op.domains.face.attributes.material_index
    const map = maps[i]
    for (let f = 0; f < op.domains.face.count; f += 1) {
      const local = src ? Number(src.data[f]) : 0
      data[faceStart[i] + f] = local >= 0 && local < map.length ? map[local] : map[0]
    }
  })
  mesh.domains.face.attributes.material_index = { name: "material_index", kind: "int", itemSize: 1, data }
}

// ---------------------------------------------------------------------------
// interp_weights_poly_v2 (math_geom.cc)
// ---------------------------------------------------------------------------

const f32 = Math.fround

/** C `round`: halfway cases away from zero. */
function roundHalfAway(x: number) {
  return x < 0 ? -Math.round(-x) : Math.round(x)
}
const FLT_EPSILON = 1.1920928955078125e-7

function meanValueHalfTan(d0: number[], l0: number, d1: number[], l1: number) {
  const area = d0[0] * d1[1] - d0[1] * d1[0]
  if (area !== 0) {
    const dot = d0[0] * d1[0] + d0[1] * d1[1]
    const result = (l0 * l1 - dot) / area
    if (Number.isFinite(result)) return result
  }
  return 0
}

function distSquaredToSegment(p: number[], a: number[], b: number[]) {
  const ab = [b[0] - a[0], b[1] - a[1]]
  const len = ab[0] * ab[0] + ab[1] * ab[1]
  let t = len > 0 ? ((p[0] - a[0]) * ab[0] + (p[1] - a[1]) * ab[1]) / len : 0
  t = Math.min(Math.max(t, 0), 1)
  const dx = p[0] - (a[0] + ab[0] * t)
  const dy = p[1] - (a[1] + ab[1] * t)
  return dx * dx + dy * dy
}

export function interpWeightsPolyV2(v: number[][], co: number[]): number[] {
  const n = v.length
  const w = new Array<number>(n).fill(0)
  let maxValue = 0
  for (let i = 0; i < n; i += 1) {
    maxValue = Math.max(maxValue, Math.abs(f32(v[i][0] - co[0])), Math.abs(f32(v[i][1] - co[1])))
  }
  const eps = f32(16 * FLT_EPSILON * maxValue)
  const epsSq = eps * eps
  const dir = (p: number[]) => {
    const d = [f32(p[0] - co[0]), f32(p[1] - co[1])]
    return { d, len: Math.hypot(d[0], d[1]) }
  }
  let iCurr = n - 1
  let iNext = 0
  let dCurr = dir(v[(n - 2 + n) % n])
  let dNext = dir(v[n - 1])
  let htPrev = meanValueHalfTan(dCurr.d, dCurr.len, dNext.d, dNext.len)
  let totweight = 0
  let flag = 0
  while (iNext < n) {
    if (dNext.len < eps) {
      flag = 1
      break
    }
    if (distSquaredToSegment(co, v[iCurr], v[iNext]) < epsSq) {
      flag = 2
      break
    }
    dCurr = dNext
    dNext = dir(v[iNext])
    const ht = meanValueHalfTan(dCurr.d, dCurr.len, dNext.d, dNext.len)
    w[iCurr] = dCurr.len === 0 ? 0 : f32((htPrev + ht) / dCurr.len)
    totweight = f32(totweight + w[iCurr])
    iCurr = iNext++
    htPrev = ht
  }
  if (flag) {
    w.fill(0)
    if (flag === 1) {
      w[iCurr] = 1
    } else {
      const a = v[iCurr]
      const b = v[iNext]
      const u = [b[0] - a[0], b[1] - a[1]]
      const dd = u[0] * u[0] + u[1] * u[1]
      let fac = dd > 0 ? ((co[0] - a[0]) * u[0] + (co[1] - a[1]) * u[1]) / dd : 0
      fac = Math.min(Math.max(fac, 0), 1)
      w[iCurr] = 1 - fac
      w[iNext] = fac
    }
  } else if (totweight !== 0) {
    for (let i = 0; i < n; i += 1) w[i] = f32(w[i] / totweight)
  }
  return w
}

// ---------------------------------------------------------------------------
// Output construction
// ---------------------------------------------------------------------------

function faceRange(mesh: GeoState, f: number): [number, number] {
  const topo = mesh.topology!
  const s = topo.faceOffsets[f]
  const e = f + 1 < topo.faceOffsets.length ? topo.faceOffsets[f + 1] : topo.cornerPointIndices.length
  return [s, e]
}

function positionOf(mesh: GeoState, v: number): Vec3 {
  const p = mesh.domains.point.attributes.position.data
  return [Number(p[v * 3]), Number(p[v * 3 + 1]), Number(p[v * 3 + 2])]
}

function newellNormal(points: Vec3[]): Vec3 {
  const n: Vec3 = [0, 0, 0]
  for (let i = 0; i < points.length; i += 1) {
    const a = points[i]
    const b = points[(i + 1) % points.length]
    n[0] += (a[1] - b[1]) * (a[2] + b[2])
    n[1] += (a[2] - b[2]) * (a[0] + b[0])
    n[2] += (a[0] - b[0]) * (a[1] + b[1])
  }
  const l = Math.hypot(n[0], n[1], n[2])
  return l > 0 ? [n[0] / l, n[1] / l, n[2] / l] : [0, 0, 1]
}

function gather(src: AttributeBuffer, map: ArrayLike<number>, count: number): AttributeBuffer {
  const size = src.itemSize
  const data = newLike(src.data, count * size)
  for (let i = 0; i < count; i += 1) {
    const s = map[i]
    if (s < 0) continue
    for (let c = 0; c < size; c += 1) data[i * size + c] = src.data[s * size + c]
  }
  return { ...src, data }
}

/** MeshesToIMeshInfo::input_mesh_for_imesh_face / mesh_id_for_face. */
function meshForFace(joined: JoinedOperands, face: number) {
  for (let i = 0; i + 1 < joined.faceStart.length; i += 1) if (face < joined.faceStart[i + 1]) return i
  return joined.faceStart.length - 2
}

/**
 * Builds the output mesh of a boolean and propagates the joined input's attributes.
 * Returns the mesh; the "Intersecting Edges" selection (EXACT / MANIFOLD) is stored as the
 * edge attribute `isectName` when given.
 */
export function buildBooleanOutput(
  joined: JoinedOperands,
  prov: BooleanProvenance,
  solver: AttributeSolver,
  isectName?: string,
): GeoState {
  const src = joined.mesh
  const positions = new Float32Array(prov.positions.length * 3)
  prov.positions.forEach((p, i) => positions.set(p, i * 3))
  const out = buildMesh("Mesh Boolean", {
    positions,
    faceSizes: prov.faces.map((f) => f.length),
    cornerVerts: prov.faces.flat(),
  })
  const topo = out.topology!
  const vertCount = out.domains.point.count
  const edgeCount = out.domains.edge.count
  const faceCount = out.domains.face.count
  const cornerCount = out.domains.corner.count
  const srcTopo = src.topology!

  // --- Face map / material index -------------------------------------------------------
  const faceMap = prov.faceSrc

  // --- Vertex map --------------------------------------------------------------------
  let vertMap: number[]
  if (solver === "EXACT") {
    // imesh_to_mesh gathers with `Vert::orig`, which is the index local to the input mesh the
    // vertex came from (meshes_to_imesh), used directly as a joined-mesh index.
    vertMap = prov.vertOrigLocal ?? prov.vertSrc
  } else if (solver === "MANIFOLD") {
    // OutToInMaps::ensure_vertex_map: first input vertex of the corresponding input face with
    // exactly the same position.
    vertMap = new Array<number>(vertCount).fill(-1)
    for (let f = 0; f < faceCount; f += 1) {
      const [s, e] = faceRange(src, faceMap[f])
      for (const v of prov.faces[f]) {
        if (vertMap[v] !== -1) continue
        const p = [positions[v * 3], positions[v * 3 + 1], positions[v * 3 + 2]]
        for (let c = s; c < e; c += 1) {
          const iv = srcTopo.cornerPointIndices[c]
          const q = positionOf(src, iv)
          if (f32(q[0]) === p[0] && f32(q[1]) === p[1] && f32(q[2]) === p[2]) {
            vertMap[v] = iv
            break
          }
        }
      }
    }
  } else {
    vertMap = prov.vertSrc
  }

  // --- Corner map (an output corner that is an unchanged input corner) -------------------
  const cornerMap = new Array<number>(cornerCount).fill(-1)
  for (let f = 0; f < faceCount; f += 1) {
    const [s, e] = faceRange(src, faceMap[f])
    const os = topo.faceOffsets[f]
    prov.faces[f].forEach((v, k) => {
      if (solver === "MANIFOLD") {
        const iv = vertMap[v]
        if (iv < 0) return
        for (let c = s; c < e; c += 1) {
          if (srcTopo.cornerPointIndices[c] === iv) {
            cornerMap[os + k] = c
            return
          }
        }
        return
      }
      const p = [positions[v * 3], positions[v * 3 + 1], positions[v * 3 + 2]]
      for (let c = s; c < e; c += 1) {
        const iv = srcTopo.cornerPointIndices[c]
        if (iv === prov.vertSrc[v]) {
          cornerMap[os + k] = c
          return
        }
      }
      for (let c = s; c < e; c += 1) {
        const q = positionOf(src, srcTopo.cornerPointIndices[c])
        if (f32(q[0]) === p[0] && f32(q[1]) === p[1] && f32(q[2]) === p[2]) {
          cornerMap[os + k] = c
          return
        }
      }
    })
  }

  // --- Edge map ----------------------------------------------------------------------
  let edgeMap: number[]
  if (solver === "MANIFOLD") {
    edgeMap = manifoldEdgeMap(joined, out, faceMap, vertMap, cornerMap)
  } else {
    edgeMap = new Array<number>(edgeCount).fill(-1)
    for (let f = 0; f < faceCount; f += 1) {
      const os = topo.faceOffsets[f]
      prov.faceEdgeSrc[f].forEach((e, k) => {
        if (e >= 0) edgeMap[topo.cornerEdgeIndices![os + k]] = e
      })
    }
  }

  // --- Copy point / edge / face attributes ------------------------------------------
  for (const [name, attribute] of Object.entries(src.domains.point.attributes)) {
    if (name === "position") continue
    out.domains.point.attributes[name] = gather(attribute, vertMap, vertCount)
  }
  for (const [name, attribute] of Object.entries(src.domains.edge.attributes)) {
    out.domains.edge.attributes[name] = gather(attribute, edgeMap, edgeCount)
  }
  for (const [name, attribute] of Object.entries(src.domains.face.attributes)) {
    out.domains.face.attributes[name] = gather(attribute, faceMap, faceCount)
  }

  // --- Corner attributes (copy or interpolate in the input face) ----------------------
  const cornerAttrs = Object.entries(src.domains.corner.attributes)
  // BM_face_split_edgenet only copies / interpolates loop data when a loop layer supports
  // math (CustomData_has_math: float2 and color layers); otherwise the rebuilt faces keep the
  // default (zero) loop data.
  const hasMath = cornerAttrs.some(([, a]) => a.kind === "vec2" || (a.kind === "vec4" && a.dataType !== "QUATERNION"))
  if (cornerAttrs.length > 0) {
    const layers = cornerAttrs.map(([name, a]) => {
      const buffer: AttributeBuffer = { ...a, name, data: newLike(a.data, cornerCount * a.itemSize) }
      out.domains.corner.attributes[name] = buffer
      return { src: a, dst: buffer }
    })
    if (solver === "FLOAT") {
      floatCornerAttributes(src, prov, out, layers, hasMath)
    } else {
      mixerCornerAttributes(src, prov, out, layers, cornerMap)
    }
  }

  // --- Intersecting edges -----------------------------------------------------------
  if (isectName) {
    const flags = new Float32Array(edgeCount)
    if (solver === "EXACT") {
      for (let f = 0; f < faceCount; f += 1) {
        const os = topo.faceOffsets[f]
        prov.faceIsect?.[f]?.forEach((is, k) => {
          if (is) flags[topo.cornerEdgeIndices![os + k]] = 1
        })
      }
    } else if (solver === "MANIFOLD") {
      const first = new Array<number>(edgeCount).fill(-1)
      for (let f = 0; f < faceCount; f += 1) {
        const os = topo.faceOffsets[f]
        for (let k = 0; k < prov.faces[f].length; k += 1) {
          const e = topo.cornerEdgeIndices![os + k]
          if (first[e] === -1) first[e] = f
          else if (meshForFace(joined, faceMap[f]) !== meshForFace(joined, faceMap[first[e]])) flags[e] = 1
        }
      }
    }
    out.domains.edge.attributes[isectName] = { name: isectName, kind: "bool", itemSize: 1, data: flags }
  }
  return out
}

/** OutToInMaps::ensure_edge_map (mesh_boolean_manifold.cc). */
function manifoldEdgeMap(joined: JoinedOperands, out: GeoState, faceMap: number[], vertMap: number[], cornerMap: number[]) {
  const src = joined.mesh
  const st = src.topology!
  const ot = out.topology!
  const edgeCount = out.domains.edge.count
  const edgeMap = new Array<number>(edgeCount).fill(-1)
  const done = new Array<boolean>(edgeCount).fill(false)
  const outPos = (v: number) => positionOf(out, v)
  const inPos = (v: number) => positionOf(src, v)
  const sameDir = (p1: Vec3, p2: Vec3, q1: Vec3, q2: Vec3) => {
    const p = [f32(p1[0] - p2[0]), f32(p1[1] - p2[1]), f32(p1[2] - p2[2])]
    const q = [f32(q1[0] - q2[0]), f32(q1[1] - q2[1]), f32(q1[2] - q2[2])]
    const pq = f32(Math.hypot(p[0], p[1], p[2]) * Math.hypot(q[0], q[1], q[2]))
    if (pq === 0) return true
    const c = Math.abs((p[0] * q[0] + p[1] * q[1] + p[2] * q[2]) / pq)
    return Math.abs(c - 1) <= 1e-5
  }
  for (let f = 0; f < out.domains.face.count; f += 1) {
    const inFace = faceMap[f]
    const [is, ie] = faceRange(src, inFace)
    const mesh = meshForFace(joined, inFace)
    const vr0 = joined.vertStart[mesh]
    const vr1 = joined.vertStart[mesh + 1]
    const [os, oe] = faceRange(out, f)
    for (let oc = os; oc < oe; oc += 1) {
      const ic = cornerMap[oc]
      if (ic === -1) continue
      const oeIdx = ot.cornerEdgeIndices![oc]
      if (done[oeIdx]) continue
      const outV = ot.cornerPointIndices[oc]
      const inE = st.cornerEdgeIndices![ic]
      const inV = st.cornerPointIndices[ic]
      let oev = [ot.edgePointIndices[oeIdx * 2], ot.edgePointIndices[oeIdx * 2 + 1]]
      if (oev[0] !== outV) oev = [oev[1], oev[0]]
      let iev = [st.edgePointIndices[inE * 2], st.edgePointIndices[inE * 2 + 1]]
      if (iev[0] !== inV) iev = [iev[1], iev[0]]
      let rep = -1
      const end = vertMap[oev[1]]
      if (end === iev[1]) rep = inE
      else if (!(end >= vr0 && end < vr1)) {
        if (sameDir(outPos(oev[0]), outPos(oev[1]), inPos(iev[0]), inPos(iev[1]))) rep = inE
      }
      if (rep === -1) {
        const icPrev = ic === is ? ie - 1 : ic - 1
        const inEPrev = st.cornerEdgeIndices![icPrev]
        const inVPrev = st.cornerPointIndices[icPrev]
        let ievp = [st.edgePointIndices[inEPrev * 2], st.edgePointIndices[inEPrev * 2 + 1]]
        if (ievp[0] !== inVPrev) ievp = [ievp[1], ievp[0]]
        if (vertMap[oev[0]] === ievp[1]) {
          if (vertMap[oev[1]] === ievp[0]) rep = inEPrev
          else if (vertMap[oev[1]] === -1) {
            if (sameDir(outPos(oev[0]), outPos(oev[1]), inPos(ievp[0]), inPos(ievp[1]))) rep = inEPrev
          }
        }
      }
      if (rep !== -1) {
        edgeMap[oeIdx] = rep
        done[oeIdx] = true
      }
    }
  }
  return edgeMap
}

interface CornerLayer {
  src: AttributeBuffer
  dst: AttributeBuffer
}

/** Per-layer value tuple of one loop. */
type LoopValues = number[][]

function loopValues(layers: CornerLayer[], corner: number): LoopValues {
  return layers.map(({ src }) => {
    const out: number[] = []
    for (let c = 0; c < src.itemSize; c += 1) out.push(Number(src.data[corner * src.itemSize + c]))
    return out
  })
}

function writeLoop(layers: CornerLayer[], corner: number, values: LoopValues) {
  layers.forEach(({ dst }, i) => {
    for (let c = 0; c < dst.itemSize; c += 1) dst.data[corner * dst.itemSize + c] = values[i][c]
  })
}

/** CustomData_bmesh_interp with each layer type's interp callback (customdata.cc). */
function bmeshInterp(layers: CornerLayer[], sources: LoopValues[], weights: number[]): LoopValues {
  return layers.map(({ src }, li) => {
    const out: number[] = []
    for (let c = 0; c < src.itemSize; c += 1) {
      if (src.kind === "bool") {
        // layerInterp_propbool
        out.push(sources.some((v, i) => v[li][c] !== 0 && weights[i] > 0) ? 1 : 0)
        continue
      }
      let acc = 0
      for (let i = 0; i < sources.length; i += 1) acc = f32(acc + f32(sources[i][li][c] * weights[i]))
      // layerInterp_propInt rounds the weighted sum.
      out.push(src.kind === "int" ? roundHalfAway(acc) : acc)
    }
    return out
  })
}

/**
 * FLOAT solver loop data. BM_edge_split interpolates the loops of split verts along the edge
 * (BM_data_interp_face_vert_edge, walking from the BMesh edge's v1); faces that receive
 * intersection edges are rebuilt by BM_face_split_edgenet, which copies loop data at the old
 * boundary verts and interpolates the rest with mean value weights over the old boundary, but
 * only when some loop layer supports math -- otherwise the rebuilt loops stay zero.
 */
function floatCornerAttributes(src: GeoState, prov: BooleanProvenance, out: GeoState, layers: CornerLayer[], hasMath: boolean) {
  const st = src.topology!
  const ot = out.topology!
  const outOfJoined = new Map<number, number>()
  prov.vertSrc.forEach((j, o) => {
    if (j >= 0) outOfJoined.set(j, o)
  })
  interface BoundaryLoop {
    vert: number
    co: Vec3
    values: LoopValues
  }
  const boundaries = new Map<number, BoundaryLoop[]>()
  const boundaryOf = (face: number) => {
    let boundary = boundaries.get(face)
    if (boundary) return boundary
    boundary = []
    const [s, e] = faceRange(src, face)
    const n = e - s
    for (let k = 0; k < n; k += 1) {
      const ck = s + k
      const ck1 = s + ((k + 1) % n)
      const vk = st.cornerPointIndices[ck]
      const vk1 = st.cornerPointIndices[ck1]
      boundary.push({ vert: outOfJoined.get(vk) ?? -1, co: positionOf(src, vk), values: loopValues(layers, ck) })
      const splits = prov.edgeSplits?.get(`${Math.min(vk, vk1)},${Math.max(vk, vk1)}`)
      if (!splits || splits.length === 0) continue
      // Walk from the BMesh edge's v1 (the mesh edge's first vertex).
      const edge = st.cornerEdgeIndices![ck]
      const v1 = st.edgePointIndices[edge * 2]
      const fromK = v1 === vk
      const ordered = (vk < vk1) === fromK ? splits : splits.slice().reverse()
      let prevCo = fromK ? positionOf(src, vk) : positionOf(src, vk1)
      let prevVal = loopValues(layers, fromK ? ck : ck1)
      const endCo = fromK ? positionOf(src, vk1) : positionOf(src, vk)
      const endVal = loopValues(layers, fromK ? ck1 : ck)
      const inserted: BoundaryLoop[] = []
      for (const split of ordered) {
        const d = [endCo[0] - prevCo[0], endCo[1] - prevCo[1], endCo[2] - prevCo[2]]
        const dd = d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
        let fac = dd > 0 ? ((split.co[0] - prevCo[0]) * d[0] + (split.co[1] - prevCo[1]) * d[1] + (split.co[2] - prevCo[2]) * d[2]) / dd : 0
        fac = Math.min(Math.max(f32(fac), 0), 1)
        const values = bmeshInterp(layers, [endVal, prevVal], [fac, 1 - fac])
        inserted.push({ vert: split.vert, co: split.co, values })
        prevCo = split.co
        prevVal = values
      }
      boundary.push(...(fromK ? inserted : inserted.reverse()))
    }
    boundaries.set(face, boundary)
    return boundary
  }
  const projections = new Map<number, { mat: number[][]; cos: number[][] }>()
  for (let f = 0; f < out.domains.face.count; f += 1) {
    const face = prov.faceSrc[f]
    if (prov.faceNetted?.[f] && !hasMath) continue
    const boundary = boundaryOf(face)
    const [os, oe] = faceRange(out, f)
    for (let oc = os; oc < oe; oc += 1) {
      const v = ot.cornerPointIndices[oc]
      const loop = boundary.find((b) => b.vert === v)
      if (loop) {
        writeLoop(layers, oc, loop.values)
        continue
      }
      let proj = projections.get(face)
      if (!proj) {
        const [s, e] = faceRange(src, face)
        const pts: Vec3[] = []
        for (let c = s; c < e; c += 1) pts.push(positionOf(src, st.cornerPointIndices[c]))
        const mat = axisDominantV3ToM3(newellNormal(pts))
        proj = { mat, cos: boundary.map((b) => projectToM3(mat, b.co)) }
        projections.set(face, proj)
      }
      const w = interpWeightsPolyV2(proj.cos, projectToM3(proj.mat, positionOf(out, v)))
      writeLoop(layers, oc, bmeshInterp(layers, boundary.map((b) => b.values), w))
    }
  }
}

/** interpolate_corner_attributes (geometry/intern/mesh_boolean.cc) with DefaultMixer. */
function mixerCornerAttributes(src: GeoState, prov: BooleanProvenance, out: GeoState, layers: CornerLayer[], cornerMap: number[]) {
  const st = src.topology!
  const ot = out.topology!
  for (let f = 0; f < out.domains.face.count; f += 1) {
    const [os, oe] = faceRange(out, f)
    const [s, e] = faceRange(src, prov.faceSrc[f])
    let proj: { mat: number[][]; cos: number[][] } | null = null
    for (let oc = os; oc < oe; oc += 1) {
      const ic = cornerMap[oc]
      if (ic >= 0) {
        writeLoop(layers, oc, loopValues(layers, ic))
        continue
      }
      if (!proj) {
        const pts: Vec3[] = []
        for (let c = s; c < e; c += 1) pts.push(positionOf(src, st.cornerPointIndices[c]))
        const mat = axisDominantV3ToM3(newellNormal(pts))
        proj = { mat, cos: pts.map((p) => projectToM3(mat, p)) }
      }
      const w = interpWeightsPolyV2(proj.cos, projectToM3(proj.mat, positionOf(out, ot.cornerPointIndices[oc])))
      const values = layers.map(({ src: buf }) => {
        const r: number[] = []
        for (let c = 0; c < buf.itemSize; c += 1) {
          let acc = 0
          let tot = 0
          for (let i = 0; i < w.length; i += 1) {
            const value = Number(buf.data[(s + i) * buf.itemSize + c])
            acc += (buf.kind === "bool" ? (value ? 1 : 0) : value) * w[i]
            tot += w[i]
          }
          const mixed = tot > 0 ? acc / tot : 0
          // DefaultMixer: ints round, booleans use a 0.5 threshold.
          r.push(buf.kind === "int" ? roundHalfAway(mixed) : buf.kind === "bool" ? (f32(mixed) >= 0.5 ? 1 : 0) : mixed)
        }
        return r
      })
      writeLoop(layers, oc, values)
    }
  }
}
