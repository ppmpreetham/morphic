/**
 * Index-map based element copies used by Delete/Separate Geometry, Duplicate Elements,
 * Sort Elements and Split to Instances. Ports of Blender's
 * geometry/intern/reorder.cc, blenkernel curves_copy_{point,curve}_selection and
 * node_geo_duplicate_elements.cc. Every function returns a new GeoState; `indices`
 * are new -> old element maps (duplicates allowed).
 */
import { HANDLE_BASIS } from "./curves"
import { cloneGeoState, createEmptyGeoState } from "./geo"
import { buildMesh, refreshTriangulation } from "./mesh"
import { cornerEdgesOf, gatherDomain } from "./meshOps"
import type { AttributeBuffer, CurveSpline, DomainName, GeoState, NumericArray } from "./types"

function copyMeta(target: GeoState, source: GeoState) {
  target.metadata = {
    ...source.metadata,
    captured: source.metadata.captured.slice(),
    sourceNodes: source.metadata.sourceNodes.slice(),
    materials: source.metadata.materials?.slice(),
  }
}

function gatherArray(attribute: AttributeBuffer, indices: ArrayLike<number>): NumericArray {
  const size = attribute.itemSize
  const data = new (attribute.data.constructor as { new (n: number): NumericArray })(indices.length * size)
  for (let i = 0; i < indices.length; i += 1) {
    const from = indices[i] * size
    for (let c = 0; c < size; c += 1) data[i * size + c] = attribute.data[from + c]
  }
  return data
}

function faceRange(state: GeoState, face: number): [number, number] {
  const t = state.topology!
  const start = t.faceOffsets[face]
  const end = face + 1 < t.faceOffsets.length ? t.faceOffsets[face + 1] : t.cornerPointIndices.length
  return [start, end]
}

// ---------------------------------------------------------------------------
// Point clouds / instances
// ---------------------------------------------------------------------------

export function gatherPoints(points: GeoState, indices: ArrayLike<number>): GeoState {
  const result = createEmptyGeoState(points.label)
  result.kind = points.kind
  copyMeta(result, points)
  gatherDomain(result, points, "point", indices)
  return result
}

export function gatherInstances(instances: GeoState, indices: ArrayLike<number>): GeoState {
  const result = createEmptyGeoState(instances.label)
  result.kind = "instances"
  copyMeta(result, instances)
  result.references = instances.references
  gatherDomain(result, instances, "instance", indices)
  return result
}

// ---------------------------------------------------------------------------
// Curves
// ---------------------------------------------------------------------------

/** Copies whole curves (curves_copy_curve_selection / reorder / duplicate). */
export function gatherCurves(curve: GeoState, curveIndices: ArrayLike<number>): GeoState {
  const splines = curve.curves ?? []
  const pointMap: number[] = []
  const newSplines: CurveSpline[] = []
  for (let i = 0; i < curveIndices.length; i += 1) {
    const spline = splines[curveIndices[i]]
    newSplines.push({ ...spline, start: pointMap.length })
    for (let p = 0; p < spline.count; p += 1) pointMap.push(spline.start + p)
  }
  const result = createEmptyGeoState(curve.label)
  result.kind = "curve"
  copyMeta(result, curve)
  gatherDomain(result, curve, "point", pointMap)
  result.curves = newSplines
  return result
}

/** Keeps the selected points; curves left without points are removed. */
export function curvesKeepPoints(curve: GeoState, keep: boolean[]): GeoState {
  const pointMap: number[] = []
  const newSplines: CurveSpline[] = []
  for (const spline of curve.curves ?? []) {
    const start = pointMap.length
    for (let p = 0; p < spline.count; p += 1) if (keep[spline.start + p]) pointMap.push(spline.start + p)
    const count = pointMap.length - start
    if (count > 0) newSplines.push({ ...spline, start, count })
  }
  const result = createEmptyGeoState(curve.label)
  result.kind = "curve"
  copyMeta(result, curve)
  gatherDomain(result, curve, "point", pointMap)
  result.curves = newSplines
  return result
}

/** Reorders points of curves (each point stays in its curve's range). */
export function curvesReorderPoints(curve: GeoState, indices: ArrayLike<number>): GeoState {
  const result = cloneGeoState(curve)
  for (const [name, attribute] of Object.entries(curve.domains.point.attributes)) {
    result.domains.point.attributes[name] = { ...attribute, data: gatherArray(attribute, indices) }
  }
  delete result.domains.point.attributes[HANDLE_BASIS]
  return result
}

// ---------------------------------------------------------------------------
// Meshes
// ---------------------------------------------------------------------------

/** reorder_mesh for the point domain. */
export function meshReorderVerts(mesh: GeoState, newToOld: ArrayLike<number>): GeoState {
  const result = cloneGeoState(mesh)
  const oldToNew = new Uint32Array(newToOld.length)
  for (let i = 0; i < newToOld.length; i += 1) oldToNew[newToOld[i]] = i
  for (const [name, attribute] of Object.entries(mesh.domains.point.attributes)) {
    result.domains.point.attributes[name] = { ...attribute, data: gatherArray(attribute, newToOld) }
  }
  const t = result.topology!
  t.cornerPointIndices = t.cornerPointIndices.map((v) => oldToNew[v])
  t.edgePointIndices = t.edgePointIndices.map((v) => oldToNew[v])
  refreshTriangulation(result)
  return result
}

/** reorder_mesh for the edge domain. */
export function meshReorderEdges(mesh: GeoState, newToOld: ArrayLike<number>): GeoState {
  const result = cloneGeoState(mesh)
  const oldToNew = new Uint32Array(newToOld.length)
  for (let i = 0; i < newToOld.length; i += 1) oldToNew[newToOld[i]] = i
  for (const [name, attribute] of Object.entries(mesh.domains.edge.attributes)) {
    result.domains.edge.attributes[name] = { ...attribute, data: gatherArray(attribute, newToOld) }
  }
  const t = result.topology!
  const edges = mesh.topology!.edgePointIndices
  const next = new Uint32Array(edges.length)
  for (let i = 0; i < newToOld.length; i += 1) {
    next[i * 2] = edges[newToOld[i] * 2]
    next[i * 2 + 1] = edges[newToOld[i] * 2 + 1]
  }
  t.edgePointIndices = next
  t.cornerEdgeIndices = cornerEdgesOf(mesh).map((e) => oldToNew[e])
  return result
}

/** reorder_mesh for the face domain: faces move together with their corners. */
export function meshReorderFaces(mesh: GeoState, newToOld: ArrayLike<number>): GeoState {
  const result = cloneGeoState(mesh)
  const cornerMap: number[] = []
  const offsets = new Uint32Array(newToOld.length)
  for (let i = 0; i < newToOld.length; i += 1) {
    offsets[i] = cornerMap.length
    const [start, end] = faceRange(mesh, newToOld[i])
    for (let c = start; c < end; c += 1) cornerMap.push(c)
  }
  for (const [name, attribute] of Object.entries(mesh.domains.face.attributes)) {
    result.domains.face.attributes[name] = { ...attribute, data: gatherArray(attribute, newToOld) }
  }
  for (const [name, attribute] of Object.entries(mesh.domains.corner.attributes)) {
    result.domains.corner.attributes[name] = { ...attribute, data: gatherArray(attribute, cornerMap) }
  }
  const t = result.topology!
  const cornerEdges = cornerEdgesOf(mesh)
  t.faceOffsets = offsets
  t.cornerPointIndices = Uint32Array.from(cornerMap, (c) => mesh.topology!.cornerPointIndices[c])
  t.cornerEdgeIndices = Uint32Array.from(cornerMap, (c) => cornerEdges[c])
  refreshTriangulation(result)
  return result
}

function gatherMeshDomain(target: GeoState, source: GeoState, domain: DomainName, indices: ArrayLike<number>) {
  gatherDomain(target, source, domain, indices)
}

/** Duplicate Elements on mesh points: a vertex-only mesh. */
export function meshFromVertexMap(mesh: GeoState, vertMap: number[]): GeoState {
  const result = buildMesh(mesh.label, { positions: gatherArray(mesh.domains.point.attributes.position, vertMap) })
  copyMeta(result, mesh)
  gatherMeshDomain(result, mesh, "point", vertMap)
  return result
}

/** Duplicate Elements on mesh edges: every copy gets its own two vertices. */
export function meshFromEdgeMap(mesh: GeoState, edgeMap: number[]): GeoState {
  const edges = mesh.topology!.edgePointIndices
  const vertMap: number[] = []
  const newEdges: number[] = []
  edgeMap.forEach((e, i) => {
    vertMap.push(edges[e * 2], edges[e * 2 + 1])
    newEdges.push(i * 2, i * 2 + 1)
  })
  const result = buildMesh(mesh.label, {
    positions: gatherArray(mesh.domains.point.attributes.position, vertMap),
    edges: newEdges,
    cornerEdges: [],
  })
  copyMeta(result, mesh)
  gatherMeshDomain(result, mesh, "point", vertMap)
  gatherMeshDomain(result, mesh, "edge", edgeMap)
  return result
}

/** Duplicate Elements on mesh faces: each copy gets its own corners, vertices and edges. */
export function meshFromFaceMap(mesh: GeoState, faceMap: number[]): GeoState {
  const t = mesh.topology!
  const cornerEdges = cornerEdgesOf(mesh)
  const cornerMap: number[] = []
  const vertMap: number[] = []
  const edgeMap: number[] = []
  const edges: number[] = []
  const sizes: number[] = []
  for (const f of faceMap) {
    const [start, end] = faceRange(mesh, f)
    const base = cornerMap.length
    sizes.push(end - start)
    for (let c = start; c < end; c += 1) {
      const index = cornerMap.length
      cornerMap.push(c)
      vertMap.push(t.cornerPointIndices[c])
      edgeMap.push(cornerEdges[c])
      edges.push(index, c === end - 1 ? base : index + 1)
    }
  }
  const result = buildMesh(mesh.label, {
    positions: gatherArray(mesh.domains.point.attributes.position, vertMap),
    edges,
    faceSizes: sizes,
    cornerVerts: cornerMap.map((_, i) => i),
    cornerEdges: cornerMap.map((_, i) => i),
  })
  copyMeta(result, mesh)
  gatherMeshDomain(result, mesh, "point", vertMap)
  gatherMeshDomain(result, mesh, "edge", edgeMap)
  gatherMeshDomain(result, mesh, "face", faceMap)
  gatherMeshDomain(result, mesh, "corner", cornerMap)
  return result
}
