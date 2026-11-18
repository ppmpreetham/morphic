/**
 * Extrude Mesh (node_geo_extrude_mesh.cc): vertices, edges, individual faces and
 * face regions. New elements are appended after the originals; attributes of new
 * elements are copied from the elements they were extruded from. The "Top" and
 * "Side" selection outputs are stored as the attributes __extrude_top / __extrude_side.
 */
import { buildMesh } from "./mesh"
import { cornerEdgesOf, gatherDomain } from "./meshOps"
import type { DomainName, GeoState, GeometryTopology, Vec3 } from "./types"

function faceRange(topology: GeometryTopology, face: number) {
  const start = topology.faceOffsets[face]
  const end =
    face + 1 < topology.faceOffsets.length ? topology.faceOffsets[face + 1] : topology.cornerPointIndices.length
  return [start, end] as const
}

interface Draft {
  positions: number[]
  vertSources: number[]
  edges: number[]
  edgeSources: number[]
  faces: number[][]
  faceSources: number[]
  cornerSources: number[]
  topFaces: Set<number>
  sideFaces: Set<number>
  topEdges: Set<number>
  sideEdges: Set<number>
  topVerts: Set<number>
}

function startDraft(mesh: GeoState): Draft {
  const topology = mesh.topology!
  const faces: number[][] = []
  const cornerSources: number[] = []
  for (let f = 0; f < topology.faceOffsets.length; f += 1) {
    const [start, end] = faceRange(topology, f)
    faces.push(Array.from(topology.cornerPointIndices.subarray(start, end)))
    for (let c = start; c < end; c += 1) cornerSources.push(c)
  }
  return {
    positions: Array.from(mesh.domains.point.attributes.position.data),
    vertSources: Array.from({ length: mesh.domains.point.count }, (_, i) => i),
    edges: Array.from(topology.edgePointIndices),
    edgeSources: Array.from({ length: mesh.domains.edge.count }, (_, i) => i),
    faces,
    faceSources: faces.map((_, f) => f),
    cornerSources,
    topFaces: new Set(),
    sideFaces: new Set(),
    topEdges: new Set(),
    sideEdges: new Set(),
    topVerts: new Set(),
  }
}

function addVert(draft: Draft, source: number, offset: Vec3) {
  const index = draft.vertSources.length
  draft.vertSources.push(source)
  draft.positions.push(
    draft.positions[source * 3] + offset[0],
    draft.positions[source * 3 + 1] + offset[1],
    draft.positions[source * 3 + 2] + offset[2],
  )
  return index
}

function addEdge(draft: Draft, a: number, b: number, source: number) {
  draft.edges.push(a, b)
  draft.edgeSources.push(source)
  return draft.edgeSources.length - 1
}

function finish(mesh: GeoState, draft: Draft, topDomain: DomainName): GeoState {
  const result = buildMesh(mesh.label, {
    positions: draft.positions,
    edges: draft.edges,
    faceSizes: draft.faces.map((face) => face.length),
    cornerVerts: draft.faces.flat(),
  })
  // buildMesh may append edges it discovers on faces; give them a source too.
  const edgeSources = draft.edgeSources.slice()
  while (edgeSources.length < result.domains.edge.count) edgeSources.push(0)
  gatherDomain(result, mesh, "point", draft.vertSources)
  // gatherDomain copied the source positions; the extruded ones live in the draft.
  result.domains.point.attributes.position.data.set(Float32Array.from(draft.positions))
  if (mesh.domains.edge.count > 0) gatherDomain(result, mesh, "edge", edgeSources)
  if (mesh.domains.face.count > 0) gatherDomain(result, mesh, "face", draft.faceSources)
  if (mesh.domains.corner.count > 0 && draft.cornerSources.length === result.domains.corner.count) {
    gatherDomain(result, mesh, "corner", draft.cornerSources)
  }
  // Restore exact counts (gatherDomain sets counts from the source maps).
  result.domains.point.count = draft.vertSources.length
  result.domains.edge.count = Math.max(edgeSources.length, result.topology!.edgePointIndices.length / 2)
  result.domains.face.count = draft.faces.length

  const flag = (domain: DomainName, name: string, set: Set<number>) => {
    const count = result.domains[domain].count
    const data = new Uint32Array(count)
    set.forEach((index) => {
      if (index < count) data[index] = 1
    })
    result.domains[domain].attributes[name] = { name, kind: "bool", itemSize: 1, data }
  }
  if (topDomain === "face") flag("face", "__extrude_top", draft.topFaces)
  else if (topDomain === "edge") flag("edge", "__extrude_top", draft.topEdges)
  else flag("point", "__extrude_top", draft.topVerts)
  if (topDomain === "face") flag("face", "__extrude_side", draft.sideFaces)
  else flag(topDomain === "edge" ? "face" : "edge", "__extrude_side", topDomain === "edge" ? draft.sideFaces : draft.sideEdges)
  result.metadata = { ...mesh.metadata }
  return result
}

export function extrudeVertices(mesh: GeoState, selection: boolean[], offsets: Vec3[]): GeoState {
  const draft = startDraft(mesh)
  selection.forEach((selected, v) => {
    if (!selected) return
    const nv = addVert(draft, v, offsets[v])
    draft.topVerts.add(nv)
    draft.sideEdges.add(addEdge(draft, v, nv, 0))
  })
  return finish(mesh, draft, "point")
}

export function extrudeEdges(mesh: GeoState, selection: boolean[], edgeOffsets: Vec3[]): GeoState {
  const topology = mesh.topology!
  const draft = startDraft(mesh)
  const selectedEdges = selection.flatMap((s, e) => (s ? [e] : []))
  const verts = new Set<number>()
  selectedEdges.forEach((e) => {
    verts.add(topology.edgePointIndices[e * 2])
    verts.add(topology.edgePointIndices[e * 2 + 1])
  })
  // Each new vertex moves by the mean offset of the selected edges using it.
  const vertOffsets = new Map<number, Vec3>()
  const vertUses = new Map<number, number>()
  for (const e of selectedEdges) {
    for (const v of [topology.edgePointIndices[e * 2], topology.edgePointIndices[e * 2 + 1]]) {
      const sum = vertOffsets.get(v) ?? [0, 0, 0]
      vertOffsets.set(v, [sum[0] + edgeOffsets[e][0], sum[1] + edgeOffsets[e][1], sum[2] + edgeOffsets[e][2]])
      vertUses.set(v, (vertUses.get(v) ?? 0) + 1)
    }
  }
  const newVert = new Map<number, number>()
  Array.from(verts)
    .sort((a, b) => a - b)
    .forEach((v) => {
      const sum = vertOffsets.get(v)!
      const n = vertUses.get(v)!
      newVert.set(v, addVert(draft, v, [sum[0] / n, sum[1] / n, sum[2] / n]))
      draft.sideEdges.add(addEdge(draft, v, newVert.get(v)!, 0))
    })
  // Orient each side face against an existing face using the edge, if any.
  const cornerEdges = cornerEdgesOf(mesh)
  const edgeFaceDir = new Map<number, [number, number]>()
  for (let f = 0; f < topology.faceOffsets.length; f += 1) {
    const [start, end] = faceRange(topology, f)
    for (let c = start; c < end; c += 1) {
      const next = c + 1 < end ? c + 1 : start
      if (!edgeFaceDir.has(cornerEdges[c])) {
        edgeFaceDir.set(cornerEdges[c], [topology.cornerPointIndices[c], topology.cornerPointIndices[next]])
      }
    }
  }
  for (const e of selectedEdges) {
    let a = topology.edgePointIndices[e * 2]
    let b = topology.edgePointIndices[e * 2 + 1]
    const dir = edgeFaceDir.get(e)
    if (dir) [b, a] = dir // reverse relative to the adjacent face so normals agree
    const na = newVert.get(a)!
    const nb = newVert.get(b)!
    draft.topEdges.add(addEdge(draft, na, nb, e))
    draft.sideFaces.add(draft.faces.length)
    draft.faces.push([a, b, nb, na])
    draft.faceSources.push(0)
  }
  draft.cornerSources = []
  return finish(mesh, draft, "edge")
}

export function extrudeFacesIndividual(mesh: GeoState, selection: boolean[], faceOffsets: Vec3[]): GeoState {
  const draft = startDraft(mesh)
  const original = draft.faces.map((face) => face.slice())
  original.forEach((face, f) => {
    if (!selection[f]) return
    const top = face.map((v) => addVert(draft, v, faceOffsets[f]))
    top.forEach((v) => draft.topVerts.add(v))
    draft.faces[f] = top
    draft.topFaces.add(f)
    const n = face.length
    for (let i = 0; i < n; i += 1) {
      draft.topEdges.add(addEdge(draft, top[i], top[(i + 1) % n], 0))
    }
    for (let i = 0; i < n; i += 1) {
      draft.sideEdges.add(addEdge(draft, face[i], top[i], 0))
    }
    for (let i = 0; i < n; i += 1) {
      const j = (i + 1) % n
      draft.sideFaces.add(draft.faces.length)
      draft.faces.push([face[i], face[j], top[j], top[i]])
      draft.faceSources.push(f)
    }
  })
  draft.cornerSources = []
  return finish(mesh, draft, "face")
}

export function extrudeFaceRegions(mesh: GeoState, selection: boolean[], faceOffsets: Vec3[]): GeoState {
  // Port of extrude_mesh_face_regions (node_geo_extrude_mesh.cc).
  const topology = mesh.topology!
  const vertCount = mesh.domains.point.count
  const faceCount = topology.faceOffsets.length
  const edges = Array.from(topology.edgePointIndices)
  const edgeCount = edges.length / 2
  const cornerVerts = Array.from(topology.cornerPointIndices)
  const cornerEdges = Array.from(cornerEdgesOf(mesh))
  if (!selection.some(Boolean)) return mesh

  // Mix face offsets to vertices (DefaultPropagationMixer = mean).
  const sums = new Float64Array(vertCount * 3)
  const counts = new Int32Array(vertCount)
  for (let f = 0; f < faceCount; f += 1) {
    if (!selection[f]) continue
    const [start, end] = faceRange(topology, f)
    for (let c = start; c < end; c += 1) {
      const v = cornerVerts[c]
      sums[v * 3] += faceOffsets[f][0]
      sums[v * 3 + 1] += faceOffsets[f][1]
      sums[v * 3 + 2] += faceOffsets[f][2]
      counts[v] += 1
    }
  }

  const edgeFaces: number[][] = Array.from({ length: edgeCount }, () => [])
  for (let f = 0; f < faceCount; f += 1) {
    const [start, end] = faceRange(topology, f)
    for (let c = start; c < end; c += 1) edgeFaces[cornerEdges[c]].push(f)
  }
  const newInner: number[] = []
  const inner: number[] = []
  const boundary: number[] = []
  const boundaryFace: number[] = []
  for (let e = 0; e < edgeCount; e += 1) {
    let selected = 0
    let deselected = 0
    let lastSelected = -1
    for (const f of edgeFaces[e]) {
      if (selection[f]) {
        selected += 1
        lastSelected = f
      } else deselected += 1
    }
    if (selected === 1) {
      boundary.push(e)
      boundaryFace.push(lastSelected)
    } else if (selected > 1) {
      if (deselected > 0) newInner.push(e)
      else inner.push(e)
    }
  }
  const newVerts: number[] = []
  const newIndex = new Map<number, number>()
  const addNew = (v: number) => {
    if (!newIndex.has(v)) {
      newIndex.set(v, newVerts.length)
      newVerts.push(v)
    }
  }
  for (const e of boundary) {
    addNew(edges[e * 2])
    addNew(edges[e * 2 + 1])
  }
  const extrudedVertCount = newVerts.length
  for (const e of newInner) {
    addNew(edges[e * 2])
    addNew(edges[e * 2 + 1])
  }
  const nv = (v: number) => vertCount + newIndex.get(v)!

  const connectStart = edgeCount
  const boundaryStart = connectStart + extrudedVertCount
  const innerStart = boundaryStart + boundary.length
  for (let i = 0; i < extrudedVertCount; i += 1) edges.push(newVerts[i], vertCount + i)
  for (const e of boundary) edges.push(nv(edges[e * 2]), nv(edges[e * 2 + 1]))
  for (const e of newInner) edges.push(nv(edges[e * 2]), nv(edges[e * 2 + 1]))
  for (const e of inner) {
    if (newIndex.has(edges[e * 2])) edges[e * 2] = nv(edges[e * 2])
    if (newIndex.has(edges[e * 2 + 1])) edges[e * 2 + 1] = nv(edges[e * 2 + 1])
  }
  const boundaryIndex = new Map(boundary.map((e, i) => [e, i]))
  const newInnerIndex = new Map(newInner.map((e, i) => [e, i]))
  for (let f = 0; f < faceCount; f += 1) {
    if (!selection[f]) continue
    const [start, end] = faceRange(topology, f)
    for (let c = start; c < end; c += 1) {
      if (newIndex.has(cornerVerts[c])) cornerVerts[c] = nv(cornerVerts[c])
      const b = boundaryIndex.get(cornerEdges[c])
      if (b !== undefined) {
        cornerEdges[c] = boundaryStart + b
        continue
      }
      const n = newInnerIndex.get(cornerEdges[c])
      if (n !== undefined) cornerEdges[c] = innerStart + n
    }
  }
  const faceSizes: number[] = []
  for (let f = 0; f < faceCount; f += 1) {
    const [start, end] = faceRange(topology, f)
    faceSizes.push(end - start)
  }
  const faceSources = Array.from({ length: faceCount }, (_, f) => f)
  const cornerSources = Array.from({ length: cornerVerts.length }, (_, c) => c)
  boundary.forEach((_e, i) => {
    const new1 = edges[(boundaryStart + i) * 2]
    const new2 = edges[(boundaryStart + i) * 2 + 1]
    const orig1 = newVerts[new1 - vertCount]
    const orig2 = newVerts[new2 - vertCount]
    const face = boundaryFace[i]
    const [start, end] = faceRange(topology, face)
    let startWithConnecting = true
    let corner1 = start
    let corner2 = start
    for (let c = start; c < end; c += 1) {
      if (cornerEdges[c] === boundaryStart + i) {
        startWithConnecting = cornerVerts[c] === new1
        break
      }
    }
    for (let c = start; c < end; c += 1) {
      if (cornerVerts[c] === new1) corner1 = c
      if (cornerVerts[c] === new2) corner2 = c
    }
    const quad = startWithConnecting ? [new1, orig1, orig2, new2] : [new1, new2, orig2, orig1]
    cornerVerts.push(...quad)
    cornerSources.push(...quad.map((v) => (v === new1 || v === orig1 ? corner1 : corner2)))
    faceSizes.push(4)
    faceSources.push(face)
  })

  const positionData = mesh.domains.point.attributes.position.data
  const positions = new Float32Array((vertCount + newVerts.length) * 3)
  positions.set(positionData.subarray(0, vertCount * 3))
  newVerts.forEach((v, i) => positions.set(positionData.subarray(v * 3, v * 3 + 3), (vertCount + i) * 3))
  for (let v = 0; v < vertCount; v += 1) {
    if (!counts[v]) continue
    const target = newIndex.has(v) ? nv(v) : v
    for (let k = 0; k < 3; k += 1) positions[target * 3 + k] += sums[v * 3 + k] / counts[v]
  }

  const result = buildMesh(mesh.label, { positions, edges, faceSizes, cornerVerts })
  const vertSources = [...Array.from({ length: vertCount }, (_, i) => i), ...newVerts]
  gatherDomain(result, mesh, "point", vertSources)
  result.domains.point.attributes.position.data.set(positions)
  const edgeSources = [
    ...Array.from({ length: edgeCount }, (_, i) => i),
    ...newVerts.slice(0, extrudedVertCount).map(() => 0),
    ...boundary,
    ...newInner,
  ]
  if (edgeCount > 0) gatherDomain(result, mesh, "edge", edgeSources)
  gatherDomain(result, mesh, "face", faceSources)
  gatherDomain(result, mesh, "corner", cornerSources)
  const top = new Uint32Array(faceSources.length)
  const side = new Uint32Array(faceSources.length)
  for (let f = 0; f < faceCount; f += 1) top[f] = selection[f] ? 1 : 0
  for (let f = faceCount; f < faceSources.length; f += 1) side[f] = 1
  result.domains.face.attributes.__extrude_top = { name: "__extrude_top", kind: "bool", itemSize: 1, data: top }
  result.domains.face.attributes.__extrude_side = { name: "__extrude_side", kind: "bool", itemSize: 1, data: side }
  result.metadata = { ...mesh.metadata }
  return result
}
