/**
 * Dual Mesh: exact port of Blender 5.1's node_geo_dual_mesh.cc (calc_dual_mesh).
 *
 * - Dual vertices: face centers of the input (in face order), then (Keep Boundaries)
 *   boundary edge midpoints in edge order, then boundary vertex copies appended while
 *   building the boundary faces.
 * - Dual faces: one per usable input vertex, in vertex order, walking its faces in the
 *   order computed by `sort_vertex_faces`.
 * - Dual edges: created on first use, after the edges from `dissolve_redundant_verts`.
 * Attributes follow `transfer_attributes` (face <-> point swap, edges/corners gathered).
 */
import { buildMesh } from "./mesh"
import { cornerEdgesOf } from "./meshOps"
import type { AttributeBuffer, DomainName, GeoState, NumericArray } from "./types"

const EDGE_LOOSE = 0
const EDGE_BOUNDARY = 1
const EDGE_NORMAL = 2
const EDGE_NON_MANIFOLD = 3

const VERT_LOOSE = 0
const VERT_NORMAL = 1
const VERT_BOUNDARY = 2
const VERT_NON_MANIFOLD = 3

const f32 = Math.fround

function edgeTypeWithAddedNeighbor(old: number) {
  if (old === EDGE_LOOSE) return EDGE_BOUNDARY
  if (old === EDGE_BOUNDARY) return EDGE_NORMAL
  return EDGE_NON_MANIFOLD
}

function vertexTypeWithAddedNeighbor(old: number) {
  if (old === VERT_LOOSE) return VERT_NORMAL
  if (old === VERT_NORMAL) return VERT_BOUNDARY
  return VERT_NON_MANIFOLD
}

interface SrcMesh {
  vertsNum: number
  edgesNum: number
  facesNum: number
  edges: Uint32Array
  faceStart: (face: number) => number
  faceEnd: (face: number) => number
  cornerVerts: Uint32Array
  cornerEdges: Uint32Array
}

function calcBoundaries(src: SrcMesh, vertexTypes: Int8Array, edgeTypes: Int8Array) {
  for (let f = 0; f < src.facesNum; f += 1) {
    for (let c = src.faceStart(f); c < src.faceEnd(f); c += 1) {
      const e = src.cornerEdges[c]
      edgeTypes[e] = edgeTypeWithAddedNeighbor(edgeTypes[e])
    }
  }
  for (let e = 0; e < src.edgesNum; e += 1) {
    const type = edgeTypes[e]
    if (type === EDGE_LOOSE) continue
    const v0 = src.edges[e * 2]
    const v1 = src.edges[e * 2 + 1]
    if (type === EDGE_BOUNDARY) {
      vertexTypes[v0] = vertexTypeWithAddedNeighbor(vertexTypes[v0])
      vertexTypes[v1] = vertexTypeWithAddedNeighbor(vertexTypes[v1])
    } else if (type >= EDGE_NON_MANIFOLD) {
      vertexTypes[v0] = VERT_NON_MANIFOLD
      vertexTypes[v1] = VERT_NON_MANIFOLD
    }
  }
  for (let e = 0; e < src.edgesNum; e += 1) {
    if (edgeTypes[e] !== EDGE_NORMAL) continue
    const v0 = src.edges[e * 2]
    const v1 = src.edges[e * 2 + 1]
    if (vertexTypes[v0] === VERT_LOOSE) vertexTypes[v0] = VERT_NORMAL
    if (vertexTypes[v1] === VERT_LOOSE) vertexTypes[v1] = VERT_NORMAL
  }
}

function swap<T>(array: T[], a: number, b: number) {
  const t = array[a]
  array[a] = array[b]
  array[b] = t
}

/** Port of sort_vertex_faces. `connectedFaces` is sorted in place. */
function sortVertexFaces(
  src: SrcMesh,
  vertexIndex: number,
  boundaryVertex: boolean,
  edgeTypes: Int8Array,
  connectedFaces: number[],
  sharedEdges: number[],
  sortedCorners: number[],
): boolean {
  const n = connectedFaces.length
  if (n <= 2 && (!boundaryVertex || n === 0)) return true
  const { edges, cornerVerts, cornerEdges } = src

  const fvc: [number, number][] = []
  for (let i = 0; i < n; i += 1) {
    const pair: [number, number] = [0, 0]
    let firstDone = false
    const face = connectedFaces[i]
    for (let c = src.faceStart(face); c < src.faceEnd(face); c += 1) {
      const e = cornerEdges[c]
      if (edges[e * 2] === vertexIndex || edges[e * 2 + 1] === vertexIndex) {
        if (!firstDone) {
          pair[0] = c
          firstDone = true
        } else {
          pair[1] = c
          break
        }
      }
    }
    fvc.push(pair)
  }

  let sharedEdge = -1
  if (boundaryVertex) {
    for (let i = 0; i < n; i += 1) {
      const c1 = fvc[i][0]
      const c2 = fvc[i][1]
      if (edgeTypes[cornerEdges[c1]] === EDGE_BOUNDARY && cornerVerts[c1] === vertexIndex) {
        sharedEdge = cornerEdges[c2]
        sortedCorners[0] = fvc[i][0]
        swap(connectedFaces, i, 0)
        swap(fvc, i, 0)
        break
      }
      if (edgeTypes[cornerEdges[c2]] === EDGE_BOUNDARY && cornerVerts[c2] === vertexIndex) {
        sharedEdge = cornerEdges[c1]
        sortedCorners[0] = fvc[i][1]
        swap(connectedFaces, i, 0)
        swap(fvc, i, 0)
        break
      }
    }
    if (sharedEdge === -1) {
      for (let i = 0; i < n; i += 1) {
        const c1 = fvc[i][0]
        const c2 = fvc[i][1]
        if (edgeTypes[cornerEdges[c1]] === EDGE_BOUNDARY) {
          sharedEdge = cornerEdges[c2]
          sortedCorners[0] = fvc[i][0]
          swap(connectedFaces, i, 0)
          swap(fvc, i, 0)
          break
        }
        if (edgeTypes[cornerEdges[c2]] === EDGE_BOUNDARY) {
          sharedEdge = cornerEdges[c1]
          sortedCorners[0] = fvc[i][1]
          swap(connectedFaces, i, 0)
          swap(fvc, i, 0)
          break
        }
      }
    }
  } else {
    const c1 = fvc[0][0]
    const c2 = fvc[0][1]
    if (cornerVerts[c1] === vertexIndex) {
      sharedEdge = cornerEdges[c2]
      sortedCorners[0] = fvc[0][0]
    } else {
      sortedCorners[0] = fvc[0][1]
      sharedEdge = cornerEdges[c1]
    }
  }

  for (let i = 0; i < n - 1; i += 1) {
    sharedEdges[i] = sharedEdge
    let j = i + 1
    for (; j < n; j += 1) {
      const c1 = fvc[j][0]
      const c2 = fvc[j][1]
      if (cornerEdges[c1] === sharedEdge) {
        sortedCorners[i + 1] = fvc[j][0]
        sharedEdge = cornerEdges[c2]
        break
      }
      if (cornerEdges[c2] === sharedEdge) {
        sortedCorners[i + 1] = fvc[j][1]
        sharedEdge = cornerEdges[c1]
        break
      }
    }
    if (j === n) return false
    swap(connectedFaces, i + 1, j)
    swap(fvc, i + 1, j)
  }

  if (!boundaryVertex) sharedEdges[sharedEdges.length - 1] = sharedEdge
  return true
}

function boundaryEdgeOnFace(src: SrcMesh, face: number, vertexIndex: number, edgeTypes: Int8Array): number {
  for (let c = src.faceStart(face); c < src.faceEnd(face); c += 1) {
    const e = src.cornerEdges[c]
    if (edgeTypes[e] === EDGE_BOUNDARY && (src.edges[e * 2] === vertexIndex || src.edges[e * 2 + 1] === vertexIndex)) {
      return e
    }
  }
  return -1
}

function boundaryEdgesOnFace(src: SrcMesh, face: number, vertexIndex: number, edgeTypes: Int8Array): [number, number] {
  let edge1 = -1
  let edge2 = -1
  let edge1Done = false
  let needsSwap = false
  for (let c = src.faceStart(face); c < src.faceEnd(face); c += 1) {
    const e = src.cornerEdges[c]
    if (edgeTypes[e] !== EDGE_BOUNDARY) continue
    if (src.edges[e * 2] !== vertexIndex && src.edges[e * 2 + 1] !== vertexIndex) continue
    if (edge1Done) {
      if (needsSwap) {
        edge2 = edge1
        edge1 = e
      } else {
        edge2 = e
      }
      return [edge1, edge2]
    }
    edge1 = e
    edge1Done = true
    if (src.cornerVerts[c] === vertexIndex) needsSwap = true
  }
  return [edge1, edge2]
}

function vertexNeedsDissolving(vertex: number, first: number, second: number, vertexTypes: Int8Array, vertToFace: number[][]) {
  const faces = vertToFace[vertex]
  return vertexTypes[vertex] !== VERT_BOUNDARY && faces.length === 2 && faces[0] === first && faces[1] === second
}

function dissolveRedundantVerts(
  src: SrcMesh,
  vertToFace: number[][],
  vertexTypes: Int8Array,
  oldToNewEdges: Int32Array,
  newEdges: number[],
  newToOldEdges: number[],
) {
  for (let v = 0; v < src.vertsNum; v += 1) {
    if (vertToFace[v].length !== 2 || vertexTypes[v] !== VERT_NORMAL) continue
    const first = vertToFace[v][0]
    const second = vertToFace[v][1]
    const newEdgeIndex = newEdges.length / 2
    let edgeCreated = false
    for (let c = src.faceStart(first); c < src.faceEnd(first); c += 1) {
      const e = src.cornerEdges[c]
      const a = src.edges[e * 2]
      const b = src.edges[e * 2 + 1]
      let mark = false
      if (vertexNeedsDissolving(a, first, second, vertexTypes, vertToFace)) {
        vertexTypes[a] = VERT_LOOSE
        mark = true
      }
      if (vertexNeedsDissolving(b, first, second, vertexTypes, vertToFace)) {
        vertexTypes[b] = VERT_LOOSE
        mark = true
      }
      if (mark) {
        if (!edgeCreated) {
          newToOldEdges.push(e)
          newEdges.push(first, second)
          edgeCreated = true
        }
        oldToNewEdges[e] = newEdgeIndex
      }
    }
  }
}

function sameTypedArray(source: NumericArray, length: number): NumericArray {
  return new (source.constructor as { new (n: number): NumericArray })(length)
}

function gatherInto(src: AttributeBuffer, dst: NumericArray, indices: ArrayLike<number>, dstCount: number) {
  const size = src.itemSize
  const count = Math.min(dstCount, indices.length)
  for (let i = 0; i < count; i += 1) {
    const from = indices[i] * size
    for (let k = 0; k < size; k += 1) dst[i * size + k] = src.data[from + k]
  }
}

/** Port of transfer_attributes. */
function transferAttributes(
  src: GeoState,
  dst: GeoState,
  vertexTypes: Int8Array,
  keepBoundaries: boolean,
  newToOldEdges: number[],
  newToOldCorners: number[],
  boundaryVertToFace: [number, number][],
) {
  const skip = new Set(["position", "sharp_face"])
  let newFaceToOldVert: number[] | null = null
  const ensureVertMap = () => {
    if (newFaceToOldVert) return newFaceToOldVert
    newFaceToOldVert = []
    for (let v = 0; v < src.domains.point.count; v += 1) {
      const t = vertexTypes[v]
      if (t === VERT_NORMAL || (keepBoundaries && t === VERT_BOUNDARY)) newFaceToOldVert.push(v)
    }
    return newFaceToOldVert
  }

  const domains: DomainName[] = ["point", "edge", "face", "corner"]
  for (const srcDomain of domains) {
    for (const [name, attribute] of Object.entries(src.domains[srcDomain].attributes)) {
      if (skip.has(name)) continue
      const outDomain: DomainName = srcDomain === "face" ? "point" : srcDomain === "point" ? "face" : srcDomain
      /* Builtin attributes with a fixed domain can't be created on another domain. */
      if (name === "material_index" && outDomain !== "face") continue
      if (name === "sharp_edge" && outDomain !== "edge") continue
      if (dst.domains[outDomain].attributes[name]) continue
      const dstCount = dst.domains[outDomain].count
      const data = sameTypedArray(attribute.data, dstCount * attribute.itemSize)
      switch (srcDomain) {
        case "point":
          gatherInto(attribute, data, ensureVertMap(), dstCount)
          break
        case "edge":
          gatherInto(attribute, data, newToOldEdges, dstCount)
          break
        case "face": {
          const size = attribute.itemSize
          const n = Math.min(attribute.data.length, data.length)
          for (let i = 0; i < n; i += 1) data[i] = attribute.data[i]
          if (keepBoundaries) {
            for (const [dstVert, srcFace] of boundaryVertToFace) {
              for (let k = 0; k < size; k += 1) data[dstVert * size + k] = attribute.data[srcFace * size + k]
            }
          }
          break
        }
        case "corner":
          gatherInto(attribute, data, newToOldCorners, dstCount)
          break
      }
      dst.domains[outDomain].attributes[name] = { ...attribute, data }
    }
  }
}

/** Blender's Dual Mesh node (calc_dual_mesh) with identical element order. */
export function dualMeshExact(mesh: GeoState, keepBoundaries: boolean): GeoState {
  if (mesh.kind !== "mesh" || !mesh.topology) return mesh
  const topology = mesh.topology
  const positions = mesh.domains.point.attributes.position.data
  const faceOffsets = topology.faceOffsets
  const cornerVertsSrc = topology.cornerPointIndices
  const facesNum = faceOffsets.length
  const src: SrcMesh = {
    vertsNum: mesh.domains.point.count,
    edgesNum: topology.edgePointIndices.length / 2,
    facesNum,
    edges: topology.edgePointIndices,
    faceStart: (f) => faceOffsets[f],
    faceEnd: (f) => (f + 1 < facesNum ? faceOffsets[f + 1] : cornerVertsSrc.length),
    cornerVerts: cornerVertsSrc,
    cornerEdges: cornerEdgesOf(mesh),
  }

  const vertexTypes = new Int8Array(src.vertsNum)
  const edgeTypes = new Int8Array(src.edgesNum)
  calcBoundaries(src, vertexTypes, edgeTypes)

  /* vert_to_face_map: faces in ascending order (one entry per corner). */
  const vertToFace: number[][] = Array.from({ length: src.vertsNum }, () => [])
  for (let f = 0; f < facesNum; f += 1) {
    for (let c = src.faceStart(f); c < src.faceEnd(f); c += 1) vertToFace[src.cornerVerts[c]].push(f)
  }

  const isBad = (v: number) =>
    vertexTypes[v] === VERT_LOOSE ||
    vertexTypes[v] >= VERT_NON_MANIFOLD ||
    (!keepBoundaries && vertexTypes[v] === VERT_BOUNDARY)

  const vertexSharedEdges: number[][] = Array.from({ length: src.vertsNum }, () => [])
  const vertexCorners: number[][] = Array.from({ length: src.vertsNum }, () => [])
  for (let v = 0; v < src.vertsNum; v += 1) {
    if (isBad(v)) continue
    const connected = vertToFace[v]
    const sortedCorners = new Array<number>(connected.length).fill(0)
    const normal = vertexTypes[v] === VERT_NORMAL
    const sharedEdges = new Array<number>(normal ? connected.length : Math.max(0, connected.length - 1)).fill(0)
    const ok = sortVertexFaces(src, v, !normal, edgeTypes, connected, sharedEdges, sortedCorners)
    vertexSharedEdges[v] = sharedEdges
    if (!ok) {
      vertexTypes[v] = VERT_NON_MANIFOLD
      continue
    }
    vertexCorners[v] = sortedCorners
  }

  const vertPositions: number[] = []
  for (let f = 0; f < facesNum; f += 1) {
    const start = src.faceStart(f)
    const size = src.faceEnd(f) - start
    for (let k = 0; k < 3; k += 1) {
      const p = (i: number) => positions[src.cornerVerts[start + i] * 3 + k]
      let value: number
      if (size === 3) {
        value = f32(f32(f32(p(0) + p(1)) + p(2)) / 3)
      } else if (size === 4) {
        value = f32(f32(f32(f32(p(0) + p(1)) + p(2)) + p(3)) / 4)
      } else {
        const w = f32(1 / size)
        value = 0
        for (let i = 0; i < size; i += 1) value = f32(value + f32(p(i) * w))
      }
      vertPositions.push(value)
    }
  }

  const boundaryEdgeMidpoint = new Int32Array(keepBoundaries ? src.edgesNum : 0)
  if (keepBoundaries) {
    for (let e = 0; e < src.edgesNum; e += 1) {
      if (edgeTypes[e] !== EDGE_BOUNDARY) continue
      const a = src.edges[e * 2]
      const b = src.edges[e * 2 + 1]
      boundaryEdgeMidpoint[e] = vertPositions.length / 3
      for (let k = 0; k < 3; k += 1) vertPositions.push(f32(f32(positions[a * 3 + k] + positions[b * 3 + k]) * 0.5))
    }
  }

  const faceSizes: number[] = []
  const cornerVerts: number[] = []
  const cornerEdges: number[] = []
  const newEdges: number[] = []
  const newToOldCorners: number[] = []
  const newToOldEdges: number[] = []
  const boundaryVertToFace: [number, number][] = []
  const oldToNewEdges = new Int32Array(src.edgesNum).fill(-1)

  dissolveRedundantVerts(src, vertToFace, vertexTypes, oldToNewEdges, newEdges, newToOldEdges)

  const addEdge = (oldEdge: number, v1: number, v2: number) => {
    const newEdge = newEdges.length / 2
    newToOldEdges.push(oldEdge)
    newEdges.push(v1, v2)
    cornerEdges.push(newEdge)
  }

  for (let v = 0; v < src.vertsNum; v += 1) {
    if (isBad(v)) continue
    const cornerIndices = vertToFace[v].slice()
    const sharedEdges = vertexSharedEdges[v]
    const sortedCorners = vertexCorners[v]
    if (vertexTypes[v] === VERT_NORMAL) {
      if (cornerIndices.length <= 2) continue
      for (let i = 0; i < sharedEdges.length; i += 1) {
        const oldEdge = sharedEdges[i]
        if (oldToNewEdges[oldEdge] === -1) {
          newToOldEdges.push(oldEdge)
          oldToNewEdges[oldEdge] = newEdges.length / 2
          newEdges.push(cornerIndices[i], cornerIndices[(i + 1) % cornerIndices.length])
        }
        cornerEdges.push(oldToNewEdges[oldEdge])
      }
      newToOldCorners.push(...sortedCorners)
    } else {
      for (let i = 0; i < sharedEdges.length; i += 1) {
        const oldEdge = sharedEdges[i]
        if (oldToNewEdges[oldEdge] === -1) {
          newToOldEdges.push(oldEdge)
          oldToNewEdges[oldEdge] = newEdges.length / 2
          newEdges.push(cornerIndices[i], cornerIndices[i + 1])
        }
        cornerEdges.push(oldToNewEdges[oldEdge])
      }
      newToOldCorners.push(...sortedCorners)

      let edge1: number
      let edge2: number
      if (cornerIndices.length >= 2) {
        edge1 = boundaryEdgeOnFace(src, cornerIndices[cornerIndices.length - 1], v, edgeTypes)
        edge2 = boundaryEdgeOnFace(src, cornerIndices[0], v, edgeTypes)
      } else {
        ;[edge1, edge2] = boundaryEdgesOnFace(src, cornerIndices[0], v, edgeTypes)
      }

      const lastFaceCenter = cornerIndices[cornerIndices.length - 1]
      const firstMidpoint = boundaryEdgeMidpoint[edge1]
      cornerIndices.push(firstMidpoint)
      newToOldCorners.push(sortedCorners[sortedCorners.length - 1])
      if (oldToNewEdges[edge1] === -1) {
        addEdge(edge1, lastFaceCenter, firstMidpoint)
        oldToNewEdges[edge1] = newEdges.length / 2 - 1
        boundaryVertToFace.push([firstMidpoint, lastFaceCenter])
      } else {
        cornerEdges.push(oldToNewEdges[edge1])
      }
      const boundaryVertex = vertPositions.length / 3
      cornerIndices.push(boundaryVertex)
      newToOldCorners.push(sortedCorners[0])
      boundaryVertToFace.push([boundaryVertex, lastFaceCenter])
      vertPositions.push(positions[v * 3], positions[v * 3 + 1], positions[v * 3 + 2])
      addEdge(edge1, firstMidpoint, boundaryVertex)

      const secondMidpoint = boundaryEdgeMidpoint[edge2]
      cornerIndices.push(secondMidpoint)
      newToOldCorners.push(sortedCorners[0])
      addEdge(edge2, boundaryVertex, secondMidpoint)

      if (oldToNewEdges[edge2] === -1) {
        addEdge(edge2, secondMidpoint, cornerIndices[0])
        oldToNewEdges[edge2] = newEdges.length / 2 - 1
        boundaryVertToFace.push([secondMidpoint, cornerIndices[0]])
      } else {
        cornerEdges.push(oldToNewEdges[edge2])
      }
    }
    faceSizes.push(cornerIndices.length)
    cornerVerts.push(...cornerIndices)
  }

  boundaryVertToFace.sort((a, b) => a[0] - b[0])

  const result = buildMesh(`${mesh.label} Dual`, {
    positions: vertPositions,
    edges: newEdges,
    faceSizes,
    cornerVerts,
    cornerEdges,
  })

  transferAttributes(mesh, result, vertexTypes, keepBoundaries, newToOldEdges, newToOldCorners, boundaryVertToFace)

  /* mesh_smooth_set(false): all faces sharp. */
  const sharp = new Uint32Array(result.domains.face.count).fill(1)
  result.domains.face.attributes.sharp_face = { name: "sharp_face", kind: "bool", itemSize: 1, data: sharp }
  return result
}
