/**
 * Native polygon mesh core.
 *
 * Meshes follow Blender's layout: points, edges (vertex pairs), faces as ranges of
 * corners, and corners referencing a vertex and an edge. Faces may be n-gons; the
 * triangle list in `topology.indices` is derived only for rendering and sampling.
 * Primitives are ported from blender/source/blender/geometry/intern/mesh_primitive_*.cc
 * and keep Blender's element order so index-based fields evaluate identically.
 */
import { ShapeUtils, Vector2 } from "three"
import { attributeItemSize, createEmptyGeoState, ensureAttribute } from "./geo"
import { transformVolumeGrid } from "./volume/volumeGeometry"
import {
  DOMAIN_ORDER,
  type AttributeBuffer,
  type AttributeKind,
  type DomainName,
  type GeoState,
  type NumericArray,
  type Vec3,
} from "./types"

export interface MeshInput {
  positions: ArrayLike<number>
  /** Vertex pairs. Derived from faces (in corner order) when omitted. */
  edges?: ArrayLike<number>
  /** Corner count of each face. Use either faceSizes or faceOffsets. */
  faceSizes?: ArrayLike<number>
  /** Start corner of each face (length = face count). */
  faceOffsets?: ArrayLike<number>
  cornerVerts?: ArrayLike<number>
  cornerEdges?: ArrayLike<number>
}

function edgeKey(a: number, b: number) {
  return a < b ? a * 0x100000000 + b : b * 0x100000000 + a
}

/** Builds a GeoState mesh from raw arrays. Loose edges in `edges` are kept. */
export function buildMesh(label: string, input: MeshInput): GeoState {
  const state = createEmptyGeoState(label)
  state.kind = "mesh"

  const pointCount = Math.floor(input.positions.length / 3)
  const cornerVerts = Uint32Array.from(input.cornerVerts ?? [])
  const cornerCount = cornerVerts.length

  let faceOffsets: Uint32Array
  if (input.faceOffsets) {
    faceOffsets = Uint32Array.from(input.faceOffsets)
  } else {
    const sizes = input.faceSizes ?? []
    faceOffsets = new Uint32Array(sizes.length)
    let cursor = 0
    for (let face = 0; face < sizes.length; face += 1) {
      faceOffsets[face] = cursor
      cursor += sizes[face]
    }
  }
  const faceCount = faceOffsets.length

  let edges: Uint32Array
  let cornerEdges: Uint32Array
  if (input.edges && input.cornerEdges) {
    edges = Uint32Array.from(input.edges)
    cornerEdges = Uint32Array.from(input.cornerEdges)
  } else {
    const derived = deriveEdges(faceOffsets, cornerVerts, input.edges)
    edges = derived.edges
    cornerEdges = derived.cornerEdges
  }

  state.domains.point.count = pointCount
  state.domains.edge.count = edges.length / 2
  state.domains.face.count = faceCount
  state.domains.corner.count = cornerCount

  const position = ensureAttribute(state, "point", "position", "vec3")
  position.data.set(Float32Array.from(input.positions))

  state.topology = {
    indices: triangulateFaces(position.data as Float32Array, faceOffsets, cornerVerts),
    faceOffsets,
    cornerPointIndices: cornerVerts,
    cornerEdgeIndices: cornerEdges,
    edgePointIndices: edges,
  }
  state.metadata.sourceNodes.push(label)
  return state
}

/**
 * Edges in first-use order while walking face corners; explicit loose edges come
 * first (their order is preserved), mirroring how Blender keeps existing edges.
 */
export function deriveEdges(
  faceOffsets: Uint32Array,
  cornerVerts: Uint32Array,
  existingEdges?: ArrayLike<number>,
) {
  const lookup = new Map<number, number>()
  const edgeList: number[] = []
  if (existingEdges) {
    for (let index = 0; index + 1 < existingEdges.length; index += 2) {
      const a = existingEdges[index]
      const b = existingEdges[index + 1]
      const key = edgeKey(a, b)
      if (!lookup.has(key)) {
        lookup.set(key, edgeList.length / 2)
        edgeList.push(a, b)
      }
    }
  }

  const cornerCount = cornerVerts.length
  const cornerEdges = new Uint32Array(cornerCount)
  const faceCount = faceOffsets.length
  // bke::mesh_calc_edges: new edges are added as ordered (low, high) pairs while walking each
  // face corner with its previous corner; corner_edge is the edge to the next corner.
  for (let face = 0; face < faceCount; face += 1) {
    const start = faceOffsets[face]
    const end = face + 1 < faceCount ? faceOffsets[face + 1] : cornerCount
    for (let corner = start; corner < end; corner += 1) {
      const prev = corner > start ? corner - 1 : end - 1
      const a = cornerVerts[prev]
      const b = cornerVerts[corner]
      const key = edgeKey(a, b)
      if (!lookup.has(key)) {
        lookup.set(key, edgeList.length / 2)
        edgeList.push(Math.min(a, b), Math.max(a, b))
      }
    }
    for (let corner = start; corner < end; corner += 1) {
      const next = corner + 1 < end ? corner + 1 : start
      cornerEdges[corner] = lookup.get(edgeKey(cornerVerts[corner], cornerVerts[next]))!
    }
  }
  return { edges: Uint32Array.from(edgeList), cornerEdges }
}

/** Triangulates every face for rendering. Quads/tris fan; n-gons use ear clipping. */
export function triangulateFaces(
  positions: ArrayLike<number>,
  faceOffsets: ArrayLike<number>,
  cornerVerts: ArrayLike<number>,
): Uint32Array {
  const faceCount = faceOffsets.length
  const cornerCount = cornerVerts.length
  const out: number[] = []
  for (let face = 0; face < faceCount; face += 1) {
    const start = faceOffsets[face]
    const end = face + 1 < faceCount ? faceOffsets[face + 1] : cornerCount
    const size = end - start
    if (size < 3) {
      continue
    }
    if (size <= 4) {
      for (let k = 1; k < size - 1; k += 1) {
        out.push(cornerVerts[start], cornerVerts[start + k], cornerVerts[start + k + 1])
      }
      continue
    }
    const verts: number[] = []
    for (let corner = start; corner < end; corner += 1) {
      verts.push(cornerVerts[corner])
    }
    out.push(...triangulatePolygon(positions, verts))
  }
  return Uint32Array.from(out)
}

function triangulatePolygon(positions: ArrayLike<number>, verts: number[]): number[] {
  // Newell normal -> project onto the dominant plane -> ear clip.
  let nx = 0
  let ny = 0
  let nz = 0
  for (let i = 0; i < verts.length; i += 1) {
    const a = verts[i] * 3
    const b = verts[(i + 1) % verts.length] * 3
    nx += (positions[a + 1] - positions[b + 1]) * (positions[a + 2] + positions[b + 2])
    ny += (positions[a + 2] - positions[b + 2]) * (positions[a] + positions[b])
    nz += (positions[a] - positions[b]) * (positions[a + 1] + positions[b + 1])
  }
  const ax = Math.abs(nx)
  const ay = Math.abs(ny)
  const az = Math.abs(nz)
  const [u, v] = az >= ax && az >= ay ? [0, 1] : ax >= ay ? [1, 2] : [2, 0]
  const contour = verts.map((vert) => new Vector2(positions[vert * 3 + u], positions[vert * 3 + v]))
  const triangles = ShapeUtils.triangulateShape(contour, [])
  if (triangles.length !== verts.length - 2) {
    const fan: number[] = []
    for (let k = 1; k < verts.length - 1; k += 1) {
      fan.push(verts[0], verts[k], verts[k + 1])
    }
    return fan
  }
  // Keep the polygon's winding for every triangle.
  const reversed = ShapeUtils.isClockWise(contour)
  const out: number[] = []
  for (const [a, b, c] of triangles) {
    const tri = [verts[a], verts[b], verts[c]]
    const triContour = [contour[a], contour[b], contour[c]]
    if (ShapeUtils.isClockWise(triContour) !== reversed) {
      out.push(tri[0], tri[2], tri[1])
    } else {
      out.push(tri[0], tri[1], tri[2])
    }
  }
  return out
}

/** Recomputes the render triangulation after positions changed (e.g. Set Position). */
export function refreshTriangulation(state: GeoState) {
  if (state.kind !== "mesh" || !state.topology) {
    return
  }
  const position = state.domains.point.attributes.position
  if (!position) {
    return
  }
  state.topology.indices = triangulateFaces(
    position.data,
    state.topology.faceOffsets,
    state.topology.cornerPointIndices,
  )
}

// ---------------------------------------------------------------------------
// Primitives (ports of Blender's geometry/intern/mesh_primitive_*.cc)
// ---------------------------------------------------------------------------

const f32 = Math.fround

export function createLineMesh(label: string, start: Vec3, delta: Vec3, count: number): GeoState {
  if (count < 1) {
    return createEmptyGeoState(label)
  }
  const positions = new Float32Array(count * 3)
  for (let i = 0; i < count; i += 1) {
    positions[i * 3] = start[0] + delta[0] * i
    positions[i * 3 + 1] = start[1] + delta[1] * i
    positions[i * 3 + 2] = start[2] + delta[2] * i
  }
  const edges = new Uint32Array(Math.max(0, count - 1) * 2)
  for (let i = 0; i < count - 1; i += 1) {
    edges[i * 2] = i
    edges[i * 2 + 1] = i + 1
  }
  return buildMesh(label, { positions, edges, cornerEdges: [], cornerVerts: [], faceSizes: [] })
}

export function createGridMesh(
  label: string,
  vertsX: number,
  vertsY: number,
  sizeX: number,
  sizeY: number,
): GeoState {
  if (vertsX < 1 || vertsY < 1) {
    return createEmptyGeoState(label)
  }
  if (vertsX === 1 && vertsY === 1) {
    return createLineMesh(label, [0, 0, 0], [0, 0, 0], 1)
  }
  const edgesX = vertsX - 1
  const edgesY = vertsY - 1
  const positions = new Float32Array(vertsX * vertsY * 3)
  const dx = edgesX === 0 ? 0 : f32(sizeX / edgesX)
  const dy = edgesY === 0 ? 0 : f32(sizeY / edgesY)
  const xShift = edgesX / 2
  const yShift = edgesY / 2
  for (let x = 0; x < vertsX; x += 1) {
    for (let y = 0; y < vertsY; y += 1) {
      const vert = x * vertsY + y
      positions[vert * 3] = (x - xShift) * dx
      positions[vert * 3 + 1] = (y - yShift) * dy
      positions[vert * 3 + 2] = 0
    }
  }

  const edges = new Uint32Array((edgesX * vertsY + edgesY * vertsX) * 2)
  const yEdgesStart = 0
  const xEdgesStart = vertsX * edgesY
  for (let x = 0; x < vertsX; x += 1) {
    for (let y = 0; y < edgesY; y += 1) {
      const vert = x * vertsY + y
      const edge = yEdgesStart + x * edgesY + y
      edges[edge * 2] = vert
      edges[edge * 2 + 1] = vert + 1
    }
  }
  for (let y = 0; y < vertsY; y += 1) {
    for (let x = 0; x < edgesX; x += 1) {
      const vert = x * vertsY + y
      const edge = xEdgesStart + y * edgesX + x
      edges[edge * 2] = vert
      edges[edge * 2 + 1] = vert + vertsY
    }
  }

  const faceCount = edgesX * edgesY
  const cornerVerts = new Uint32Array(faceCount * 4)
  const cornerEdges = new Uint32Array(faceCount * 4)
  for (let x = 0; x < edgesX; x += 1) {
    for (let y = 0; y < edgesY; y += 1) {
      const face = x * edgesY + y
      const corner = face * 4
      const vert = x * vertsY + y
      cornerVerts[corner] = vert
      cornerEdges[corner] = xEdgesStart + edgesX * y + x
      cornerVerts[corner + 1] = vert + vertsY
      cornerEdges[corner + 1] = yEdgesStart + edgesY * (x + 1) + y
      cornerVerts[corner + 2] = vert + vertsY + 1
      cornerEdges[corner + 2] = xEdgesStart + edgesX * (y + 1) + x
      cornerVerts[corner + 3] = vert + 1
      cornerEdges[corner + 3] = yEdgesStart + edgesY * x + y
    }
  }
  const state = buildMesh(label, {
    positions,
    edges,
    cornerEdges,
    cornerVerts,
    faceSizes: new Array(faceCount).fill(4),
  })
  setSharpFaces(state, true)
  addUvMap(state, (corner) => {
    const vert = cornerVerts[corner]
    return [
      sizeX === 0 ? 0 : (positions[vert * 3] + sizeX * 0.5) / sizeX,
      sizeY === 0 ? 0 : (positions[vert * 3 + 1] + sizeY * 0.5) / sizeY,
    ]
  })
  return state
}

export function createCubeMesh(
  label: string,
  size: Vec3,
  vertsX: number,
  vertsY: number,
  vertsZ: number,
): GeoState {
  if (vertsX < 1 || vertsY < 1 || vertsZ < 1) {
    return createEmptyGeoState(label)
  }
  const dimensions = (vertsX > 1 ? 1 : 0) + (vertsY > 1 ? 1 : 0) + (vertsZ > 1 ? 1 : 0)
  if (dimensions === 0) {
    return createLineMesh(label, [0, 0, 0], [0, 0, 0], 1)
  }
  if (dimensions === 1) {
    if (vertsX > 1) {
      return createLineMesh(label, [-size[0] / 2, 0, 0], [size[0] / (vertsX - 1), 0, 0], vertsX)
    }
    if (vertsY > 1) {
      return createLineMesh(label, [0, -size[1] / 2, 0], [0, size[1] / (vertsY - 1), 0], vertsY)
    }
    return createLineMesh(label, [0, 0, -size[2] / 2], [0, 0, size[2] / (vertsZ - 1)], vertsZ)
  }
  if (dimensions === 2) {
    if (vertsZ === 1) {
      return createGridMesh(label, vertsX, vertsY, size[0], size[1])
    }
    if (vertsY === 1) {
      // XZ plane: grid rotated +90deg about X  (y -> z, z -> -y)
      const grid = createGridMesh(label, vertsX, vertsZ, size[0], size[2])
      transformPositions(grid, ([x, y, z]) => [x, -z, y])
      return grid
    }
    // YZ plane: grid(z, y) rotated +90deg about Y  (x -> -z, z -> x)
    const grid = createGridMesh(label, vertsZ, vertsY, size[2], size[1])
    transformPositions(grid, ([x, y, z]) => [z, y, -x])
    return grid
  }
  return createCuboidMesh(label, size, vertsX, vertsY, vertsZ)
}

function transformPositions(state: GeoState, fn: (p: Vec3) => Vec3) {
  const data = state.domains.point.attributes.position.data
  for (let i = 0; i < state.domains.point.count; i += 1) {
    const [x, y, z] = fn([data[i * 3], data[i * 3 + 1], data[i * 3 + 2]])
    data[i * 3] = x
    data[i * 3 + 1] = y
    data[i * 3 + 2] = z
  }
  refreshTriangulation(state)
}

function createCuboidMesh(label: string, size: Vec3, vx: number, vy: number, vz: number) {
  const ex = vx - 1
  const ey = vy - 1
  const ez = vz - 1
  const vertexCount = vx * vy * vz - (vx - 2) * (vy - 2) * (vz - 2)
  const faceCount = 2 * (ex * ey + ey * ez + ez * ex)
  const positions = new Float32Array(vertexCount * 3)

  const zBottom = -size[2] / 2
  const zDelta = size[2] / ez
  const xLeft = -size[0] / 2
  const xDelta = size[0] / ex
  const yFront = -size[1] / 2
  const yDelta = size[1] / ey
  let v = 0
  const put = (x: number, y: number, z: number) => {
    positions[v * 3] = x
    positions[v * 3 + 1] = y
    positions[v * 3 + 2] = z
    v += 1
  }
  for (let z = 0; z < vz; z += 1) {
    if (z === 0 || z === ez) {
      const zPos = zBottom + zDelta * z
      for (let y = 0; y < vy; y += 1) {
        const yPos = yFront + yDelta * y
        for (let x = 0; x < vx; x += 1) {
          put(xLeft + xDelta * x, yPos, zPos)
        }
      }
    } else {
      for (let y = 0; y < vy; y += 1) {
        const yPos = yFront + yDelta * y
        const zPos = zBottom + zDelta * z
        if (y === 0 || y === ey) {
          for (let x = 0; x < vx; x += 1) {
            put(xLeft + xDelta * x, yPos, zPos)
          }
        } else {
          put(xLeft, yPos, zPos)
          put(xLeft + xDelta * ex, yPos, zPos)
        }
      }
    }
  }

  const cornerVerts = new Uint32Array(faceCount * 4)
  let corner = 0
  const quad = (a: number, b: number, c: number, d: number) => {
    cornerVerts[corner] = a
    cornerVerts[corner + 1] = b
    cornerVerts[corner + 2] = c
    cornerVerts[corner + 3] = d
    corner += 4
  }
  const xyCross = vx * vy - (vx - 2) * (vy - 2)

  // Bottom
  let v1Start = 0
  for (let y = 0; y < ey; y += 1) {
    for (let x = 0; x < ex; x += 1) {
      const a = v1Start + x
      const b = v1Start + vx + x
      quad(a, b, b + 1, a + 1)
    }
    v1Start += vx
  }
  // Front
  v1Start = 0
  let v2Start = vx * vy
  for (let z = 0; z < ez; z += 1) {
    for (let x = 0; x < ex; x += 1) {
      quad(v1Start + x, v1Start + x + 1, v2Start + x + 1, v2Start + x)
    }
    v1Start = v2Start
    v2Start += vx * vy - (vx - 2) * (vy - 2)
  }
  // Top
  v1Start = vx * vy + (vz - 2) * (vx * vy - (vx - 2) * (vy - 2))
  v2Start = v1Start + vx
  for (let y = 0; y < ey; y += 1) {
    for (let x = 0; x < ex; x += 1) {
      quad(v1Start + x, v1Start + x + 1, v2Start + x + 1, v2Start + x)
    }
    v2Start += vx
    v1Start += vx
  }
  // Back
  v1Start = vx * ey
  v2Start = v1Start + xyCross
  for (let z = 0; z < ez; z += 1) {
    if (z === ez - 1) {
      v2Start += (vx - 2) * (vy - 2)
    }
    for (let x = 0; x < ex; x += 1) {
      quad(v1Start + x, v2Start + x, v2Start + x + 1, v1Start + x + 1)
    }
    v2Start += xyCross
    v1Start += xyCross
  }
  // Left
  v1Start = 0
  v2Start = vx * vy
  for (let z = 0; z < ez; z += 1) {
    for (let y = 0; y < ey; y += 1) {
      let a: number
      let b: number
      let c: number
      let d: number
      if (z === 0 || y === 0) {
        a = v1Start + vx * y
        d = a + vx
      } else {
        a = v1Start + 2 * y + (vx - 2)
        d = a + 2
      }
      if (y === 0 || z === ez - 1) {
        b = v2Start + vx * y
        c = b + vx
      } else {
        b = v2Start + 2 * y + (vx - 2)
        c = b + 2
      }
      quad(a, b, c, d)
    }
    v1Start += z === 0 ? vx * vy : xyCross
    v2Start += xyCross
  }
  // Right
  v1Start = ex
  v2Start = v1Start + vx * vy
  for (let z = 0; z < ez; z += 1) {
    for (let y = 0; y < ey; y += 1) {
      let a: number
      let b: number
      let c: number
      let d: number
      if (z === 0) {
        a = v1Start + vx * y
        d = a + vx
      } else {
        a = v1Start + 2 * y
        d = a + 2
      }
      if (z === ez - 1) {
        b = v2Start + vx * y
        c = b + vx
      } else {
        b = v2Start + 2 * y
        c = b + 2
      }
      if (y === ey - 1) {
        c = b + vx
        d = a + vx
      }
      quad(a, d, c, b)
    }
    v1Start += z === 0 ? vx * vy : xyCross
    v2Start += xyCross
  }

  const state = buildMesh(label, {
    positions,
    cornerVerts,
    faceSizes: new Array(faceCount).fill(4),
  })
  setSharpFaces(state, true)
  return state
}

export type ConeFillType = "NONE" | "NGON" | "TRIANGLE_FAN"

export function createCylinderOrConeMesh(
  label: string,
  radiusTop: number,
  radiusBottom: number,
  depth: number,
  circleSegments: number,
  sideSegments: number,
  fillSegments: number,
  fillType: ConeFillType,
): GeoState {
  const height = 0.5 * depth
  const topIsPoint = radiusTop === 0
  const bottomIsPoint = radiusBottom === 0
  const topHasCenter = topIsPoint || fillType === "TRIANGLE_FAN"
  const bottomHasCenter = bottomIsPoint || fillType === "TRIANGLE_FAN"

  if (topIsPoint && bottomIsPoint) {
    if (height === 0) {
      return createLineMesh(label, [0, 0, 0], [0, 0, 0], 1)
    }
    return createLineMesh(label, [0, 0, height], [0, 0, (-2 * height) / sideSegments], sideSegments + 1)
  }

  let quadRings = 0
  if (!topIsPoint) quadRings += fillSegments - 1
  quadRings += !topIsPoint && !bottomIsPoint ? sideSegments : sideSegments - 1
  if (!bottomIsPoint) quadRings += fillSegments - 1

  let edgeRings = 0
  if (!topIsPoint) edgeRings += fillSegments
  edgeRings += sideSegments - 1
  if (!bottomIsPoint) edgeRings += fillSegments

  let totVerts = 0
  if (topHasCenter) totVerts += 1
  if (!topIsPoint) totVerts += circleSegments * fillSegments
  totVerts += circleSegments * (sideSegments - 1)
  if (!bottomIsPoint) totVerts += circleSegments * fillSegments
  if (bottomHasCenter) totVerts += 1

  let totEdges = 0
  if (topHasCenter) totEdges += circleSegments
  totEdges += circleSegments * (quadRings * 2 + 1)
  if (bottomHasCenter) totEdges += circleSegments

  const firstVert = 0
  const firstRingVertsStart = topHasCenter ? 1 : 0
  const lastVert = totVerts - 1
  const lastRingVertsStart = lastVert - circleSegments
  const firstRingEdgesStart = topHasCenter ? circleSegments : 0
  const lastRingEdgesStart = firstRingEdgesStart + quadRings * circleSegments * 2
  const lastFanEdgesStart = totEdges - circleSegments
  const lastEdge = totEdges - 1

  // Positions
  const circle: Array<[number, number]> = []
  const angleDelta = f32(2 * f32(Math.PI / circleSegments))
  let angle = 0
  for (let i = 0; i < circleSegments; i += 1) {
    circle.push([Math.cos(angle), Math.sin(angle)])
    angle = f32(angle + angleDelta)
  }
  const positions = new Float32Array(totVerts * 3)
  let v = 0
  const put = (x: number, y: number, z: number) => {
    positions[v * 3] = x
    positions[v * 3 + 1] = y
    positions[v * 3 + 2] = z
    v += 1
  }
  if (topHasCenter) put(0, 0, height)
  if (!topIsPoint) {
    const delta = radiusTop / fillSegments
    for (let i = 0; i < fillSegments; i += 1) {
      const r = delta * (i + 1)
      for (const [cx, cy] of circle) put(cx * r, cy * r, height)
    }
  }
  const sideRadiusDelta = (radiusBottom - radiusTop) / sideSegments
  const heightDelta = (2 * height) / sideSegments
  for (let i = 0; i < sideSegments - 1; i += 1) {
    const r = radiusTop + sideRadiusDelta * (i + 1)
    const h = height - heightDelta * (i + 1)
    for (const [cx, cy] of circle) put(cx * r, cy * r, h)
  }
  if (!bottomIsPoint) {
    const delta = radiusBottom / fillSegments
    for (let i = 0; i < fillSegments; i += 1) {
      const r = radiusBottom - i * delta
      for (const [cx, cy] of circle) put(cx * r, cy * r, -height)
    }
  }
  if (bottomHasCenter) put(0, 0, -height)

  // Edges
  const edges = new Uint32Array(totEdges * 2)
  let e = 0
  const edge = (a: number, b: number) => {
    edges[e * 2] = a
    edges[e * 2 + 1] = b
    e += 1
  }
  if (topHasCenter) {
    for (let i = 0; i < circleSegments; i += 1) edge(firstVert, firstRingVertsStart + i)
  }
  for (let i = 0; i < edgeRings; i += 1) {
    const ringStart = firstRingVertsStart + i * circleSegments
    const nextStart = ringStart + circleSegments
    for (let j = 0; j < circleSegments; j += 1) edge(ringStart + j, ringStart + ((j + 1) % circleSegments))
    if (i === edgeRings - 1) break
    for (let j = 0; j < circleSegments; j += 1) edge(ringStart + j, nextStart + j)
  }
  if (bottomHasCenter) {
    for (let i = 0; i < circleSegments; i += 1) edge(lastRingVertsStart + i, lastVert)
  }

  // Faces
  const faceSizes: number[] = []
  const cornerVerts: number[] = []
  const cornerEdges: number[] = []
  const corner = (vert: number, edgeIndex: number) => {
    cornerVerts.push(vert)
    cornerEdges.push(edgeIndex)
  }
  if (topHasCenter) {
    for (let i = 0; i < circleSegments; i += 1) {
      faceSizes.push(3)
      corner(firstRingVertsStart + i, firstRingEdgesStart + i)
      corner(firstRingVertsStart + ((i + 1) % circleSegments), (i + 1) % circleSegments)
      corner(0, i)
    }
  } else if (fillType === "NGON") {
    faceSizes.push(circleSegments)
    for (let i = 0; i < circleSegments; i += 1) corner(i, i)
  }
  for (let i = 0; i < quadRings; i += 1) {
    const ringVertStart = firstRingVertsStart + i * circleSegments
    const nextRingVertStart = ringVertStart + circleSegments
    const ringEdgesStart = firstRingEdgesStart + i * 2 * circleSegments
    const nextRingEdgesStart = ringEdgesStart + 2 * circleSegments
    const connectionsStart = ringEdgesStart + circleSegments
    for (let j = 0; j < circleSegments; j += 1) {
      const jn = (j + 1) % circleSegments
      faceSizes.push(4)
      corner(ringVertStart + j, connectionsStart + j)
      corner(nextRingVertStart + j, nextRingEdgesStart + j)
      corner(nextRingVertStart + jn, connectionsStart + jn)
      corner(ringVertStart + jn, ringEdgesStart + j)
    }
  }
  if (bottomHasCenter) {
    for (let i = 0; i < circleSegments; i += 1) {
      faceSizes.push(3)
      corner(lastRingVertsStart + i, lastFanEdgesStart + i)
      corner(lastVert, lastFanEdgesStart + ((i + 1) % circleSegments))
      corner(lastRingVertsStart + ((i + 1) % circleSegments), lastRingEdgesStart + i)
    }
  } else if (fillType === "NGON") {
    faceSizes.push(circleSegments)
    for (let i = 0; i < circleSegments; i += 1) {
      corner(lastVert - i, lastEdge - ((i + 1) % circleSegments))
    }
  }

  const state = buildMesh(label, { positions, edges, cornerVerts, cornerEdges, faceSizes })
  setSharpFaces(state, true)
  return state
}

export function createUvSphereMesh(label: string, radius: number, segments: number, rings: number) {
  const deltaTheta = Math.PI / rings
  const deltaPhi = (2 * Math.PI) / segments
  const vertCount = segments * (rings - 1) + 2
  const positions = new Float32Array(vertCount * 3)
  const cos: number[] = []
  const sin: number[] = []
  for (let s = 1; s <= segments; s += 1) {
    cos[s] = Math.cos(f32(s * deltaPhi))
    sin[s] = Math.sin(f32(s * deltaPhi))
  }
  positions[2] = radius
  let v = 1
  for (let ring = 1; ring < rings; ring += 1) {
    const theta = f32(ring * deltaTheta)
    const sinTheta = Math.sin(theta)
    const z = Math.cos(theta)
    for (let s = 1; s <= segments; s += 1) {
      positions[v * 3] = sinTheta * cos[s] * radius
      positions[v * 3 + 1] = sinTheta * sin[s] * radius
      positions[v * 3 + 2] = z * radius
      v += 1
    }
  }
  positions[(vertCount - 1) * 3 + 2] = -radius

  const edges: number[] = []
  for (let s = 0; s < segments; s += 1) edges.push(0, 1 + s)
  let ringStart = 1
  for (let ring = 0; ring < rings - 1; ring += 1) {
    const next = ringStart + segments
    for (let s = 0; s < segments; s += 1) edges.push(ringStart + s, ringStart + ((s + 1) % segments))
    if (ring < rings - 2) {
      for (let s = 0; s < segments; s += 1) edges.push(ringStart + s, next + s)
    }
    ringStart += segments
  }
  const lastVert = vertCount - 1
  const lastRingStart = lastVert - segments
  for (let s = 0; s < segments; s += 1) edges.push(lastVert, lastRingStart + s)

  const faceSizes: number[] = []
  const cornerVerts: number[] = []
  const cornerEdges: number[] = []
  const nextSeg = (s: number) => (s === segments - 1 ? 0 : s + 1)
  for (let s = 0; s < segments; s += 1) {
    faceSizes.push(3)
    cornerVerts.push(0, 1 + s, 1 + nextSeg(s))
    cornerEdges.push(s, segments + s, nextSeg(s))
  }
  for (let ring = 1; ring < rings - 1; ring += 1) {
    const ringVertStart = 1 + (ring - 1) * segments
    const ringEdgeStart = segments + (ring - 1) * segments * 2
    const nextRingVertStart = ringVertStart + segments
    const nextRingEdgeStart = ringEdgeStart + segments * 2
    const verticalStart = ringEdgeStart + segments
    for (let s = 0; s < segments; s += 1) {
      const sn = nextSeg(s)
      faceSizes.push(4)
      cornerVerts.push(ringVertStart + s, nextRingVertStart + s, nextRingVertStart + sn, ringVertStart + sn)
      cornerEdges.push(verticalStart + s, nextRingEdgeStart + s, verticalStart + sn, ringEdgeStart + s)
    }
  }
  const lastEdgeRingStart = segments * (rings - 2) * 2 + segments
  const bottomFanStart = lastEdgeRingStart + segments
  for (let s = 0; s < segments; s += 1) {
    const sn = nextSeg(s)
    faceSizes.push(3)
    cornerVerts.push(lastVert, lastRingStart + sn, lastRingStart + s)
    cornerEdges.push(bottomFanStart + sn, lastEdgeRingStart + s, bottomFanStart + s)
  }
  const sphere = buildMesh(label, { positions, edges, cornerVerts, cornerEdges, faceSizes })
  // mesh_primitive_uv_sphere.cc: bke::mesh_smooth_set(*mesh, false)
  setSharpFaces(sphere, true)
  return sphere
}

export function createCircleMesh(
  label: string,
  radius: number,
  vertsNum: number,
  fillType: ConeFillType,
): GeoState {
  const fan = fillType === "TRIANGLE_FAN"
  const positions = new Float32Array((vertsNum + (fan ? 1 : 0)) * 3)
  const angleDelta = f32(2 * f32(Math.PI / vertsNum))
  for (let i = 0; i < vertsNum; i += 1) {
    const angle = f32(i * angleDelta)
    positions[i * 3] = Math.cos(angle) * radius
    positions[i * 3 + 1] = Math.sin(angle) * radius
  }
  const edges: number[] = []
  for (let i = 0; i < vertsNum; i += 1) edges.push(i, (i + 1) % vertsNum)
  if (fan) {
    for (let i = 0; i < vertsNum; i += 1) edges.push(vertsNum, i)
  }
  const faceSizes: number[] = []
  const cornerVerts: number[] = []
  const cornerEdges: number[] = []
  if (fillType === "NGON") {
    faceSizes.push(vertsNum)
    for (let i = 0; i < vertsNum; i += 1) {
      cornerVerts.push(i)
      cornerEdges.push(i)
    }
  } else if (fan) {
    for (let i = 0; i < vertsNum; i += 1) {
      faceSizes.push(3)
      cornerVerts.push(i, (i + 1) % vertsNum, vertsNum)
      cornerEdges.push(i, vertsNum + ((i + 1) % vertsNum), vertsNum + i)
    }
  }
  const state = buildMesh(label, { positions, edges, cornerVerts, cornerEdges, faceSizes })
  if (fillType !== "NONE") {
    setSharpFaces(state, true)
  }
  return state
}

const ICO_VERTS: Vec3[] = [
  [0, 0, -200],
  [144.72, -105.144, -89.443],
  [-55.277, -170.128, -89.443],
  [-178.885, 0, -89.443],
  [-55.277, 170.128, -89.443],
  [144.72, 105.144, -89.443],
  [55.277, -170.128, 89.443],
  [-144.72, -105.144, 89.443],
  [-144.72, 105.144, 89.443],
  [55.277, 170.128, 89.443],
  [178.885, 0, 89.443],
  [0, 0, 200],
]
const ICO_FACES = [
  [0, 1, 2], [1, 0, 5], [0, 2, 3], [0, 3, 4], [0, 4, 5], [1, 5, 10], [2, 1, 6],
  [3, 2, 7], [4, 3, 8], [5, 4, 9], [1, 10, 6], [2, 6, 7], [3, 7, 8], [4, 8, 9],
  [5, 9, 10], [6, 10, 11], [7, 6, 11], [8, 7, 11], [9, 8, 11], [10, 9, 11],
]

/**
 * Icosphere: Blender's base icosahedron refined with (2^(s-1) - 1) edge cuts and grid
 * fill, every new vertex projected onto the sphere. Element counts and positions
 * match Blender; element order is canonical rather than BMesh's.
 */
export function createIcoSphereMesh(label: string, radius: number, subdivisions: number) {
  const r = Math.abs(radius)
  const div = r / 200
  const n = subdivisions > 1 ? 1 << (subdivisions - 1) : 1
  const positions: number[] = []
  const lookup = new Map<string, number>()
  const base = ICO_VERTS.map((v) => [v[0] * div, v[1] * div, v[2] * div] as Vec3)
  base.forEach((p) => positions.push(...p))

  const vertexFor = (face: number[], i: number, j: number): number => {
    // Barycentric lattice point (i along a->b, j along a->c) with n divisions.
    const k = n - i - j
    if (i === 0 && j === 0) return face[0]
    if (i === n) return face[1]
    if (j === n) return face[2]
    let key: string
    if (j === 0) key = edgeLatticeKey(face[0], face[1], i, n)
    else if (i === 0) key = edgeLatticeKey(face[0], face[2], j, n)
    else if (k === 0) key = edgeLatticeKey(face[1], face[2], j, n)
    else key = `f${face.join(",")}:${i}:${j}`
    const existing = lookup.get(key)
    if (existing !== undefined) return existing
    const a = base[face[0]]
    const b = base[face[1]]
    const c = base[face[2]]
    const p: Vec3 = [0, 1, 2].map((axis) => (a[axis] * k + b[axis] * i + c[axis] * j) / n) as Vec3
    const len = Math.hypot(p[0], p[1], p[2]) || 1
    const index = positions.length / 3
    positions.push((p[0] / len) * r, (p[1] / len) * r, (p[2] / len) * r)
    lookup.set(key, index)
    return index
  }

  const cornerVerts: number[] = []
  for (const face of ICO_FACES) {
    for (let i = 0; i < n; i += 1) {
      for (let j = 0; j < n - i; j += 1) {
        cornerVerts.push(vertexFor(face, i, j), vertexFor(face, i + 1, j), vertexFor(face, i, j + 1))
        if (j < n - i - 1) {
          cornerVerts.push(vertexFor(face, i + 1, j), vertexFor(face, i + 1, j + 1), vertexFor(face, i, j + 1))
        }
      }
    }
  }
  const faceCount = cornerVerts.length / 3
  const state = buildMesh(label, { positions, cornerVerts, faceSizes: new Array(faceCount).fill(3) })
  setSharpFaces(state, true)
  return state
}

function edgeLatticeKey(a: number, b: number, step: number, n: number) {
  return a < b ? `e${a},${b}:${step}` : `e${b},${a}:${n - step}`
}

// ---------------------------------------------------------------------------
// Builtin attributes
// ---------------------------------------------------------------------------

export function setSharpFaces(state: GeoState, sharp: boolean) {
  const attribute = ensureAttribute(state, "face", "sharp_face", "bool")
  attribute.data.fill(sharp ? 1 : 0)
}

function addUvMap(state: GeoState, uvOfCorner: (corner: number) => [number, number]) {
  const attribute = ensureAttribute(state, "corner", "uv_map", "vec2")
  for (let corner = 0; corner < state.domains.corner.count; corner += 1) {
    const [u, v] = uvOfCorner(corner)
    attribute.data[corner * 2] = u
    attribute.data[corner * 2 + 1] = v
  }
}

// ---------------------------------------------------------------------------
// Joining (Blender's join_geometries for meshes / point clouds / curves)
// ---------------------------------------------------------------------------

function newArray(kind: AttributeKind, length: number): NumericArray {
  if (kind === "int") return new Int32Array(length)
  if (kind === "bool") return new Uint32Array(length)
  return new Float32Array(length)
}

/** Attribute kinds rank like Blender's attribute type promotion. */
const KIND_RANK: Record<AttributeKind, number> = {
  bool: 0,
  int: 1,
  float: 2,
  vec2: 3,
  vec3: 4,
  vec4: 5,
  mat4: 6,
}

/**
 * Concatenates the per-domain attributes of `states`. Attributes missing on a
 * part are zero-filled, as in Blender.
 */
export function concatDomainAttributes(target: GeoState, states: GeoState[], domains: DomainName[]) {
  for (const domain of domains) {
    const kinds = new Map<string, AttributeKind>()
    for (const state of states) {
      for (const [name, attribute] of Object.entries(state.domains[domain].attributes)) {
        const previous = kinds.get(name)
        if (!previous || KIND_RANK[attribute.kind] > KIND_RANK[previous]) {
          kinds.set(name, attribute.kind)
        }
      }
    }
    const total = target.domains[domain].count
    for (const [name, kind] of kinds) {
      const itemSize = attributeItemSize(kind)
      const data = newArray(kind, total * itemSize)
      let offset = 0
      for (const state of states) {
        const count = state.domains[domain].count
        const source = state.domains[domain].attributes[name]
        if (source) {
          copyConverted(source, data, offset, itemSize, count)
        }
        offset += count
      }
      target.domains[domain].attributes[name] = { name, kind, itemSize, data } as AttributeBuffer
    }
  }
}

function copyConverted(
  source: AttributeBuffer,
  target: NumericArray,
  offset: number,
  itemSize: number,
  count: number,
) {
  if (source.itemSize === itemSize) {
    target.set(source.data.subarray(0, count * itemSize), offset * itemSize)
    return
  }
  for (let i = 0; i < count; i += 1) {
    for (let c = 0; c < itemSize; c += 1) {
      const value =
        source.itemSize === 1 ? source.data[i] : c < source.itemSize ? source.data[i * source.itemSize + c] : 0
      target[(offset + i) * itemSize + c] = value
    }
  }
}

export function joinMeshes(label: string, meshes: GeoState[]): GeoState {
  const parts = meshes.filter((mesh) => mesh.kind === "mesh" && mesh.domains.point.count > 0)
  if (parts.length === 0) {
    return createEmptyGeoState(label)
  }
  if (parts.length === 1) {
    return { ...parts[0], label }
  }
  const state = createEmptyGeoState(label)
  state.kind = "mesh"
  for (const domain of DOMAIN_ORDER) {
    if (domain === "instance") continue
    state.domains[domain].count = parts.reduce((sum, part) => sum + part.domains[domain].count, 0)
  }
  const indices: number[] = []
  const faceOffsets = new Uint32Array(state.domains.face.count)
  const cornerVerts = new Uint32Array(state.domains.corner.count)
  const cornerEdges = new Uint32Array(state.domains.corner.count)
  const edges = new Uint32Array(state.domains.edge.count * 2)
  let pointOffset = 0
  let edgeOffset = 0
  let faceOffset = 0
  let cornerOffset = 0
  for (const part of parts) {
    const topology = part.topology
    if (topology) {
      for (let i = 0; i < topology.edgePointIndices.length; i += 1) {
        edges[edgeOffset * 2 + i] = topology.edgePointIndices[i] + pointOffset
      }
      for (let i = 0; i < topology.faceOffsets.length; i += 1) {
        faceOffsets[faceOffset + i] = topology.faceOffsets[i] + cornerOffset
      }
      for (let i = 0; i < topology.cornerPointIndices.length; i += 1) {
        cornerVerts[cornerOffset + i] = topology.cornerPointIndices[i] + pointOffset
        cornerEdges[cornerOffset + i] = (topology.cornerEdgeIndices?.[i] ?? 0) + edgeOffset
      }
      for (let i = 0; i < topology.indices.length; i += 1) {
        indices.push(topology.indices[i] + pointOffset)
      }
    }
    pointOffset += part.domains.point.count
    edgeOffset += part.domains.edge.count
    faceOffset += part.domains.face.count
    cornerOffset += part.domains.corner.count
  }
  state.topology = {
    indices: Uint32Array.from(indices),
    faceOffsets,
    cornerPointIndices: cornerVerts,
    cornerEdgeIndices: cornerEdges,
    edgePointIndices: edges,
  }
  concatDomainAttributes(state, parts, ["point", "edge", "face", "corner"])
  state.metadata.materialName = parts.find((part) => part.metadata.materialName)?.metadata.materialName
  state.metadata.sourceNodes.push(label)
  return state
}

// ---------------------------------------------------------------------------
// Transforms
// ---------------------------------------------------------------------------

/**
 * Applies a 4x4 column-major matrix in place, like Blender's transform_geometry:
 * positions (and curve handles) are transformed, instance transforms are
 * pre-multiplied, and stored normals are rotated with the inverse transpose.
 */
export function transformGeometryInPlace(state: GeoState, m: ArrayLike<number>) {
  const transformPoint = (data: NumericArray, index: number) => {
    const x = data[index]
    const y = data[index + 1]
    const z = data[index + 2]
    data[index] = m[0] * x + m[4] * y + m[8] * z + m[12]
    data[index + 1] = m[1] * x + m[5] * y + m[9] * z + m[13]
    data[index + 2] = m[2] * x + m[6] * y + m[10] * z + m[14]
  }

  if (state.kind === "instances") {
    const transform = state.domains.instance.attributes.transform
    if (transform) {
      const data = transform.data
      for (let i = 0; i < state.domains.instance.count; i += 1) {
        const o = i * 16
        const current = Array.from(data.subarray(o, o + 16))
        for (let col = 0; col < 4; col += 1) {
          for (let row = 0; row < 4; row += 1) {
            let sum = 0
            for (let k = 0; k < 4; k += 1) {
              sum += m[k * 4 + row] * current[col * 4 + k]
            }
            data[o + col * 4 + row] = sum
          }
        }
      }
    }
    return state
  }

  if (state.kind === "volume") {
    // Blender's transform_volume: every grid transform is pre-multiplied by the matrix.
    state.volume = (state.volume ?? []).map((grid) => transformVolumeGrid(grid, m))
    return state
  }

  const pointAttributes = state.domains.point.attributes
  for (const name of ["position", "handle_left", "handle_right"]) {
    const attribute = pointAttributes[name]
    if (!attribute) continue
    for (let i = 0; i < state.domains.point.count; i += 1) {
      transformPoint(attribute.data, i * 3)
    }
  }
  // Normals are derived data in Blender; drop cached ones so they are recomputed.
  delete pointAttributes.normal
  if (state.kind === "mesh") {
    refreshTriangulation(state)
  }
  return state
}

// ---------------------------------------------------------------------------
// Join / realize for every component type
// ---------------------------------------------------------------------------

export function joinPointClouds(label: string, parts: GeoState[]): GeoState {
  const state = createEmptyGeoState(label)
  state.kind = "points"
  state.domains.point.count = parts.reduce((sum, part) => sum + part.domains.point.count, 0)
  concatDomainAttributes(state, parts, ["point"])
  return state
}

export function joinCurves(label: string, parts: GeoState[]): GeoState {
  const state = createEmptyGeoState(label)
  state.kind = "curve"
  state.domains.point.count = parts.reduce((sum, part) => sum + part.domains.point.count, 0)
  state.curves = []
  let offset = 0
  for (const part of parts) {
    for (const spline of part.curves ?? []) {
      state.curves.push({ ...spline, start: spline.start + offset })
    }
    offset += part.domains.point.count
  }
  concatDomainAttributes(state, parts, ["point"])
  return state
}

export function joinInstances(label: string, parts: GeoState[]): GeoState {
  const state = createEmptyGeoState(label)
  state.kind = "instances"
  state.domains.instance.count = parts.reduce((sum, part) => sum + part.domains.instance.count, 0)
  concatDomainAttributes(state, parts, ["instance"])
  const referenceIndex = state.domains.instance.attributes.reference_index
  let instanceOffset = 0
  for (const part of parts) {
    const base = state.references.length
    state.references.push(...part.references)
    if (referenceIndex) {
      for (let i = 0; i < part.domains.instance.count; i += 1) {
        referenceIndex.data[instanceOffset + i] += base
      }
    }
    instanceOffset += part.domains.instance.count
  }
  return state
}

/**
 * Blender's Join Geometry. Components of the same type are merged; when several
 * component types are present the result is a component shell: an instances
 * geometry whose identity-transformed references are the joined components.
 */
export function joinAny(label: string, states: GeoState[]): GeoState {
  const flat: GeoState[] = []
  for (const state of states) {
    if (state.metadata.componentShell) {
      flat.push(...state.references.map((reference) => reference.geometry))
    } else if (state.kind !== "empty") {
      flat.push(state)
    }
  }
  const byKind = {
    mesh: flat.filter((state) => state.kind === "mesh"),
    points: flat.filter((state) => state.kind === "points"),
    curve: flat.filter((state) => state.kind === "curve"),
    instances: flat.filter((state) => state.kind === "instances"),
    volume: flat.filter((state) => state.kind === "volume"),
  }
  const components: GeoState[] = []
  if (byKind.mesh.length) components.push(joinMeshes(label, byKind.mesh))
  if (byKind.points.length) components.push(joinPointClouds(label, byKind.points))
  if (byKind.curve.length) components.push(joinCurves(label, byKind.curve))
  if (byKind.instances.length) components.push(joinInstances(label, byKind.instances))
  if (byKind.volume.length) {
    // Blender's Join Geometry concatenates the grids of all volume components.
    const volume = createEmptyGeoState(label)
    volume.kind = "volume"
    volume.volume = byKind.volume.flatMap((state) => state.volume ?? [])
    components.push(volume)
  }
  if (components.length === 0) return createEmptyGeoState(label)
  if (components.length === 1) return components[0]
  return componentShell(label, components)
}

export function componentShell(label: string, components: GeoState[]): GeoState {
  const state = createEmptyGeoState(label)
  state.kind = "instances"
  state.metadata.componentShell = true
  state.references = components.map((geometry, index) => ({ key: `${label}:component${index}`, geometry }))
  state.domains.instance.count = components.length
  const transform = ensureAttribute(state, "instance", "transform", "mat4")
  const reference = ensureAttribute(state, "instance", "reference_index", "int")
  for (let i = 0; i < components.length; i += 1) {
    transform.data.set([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], i * 16)
    reference.data[i] = i
  }
  return state
}

/** Splits a geometry into its components (a shell yields its parts). */
export function geometryComponents(state: GeoState): GeoState[] {
  if (state.metadata.componentShell) {
    return state.references.map((reference) => reference.geometry)
  }
  return state.kind === "empty" ? [] : [state]
}

function deepCopy(state: GeoState): GeoState {
  // Structured copy of typed arrays and topology; references are shared (immutable).
  const copy: GeoState = {
    ...state,
    domains: Object.fromEntries(
      Object.entries(state.domains).map(([domain, store]) => [
        domain,
        {
          count: store.count,
          attributes: Object.fromEntries(
            Object.entries(store.attributes).map(([name, attribute]) => [
              name,
              { ...attribute, data: attribute.data.slice() },
            ]),
          ),
        },
      ]),
    ) as GeoState["domains"],
    topology: state.topology
      ? {
          indices: state.topology.indices,
          faceOffsets: state.topology.faceOffsets,
          cornerPointIndices: state.topology.cornerPointIndices,
          cornerEdgeIndices: state.topology.cornerEdgeIndices,
          edgePointIndices: state.topology.edgePointIndices,
        }
      : undefined,
    curves: state.curves?.map((spline) => ({ ...spline })),
    metadata: { ...state.metadata, captured: state.metadata.captured.slice(), sourceNodes: state.metadata.sourceNodes.slice() },
  }
  return copy
}

/** Blender's Realize Instances: bakes every instance (recursively) into real geometry. */
export function realizeAll(state: GeoState): GeoState {
  if (state.kind !== "instances") {
    return state
  }
  const transform = state.domains.instance.attributes.transform
  const referenceIndex = state.domains.instance.attributes.reference_index
  const parts: GeoState[] = []
  for (let i = 0; i < state.domains.instance.count; i += 1) {
    const reference = state.references[Number(referenceIndex?.data[i] ?? 0)]
    if (!reference) continue
    const realized = realizeAll(reference.geometry)
    for (const component of geometryComponents(realized)) {
      const copy = deepCopy(component)
      if (transform) {
        transformGeometryInPlace(copy, transform.data.subarray(i * 16, i * 16 + 16))
      }
      parts.push(copy)
    }
  }
  return joinAny(`${state.label} Realized`, parts)
}

// ---------------------------------------------------------------------------
// Rendering
// ---------------------------------------------------------------------------

/** Triangulates faces into corner-index triples, with the source face per triangle. */
export function cornerTriangles(state: GeoState) {
  const topology = state.topology
  const tris: number[] = []
  const triFaces: number[] = []
  if (!topology) return { tris: new Uint32Array(0), triFaces: new Uint32Array(0) }
  const positions = state.domains.point.attributes.position?.data ?? new Float32Array(0)
  const faceCount = topology.faceOffsets.length
  const cornerCount = topology.cornerPointIndices.length
  for (let face = 0; face < faceCount; face += 1) {
    const start = topology.faceOffsets[face]
    const end = face + 1 < faceCount ? topology.faceOffsets[face + 1] : cornerCount
    const size = end - start
    if (size < 3) continue
    if (size <= 4) {
      for (let k = 1; k < size - 1; k += 1) {
        tris.push(start, start + k, start + k + 1)
        triFaces.push(face)
      }
      continue
    }
    const verts: number[] = []
    for (let corner = start; corner < end; corner += 1) verts.push(corner)
    // Triangulate in corner space by mapping corners to their vertex positions.
    const cornerPositions = new Float32Array(size * 3)
    verts.forEach((corner, i) => {
      const vert = topology.cornerPointIndices[corner]
      cornerPositions[i * 3] = positions[vert * 3]
      cornerPositions[i * 3 + 1] = positions[vert * 3 + 1]
      cornerPositions[i * 3 + 2] = positions[vert * 3 + 2]
    })
    const local = triangulatePolygon(cornerPositions, verts.map((_, i) => i))
    for (let i = 0; i < local.length; i += 3) {
      tris.push(start + local[i], start + local[i + 1], start + local[i + 2])
      triFaces.push(face)
    }
  }
  return { tris: Uint32Array.from(tris), triFaces: Uint32Array.from(triFaces) }
}
