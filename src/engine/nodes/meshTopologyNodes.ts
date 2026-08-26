import { Vector3 } from "three"
import { createField, floatField, type Field, type FieldContext } from "../fields"
import { evaluateFieldArray, readBoolField, readFloatField } from "../context"
import { getAdjacency, shortestEdgePaths, type MeshAdjacency } from "../topology"
import type { GeoState, NumericArray, Vec3 } from "../types"
import { registerNode } from "./registry"
import { cachedStateValue } from "./cached"

type AnyField = Field<boolean | number | Vec3>

function pointVec(
  positions: { data: NumericArray; itemSize: number } | undefined,
  index: number,
): Vec3 {
  if (!positions) {
    return [0, 0, 0]
  }
  const offset = index * positions.itemSize
  return [
    Number(positions.data[offset] ?? 0),
    Number(positions.data[offset + 1] ?? 0),
    Number(positions.data[offset + 2] ?? 0),
  ]
}

function topologyFloatField(
  label: string,
  key: string,
  compute: (state: GeoState, adjacency: MeshAdjacency) => ArrayLike<number>,
): AnyField {
  const cache = new WeakMap<GeoState, Map<string, ArrayLike<number>>>()
  return createField(label, "float", (index, context) => {
    const values = cachedStateValue(cache, context, key, (state) => compute(state, getAdjacency(state)))
    return Number(values?.[index] ?? 0)
  })
}

function faceNormal(
  adj: MeshAdjacency,
  positions: { data: NumericArray; itemSize: number } | undefined,
  faceIndex: number,
) {
  const corners = adj.cornersOfFace[faceIndex] ?? []
  if (corners.length < 3) {
    return new Vector3(0, 1, 0)
  }
  const p0 = new Vector3(...pointVec(positions, adj.cornerPoint[corners[0]] ?? 0))
  const p1 = new Vector3(...pointVec(positions, adj.cornerPoint[corners[1]] ?? 0))
  const p2 = new Vector3(...pointVec(positions, adj.cornerPoint[corners[2]] ?? 0))
  return p1.clone().sub(p0).cross(p2.clone().sub(p0)).normalize()
}

export function registerMeshTopologyNodes() {
  const register = registerNode

  register("INPUT_MESH_EDGE_ANGLE", () => {
    const unsignedCache = new WeakMap<GeoState, Map<string, Float64Array>>()
    const signCache = new WeakMap<GeoState, Map<string, Float64Array>>()

    return createField("Edge Angle", "float", (index, context): number => {
      const unsigned = cachedStateValue(unsignedCache, context, "edge_angle", (state) => {
        const positions = state.domains.point.attributes.position
        const adj = getAdjacency(state)
        const result = new Float64Array(adj.edgeCount)
        for (let edgeIndex = 0; edgeIndex < adj.edgeCount; edgeIndex += 1) {
          const faces = adj.facesOfEdge[edgeIndex] ?? []
          if (faces.length < 2) {
            continue
          }
          const n0 = faceNormal(adj, positions, faces[0] ?? 0)
          const n1 = faceNormal(adj, positions, faces[faces.length - 1] ?? 0)
          result[edgeIndex] = Math.acos(Math.min(1, Math.max(-1, -n0.dot(n1))))
        }
        return result
      })

      const sign = cachedStateValue(signCache, context, "edge_angle_sign", (state) => {
        const positions = state.domains.point.attributes.position
        const adj = getAdjacency(state)
        const signs = new Float64Array(adj.edgeCount).fill(-1)
        for (let edgeIndex = 0; edgeIndex < adj.edgeCount; edgeIndex += 1) {
          const faces = adj.facesOfEdge[edgeIndex] ?? []
          if (faces.length < 2) {
            continue
          }
          const sharedA = adj.edgePoints[edgeIndex * 2] ?? 0
          const sharedB = adj.edgePoints[edgeIndex * 2 + 1] ?? 0
          const opposite: Vec3[] = []
          for (const faceIndex of faces.slice(0, 2)) {
            const corners = adj.cornersOfFace[faceIndex] ?? []
            const others = corners
              .map((corner) => adj.cornerPoint[corner] ?? 0)
              .filter((point) => point !== sharedA && point !== sharedB)
            opposite.push(pointVec(positions, others[0] ?? 0))
          }
          if (opposite.length === 2) {
            const a = pointVec(positions, sharedA)
            const b = pointVec(positions, sharedB)
            const edgeDir = new Vector3(b[0] - a[0], b[1] - a[1], b[2] - a[2]).normalize()
            const side = (point: Vec3) =>
              edgeDir.dot(new Vector3(point[0] - a[0], point[1] - a[1], point[2] - a[2]))
            signs[edgeIndex] = side(opposite[0]) * side(opposite[1]) > 0 ? 1 : -1
          }
        }
        return signs
      })

      const angleValue = Number(unsigned?.[index] ?? 0)
      return (sign?.[index] ?? -1) === 1 ? -angleValue : angleValue
    })
  })

  register("INPUT_MESH_EDGE_VERTICES", (_ctx, _node, socketId) => {
    const slot: 0 | 1 = socketId === "Vertex Index 2" || socketId === "Position 2" ? 1 : 0
    if (socketId.startsWith("Position")) {
      const cache = new WeakMap<GeoState, Map<string, Float32Array>>()
      return createField(`Edge Position ${slot + 1}`, "vec3", (index, context) => {
        const flat =
          cachedStateValue(cache, context, `edge_position_${slot}`, (state) => {
            const positions = state.domains.point.attributes.position
            const adj = getAdjacency(state)
            const result = new Float32Array(adj.edgeCount * 3)
            for (let edgeIndex = 0; edgeIndex < adj.edgeCount; edgeIndex += 1) {
              const point = pointVec(positions, adj.edgePoints[edgeIndex * 2 + slot] ?? 0)
              result[edgeIndex * 3] = point[0]
              result[edgeIndex * 3 + 1] = point[1]
              result[edgeIndex * 3 + 2] = point[2]
            }
            return result
          }) ?? new Float32Array()
        return [flat[index * 3] ?? 0, flat[index * 3 + 1] ?? 0, flat[index * 3 + 2] ?? 0] as Vec3
      })
    }
    return topologyFloatField(`Edge Vertex ${slot + 1}`, `edge_vertex_${slot}`, (_state, adj) => {
      const result = new Int32Array(adj.edgeCount)
      for (let edgeIndex = 0; edgeIndex < adj.edgeCount; edgeIndex += 1) {
        result[edgeIndex] = adj.edgePoints[edgeIndex * 2 + slot] ?? 0
      }
      return result
    })
  })

  register("INPUT_MESH_EDGE_NEIGHBORS", () =>
    topologyFloatField("Edge Face Count", "edge_face_count", (_state, adj) =>
      adj.facesOfEdge.map((faces) => faces.length),
    ),
  )

  register("INPUT_MESH_FACE_AREA", () =>
    topologyFloatField("Face Area", "face_area", (state, adj) => {
      const positions = state.domains.point.attributes.position
      const result = new Float64Array(adj.faceCount)
      for (let faceIndex = 0; faceIndex < adj.faceCount; faceIndex += 1) {
        const corners = adj.cornersOfFace[faceIndex] ?? []
        let area = 0
        for (let offset = 1; offset < corners.length - 1; offset += 1) {
          const a = new Vector3(...pointVec(positions, adj.cornerPoint[corners[0]] ?? 0))
          const b = new Vector3(...pointVec(positions, adj.cornerPoint[corners[offset]] ?? 0))
          const c = new Vector3(...pointVec(positions, adj.cornerPoint[corners[offset + 1]] ?? 0))
          area += b.sub(a).cross(c.sub(a)).length() * 0.5
        }
        result[faceIndex] = area
      }
      return result
    }),
  )

  register("INPUT_MESH_FACE_NEIGHBORS", (_ctx, _node, socketId) =>
    socketId === "Vertex Count"
      ? topologyFloatField("Face Vertex Count", "face_vertex_count", (_state, adj) =>
          adj.cornersOfFace.map((corners) => corners.length),
        )
      : topologyFloatField("Face Neighbor Count", "face_neighbor_count", (_state, adj) => {
          const result = new Int32Array(adj.faceCount)
          for (let faceIndex = 0; faceIndex < adj.faceCount; faceIndex += 1) {
            const neighbors = new Set<number>()
            for (const edgeIndex of adj.edgesOfFace[faceIndex] ?? []) {
              for (const other of adj.facesOfEdge[edgeIndex] ?? []) {
                if (other !== faceIndex) {
                  neighbors.add(other)
                }
              }
            }
            result[faceIndex] = neighbors.size
          }
          return result
        }),
  )

  register("INPUT_MESH_VERTEX_NEIGHBORS", (_ctx, _node, socketId) =>
    socketId === "Face Count"
      ? topologyFloatField("Vertex Face Count", "vertex_face_count", (_state, adj) =>
          adj.facesOfPoint.map((faces) => faces.length),
        )
      : topologyFloatField("Vertex Edge Count", "vertex_edge_count", (_state, adj) =>
          adj.edgesOfPoint.map((edges) => edges.length),
        ),
  )

  register("INPUT_MESH_ISLAND", (_ctx, _node, socketId) => {
    if (socketId === "Island Count") {
      return floatField(1)
    }
    return topologyFloatField("Island Index", "island_index", (_state, adj) => adj.pointIsland)
  })

  register("MESH_TOPOLOGY_FACE_OF_CORNER", (_ctx, _node, socketId) => {
    if (socketId === "Index in Face") {
      return topologyFloatField("Corner Offset in Face", "corner_offset_in_face", (_state, adj) => {
        const result = new Int32Array(adj.cornerCount)
        for (let faceIndex = 0; faceIndex < adj.faceCount; faceIndex += 1) {
          ;(adj.cornersOfFace[faceIndex] ?? []).forEach((corner, offset) => {
            result[corner] = offset
          })
        }
        return result
      })
    }
    if (socketId === "Corner Index") {
      // Input echo: the node's Corner Index input is also an output alias in some exports.
      return floatField(0)
    }
    return topologyFloatField(
      "Corner Face Index",
      "corner_face_index_topo",
      (_state, adj) => adj.cornerFace,
    )
  })

  register("MESH_TOPOLOGY_VERTEX_OF_CORNER", () =>
    topologyFloatField("Corner Vertex Index", "corner_vertex_index_topo", (_state, adj) =>
      adj.cornerPoint,
    ),
  )

  register("MESH_TOPOLOGY_EDGES_OF_CORNER", (_ctx, _node, socketId) =>
    topologyFloatField(
      socketId === "Next Edge Index" ? "Next Edge of Corner" : "Previous Edge of Corner",
      `edges_of_corner_${socketId}`,
      (_state, adj) => {
        const result = new Int32Array(adj.cornerCount).fill(-1)
        for (let faceIndex = 0; faceIndex < adj.faceCount; faceIndex += 1) {
          const edges = adj.edgesOfFace[faceIndex] ?? []
          ;(adj.cornersOfFace[faceIndex] ?? []).forEach((corner, offset) => {
            if (edges.length === 0) {
              return
            }
            result[corner] =
              socketId === "Next Edge Index"
                ? edges[offset % edges.length] ?? -1
                : edges[(offset - 1 + edges.length) % edges.length] ?? -1
          })
        }
        return result
      },
    ),
  )

  const listOfField = (
    label: string,
    key: string,
    elementCount: (adj: MeshAdjacency) => number,
    extract: (adj: MeshAdjacency, elementIndex: number) => number[],
  ): AnyField => {
    const cache = new WeakMap<GeoState, Map<string, number[][]>>()
    return createField(label, "float", (index, context) => {
      const lists =
        cachedStateValue(
          cache,
          context,
          key,
          (state) => {
            const adj = getAdjacency(state)
            const count = elementCount(adj)
            const result: number[][] = []
            for (let elementIndex = 0; elementIndex < count; elementIndex += 1) {
              result.push(extract(adj, elementIndex))
            }
            return result
          },
        ) ?? []
      return Number(lists[index]?.[0] ?? 0)
    })
  }

  register("MESH_TOPOLOGY_CORNERS_OF_EDGE", () =>
    listOfField(
      "Corner of Edge",
      "corners_of_edge_list",
      (adj) => adj.edgeCount,
      (adj, edgeIndex) => {
        const a = adj.edgePoints[edgeIndex * 2] ?? 0
        const b = adj.edgePoints[edgeIndex * 2 + 1] ?? 0
        const result: number[] = []
        for (const faceIndex of adj.facesOfEdge[edgeIndex] ?? []) {
          const corners = adj.cornersOfFace[faceIndex] ?? []
          corners.forEach((corner, offset) => {
            const point = adj.cornerPoint[corner] ?? 0
            const nextPoint = adj.cornerPoint[corners[(offset + 1) % corners.length]] ?? 0
            if ((point === a && nextPoint === b) || (point === b && nextPoint === a)) {
              result.push(corner)
            }
          })
        }
        return result
      },
    ),
  )

  register("MESH_TOPOLOGY_CORNERS_OF_FACE", () =>
    listOfField(
      "Corner of Face",
      "corners_of_face_list",
      (adj) => adj.faceCount,
      (adj, faceIndex) => adj.cornersOfFace[faceIndex] ?? [],
    ),
  )

  register("MESH_TOPOLOGY_CORNERS_OF_VERTEX", () =>
    listOfField(
      "Corner of Vertex",
      "corners_of_vertex_list",
      (adj) => adj.pointCount,
      (adj, pointIndex) => adj.cornersOfPoint[pointIndex] ?? [],
    ),
  )

  register("MESH_TOPOLOGY_EDGES_OF_VERTEX", () =>
    listOfField(
      "Edge of Vertex",
      "edges_of_vertex_list",
      (adj) => adj.pointCount,
      (adj, pointIndex) => adj.edgesOfPoint[pointIndex] ?? [],
    ),
  )

  register("INPUT_SHORTEST_EDGE_PATHS", (ctx, node, socketId) => {
    const endVerticesField = readBoolField(ctx, node, "End Vertex")
    const costField = readFloatField(ctx, node, "Edge Cost")
    const pathCache = new WeakMap<
      GeoState,
      Map<string, ReturnType<typeof shortestEdgePaths>>
    >()

    const ensurePaths = (context: FieldContext) =>
      cachedStateValue(
        pathCache,
        context,
        "shortest_paths",
        (state) => {
          const adj = getAdjacency(state)
          const endVertices = evaluateFieldArray(endVerticesField, adj.pointCount, state, "point").map(
            Boolean,
          )
          const costs = evaluateFieldArray(costField, adj.edgeCount, state, "edge").map(Number)
          return shortestEdgePaths(adj, endVertices, costs)
        },
      )

    if (socketId === "Total Cost") {
      return createField("Total Cost", "float", (index, context) =>
        Number(ensurePaths(context)?.totalCost[index] ?? 0),
      )
    }
    return createField("Next Vertex Index", "float", (index, context) =>
      Number(ensurePaths(context)?.nextVertex[index] ?? -1),
    )
  })

  register("EDGES_TO_FACE_GROUPS", (ctx, node) => {
    const boundaryField = readBoolField(ctx, node, "Boundary Edges")
    const groupCache = new WeakMap<GeoState, Map<string, Int32Array>>()
    return createField("Face Group ID", "float", (index, context) => {
      const groups =
        cachedStateValue(groupCache, context, "face_groups", (state) => {
          const adj = getAdjacency(state)
          const boundaryEdges = evaluateFieldArray(boundaryField, adj.edgeCount, state, "edge").map(
            Boolean,
          )
          const faceGroup = new Int32Array(adj.faceCount)
          for (let faceIndex = 0; faceIndex < adj.faceCount; faceIndex += 1) {
            const firstPoint = adj.cornerPoint[(adj.cornersOfFace[faceIndex] ?? [])[0] ?? 0] ?? 0
            faceGroup[faceIndex] = firstPoint
          }

          const parent = new Map<number, number>()
          const find = (x: number): number => {
            const current = parent.get(x) ?? x
            if (current === x) {
              parent.set(x, x)
              return x
            }
            const root = find(current)
            parent.set(x, root)
            return root
          }

          for (let edgeIndex = 0; edgeIndex < adj.edgeCount; edgeIndex += 1) {
            if (boundaryEdges[edgeIndex]) {
              continue
            }
            const faces = adj.facesOfEdge[edgeIndex] ?? []
            for (let offset = 1; offset < faces.length; offset += 1) {
              const ra = find(faceGroup[faces[0] ?? 0])
              const rb = find(faceGroup[faces[offset] ?? 0])
              if (ra !== rb) {
                parent.set(ra, rb)
              }
            }
          }

          const normalized = new Int32Array(adj.faceCount)
          const remap = new Map<number, number>()
          for (let faceIndex = 0; faceIndex < adj.faceCount; faceIndex += 1) {
            const root = find(faceGroup[faceIndex])
            if (!remap.has(root)) {
              remap.set(root, remap.size)
            }
            normalized[faceIndex] = remap.get(root) ?? 0
          }
          return normalized
        }) ?? new Int32Array()
      return Number(groups[index] ?? 0)
    })
  })
}
