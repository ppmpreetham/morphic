import type { GeoState } from "./types"

export interface MeshAdjacency {
  pointCount: number
  edgeCount: number
  faceCount: number
  cornerCount: number
  cornerPoint: Uint32Array
  cornerFace: Uint32Array
  faceOffsets: Uint32Array
  edgePoints: Uint32Array
  edgesOfPoint: number[][]
  facesOfPoint: number[][]
  cornersOfPoint: number[][]
  facesOfEdge: number[][]
  edgesOfFace: number[][]
  cornersOfFace: number[][]
  pointIsland: Int32Array
  islandCount: number
}

export function faceCornerRange(adj: MeshAdjacency, faceIndex: number) {
  const start = adj.faceOffsets[faceIndex] ?? 0
  const end =
    faceIndex + 1 < adj.faceCount ? (adj.faceOffsets[faceIndex + 1] ?? adj.cornerCount) : adj.cornerCount
  return { start, end }
}

function emptyAdjacency(): MeshAdjacency {
  return {
    pointCount: 0,
    edgeCount: 0,
    faceCount: 0,
    cornerCount: 0,
    cornerPoint: new Uint32Array(0),
    cornerFace: new Uint32Array(0),
    faceOffsets: new Uint32Array(0),
    edgePoints: new Uint32Array(0),
    edgesOfPoint: [],
    facesOfPoint: [],
    cornersOfPoint: [],
    facesOfEdge: [],
    edgesOfFace: [],
    cornersOfFace: [],
    pointIsland: new Int32Array(0),
    islandCount: 0,
  }
}

const adjacencyCache = new WeakMap<GeoState, MeshAdjacency>()

export function getAdjacency(state: GeoState): MeshAdjacency {
  const cached = adjacencyCache.get(state)
  if (cached) {
    return cached
  }

  const adjacency = buildAdjacency(state)
  adjacencyCache.set(state, adjacency)
  return adjacency
}

function buildAdjacency(state: GeoState): MeshAdjacency {
  const topology = state.topology
  if (!topology || state.kind !== "mesh") {
    return emptyAdjacency()
  }

  const adj = emptyAdjacency()
  adj.pointCount = state.domains.point.count
  adj.faceCount = Math.max(state.domains.face.count, topology.faceOffsets.length)
  adj.cornerPoint = topology.cornerPointIndices
  adj.cornerCount = adj.cornerPoint.length
  adj.edgePoints = topology.edgePointIndices
  adj.edgeCount = Math.floor(adj.edgePoints.length / 2)

  adj.cornerFace = new Uint32Array(adj.cornerCount)
  adj.faceOffsets = topology.faceOffsets.length === adj.faceCount
    ? topology.faceOffsets
    : rebuildFaceOffsets(adj)

  for (let faceIndex = 0; faceIndex < adj.faceCount; faceIndex += 1) {
    const { start, end } = faceCornerRange(adj, faceIndex)
    for (let corner = start; corner < end; corner += 1) {
      if (corner < adj.cornerCount) {
        adj.cornerFace[corner] = faceIndex
      }
    }
  }

  const push = (map: number[][], key: number, value: number) => {
    ;(map[key] ??= []).push(value)
  }

  adj.edgesOfPoint = Array.from({ length: adj.pointCount }, () => [])
  adj.facesOfPoint = Array.from({ length: adj.pointCount }, () => [])
  adj.cornersOfPoint = Array.from({ length: adj.pointCount }, () => [])
  adj.facesOfEdge = Array.from({ length: adj.edgeCount }, () => [])
  adj.edgesOfFace = Array.from({ length: adj.faceCount }, () => [])
  adj.cornersOfFace = Array.from({ length: adj.faceCount }, () => [])

  const edgeLookup = new Map<string, number>()
  const edgeKey = (a: number, b: number) => (a < b ? `${a}:${b}` : `${b}:${a}`)

  // Existing edges must be found when walking face loops, otherwise faces would
  // reference phantom edges.
  const existingEdges = new Map<string, number>()
  for (let edgeIndex = 0; edgeIndex < adj.edgeCount; edgeIndex += 1) {
    const a = adj.edgePoints[edgeIndex * 2] ?? 0
    const b = adj.edgePoints[edgeIndex * 2 + 1] ?? 0
    if (!existingEdges.has(edgeKey(a, b))) existingEdges.set(edgeKey(a, b), edgeIndex)
    if (a < adj.pointCount && b < adj.pointCount) {
      push(adj.edgesOfPoint, a, edgeIndex)
      if (a !== b) {
        push(adj.edgesOfPoint, b, edgeIndex)
      }
    }
  }

  for (let faceIndex = 0; faceIndex < adj.faceCount; faceIndex += 1) {
    const { start, end } = faceCornerRange(adj, faceIndex)
    const faceEdges: number[] = []
    const facePoints: number[] = []

    for (let corner = start; corner < end; corner += 1) {
      const point = adj.cornerPoint[corner] ?? 0
      facePoints.push(point)
      adj.cornersOfFace[faceIndex].push(corner)
      push(adj.facesOfPoint, point, faceIndex)
      push(adj.cornersOfPoint, point, corner)
      if (point < adj.pointCount) {
        adj.cornerFace[corner] = faceIndex
      }
    }

    for (let offset = 0; offset < facePoints.length; offset += 1) {
      const a = facePoints[offset]
      const b = facePoints[(offset + 1) % facePoints.length]
      if (a === b) {
        continue
      }
      const key = edgeKey(a, b)
      let edgeIndex = existingEdges.get(key) ?? edgeLookup.get(key)
      if (edgeIndex === undefined) {
        edgeIndex = adj.edgeCount + edgeLookup.size
        edgeLookup.set(key, edgeIndex)
      }
      faceEdges.push(edgeIndex)
      push(adj.facesOfEdge, edgeIndex, faceIndex)
    }

    adj.edgesOfFace[faceIndex] = faceEdges
  }

  // Merge implicitly-discovered boundary edges (from face loops) into the edge array.
  if (edgeLookup.size > 0) {
    const known = new Set<string>()
    for (let edgeIndex = 0; edgeIndex < adj.edgeCount; edgeIndex += 1) {
      const a = adj.edgePoints[edgeIndex * 2] ?? 0
      const b = adj.edgePoints[edgeIndex * 2 + 1] ?? 0
      known.add(`${a}:${b}`)
    }
    const additions: Array<[number, number]> = []
    for (const key of edgeLookup.keys()) {
      const [a, b] = key.split(":").map(Number)
      if (!known.has(`${a}:${b}`) && !known.has(`${b}:${a}`)) {
        additions.push([a, b])
      }
    }

    if (additions.length > 0) {
      const merged = new Uint32Array((adj.edgeCount + additions.length) * 2)
      merged.set(adj.edgePoints)
      additions.forEach(([a, b], offset) => {
        merged[(adj.edgeCount + offset) * 2] = a
        merged[(adj.edgeCount + offset) * 2 + 1] = b
        adj.edgesOfPoint[a]?.push(adj.edgeCount + offset)
        if (b !== a && adj.edgesOfPoint[b]) {
          adj.edgesOfPoint[b].push(adj.edgeCount + offset)
        }
      })
      adj.edgePoints = merged
      adj.edgeCount += additions.length
    }
  }

  computeIslands(adj)
  return adj
}

function rebuildFaceOffsets(adj: MeshAdjacency): Uint32Array {
  // Faces are triangles in this runtime unless offsets were supplied.
  const offsets = new Uint32Array(adj.faceCount)
  for (let index = 0; index < adj.faceCount; index += 1) {
    offsets[index] = index * 3
  }
  return offsets
}

function computeIslands(adj: MeshAdjacency) {
  adj.pointIsland = new Int32Array(adj.pointCount).fill(-1)
  let islandCount = 0

  const stack: number[] = []
  for (let seed = 0; seed < adj.pointCount; seed += 1) {
    if (adj.pointIsland[seed] !== -1) {
      continue
    }
    const islandId = islandCount
    islandCount += 1
    adj.pointIsland[seed] = islandId
    stack.push(seed)

    while (stack.length > 0) {
      const point = stack.pop() ?? 0
      for (const edgeIndex of adj.edgesOfPoint[point] ?? []) {
        const a = adj.edgePoints[edgeIndex * 2] ?? 0
        const b = adj.edgePoints[edgeIndex * 2 + 1] ?? 0
        const other = a === point ? b : a
        if ((adj.pointIsland[other] ?? -1) === -1) {
          adj.pointIsland[other] = islandId
          stack.push(other)
        }
      }
    }
  }

  adj.islandCount = islandCount
}

export function shortestEdgePaths(
  adj: MeshAdjacency,
  endVertices: boolean[],
  edgeCost: number[],
) {
  const totalCost = new Float64Array(adj.pointCount).fill(Infinity)
  const nextVertex = new Int32Array(adj.pointCount).fill(-1)
  const visited = new Uint8Array(adj.pointCount)
  type Entry = { cost: number; point: number }
  const queue: Entry[] = []

  for (let point = 0; point < adj.pointCount; point += 1) {
    if (endVertices[point]) {
      totalCost[point] = 0
      queue.push({ cost: 0, point })
    }
  }

  const popMin = () => {
    let best = 0
    for (let index = 1; index < queue.length; index += 1) {
      if ((queue[index]?.cost ?? Infinity) < (queue[best]?.cost ?? Infinity)) {
        best = index
      }
    }
    return queue.splice(best, 1)[0]
  }

  while (queue.length > 0) {
    const entry = popMin()
    if (visited[entry.point]) {
      continue
    }
    visited[entry.point] = 1

    for (const edgeIndex of adj.edgesOfPoint[entry.point] ?? []) {
      const a = adj.edgePoints[edgeIndex * 2] ?? 0
      const b = adj.edgePoints[edgeIndex * 2 + 1] ?? 0
      const other = a === entry.point ? b : a
      const stepCost = Math.max(0, edgeCost[edgeIndex] ?? 0)
      const candidate = entry.cost + stepCost
      if (candidate < totalCost[other]) {
        totalCost[other] = candidate
        nextVertex[other] = entry.point
        queue.push({ cost: candidate, point: other })
      }
    }
  }

  return { totalCost, nextVertex }
}
