import { BufferGeometry, Float32BufferAttribute, Matrix4 } from "three"
import { readAttributeValue, realizeInstances, toThreeGeometry } from "./geo"
import { cornerTriangles, geometryComponents } from "./mesh"
import type { GeoState, Vec3 } from "./types"

export interface PreviewPacket {
  key: string
  kind: "instancedMesh" | "mesh" | "points" | "line"
  geometry: BufferGeometry
  matrices?: Matrix4[]
}

function matrixArrayFromState(state: GeoState) {
  const transformAttribute = state.domains.instance.attributes.transform
  if (!transformAttribute) {
    return []
  }

  const matrices: Matrix4[] = []
  for (let index = 0; index < state.domains.instance.count; index += 1) {
    matrices.push(new Matrix4().fromArray(transformAttribute.data as Float32Array, index * 16))
  }
  return matrices
}

function edgePreviewGeometry(state: GeoState) {
  const positionAttribute = state.domains.point.attributes.position
  const edgePointIndices = state.topology?.edgePointIndices
  if (!positionAttribute || !edgePointIndices || edgePointIndices.length === 0) {
    return null
  }

  const geometry = new BufferGeometry()
  geometry.setAttribute(
    "position",
    new Float32BufferAttribute(positionAttribute.data as Float32Array, 3),
  )
  geometry.setIndex(Array.from(edgePointIndices))
  geometry.computeBoundingBox()
  geometry.computeBoundingSphere()
  return geometry
}

/**
 * Builds a render mesh with one vertex per face corner so flat (sharp) faces get
 * their face normal and smooth faces get angle-weighted vertex normals, matching
 * how Blender shades the evaluated mesh.
 */
export function meshRenderGeometry(state: GeoState): BufferGeometry {
  const geometry = new BufferGeometry()
  const topology = state.topology
  const pos = state.domains.point.attributes.position?.data
  if (!topology || !pos || state.domains.face.count === 0) {
    return geometry
  }
  const vertCount = state.domains.point.count
  const faceCount = topology.faceOffsets.length
  const cornerVerts = topology.cornerPointIndices
  const cornerCount = cornerVerts.length
  const faceEnd = (f: number) => (f + 1 < faceCount ? topology.faceOffsets[f + 1] : cornerCount)

  // Face normals (triangles: cross product, quads: diagonals, n-gons: Newell), flat arrays.
  const faceNormal = new Float32Array(faceCount * 3)
  for (let f = 0; f < faceCount; f += 1) {
    const start = topology.faceOffsets[f]
    const end = faceEnd(f)
    const size = end - start
    let nx = 0
    let ny = 0
    let nz = 0
    if (size === 3 || size === 4) {
      const a = cornerVerts[start] * 3
      const b = cornerVerts[start + 1] * 3
      const c = cornerVerts[start + 2] * 3
      // Triangle: (b - a) x (c - a). Quad: (c - a) x (d - b).
      const ux = size === 3 ? pos[b] - pos[a] : pos[c] - pos[a]
      const uy = size === 3 ? pos[b + 1] - pos[a + 1] : pos[c + 1] - pos[a + 1]
      const uz = size === 3 ? pos[b + 2] - pos[a + 2] : pos[c + 2] - pos[a + 2]
      const d = size === 4 ? cornerVerts[start + 3] * 3 : 0
      const vx = size === 3 ? pos[c] - pos[a] : pos[d] - pos[b]
      const vy = size === 3 ? pos[c + 1] - pos[a + 1] : pos[d + 1] - pos[b + 1]
      const vz = size === 3 ? pos[c + 2] - pos[a + 2] : pos[d + 2] - pos[b + 2]
      nx = uy * vz - uz * vy
      ny = uz * vx - ux * vz
      nz = ux * vy - uy * vx
    } else {
      let prev = cornerVerts[end - 1] * 3
      for (let corner = start; corner < end; corner += 1) {
        const cur = cornerVerts[corner] * 3
        nx += (pos[prev + 1] - pos[cur + 1]) * (pos[prev + 2] + pos[cur + 2])
        ny += (pos[prev + 2] - pos[cur + 2]) * (pos[prev] + pos[cur])
        nz += (pos[prev] - pos[cur]) * (pos[prev + 1] + pos[cur + 1])
        prev = cur
      }
    }
    const length = Math.hypot(nx, ny, nz) || 1
    faceNormal[f * 3] = nx / length
    faceNormal[f * 3 + 1] = ny / length
    faceNormal[f * 3 + 2] = nz / length
  }

  // Smooth faces use vertex normals weighted by corner angle (Blender's mesh_vert_normals).
  const sharp = state.domains.face.attributes.sharp_face
  let anySmooth = !sharp
  if (sharp) for (let f = 0; f < faceCount && !anySmooth; f += 1) anySmooth = !sharp.data[f]
  let vertNormal: Float32Array | null = null
  if (anySmooth) {
    vertNormal = new Float32Array(vertCount * 3)
    for (let f = 0; f < faceCount; f += 1) {
      const start = topology.faceOffsets[f]
      const end = faceEnd(f)
      for (let corner = start; corner < end; corner += 1) {
        const v = cornerVerts[corner] * 3
        const p = cornerVerts[corner === start ? end - 1 : corner - 1] * 3
        const n = cornerVerts[corner + 1 === end ? start : corner + 1] * 3
        let ax = pos[p] - pos[v]
        let ay = pos[p + 1] - pos[v + 1]
        let az = pos[p + 2] - pos[v + 2]
        let bx = pos[n] - pos[v]
        let by = pos[n + 1] - pos[v + 1]
        let bz = pos[n + 2] - pos[v + 2]
        const la = Math.hypot(ax, ay, az) || 1
        const lb = Math.hypot(bx, by, bz) || 1
        ax /= la
        ay /= la
        az /= la
        bx /= lb
        by /= lb
        bz /= lb
        const angle = Math.acos(Math.max(-1, Math.min(1, ax * bx + ay * by + az * bz)))
        vertNormal[v] += faceNormal[f * 3] * angle
        vertNormal[v + 1] += faceNormal[f * 3 + 1] * angle
        vertNormal[v + 2] += faceNormal[f * 3 + 2] * angle
      }
    }
    for (let v = 0; v < vertCount; v += 1) {
      const o = v * 3
      let length = Math.hypot(vertNormal[o], vertNormal[o + 1], vertNormal[o + 2])
      if (length === 0) {
        vertNormal[o] = pos[o]
        vertNormal[o + 1] = pos[o + 1]
        vertNormal[o + 2] = pos[o + 2]
        length = Math.hypot(pos[o], pos[o + 1], pos[o + 2]) || 1
      }
      vertNormal[o] /= length
      vertNormal[o + 1] /= length
      vertNormal[o + 2] /= length
    }
  }

  const { tris, triFaces } = cornerTriangles(state)
  const positionArray = new Float32Array(tris.length * 3)
  const normalArray = new Float32Array(tris.length * 3)
  for (let i = 0; i < tris.length; i += 1) {
    const vert = cornerVerts[tris[i]] * 3
    const face = triFaces[(i / 3) | 0]
    const o = i * 3
    positionArray[o] = pos[vert]
    positionArray[o + 1] = pos[vert + 1]
    positionArray[o + 2] = pos[vert + 2]
    const flat = !vertNormal || (sharp && sharp.data[face])
    const source = flat ? faceNormal : vertNormal!
    const s = flat ? face * 3 : vert
    normalArray[o] = source[s]
    normalArray[o + 1] = source[s + 1]
    normalArray[o + 2] = source[s + 2]
  }
  geometry.setAttribute("position", new Float32BufferAttribute(positionArray, 3))
  geometry.setAttribute("normal", new Float32BufferAttribute(normalArray, 3))
  geometry.computeBoundingBox()
  geometry.computeBoundingSphere()
  return geometry
}

export function buildPreviewPackets(state: GeoState): PreviewPacket[] {
  if (state.metadata.componentShell) {
    return geometryComponents(state).flatMap((component, index) =>
      buildPreviewPackets({ ...component, label: `${state.label}:${index}` }),
    )
  }
  if (state.kind === "instances" && state.references.some((reference) => reference.geometry.kind !== "mesh")) {
    return buildPreviewPackets(realizeInstances(state))
  }
  if (state.kind === "instances") {
    const referenceAttribute = state.domains.instance.attributes.reference_index
    const matrices = matrixArrayFromState(state)

    if (!referenceAttribute || state.references.length === 0) {
      return []
    }

    const grouped = new Map<number, Matrix4[]>()
    matrices.forEach((matrix, index) => {
      const referenceIndex = Number(referenceAttribute.data[index] ?? 0)
      const bucket = grouped.get(referenceIndex) ?? []
      bucket.push(matrix)
      grouped.set(referenceIndex, bucket)
    })

    return Array.from(grouped.entries()).flatMap(([referenceIndex, groupedMatrices]) => {
      const reference = state.references[referenceIndex]
      if (!reference) {
        return []
      }

      const geometry = meshRenderGeometry(reference.geometry)

      return [
        {
          key: `${state.label}:${reference.key}`,
          kind: "instancedMesh" as const,
          geometry,
          matrices: groupedMatrices,
        },
      ]
    })
  }

  if (
    state.kind === "mesh" &&
    state.topology?.indices.length === 0 &&
    state.topology.edgePointIndices.length > 0
  ) {
    const edgeGeometry = edgePreviewGeometry(state)
    if (edgeGeometry) {
      return [
        {
          key: `${state.label}:edges`,
          kind: "line",
          geometry: edgeGeometry,
        },
      ]
    }
  }

  const geometry = state.kind === "mesh" ? meshRenderGeometry(state) : toThreeGeometry(state)
  const positionAttribute = geometry.getAttribute("position")
  if (!positionAttribute) {
    return []
  }

  if (state.kind === "curve") {
    return [
      {
        key: `${state.label}:curve`,
        kind: "line",
        geometry,
      },
    ]
  }

  if (state.kind === "points" && !geometry.index) {
    return [
      {
        key: `${state.label}:points`,
        kind: "points",
        geometry,
      },
    ]
  }

  return [
    {
      key: `${state.label}:mesh`,
      kind: "mesh",
      geometry,
    },
  ]
}

export function getPointCentroid(state: GeoState): Vec3 {
  const positionAttribute = state.domains.point.attributes.position
  if (!positionAttribute || state.domains.point.count === 0) {
    return [0, 0, 0]
  }

  const centroid: Vec3 = [0, 0, 0]
  for (let index = 0; index < state.domains.point.count; index += 1) {
    const position = readAttributeValue(positionAttribute, index) as Vec3
    centroid[0] += position[0]
    centroid[1] += position[1]
    centroid[2] += position[2]
  }

  return [
    centroid[0] / state.domains.point.count,
    centroid[1] / state.domains.point.count,
    centroid[2] / state.domains.point.count,
  ]
}

/**
 * Streams per-frame updates into the previous frame's GPU buffers whenever the
 * topology is unchanged, avoiding BufferGeometry reallocation and full re-uploads
 * at animation rates. Falls back to freshly built packets on any topology change.
 */
export function reconcilePreviewPackets(
  previous: PreviewPacket[],
  state: GeoState,
): PreviewPacket[] {
  const fresh = buildPreviewPackets(state)
  const previousByKey = new Map(previous.map((packet) => [packet.key, packet]))

  return fresh.map((packet) => {
    const old = previousByKey.get(packet.key)
    if (!old || old.kind !== packet.kind) {
      return packet
    }
    if (!tryUpdateGeometryInPlace(old.geometry, packet.geometry)) {
      old.geometry.dispose()
      return packet
    }
    packet.geometry.dispose()
    return { ...packet, geometry: old.geometry }
  })

  function tryUpdateGeometryInPlace(target: BufferGeometry, source: BufferGeometry): boolean {
    const targetPosition = target.getAttribute("position")
    const sourcePosition = source.getAttribute("position")
    if (!targetPosition || !sourcePosition || targetPosition.count !== sourcePosition.count) {
      return false
    }

    const targetIndex = target.getIndex()
    const sourceIndex = source.getIndex()
    if (Boolean(targetIndex) !== Boolean(sourceIndex)) {
      return false
    }
    if (targetIndex && sourceIndex && targetIndex.count !== sourceIndex.count) {
      return false
    }

    ;(targetPosition.array as Float32Array).set(sourcePosition.array as Float32Array)
    targetPosition.needsUpdate = true

    if (targetIndex && sourceIndex) {
      ;(targetIndex.array as Float32Array).set(
        sourceIndex.array as unknown as Float32Array,
      )
      targetIndex.needsUpdate = true
    }

    const targetNormal = target.getAttribute("normal")
    const sourceNormal = source.getAttribute("normal")
    if (targetNormal && sourceNormal && targetNormal.count === sourceNormal.count) {
      ;(targetNormal.array as Float32Array).set(sourceNormal.array as Float32Array)
      targetNormal.needsUpdate = true
    } else {
      target.deleteAttribute("normal")
    }

    target.computeBoundingSphere()
    target.computeBoundingBox()
    return true
  }
}
