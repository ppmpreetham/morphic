import { BufferGeometry, Float32BufferAttribute, Matrix4 } from "three"
import { readAttributeValue, realizeInstances, toThreeGeometry } from "./geo"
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

export function buildPreviewPackets(state: GeoState): PreviewPacket[] {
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

      const geometry =
        reference.geometry.kind === "instances"
          ? toThreeGeometry(realizeInstances(reference.geometry))
          : toThreeGeometry(reference.geometry)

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

  const geometry = toThreeGeometry(state)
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
