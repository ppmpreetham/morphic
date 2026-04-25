import { BufferGeometry, Matrix4 } from 'three'
import { readAttributeValue, realizeInstances, toThreeGeometry } from './geo'
import type { GeoState, Vec3 } from './types'

export interface PreviewPacket {
  key: string
  kind: 'instancedMesh' | 'mesh' | 'points' | 'line'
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

export function buildPreviewPackets(state: GeoState): PreviewPacket[] {
  if (state.kind === 'instances') {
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
        reference.geometry.kind === 'instances'
          ? toThreeGeometry(realizeInstances(reference.geometry))
          : toThreeGeometry(reference.geometry)

      return [
        {
          key: `${state.label}:${reference.key}`,
          kind: 'instancedMesh' as const,
          geometry,
          matrices: groupedMatrices,
        },
      ]
    })
  }

  const geometry = toThreeGeometry(state)
  const positionAttribute = geometry.getAttribute('position')
  if (!positionAttribute) {
    return []
  }

  if (state.kind === 'curve') {
    return [
      {
        key: `${state.label}:curve`,
        kind: 'line',
        geometry,
      },
    ]
  }

  if (state.kind === 'points' && !geometry.index) {
    return [
      {
        key: `${state.label}:points`,
        kind: 'points',
        geometry,
      },
    ]
  }

  return [
    {
      key: `${state.label}:mesh`,
      kind: 'mesh',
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
