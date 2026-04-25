import tgpu, { d, std, type TgpuRoot } from 'typegpu'
import type { AttributeBuffer, AttributeKind, DomainName, GeoState, SelectionDebugInfo } from './types'

export interface GpuAttributeSnapshot {
  name: string
  kind: AttributeKind
  bytes: number
}

export interface GpuDomainSnapshot {
  domain: DomainName
  count: number
  attributes: GpuAttributeSnapshot[]
}

export interface GpuUploadSnapshot {
  totalBytes: number
  domains: GpuDomainSnapshot[]
  selectionBytes: number
  selectionBuffers: number
}

export const sceneUniformSchema = d.struct({
  activeCameraMatrix: d.mat4x4f,
  selfObjectMatrix: d.mat4x4f,
  mouseRayOrigin: d.vec4f,
  mouseRayDirection: d.vec4f,
  timeSeconds: d.f32,
  frame: d.f32,
  isViewport: d.u32,
  isOrthographic: d.u32,
})

/* eslint-disable @typescript-eslint/no-explicit-any */
export const rotateVectorGpuFn = tgpu.fn([d.vec3f, d.vec4f], d.vec3f)((vector, quaternion) => {
  const q = quaternion as any
  const quaternionVector = d.vec3f(q.x, q.y, q.z)
  const doubledCross = std.cross(quaternionVector, vector) as any
  return vector
    .add(doubledCross.mul(q.w))
    .add(std.cross(quaternionVector, doubledCross))
})

export const quaternionInverseGpuFn = tgpu.fn([d.vec4f], d.vec4f)((quaternion) => {
  const q = quaternion as any
  return (
  d.vec4f(
    q.x.mul(-1),
    q.y.mul(-1),
    q.z.mul(-1),
    q.w,
  )
  )
})

export const quaternionMultiplyGpuFn = tgpu.fn([d.vec4f, d.vec4f], d.vec4f)((a, b) => {
  const qa = a as any
  const qb = b as any
  return (
  d.vec4f(
    qa.w.mul(qb.x).add(qa.x.mul(qb.w)).add(qa.y.mul(qb.z)).sub(qa.z.mul(qb.y)),
    qa.w.mul(qb.y).sub(qa.x.mul(qb.z)).add(qa.y.mul(qb.w)).add(qa.z.mul(qb.x)),
    qa.w.mul(qb.z).add(qa.x.mul(qb.y)).sub(qa.y.mul(qb.x)).add(qa.z.mul(qb.w)),
    qa.w.mul(qb.w).sub(qa.x.mul(qb.x)).sub(qa.y.mul(qb.y)).sub(qa.z.mul(qb.z)),
  )
  )
})

export const smoothMinGpuFn = tgpu.fn([d.f32, d.f32, d.f32], d.f32)((a, b, k) => {
  const left = a as any
  const right = b as any
  const smoothing = k as any
  const softness = std.max(smoothing, d.f32(0.000001)) as any
  const half = d.f32(0.5) as any
  const zero = d.f32(0)
  const one = d.f32(1) as any
  const h = std.clamp(half.add(half.mul(right.sub(left)).div(softness)), zero, one) as any
  return std.mix(right, left, h).sub(softness.mul(h).mul(one.sub(h)))
})
/* eslint-enable @typescript-eslint/no-explicit-any */

export function buildSceneUniformSnapshot(options: {
  activeCameraMatrix?: number[]
  selfObjectMatrix?: number[]
  mouseRayOrigin?: [number, number, number]
  mouseRayDirection?: [number, number, number]
  timeSeconds?: number
  frame?: number
  isViewport?: boolean
  isOrthographic?: boolean
}) {
  return {
    activeCameraMatrix: Float32Array.from(options.activeCameraMatrix ?? new Array(16).fill(0)),
    selfObjectMatrix: Float32Array.from(options.selfObjectMatrix ?? new Array(16).fill(0)),
    mouseRayOrigin: Float32Array.from([...(options.mouseRayOrigin ?? [0, 0, 0]), 0]),
    mouseRayDirection: Float32Array.from([...(options.mouseRayDirection ?? [0, 0, -1]), 0]),
    timeSeconds: Number(options.timeSeconds ?? 0),
    frame: Number(options.frame ?? 0),
    isViewport: Number(Boolean(options.isViewport)),
    isOrthographic: Number(Boolean(options.isOrthographic)),
  }
}

function makeVec4Buffer(attribute: AttributeBuffer) {
  const count = attribute.data.length / attribute.itemSize
  const expanded = new Float32Array(count * 4)
  for (let index = 0; index < count; index += 1) {
    const readOffset = index * attribute.itemSize
    const writeOffset = index * 4
    expanded[writeOffset] = Number(attribute.data[readOffset] ?? 0)
    expanded[writeOffset + 1] = Number(attribute.data[readOffset + 1] ?? 0)
    expanded[writeOffset + 2] = Number(attribute.data[readOffset + 2] ?? 0)
    expanded[writeOffset + 3] = Number(attribute.data[readOffset + 3] ?? 0)
  }
  return expanded
}

function attributeSchema(attribute: AttributeBuffer) {
  const count = attribute.data.length / attribute.itemSize

  switch (attribute.kind) {
    case 'float':
      return {
        schema: d.arrayOf(d.f32, count),
        payload: attribute.data as Float32Array,
      }
    case 'int':
      return {
        schema: d.arrayOf(d.i32, count),
        payload: attribute.data as Int32Array,
      }
    case 'bool':
      return {
        schema: d.arrayOf(d.u32, count),
        payload: attribute.data as Uint32Array,
      }
    case 'vec2':
      return {
        schema: d.arrayOf(d.vec2f, count),
        payload: attribute.data as Float32Array,
      }
    case 'vec3':
    case 'vec4':
      return {
        schema: d.arrayOf(d.vec4f, count),
        payload: makeVec4Buffer(attribute),
      }
    case 'mat4':
      return {
        schema: d.arrayOf(d.mat4x4f, count),
        payload: attribute.data as Float32Array,
      }
  }
}

export async function initGpuRoot(preferredDevice?: GPUDevice) {
  if (typeof navigator === 'undefined' || !('gpu' in navigator)) {
    return null
  }

  try {
    if (preferredDevice) {
      return tgpu.initFromDevice({ device: preferredDevice })
    }
    return await tgpu.init()
  }
  catch {
    return null
  }
}

export function uploadGeoStateToGpu(
  root: TgpuRoot,
  geometry: GeoState,
  selections: SelectionDebugInfo[],
): GpuUploadSnapshot {
  let totalBytes = 0
  let selectionBytes = 0

  const domains = Object.entries(geometry.domains).map(([domain, store]) => {
    const attributes = Object.values(store.attributes).map((attribute) => {
      const { schema, payload } = attributeSchema(attribute)
      const gpuBuffer = root.createMutable(schema)
      gpuBuffer.write(payload)
      totalBytes += payload.byteLength

      return {
        name: attribute.name,
        kind: attribute.kind,
        bytes: payload.byteLength,
      }
    })

    return {
      domain: domain as DomainName,
      count: store.count,
      attributes,
    }
  })

  for (const selection of selections) {
    const schema = d.arrayOf(d.u32, selection.mask.length)
    const buffer = root.createMutable(schema)
    buffer.write(selection.mask)
    selectionBytes += selection.mask.byteLength
  }

  return {
    totalBytes,
    domains,
    selectionBytes,
    selectionBuffers: selections.length,
  }
}
