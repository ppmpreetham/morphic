import tgpu, { d, std, type TgpuRoot } from "typegpu"
import type { BlenderNode } from "../types"

/**
 * WebGPU compute kernels for hot geometry paths, built on TypeGPU.
 * Every entry point resolves to null when WebGPU is unavailable or fails,
 * so callers always keep a synchronous CPU fallback.
 */

const MatrixParams = d.struct({
  count: d.u32,
  matrix: d.mat4x4f,
})

const StencilParams = d.struct({
  count: d.u32,
  dimX: d.u32,
  dimY: d.u32,
  dimZ: d.u32,
  background: d.f32,
  operation: d.u32, // 0 = mean, 1 = laplacian, 2 = dilate(max), 3 = erode(min)
})

let cachedRoot: Promise<TgpuRoot | null> | null = null

function getRoot(): Promise<TgpuRoot | null> {
  cachedRoot ??= (async () => {
    try {
      if (typeof navigator === "undefined" || !("gpu" in navigator)) {
        return null
      }
      return await tgpu.init()
    } catch {
      return null
    }
  })()
  return cachedRoot
}

function columnMajorMatrix(elements: number[]) {
  // three.js and WGSL are both column-major: group every 4 floats into a column.
  return d.mat4x4f(
    d.vec4f(elements[0], elements[1], elements[2], elements[3]),
    d.vec4f(elements[4], elements[5], elements[6], elements[7]),
    d.vec4f(elements[8], elements[9], elements[10], elements[11]),
    d.vec4f(elements[12], elements[13], elements[14], elements[15]),
  )
}

/**
 * Applies a 4x4 affine transform to a flat xyz position buffer on the GPU.
 */
export async function transformPositionsOnGpu(
  positions: Float32Array,
  matrixElements: number[],
): Promise<Float32Array | null> {
  try {
    const root = await getRoot()
    if (!root) {
      return null
    }

    const count = Math.floor(positions.length / 3)
    if (count === 0) {
      return positions
    }

    const inputBuffer = root.createMutable(d.arrayOf(d.vec3f, count))
    const outputBuffer = root.createMutable(d.arrayOf(d.vec3f, count))
    inputBuffer.write(
      Array.from({ length: count }, (_, i) => [
        positions[i * 3] ?? 0,
        positions[i * 3 + 1] ?? 0,
        positions[i * 3 + 2] ?? 0,
      ]) as [number, number, number][],
    )

    const params = root.createUniform(MatrixParams, {
      count,
      matrix: columnMajorMatrix(matrixElements),
    })

    const kernel = tgpu.computeFn({
      workgroupSize: [64],
      in: { gid: d.builtin.globalInvocationId },
    })(({ gid }) => {
      'use gpu'
      const index = gid.x
      if (index >= params.$.count) {
        return
      }
      const p = inputBuffer.$[index]
      const m = params.$.matrix
      const x = m.columns[0][0] * p.x + m.columns[1][0] * p.y + m.columns[2][0] * p.z + m.columns[3][0]
      const y = m.columns[0][1] * p.x + m.columns[1][1] * p.y + m.columns[2][1] * p.z + m.columns[3][1]
      const z = m.columns[0][2] * p.x + m.columns[1][2] * p.y + m.columns[2][2] * p.z + m.columns[3][2]
      outputBuffer.$[index] = d.vec3f(x, y, z)
    })

    const pipeline = root.createComputePipeline({ compute: kernel })
    pipeline.dispatchWorkgroups(Math.ceil(count / 64))

    const vectors = await outputBuffer.read()
    const result = new Float32Array(count * 3)
    for (let index = 0; index < count; index += 1) {
      result[index * 3] = vectors[index]?.x ?? 0
      result[index * 3 + 1] = vectors[index]?.y ?? 0
      result[index * 3 + 2] = vectors[index]?.z ?? 0
    }
    return result
  } catch {
    return null
  }
}

/**
 * Grid stencil operations (mean/laplacian/dilate/erode) on dense scalar voxel data.
 */
export type StencilOperation = "mean" | "laplacian" | "dilate" | "erode"

const STENCIL_OP_IDS: Record<StencilOperation, number> = {
  mean: 0,
  laplacian: 1,
  dilate: 2,
  erode: 3,
}

export async function gridStencilOnGpu(
  data: Float32Array,
  dims: [number, number, number],
  background: number,
  operation: StencilOperation,
): Promise<Float32Array | null> {
  try {
    const root = await getRoot()
    if (!root) {
      return null
    }

    const total = dims[0] * dims[1] * dims[2]
    if (total === 0 || total > 8_000_000 || data.length !== total) {
      return null
    }

    const inputBuffer = root.createMutable(d.arrayOf(d.f32, total))
    const outputBuffer = root.createMutable(d.arrayOf(d.f32, total))
    inputBuffer.write(Array.from(data))

    const params = root.createUniform(StencilParams, {
      count: total,
      dimX: dims[0],
      dimY: dims[1],
      dimZ: dims[2],
      background,
      operation: STENCIL_OP_IDS[operation],
    })

    const kernel = tgpu.computeFn({
      workgroupSize: [64],
      in: { gid: d.builtin.globalInvocationId },
    })(({ gid }) => {
      'use gpu'
      const index = gid.x
      if (index >= params.$.count) {
        return
      }
      const dx = params.$.dimX
      const dy = params.$.dimY
      const dz = params.$.dimZ
      const bg = params.$.background

      // Neighbor fetch with manual bounds checks (TGSL disallows inner arrow functions).
      const x = index % dx
      const y = (index / dx) % dy
      const z = index / (dx * dy)

      const xp1Valid = x + 1 < dx
      const xm1Valid = x >= 1
      const yp1Valid = y + 1 < dy
      const ym1Valid = y >= 1
      const zp1Valid = z + 1 < dz
      const zm1Valid = z >= 1

      const n0 = std.select(bg, inputBuffer.$[index + 1], xp1Valid)
      const n1 = std.select(bg, inputBuffer.$[index - 1], xm1Valid)
      const n2 = std.select(bg, inputBuffer.$[(x) + (y + 1) * dx + z * dx * dy], yp1Valid)
      const n3 = std.select(bg, inputBuffer.$[(x) + (y - 1) * dx + z * dx * dy], ym1Valid)
      const n4 = std.select(bg, inputBuffer.$[(x) + (y) * dx + (z + 1) * dx * dy], zp1Valid)
      const n5 = std.select(bg, inputBuffer.$[(x) + (y) * dx + (z - 1) * dx * dy], zm1Valid)
      const c = inputBuffer.$[index]

      const sum6 = n0 + n1 + n2 + n3 + n4 + n5
      const mean = (c + sum6) * d.f32(1 / 7)
      const laplacian = mean - c
      const dilate = std.max(c, std.max(std.max(n0, n1), std.max(std.max(n2, n3), std.max(n4, n5))))
      const erode = std.min(c, std.min(std.min(n0, n1), std.min(std.min(n2, n3), std.min(n4, n5))))

      let value = mean
      const op = params.$.operation
      value = std.select(value, laplacian, op == d.u32(1))
      value = std.select(value, dilate, op == d.u32(2))
      value = std.select(value, erode, op == d.u32(3))
      outputBuffer.$[index] = value
    })

    const pipeline = root.createComputePipeline({ compute: kernel })
    pipeline.dispatchWorkgroups(Math.ceil(total / 64))

    return new Float32Array(await outputBuffer.read())
  } catch {
    return null
  }
}

/**
 * Prepare-phase store: heavy nodes stash GPU results before synchronous evaluation.
 */
interface PreparedPositions {
  signature: string
  positions: Float32Array
}

const preparedResults = new WeakMap<BlenderNode, PreparedPositions>()

export function storePreparedPositions(node: BlenderNode, signature: string, positions: Float32Array) {
  preparedResults.set(node, { signature, positions })
}

export function takePreparedPositions(node: BlenderNode, signature: string): Float32Array | null {
  const entry = preparedResults.get(node)
  return entry && entry.signature === signature ? entry.positions : null
}
