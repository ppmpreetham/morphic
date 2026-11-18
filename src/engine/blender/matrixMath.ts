/**
 * 4x4 matrix helpers matching Blender's float4x4 (column-major, `elements[col * 4 + row]`, same
 * layout as three.js Matrix4.elements and MatrixValue.elements).
 */
import type { Vec3 } from "../types"
import { quatToMat3, type Mat3, type Quat } from "./rotationMath"

export type Mat4 = number[]

export function identity4(): Mat4 {
  return [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
}

export function mulMat4(a: Mat4, b: Mat4): Mat4 {
  const out = new Array<number>(16)
  for (let col = 0; col < 4; col += 1) {
    for (let row = 0; row < 4; row += 1) {
      let sum = 0
      for (let k = 0; k < 4; k += 1) sum += a[k * 4 + row] * b[col * 4 + k]
      out[col * 4 + row] = sum
    }
  }
  return out
}

export function transposeMat4(m: Mat4): Mat4 {
  const out = new Array<number>(16)
  for (let col = 0; col < 4; col += 1) {
    for (let row = 0; row < 4; row += 1) out[col * 4 + row] = m[row * 4 + col]
  }
  return out
}

export function determinantMat4(m: Mat4): number {
  const inv = cofactorInverse(m)
  return inv.det
}

function cofactorInverse(m: Mat4) {
  const inv = new Array<number>(16)
  inv[0] = m[5] * m[10] * m[15] - m[5] * m[11] * m[14] - m[9] * m[6] * m[15] + m[9] * m[7] * m[14] + m[13] * m[6] * m[11] - m[13] * m[7] * m[10]
  inv[4] = -m[4] * m[10] * m[15] + m[4] * m[11] * m[14] + m[8] * m[6] * m[15] - m[8] * m[7] * m[14] - m[12] * m[6] * m[11] + m[12] * m[7] * m[10]
  inv[8] = m[4] * m[9] * m[15] - m[4] * m[11] * m[13] - m[8] * m[5] * m[15] + m[8] * m[7] * m[13] + m[12] * m[5] * m[11] - m[12] * m[7] * m[9]
  inv[12] = -m[4] * m[9] * m[14] + m[4] * m[10] * m[13] + m[8] * m[5] * m[14] - m[8] * m[6] * m[13] - m[12] * m[5] * m[10] + m[12] * m[6] * m[9]
  inv[1] = -m[1] * m[10] * m[15] + m[1] * m[11] * m[14] + m[9] * m[2] * m[15] - m[9] * m[3] * m[14] - m[13] * m[2] * m[11] + m[13] * m[3] * m[10]
  inv[5] = m[0] * m[10] * m[15] - m[0] * m[11] * m[14] - m[8] * m[2] * m[15] + m[8] * m[3] * m[14] + m[12] * m[2] * m[11] - m[12] * m[3] * m[10]
  inv[9] = -m[0] * m[9] * m[15] + m[0] * m[11] * m[13] + m[8] * m[1] * m[15] - m[8] * m[3] * m[13] - m[12] * m[1] * m[11] + m[12] * m[3] * m[9]
  inv[13] = m[0] * m[9] * m[14] - m[0] * m[10] * m[13] - m[8] * m[1] * m[14] + m[8] * m[2] * m[13] + m[12] * m[1] * m[10] - m[12] * m[2] * m[9]
  inv[2] = m[1] * m[6] * m[15] - m[1] * m[7] * m[14] - m[5] * m[2] * m[15] + m[5] * m[3] * m[14] + m[13] * m[2] * m[7] - m[13] * m[3] * m[6]
  inv[6] = -m[0] * m[6] * m[15] + m[0] * m[7] * m[14] + m[4] * m[2] * m[15] - m[4] * m[3] * m[14] - m[12] * m[2] * m[7] + m[12] * m[3] * m[6]
  inv[10] = m[0] * m[5] * m[15] - m[0] * m[7] * m[13] - m[4] * m[1] * m[15] + m[4] * m[3] * m[13] + m[12] * m[1] * m[7] - m[12] * m[3] * m[5]
  inv[14] = -m[0] * m[5] * m[14] + m[0] * m[6] * m[13] + m[4] * m[1] * m[14] - m[4] * m[2] * m[13] - m[12] * m[1] * m[6] + m[12] * m[2] * m[5]
  inv[3] = -m[1] * m[6] * m[11] + m[1] * m[7] * m[10] + m[5] * m[2] * m[11] - m[5] * m[3] * m[10] - m[9] * m[2] * m[7] + m[9] * m[3] * m[6]
  inv[7] = m[0] * m[6] * m[11] - m[0] * m[7] * m[10] - m[4] * m[2] * m[11] + m[4] * m[3] * m[10] + m[8] * m[2] * m[7] - m[8] * m[3] * m[6]
  inv[11] = -m[0] * m[5] * m[11] + m[0] * m[7] * m[9] + m[4] * m[1] * m[11] - m[4] * m[3] * m[9] - m[8] * m[1] * m[7] + m[8] * m[3] * m[5]
  inv[15] = m[0] * m[5] * m[10] - m[0] * m[6] * m[9] - m[4] * m[1] * m[10] + m[4] * m[2] * m[9] + m[8] * m[1] * m[6] - m[8] * m[2] * m[5]
  const det = m[0] * inv[0] + m[1] * inv[4] + m[2] * inv[8] + m[3] * inv[12]
  return { inv, det }
}

/** math::invert(float4x4, success): Eigen's computeInverseWithCheck with a zero threshold. */
export function invertMat4(m: Mat4): { matrix: Mat4; invertible: boolean } {
  const { inv, det } = cofactorInverse(m)
  // Blender evaluates in float32: a determinant that underflows float32 counts as singular.
  if (!(Math.abs(Math.fround(det)) > 0) || !Number.isFinite(det)) {
    return { matrix: identity4(), invertible: false }
  }
  return { matrix: inv.map((v) => v / det), invertible: true }
}

export function mat4ToMat3(m: Mat4): Mat3 {
  return [
    [m[0], m[1], m[2]],
    [m[4], m[5], m[6]],
    [m[8], m[9], m[10]],
  ]
}

export function mat3ToMat4(m: Mat3): Mat4 {
  return [m[0][0], m[0][1], m[0][2], 0, m[1][0], m[1][1], m[1][2], 0, m[2][0], m[2][1], m[2][2], 0, 0, 0, 0, 1]
}

/** math::transform_point(float4x4, float3). */
export function transformPoint(m: Mat4, v: readonly number[]): Vec3 {
  return [
    m[0] * v[0] + m[4] * v[1] + m[8] * v[2] + m[12],
    m[1] * v[0] + m[5] * v[1] + m[9] * v[2] + m[13],
    m[2] * v[0] + m[6] * v[1] + m[10] * v[2] + m[14],
  ]
}

/** math::transform_direction(float4x4, float3). */
export function transformDirection(m: Mat4, v: readonly number[]): Vec3 {
  return [
    m[0] * v[0] + m[4] * v[1] + m[8] * v[2],
    m[1] * v[0] + m[5] * v[1] + m[9] * v[2],
    m[2] * v[0] + m[6] * v[1] + m[10] * v[2],
  ]
}

/** math::project_point(float4x4, float3). */
export function projectPoint(m: Mat4, v: readonly number[]): Vec3 {
  // Absolute value to not flip the frustum upside down behind the camera.
  const w = Math.abs(m[3] * v[0] + m[7] * v[1] + m[11] * v[2] + m[15])
  const p = transformPoint(m, v)
  return [p[0] / w, p[1] / w, p[2] / w]
}

/** math::from_loc_rot_scale<float4x4>(location, quaternion, scale). */
export function fromLocRotScale(location: readonly number[], rotation: Quat, scale: readonly number[]): Mat4 {
  const r = quatToMat3(rotation)
  return [
    r[0][0] * scale[0], r[0][1] * scale[0], r[0][2] * scale[0], 0,
    r[1][0] * scale[1], r[1][1] * scale[1], r[1][2] * scale[1], 0,
    r[2][0] * scale[2], r[2][1] * scale[2], r[2][2] * scale[2], 0,
    location[0], location[1], location[2], 1,
  ]
}

/* Eigen JacobiSVD<MatrixXf, NoQRPreconditioner> for 3x3 (used by BLI_svd_m3) ------------------- */

interface Rotation {
  c: number
  s: number
}

const FLT_MIN = 1.1754943508222875e-38
const FLT_EPSILON = 1.1920928955078125e-7

/** apply_rotation_in_the_plane(x, y, j). */
function rotatePlane(x: number[], y: number[], j: Rotation) {
  for (let i = 0; i < x.length; i += 1) {
    const xi = x[i]
    const yi = y[i]
    x[i] = j.c * xi + j.s * yi
    y[i] = -j.s * xi + j.c * yi
  }
}

/** JacobiRotation::makeJacobi(x, y, z). */
function makeJacobi(x: number, y: number, z: number): Rotation {
  const deno = 2 * Math.abs(y)
  if (deno < FLT_MIN) return { c: 1, s: 0 }
  const tau = (x - z) / deno
  const w = Math.sqrt(tau * tau + 1)
  const t = tau > 0 ? 1 / (tau + w) : 1 / (tau - w)
  const signT = t > 0 ? 1 : -1
  const n = 1 / Math.sqrt(t * t + 1)
  return { c: n, s: -signT * (y / Math.abs(y)) * Math.abs(t) * n }
}

/** Matrix stored row-major here: a[row][col]. */
type Rows = number[][]

function applyLeft(a: Rows, p: number, q: number, j: Rotation) {
  rotatePlane(a[p], a[q], j)
}

function applyRight(a: Rows, p: number, q: number, j: Rotation) {
  // Columns p, q with j.transpose().
  const x = a.map((row) => row[p])
  const y = a.map((row) => row[q])
  rotatePlane(x, y, { c: j.c, s: -j.s })
  a.forEach((row, i) => {
    row[p] = x[i]
    row[q] = y[i]
  })
}

function real2x2JacobiSvd(a: Rows, p: number, q: number) {
  const m: Rows = [
    [a[p][p], a[p][q]],
    [a[q][p], a[q][q]],
  ]
  const t = m[0][0] + m[1][1]
  const d = m[1][0] - m[0][1]
  let rot1: Rotation
  if (Math.abs(d) < FLT_MIN) {
    rot1 = { c: 1, s: 0 }
  } else {
    const u = t / d
    const tmp = Math.sqrt(1 + u * u)
    rot1 = { s: 1 / tmp, c: u / tmp }
  }
  applyLeft(m, 0, 1, rot1)
  const right = makeJacobi(m[0][0], m[0][1], m[1][1])
  // left = rot1 * right.transpose()
  const rt = { c: right.c, s: -right.s }
  const left = { c: rot1.c * rt.c - rot1.s * rt.s, s: rot1.c * rt.s + rot1.s * rt.c }
  return { left, right }
}

/** BLI_svd_m3 for a column-major 3x3 matrix. Returns U, S, V (U, V as column-major Mat3). */
export function svd3(input: Mat3): { u: Mat3; s: Vec3; v: Mat3 } {
  const size = 3
  let scale = 0
  for (const col of input) for (const value of col) scale = Math.max(scale, Math.abs(value))
  if (scale === 0 || !Number.isFinite(scale)) scale = 1
  const w: Rows = [0, 1, 2].map((row) => [0, 1, 2].map((col) => input[col][row] / scale))
  const u: Rows = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
  const v: Rows = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
  const precision = 2 * FLT_EPSILON
  let maxDiag = Math.max(Math.abs(w[0][0]), Math.abs(w[1][1]), Math.abs(w[2][2]))
  let finished = false
  let guard = 0
  while (!finished && guard < 100) {
    finished = true
    guard += 1
    for (let p = 1; p < size; p += 1) {
      for (let q = 0; q < p; q += 1) {
        const threshold = Math.max(FLT_MIN, precision * maxDiag)
        if (Math.abs(w[p][q]) > threshold || Math.abs(w[q][p]) > threshold) {
          finished = false
          const { left, right } = real2x2JacobiSvd(w, p, q)
          applyLeft(w, p, q, left)
          applyRight(u, p, q, { c: left.c, s: -left.s })
          applyRight(w, p, q, right)
          applyRight(v, p, q, right)
          maxDiag = Math.max(maxDiag, Math.abs(w[p][p]), Math.abs(w[q][q]))
        }
      }
    }
  }
  const s: number[] = [0, 1, 2].map((i) => {
    const a = w[i][i]
    if (a < 0) for (const row of u) row[i] = -row[i]
    return Math.abs(a) * scale
  })
  for (let i = 0; i < size; i += 1) {
    let pos = i
    for (let k = i + 1; k < size; k += 1) if (s[k] > s[pos]) pos = k
    if (s[pos] === 0) break
    if (pos !== i) {
      ;[s[i], s[pos]] = [s[pos], s[i]]
      for (const row of u) [row[i], row[pos]] = [row[pos], row[i]]
      for (const row of v) [row[i], row[pos]] = [row[pos], row[i]]
    }
  }
  const toMat3 = (rows: Rows): Mat3 => [0, 1, 2].map((col) => [rows[0][col], rows[1][col], rows[2][col]]) as Mat3
  return { u: toMat3(u), s: s as Vec3, v: toMat3(v) }
}
