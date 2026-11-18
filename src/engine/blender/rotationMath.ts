/**
 * Ports of Blender's rotation math (BLI_math_quaternion.hh, BLI_math_euler.hh,
 * BLI_math_matrix.hh, math_rotation_c.cc). Quaternions are [w, x, y, z]; 3x3 matrices are
 * column-major like Blender (`m[col][row]`).
 */
import type { Vec3 } from "../types"

export type Quat = [number, number, number, number]
export type Mat3 = [Vec3, Vec3, Vec3]

export const IDENTITY_QUAT: Quat = [1, 0, 0, 0]

/** math::to_quaternion(EulerXYZ). */
export function eulerToQuat(euler: readonly number[]): Quat {
  const hi = euler[0] / 2
  const hj = euler[1] / 2
  const hk = euler[2] / 2
  const ci = Math.cos(hi)
  const cj = Math.cos(hj)
  const ck = Math.cos(hk)
  const si = Math.sin(hi)
  const sj = Math.sin(hj)
  const sk = Math.sin(hk)
  const cc = ci * ck
  const cs = ci * sk
  const sc = si * ck
  const ss = si * sk
  return [cj * cc + sj * ss, cj * sc - sj * cs, cj * ss + sj * cc, cj * cs - sj * sc]
}

/** math::from_rotation<float3x3>(Quaternion). */
export function quatToMat3(q: Quat): Mat3 {
  const q0 = Math.SQRT2 * q[0]
  const q1 = Math.SQRT2 * q[1]
  const q2 = Math.SQRT2 * q[2]
  const q3 = Math.SQRT2 * q[3]
  const qda = q0 * q1
  const qdb = q0 * q2
  const qdc = q0 * q3
  const qaa = q1 * q1
  const qab = q1 * q2
  const qac = q1 * q3
  const qbb = q2 * q2
  const qbc = q2 * q3
  const qcc = q3 * q3
  return [
    [1 - qbb - qcc, qdc + qab, -qdb + qac],
    [-qdc + qab, 1 - qaa - qcc, qda + qbc],
    [qdb + qac, -qda + qbc, 1 - qaa - qbb],
  ]
}

/** eul_to_mat3 (math_rotation_c.cc). */
export function eulerToMat3(euler: readonly number[]): Mat3 {
  const ci = Math.cos(euler[0])
  const cj = Math.cos(euler[1])
  const ch = Math.cos(euler[2])
  const si = Math.sin(euler[0])
  const sj = Math.sin(euler[1])
  const sh = Math.sin(euler[2])
  const cc = ci * ch
  const cs = ci * sh
  const sc = si * ch
  const ss = si * sh
  return [
    [cj * ch, cj * sh, -sj],
    [sj * sc - cs, sj * ss + cc, cj * si],
    [sj * cc + ss, sj * cs - sc, cj * ci],
  ]
}

/** math::to_euler(float3x3) for a normalized matrix: picks the solution with the smallest
 * Manhattan length of the two candidates (normalized_to_eul2). */
export function mat3ToEuler(m: Mat3): Vec3 {
  const cy = Math.hypot(m[0][0], m[0][1])
  if (cy > 16 * 1.1920929e-7) {
    const e1: Vec3 = [Math.atan2(m[1][2], m[2][2]), Math.atan2(-m[0][2], cy), Math.atan2(m[0][1], m[0][0])]
    const e2: Vec3 = [Math.atan2(-m[1][2], -m[2][2]), Math.atan2(-m[0][2], -cy), Math.atan2(-m[0][1], -m[0][0])]
    const l1 = Math.abs(e1[0]) + Math.abs(e1[1]) + Math.abs(e1[2])
    const l2 = Math.abs(e2[0]) + Math.abs(e2[1]) + Math.abs(e2[2])
    return l1 > l2 ? e2 : e1
  }
  return [Math.atan2(-m[2][1], m[1][1]), Math.atan2(-m[0][2], cy), 0]
}

/** mat3_to_eul: normalizes the columns first. */
export function anyMat3ToEuler(m: Mat3): Vec3 {
  return mat3ToEuler(normalizeMat3(m).matrix)
}

export function quatToEuler(q: Quat): Vec3 {
  return mat3ToEuler(quatToMat3(q))
}

export function normalizeMat3(m: Mat3): { matrix: Mat3; size: Vec3 } {
  const size: Vec3 = [0, 0, 0]
  const matrix = m.map((col, i) => {
    const len = Math.hypot(col[0], col[1], col[2])
    size[i] = len
    return (len !== 0 ? [col[0] / len, col[1] / len, col[2] / len] : [0, 0, 0]) as Vec3
  }) as Mat3
  return { matrix, size }
}

export function determinantMat3(m: Mat3): number {
  return (
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) -
    m[1][0] * (m[0][1] * m[2][2] - m[0][2] * m[2][1]) +
    m[2][0] * (m[0][1] * m[1][2] - m[0][2] * m[1][1])
  )
}

function quatFromNormalizedMat3Fast(mat: Mat3): Quat {
  let w: number
  let x: number
  let y: number
  let z: number
  if (mat[2][2] < 0) {
    if (mat[0][0] > mat[1][1]) {
      const trace = 1 + mat[0][0] - mat[1][1] - mat[2][2]
      let s = 2 * Math.sqrt(trace)
      if (mat[1][2] < mat[2][1]) s = -s
      x = 0.25 * s
      s = 1 / s
      w = (mat[1][2] - mat[2][1]) * s
      y = (mat[0][1] + mat[1][0]) * s
      z = (mat[2][0] + mat[0][2]) * s
      if (trace === 1 && w === 0 && y === 0 && z === 0) x = 1
    } else {
      const trace = 1 - mat[0][0] + mat[1][1] - mat[2][2]
      let s = 2 * Math.sqrt(trace)
      if (mat[2][0] < mat[0][2]) s = -s
      y = 0.25 * s
      s = 1 / s
      w = (mat[2][0] - mat[0][2]) * s
      x = (mat[0][1] + mat[1][0]) * s
      z = (mat[1][2] + mat[2][1]) * s
      if (trace === 1 && w === 0 && x === 0 && z === 0) y = 1
    }
  } else if (mat[0][0] < -mat[1][1]) {
    const trace = 1 - mat[0][0] - mat[1][1] + mat[2][2]
    let s = 2 * Math.sqrt(trace)
    if (mat[0][1] < mat[1][0]) s = -s
    z = 0.25 * s
    s = 1 / s
    w = (mat[0][1] - mat[1][0]) * s
    x = (mat[2][0] + mat[0][2]) * s
    y = (mat[1][2] + mat[2][1]) * s
    if (trace === 1 && w === 0 && x === 0 && y === 0) z = 1
  } else {
    const trace = 1 + mat[0][0] + mat[1][1] + mat[2][2]
    let s = 2 * Math.sqrt(trace)
    w = 0.25 * s
    s = 1 / s
    x = (mat[1][2] - mat[2][1]) * s
    y = (mat[2][0] - mat[0][2]) * s
    z = (mat[0][1] - mat[1][0]) * s
    if (trace === 1 && x === 0 && y === 0 && z === 0) w = 1
  }
  const lenSq = x * x + y * y + z * z + w * w
  if (Math.abs(lenSq - 1) >= 0.0002) {
    const inv = 1 / Math.sqrt(lenSq)
    return [w * inv, x * inv, y * inv, z * inv]
  }
  return [w, x, y, z]
}

/** math::to_quaternion(float3x3) (normalized_to_quat_with_checks). */
export function mat3ToQuat(mat: Mat3): Quat {
  const det = determinantMat3(mat)
  if (!Number.isFinite(det)) return [...IDENTITY_QUAT]
  if (det < 0) return quatFromNormalizedMat3Fast(mat.map((c) => c.map((v) => -v)) as Mat3)
  return quatFromNormalizedMat3Fast(mat)
}

/** math::normalized_to_quaternion_safe: goes through Euler so sheared input is tolerated. */
export function mat3ToQuatSafe(mat: Mat3): Quat {
  return eulerToQuat(mat3ToEuler(mat))
}

export function mulQuat(a: Quat, b: Quat): Quat {
  return [
    a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
    a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
    a[0] * b[2] + a[2] * b[0] + a[3] * b[1] - a[1] * b[3],
    a[0] * b[3] + a[3] * b[0] + a[1] * b[2] - a[2] * b[1],
  ]
}

/** math::invert(Quaternion). */
export function invertQuat(q: Quat): Quat {
  const lenSq = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]
  if (lenSq === 0) return [...IDENTITY_QUAT]
  const f = 1 / lenSq
  return [q[0] * f, -q[1] * f, -q[2] * f, -q[3] * f]
}

/** math::normalize(Quaternion): identity for a zero quaternion. */
export function normalizeQuat(q: Quat): Quat {
  const len = Math.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
  if (len === 0) return [...IDENTITY_QUAT]
  return [q[0] / len, q[1] / len, q[2] / len, q[3] / len]
}

/** math::transform_point(Quaternion, float3). */
export function rotateByQuat(q: Quat, v: readonly number[]): Vec3 {
  const sw = -q[1] * v[0] - q[2] * v[1] - q[3] * v[2]
  const sx = q[0] * v[0] + q[2] * v[2] - q[3] * v[1]
  const sy = q[0] * v[1] + q[3] * v[0] - q[1] * v[2]
  const sz = q[0] * v[2] + q[1] * v[1] - q[2] * v[0]
  return [
    sw * -q[1] + sx * q[0] - sy * q[3] + sz * q[2],
    sw * -q[2] + sy * q[0] - sz * q[1] + sx * q[3],
    sw * -q[3] + sz * q[0] - sx * q[2] + sy * q[1],
  ]
}

/** math::to_quaternion(AxisAngle) with an already normalized axis. */
export function axisAngleToQuat(axis: readonly number[], angle: number): Quat {
  const hs = Math.sin(angle / 2)
  const hc = Math.cos(angle / 2)
  return [hc, axis[0] * hs, axis[1] * hs, axis[2] * hs]
}

/** math::to_axis_angle(Quaternion). */
export function quatToAxisAngle(q: Quat): { axis: Vec3; angle: number } {
  const sinHalf = Math.hypot(q[1], q[2], q[3])
  if (sinHalf < 0.0005) {
    const sign = q[0] > 0 ? 1 : q[0] < 0 ? -1 : 0
    return { axis: [0, sign, 0], angle: 0 }
  }
  return {
    axis: [q[1] / sinHalf, q[2] / sinHalf, q[3] / sinHalf],
    angle: 2 * Math.atan2(sinHalf, q[0]),
  }
}

/** Angle of a quaternion rotation (math::angle_of). */
export function quatAngle(q: Quat): number {
  return 2 * Math.acos(Math.min(1, Math.max(-1, Math.abs(q[0]))))
}

/** axis_angle_to_mat3: identity for a zero axis. */
export function axisAngleToMat3(axis: readonly number[], angle: number): Mat3 {
  const len = Math.hypot(axis[0], axis[1], axis[2])
  if (len === 0) return [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
  const n = [axis[0] / len, axis[1] / len, axis[2] / len]
  const s = Math.sin(angle)
  const c = Math.cos(angle)
  const ico = 1 - c
  const nsi = [n[0] * s, n[1] * s, n[2] * s]
  const n00 = n[0] * n[0] * ico
  const n01 = n[0] * n[1] * ico
  const n11 = n[1] * n[1] * ico
  const n02 = n[0] * n[2] * ico
  const n12 = n[1] * n[2] * ico
  const n22 = n[2] * n[2] * ico
  return [
    [n00 + c, n01 + nsi[2], n02 - nsi[1]],
    [n01 - nsi[2], n11 + c, n12 + nsi[0]],
    [n02 + nsi[1], n12 - nsi[0], n22 + c],
  ]
}

/** a * b for column-major 3x3 matrices (mul_m3_m3m3(R, a, b)). */
export function mulMat3(a: Mat3, b: Mat3): Mat3 {
  return b.map((col) => mulMat3Vec(a, col)) as Mat3
}

export function mulMat3Vec(m: Mat3, v: readonly number[]): Vec3 {
  return [
    m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2],
    m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2],
    m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2],
  ]
}

/* Vector helpers ------------------------------------------------------------------------------ */

export function cross(a: readonly number[], b: readonly number[]): Vec3 {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

export function dot(a: readonly number[], b: readonly number[]) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

export function normalize(v: readonly number[]): Vec3 {
  const len = Math.hypot(v[0], v[1], v[2])
  return len === 0 ? [0, 0, 0] : [v[0] / len, v[1] / len, v[2] / len]
}

export function isZero(v: readonly number[]) {
  return v[0] === 0 && v[1] === 0 && v[2] === 0
}

function safeAsin(x: number) {
  return Math.asin(Math.min(1, Math.max(-1, x)))
}

/** angle_normalized_v3v3. */
export function angleNormalized(a: readonly number[], b: readonly number[]) {
  if (dot(a, b) >= 0) return 2 * safeAsin(Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) / 2)
  return Math.PI - 2 * safeAsin(Math.hypot(a[0] + b[0], a[1] + b[1], a[2] + b[2]) / 2)
}

/** angle_v3v3 (normalizes both inputs). */
export function angleBetween(a: readonly number[], b: readonly number[]) {
  return angleNormalized(normalize(a), normalize(b))
}

/** angle_signed_on_axis_v3v3_v3 with a normalized axis. */
export function angleSignedOnAxis(v1: readonly number[], v2: readonly number[], axis: readonly number[]) {
  const project = (v: readonly number[]) => {
    const d = dot(v, axis)
    return [v[0] - axis[0] * d, v[1] - axis[1] * d, v[2] - axis[2] * d]
  }
  const p1 = project(v1)
  const p2 = project(v2)
  let angle = angleBetween(p1, p2)
  if (dot(cross(p2, p1), axis) < 0) angle = Math.PI * 2 - angle
  return angle
}
