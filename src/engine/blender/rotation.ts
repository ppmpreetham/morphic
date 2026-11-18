/** Ports of BLI math_rotation helpers. Quaternions are [w, x, y, z] like Blender. */
import { Euler, Quaternion } from "three"
import type { Vec3 } from "../types"

export type Quat = [number, number, number, number]

function quatToMat3(q: Quat): number[][] {
  // Blender quat_to_mat3: m[col][row]
  const M_SQRT2 = Math.SQRT2
  const q0 = M_SQRT2 * q[0]
  const q1 = M_SQRT2 * q[1]
  const q2 = M_SQRT2 * q[2]
  const q3 = M_SQRT2 * q[3]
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

function mulQuat(a: Quat, b: Quat): Quat {
  return [
    a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
    a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
    a[0] * b[2] + a[2] * b[0] + a[3] * b[1] - a[1] * b[3],
    a[0] * b[3] + a[3] * b[0] + a[1] * b[2] - a[2] * b[1],
  ]
}

/** vec_to_quat(q, vec, axis, upflag); axis 0..5 = +X,+Y,+Z,-X,-Y,-Z, upflag 0..2 = X,Y,Z. */
export function vecToQuat(vec: Vec3, axisIn: number, upflag: number): Quat {
  const eps = 1e-4
  let q: Quat = [1, 0, 0, 0]
  const len = Math.hypot(vec[0], vec[1], vec[2])
  if (len === 0) return q
  let axis = axisIn
  let tvec: Vec3
  if (axis > 2) {
    tvec = [vec[0], vec[1], vec[2]]
    axis -= 3
  } else {
    tvec = [-vec[0], -vec[1], -vec[2]]
  }
  let nor: Vec3
  let co: number
  if (axis === 0) {
    nor = [0, -tvec[2], tvec[1]]
    if (Math.abs(tvec[1]) + Math.abs(tvec[2]) < eps) nor[1] = 1
    co = tvec[0]
  } else if (axis === 1) {
    nor = [tvec[2], 0, -tvec[0]]
    if (Math.abs(tvec[0]) + Math.abs(tvec[2]) < eps) nor[2] = 1
    co = tvec[1]
  } else {
    nor = [-tvec[1], tvec[0], 0]
    if (Math.abs(tvec[0]) + Math.abs(tvec[1]) < eps) nor[0] = 1
    co = tvec[2]
  }
  co /= len
  const nlen = Math.hypot(nor[0], nor[1], nor[2]) || 1
  nor = [nor[0] / nlen, nor[1] / nlen, nor[2] / nlen]
  const angle = Math.acos(Math.min(1, Math.max(-1, co)))
  const s = Math.sin(angle / 2)
  q = [Math.cos(angle / 2), nor[0] * s, nor[1] * s, nor[2] * s]

  if (axis !== upflag) {
    const fp = quatToMat3(q)[2]
    let a: number
    if (axis === 0) a = upflag === 1 ? 0.5 * Math.atan2(fp[2], fp[1]) : -0.5 * Math.atan2(fp[1], fp[2])
    else if (axis === 1) a = upflag === 0 ? -0.5 * Math.atan2(fp[2], fp[0]) : 0.5 * Math.atan2(fp[0], fp[2])
    else a = upflag === 0 ? 0.5 * Math.atan2(-fp[1], -fp[0]) : -0.5 * Math.atan2(-fp[0], -fp[1])
    const c = Math.cos(a)
    const si = Math.sin(a) / len
    q = mulQuat(q, [c, tvec[0] * si, tvec[1] * si, tvec[2] * si])
  }
  return q
}

/** Quaternion -> Blender XYZ Euler (three.js order "ZYX"). */
export function quatToEulerXYZ(q: Quat): Vec3 {
  const e = new Euler().setFromQuaternion(new Quaternion(q[1], q[2], q[3], q[0]).normalize(), "ZYX")
  return [e.x, e.y, e.z]
}
