/**
 * Exact ports of the "UV Map" output of Blender's mesh primitives
 * (blender/source/blender/geometry/intern/mesh_primitive_*.cc and
 * bmesh/operators/bmo_primitive.cc for the ico sphere). Every function returns
 * interleaved float2 corner UVs in the corner order of the matching primitive.
 */

const f = Math.fround

/** mesh_primitive_grid.cc calculate_uvs: UVs from the (local) grid positions. */
export function gridUvs(
  positions: ArrayLike<number>,
  cornerVerts: ArrayLike<number>,
  sizeX: number,
  sizeY: number,
): Float32Array {
  const sx = f(sizeX)
  const sy = f(sizeY)
  const dx = sx === 0 ? 0 : f(1 / sx)
  const dy = sy === 0 ? 0 : f(1 / sy)
  const halfX = f(sx * 0.5)
  const halfY = f(sy * 0.5)
  const uvs = new Float32Array(cornerVerts.length * 2)
  for (let i = 0; i < cornerVerts.length; i += 1) {
    const vert = cornerVerts[i]
    uvs[i * 2] = f(f(positions[vert * 3] + halfX) * dx)
    uvs[i * 2 + 1] = f(f(positions[vert * 3 + 1] + halfY) * dy)
  }
  return uvs
}

/** mesh_primitive_cuboid.cc calculate_uvs. */
export function cuboidUvs(edgesX: number, edgesY: number, edgesZ: number): Float32Array {
  const faceCount = 2 * (edgesX * edgesY + edgesY * edgesZ + edgesZ * edgesX)
  const uvs = new Float32Array(faceCount * 8)
  let corner = 0
  const put = (u: number, v: number) => {
    uvs[corner * 2] = u
    uvs[corner * 2 + 1] = v
    corner += 1
  }
  const xd = f(0.25 / edgesX)
  const yd = f(0.25 / edgesY)
  const zd = f(0.25 / edgesZ)
  const add = (base: number, n: number, delta: number) => f(base + f(n * delta))
  const sub = (base: number, n: number, delta: number) => f(base - f(n * delta))

  // Bottom
  for (let y = 0; y < edgesY; y += 1) {
    for (let x = 0; x < edgesX; x += 1) {
      put(add(0.25, x, xd), sub(0.375, y, yd))
      put(add(0.25, x, xd), sub(0.375, y + 1, yd))
      put(add(0.25, x + 1, xd), sub(0.375, y + 1, yd))
      put(add(0.25, x + 1, xd), sub(0.375, y, yd))
    }
  }
  // Front
  for (let z = 0; z < edgesZ; z += 1) {
    for (let x = 0; x < edgesX; x += 1) {
      put(add(0.25, x, xd), add(0.375, z, zd))
      put(add(0.25, x + 1, xd), add(0.375, z, zd))
      put(add(0.25, x + 1, xd), add(0.375, z + 1, zd))
      put(add(0.25, x, xd), add(0.375, z + 1, zd))
    }
  }
  // Top
  for (let y = 0; y < edgesY; y += 1) {
    for (let x = 0; x < edgesX; x += 1) {
      put(add(0.25, x, xd), add(0.625, y, yd))
      put(add(0.25, x + 1, xd), add(0.625, y, yd))
      put(add(0.25, x + 1, xd), add(0.625, y + 1, yd))
      put(add(0.25, x, xd), add(0.625, y + 1, yd))
    }
  }
  // Back
  for (let z = 0; z < edgesZ; z += 1) {
    for (let x = 0; x < edgesX; x += 1) {
      put(sub(1, x, xd), add(0.375, z, zd))
      put(sub(1, x, xd), add(0.375, z + 1, zd))
      put(sub(1, x + 1, xd), add(0.375, z + 1, zd))
      put(sub(1, x + 1, xd), add(0.375, z, zd))
    }
  }
  // Left
  for (let z = 0; z < edgesZ; z += 1) {
    for (let y = 0; y < edgesY; y += 1) {
      put(sub(0.25, y, yd), add(0.375, z, zd))
      put(sub(0.25, y, yd), add(0.375, z + 1, zd))
      put(sub(0.25, y + 1, yd), add(0.375, z + 1, zd))
      put(sub(0.25, y + 1, yd), add(0.375, z, zd))
    }
  }
  // Right
  for (let z = 0; z < edgesZ; z += 1) {
    for (let y = 0; y < edgesY; y += 1) {
      put(add(0.5, y, yd), add(0.375, z, zd))
      put(add(0.5, y + 1, yd), add(0.375, z, zd))
      put(add(0.5, y + 1, yd), add(0.375, z + 1, zd))
      put(add(0.5, y, yd), add(0.375, z + 1, zd))
    }
  }
  return uvs
}

/** mesh_primitive_uv_sphere.cc calculate_sphere_uvs (segments/rings are floats there). */
export function uvSphereUvs(segmentsNum: number, ringsNum: number): Float32Array {
  const segments = f(segmentsNum)
  const rings = f(ringsNum)
  const corners = segmentsNum * 3 * 2 + segmentsNum * (ringsNum - 2) * 4
  const uvs = new Float32Array(corners * 2)
  const set = (corner: number, u: number, v: number) => {
    uvs[corner * 2] = u
    uvs[corner * 2 + 1] = v
  }
  const dy = f(1 / rings)
  const segmentsInv = f(1 / segments)
  for (let s = 0; s < segmentsNum; s += 1) {
    const start = s * 3
    set(start, f(f(s + 0.5) * segmentsInv), 0)
    set(start + 1, f(s * segmentsInv), dy)
    set(start + 2, f(f(s + 1) * segmentsInv), dy)
  }
  const ringsStart = segmentsNum * 3
  for (let ring = 1; ring < ringsNum - 1; ring += 1) {
    const ringStart = ringsStart + (ring - 1) * segmentsNum * 4
    const v0 = f(ring / rings)
    const v1 = f(f(ring + 1) / rings)
    for (let s = 0; s < segmentsNum; s += 1) {
      const start = ringStart + s * 4
      const u0 = f(s * segmentsInv)
      const u1 = f(f(s + 1) * segmentsInv)
      set(start, u0, v0)
      set(start + 1, u0, v1)
      set(start + 2, u1, v1)
      set(start + 3, u1, v0)
    }
  }
  const bottomStart = ringsStart + segmentsNum * (ringsNum - 2) * 4
  const bottomV = f(1 - dy)
  for (let s = 0; s < segmentsNum; s += 1) {
    const start = bottomStart + s * 3
    set(start, f(f(s + 0.5) * segmentsInv), 1)
    set(start + 1, f(f(s + 1) * segmentsInv), bottomV)
    set(start + 2, f(s * segmentsInv), bottomV)
  }
  return uvs
}

export interface ConeUvConfig {
  topIsPoint: boolean
  bottomIsPoint: boolean
  topHasCenter: boolean
  bottomHasCenter: boolean
  fillType: "NONE" | "NGON" | "TRIANGLE_FAN"
  circleSegments: number
  sideSegments: number
  fillSegments: number
  cornerCount: number
}

/** mesh_primitive_cylinder_cone.cc calculate_cone_uvs. */
export function coneUvs(config: ConeUvConfig): Float32Array {
  const n = config.circleSegments
  const uvs = new Float32Array(config.cornerCount * 2)
  let corner = 0
  const put = (u: number, v: number) => {
    uvs[corner * 2] = u
    uvs[corner * 2 + 1] = v
    corner += 1
  }
  const cx: number[] = []
  const cy: number[] = []
  let angle = 0
  const angleDelta = f((2 * Math.PI) / n)
  const radius = f(0.225)
  for (let i = 0; i < n; i += 1) {
    cx.push(f(f(Math.cos(angle)) * radius))
    cy.push(f(f(Math.sin(angle)) * radius))
    angle = f(angle + angleDelta)
  }
  // factor * circle[i] + center
  const onCircle = (factor: number, i: number, centerX: number, centerY: number) =>
    put(f(f(factor * cx[i]) + centerX), f(f(factor * cy[i]) + centerY))

  if (config.topIsPoint || config.fillType !== "NONE") {
    const count = config.topIsPoint ? config.sideSegments : config.fillSegments
    const delta = f(1 / f(count))
    if (config.topHasCenter) {
      for (let i = 0; i < n; i += 1) {
        onCircle(delta, i, 0.25, 0.25)
        onCircle(delta, (i + 1) % n, 0.25, 0.25)
        put(0.25, 0.25)
      }
    } else if (!config.topIsPoint && config.fillType === "NGON") {
      for (let i = 0; i < n; i += 1) onCircle(delta, i, 0.25, 0.25)
    }
    for (let i = 1; i < count; i += 1) {
      const inner = f(i * delta)
      const outer = f((i + 1) * delta)
      for (let j = 0; j < n; j += 1) {
        onCircle(inner, j, 0.25, 0.25)
        onCircle(outer, j, 0.25, 0.25)
        onCircle(outer, (j + 1) % n, 0.25, 0.25)
        onCircle(inner, (j + 1) % n, 0.25, 0.25)
      }
    }
  }

  if (!config.topIsPoint && !config.bottomIsPoint) {
    const bottom = config.fillType === "NONE" ? 0 : 0.5
    const xd = f(1 / n)
    const yd = f(f(1 - bottom) / config.sideSegments)
    const v = (i: number) => f(f(i * yd) + bottom)
    for (let i = 0; i < config.sideSegments; i += 1) {
      for (let j = 0; j < n; j += 1) {
        put(f(j * xd), v(i))
        put(f(j * xd), v(i + 1))
        put(f((j + 1) * xd), v(i + 1))
        put(f((j + 1) * xd), v(i))
      }
    }
  }

  if (config.bottomIsPoint || config.fillType !== "NONE") {
    const count = config.bottomIsPoint ? config.sideSegments : config.fillSegments
    const delta = f(1 / f(count))
    for (let i = 0; i < count - 1; i += 1) {
      const outer = f(1 - f(i * delta))
      const inner = f(1 - f((i + 1) * delta))
      for (let j = 0; j < n; j += 1) {
        onCircle(outer, j, 0.75, 0.25)
        onCircle(inner, j, 0.75, 0.25)
        onCircle(inner, (j + 1) % n, 0.75, 0.25)
        onCircle(outer, (j + 1) % n, 0.75, 0.25)
      }
    }
    if (config.bottomHasCenter) {
      for (let i = 0; i < n; i += 1) {
        onCircle(delta, i, 0.75, 0.25)
        put(0.75, 0.25)
        onCircle(delta, (i + 1) % n, 0.75, 0.25)
      }
    } else if (!config.bottomIsPoint && config.fillType === "NGON") {
      for (let i = 0; i < n; i += 1) onCircle(delta, n - 1 - i, 0.75, 0.25)
    }
  }
  return uvs
}

/** bmo_primitive.cc icouvs: UVs of the 20 base icosahedron faces, 3 corners each. */
export const ICO_UVS: ReadonlyArray<readonly [number, number]> = [
  [0.181819, 0.0], [0.272728, 0.157461], [0.09091, 0.157461], [0.272728, 0.157461],
  [0.363637, 0.0], [0.454546, 0.157461], [0.909091, 0.0], [1.0, 0.157461],
  [0.818182, 0.157461], [0.727273, 0.0], [0.818182, 0.157461], [0.636364, 0.157461],
  [0.545455, 0.0], [0.636364, 0.157461], [0.454546, 0.157461], [0.272728, 0.157461],
  [0.454546, 0.157461], [0.363637, 0.314921], [0.09091, 0.157461], [0.272728, 0.157461],
  [0.181819, 0.314921], [0.818182, 0.157461], [1.0, 0.157461], [0.909091, 0.314921],
  [0.636364, 0.157461], [0.818182, 0.157461], [0.727273, 0.314921], [0.454546, 0.157461],
  [0.636364, 0.157461], [0.545455, 0.314921], [0.272728, 0.157461], [0.363637, 0.314921],
  [0.181819, 0.314921], [0.09091, 0.157461], [0.181819, 0.314921], [0.0, 0.314921],
  [0.818182, 0.157461], [0.909091, 0.314921], [0.727273, 0.314921], [0.636364, 0.157461],
  [0.727273, 0.314921], [0.545455, 0.314921], [0.454546, 0.157461], [0.545455, 0.314921],
  [0.363637, 0.314921], [0.181819, 0.314921], [0.363637, 0.314921], [0.272728, 0.472382],
  [0.0, 0.314921], [0.181819, 0.314921], [0.09091, 0.472382], [0.727273, 0.314921],
  [0.909091, 0.314921], [0.818182, 0.472382], [0.545455, 0.314921], [0.727273, 0.314921],
  [0.636364, 0.472382], [0.363637, 0.314921], [0.545455, 0.314921], [0.454546, 0.472382],
].map(([u, v]) => [f(u), f(v)] as const)

/**
 * UV of the lattice point (i along a->b, j along a->c, n divisions) of base ico face
 * `face`. BMesh subdivision interpolates loop UVs linearly inside each original face.
 */
export function icoLatticeUv(face: number, i: number, j: number, n: number): [number, number] {
  const a = ICO_UVS[face * 3]
  const b = ICO_UVS[face * 3 + 1]
  const c = ICO_UVS[face * 3 + 2]
  const k = n - i - j
  return [f((a[0] * k + b[0] * i + c[0] * j) / n), f((a[1] * k + b[1] * i + c[1] * j) / n)]
}
