/**
 * Port of Blender 5.1's noise / hash / RNG code to TypeScript.
 *
 * Sources (vendored at blender/source/blender):
 *   blenlib/intern/noise.cc            Jenkins lookup3 hashes, Perlin noise + fractals
 *   blenlib/BLI_rand.hh, intern/rand.cc RandomNumberGenerator (drand48-style 48-bit LCG)
 *   nodes/shader/nodes/node_shader_tex_noise.cc, node_shader_tex_white_noise.cc
 *   nodes/function/nodes/node_fn_random_value.cc
 *   nodes/geometry/nodes/node_geo_distribute_points_on_faces.cc
 *
 * Blender evaluates all of this in float32. To stay bit-exact (or within float32 rounding) every
 * float operation is wrapped with Math.fround (`f`), following the C++ evaluation order including
 * the few places where a `double` literal promotes an expression to double (fade(), the 2D
 * bilinear mix, the 2D gradient). Inputs that are hashed (hash_float*) are rounded to float32
 * first; pass plain JS numbers, they are rounded internally.
 *
 * ---------------------------------------------------------------------------------------------
 * Distribute Points on Faces, RANDOM mode (Blender 5.1, node_geo_distribute_points_on_faces.cc)
 * ---------------------------------------------------------------------------------------------
 *  0. `seed = Seed_input * 5383843` (int32 multiply, wraps: Math.imul). Density input is wrapped
 *     in `max(density, 0)`. Applied per real mesh component (instances are not realized; each
 *     mesh in the geometry set is processed independently, everything but point clouds/edit
 *     data is removed afterwards).
 *  1. Triangulate: `mesh.corner_tris()` - for every face in order, append its triangles (as
 *     *corner* indices; positions come via corner_verts). Triangle: (0,1,2). Quad: (0,1,2),(0,2,3)
 *     unless `is_quad_flip_v3_first_third_fast(p0,p1,p2,p3)` (dot(cross(p1-p0,p2-p0),
 *     cross(p3-p0,p2-p0)) > 0) in which case they become (0,1,3),(1,2,3). N-gons (>4) use
 *     BLI_polyfill_calc (ear clipping on a projection along the Newell normal) - not ported here
 *     (`meshCornerTris` falls back to a fan for those). tri_i = index into that array.
 *  2. Per-triangle point count (calc_tri_point_offsets), for each tri_i:
 *       density = constant density, OR, if Density or Selection is a non-constant field, the
 *                 field is evaluated on the CORNER domain into an array initialised to 0 (only
 *                 selected corners are written) and density = (d[c0] + d[c1] + d[c2]) / 3.0f.
 *       area    = area_tri_v3(p[c0], p[c1], p[c2])   (0.5 * |(p0-p1) x (p1-p2)|, float32)
 *       rng     = RandomNumberGenerator(noise::hash(tri_i, seed))
 *       count   = rng.round_probabilistic(area * density)
 *                 = int(x) + (fract(x) > rng.get_float() ? 1 : 0)   (x = area*density, float32)
 *     Counts are prefix-summed (offsets) in tri order -> output point order is tri order.
 *     If the total is 0 the mesh is replaced by nothing (no point cloud).
 *  3. Sampling (sample_bary_coords), for each tri_i (in order):
 *       rng = RandomNumberGenerator(noise::hash(tri_i, seed))   (same seed as step 2, fresh RNG)
 *       rng.skip(1)                                              ("retain legacy behavior")
 *       for each of the tri's `count` points:
 *         bary = rng.get_barycentric_coordinates()  (r1=get_float, r2=get_float; if r1+r2>1 then
 *                                                    r1=1-r1, r2=1-r2; bary=(r1, r2, 1-r1-r2))
 *         position = bary.x*p0 + bary.y*p1 + bary.z*p2
 *  4. Output point cloud: "position", "radius" = 0.05, attributes propagated from the mesh
 *     (point/corner attrs interpolated with bary, face attrs copied; edge attrs dropped), and
 *     "id" = int(noise::hash(noise::hash_float(bary), tri_i)). Normal/Rotation outputs: normal
 *     sampled from mesh normals (or face normal_tri_v3 with legacy option); rotation from
 *     vec_to_quat(normal, -Z, Y).
 *  (geometry::debug_randomize_point_order only shuffles with a debug option, off by default.)
 *  Poisson mode reuses steps 1-3 with Density Max, then eliminates by KD-tree distance and by
 *  `hash_float_to_float(bary) > interpolated density factor`.
 *
 *  `distributePointsRandom()` below implements steps 1-4 (positions, bary, tri index, id).
 */

const f = Math.fround;

/* -------------------------------------------------------------------------------------------- */
/* Float bit helpers                                                                            */
/* -------------------------------------------------------------------------------------------- */

const f32buf = new Float32Array(1);
const u32buf = new Uint32Array(f32buf.buffer);

/** Reinterpret a float32 value's bits as uint32 (input is rounded to float32 first). */
export function floatAsUint(x: number): number {
  f32buf[0] = x;
  return u32buf[0];
}

/* -------------------------------------------------------------------------------------------- */
/* Jenkins lookup3 hash                                                                         */
/* -------------------------------------------------------------------------------------------- */

/** All arguments are interpreted as uint32 (negative ints wrap like C's int -> uint32_t). */
export function hash(kx: number, ky?: number, kz?: number, kw?: number): number {
  if (kw !== undefined) return hash4(kx, ky!, kz!, kw);
  if (kz !== undefined) return hash3(kx, ky!, kz);
  if (ky !== undefined) return hash2(kx, ky);
  return hash1(kx);
}

/* `x | 0` keeps everything in int32 registers; bit patterns are identical to uint32 math. */

export function hash1(kx: number): number {
  let a = (0xdeadbeef + (1 << 2) + 13) | 0;
  let b = a;
  let c = a;
  a = (a + kx) | 0;
  // final(a, b, c)
  c ^= b; c = (c - ((b << 14) | (b >>> 18))) | 0;
  a ^= c; a = (a - ((c << 11) | (c >>> 21))) | 0;
  b ^= a; b = (b - ((a << 25) | (a >>> 7))) | 0;
  c ^= b; c = (c - ((b << 16) | (b >>> 16))) | 0;
  a ^= c; a = (a - ((c << 4) | (c >>> 28))) | 0;
  b ^= a; b = (b - ((a << 14) | (a >>> 18))) | 0;
  c ^= b; c = (c - ((b << 24) | (b >>> 8))) | 0;
  return c >>> 0;
}

export function hash2(kx: number, ky: number): number {
  let a = (0xdeadbeef + (2 << 2) + 13) | 0;
  let b = a;
  let c = a;
  b = (b + ky) | 0;
  a = (a + kx) | 0;
  c ^= b; c = (c - ((b << 14) | (b >>> 18))) | 0;
  a ^= c; a = (a - ((c << 11) | (c >>> 21))) | 0;
  b ^= a; b = (b - ((a << 25) | (a >>> 7))) | 0;
  c ^= b; c = (c - ((b << 16) | (b >>> 16))) | 0;
  a ^= c; a = (a - ((c << 4) | (c >>> 28))) | 0;
  b ^= a; b = (b - ((a << 14) | (a >>> 18))) | 0;
  c ^= b; c = (c - ((b << 24) | (b >>> 8))) | 0;
  return c >>> 0;
}

export function hash3(kx: number, ky: number, kz: number): number {
  let a = (0xdeadbeef + (3 << 2) + 13) | 0;
  let b = a;
  let c = a;
  c = (c + kz) | 0;
  b = (b + ky) | 0;
  a = (a + kx) | 0;
  c ^= b; c = (c - ((b << 14) | (b >>> 18))) | 0;
  a ^= c; a = (a - ((c << 11) | (c >>> 21))) | 0;
  b ^= a; b = (b - ((a << 25) | (a >>> 7))) | 0;
  c ^= b; c = (c - ((b << 16) | (b >>> 16))) | 0;
  a ^= c; a = (a - ((c << 4) | (c >>> 28))) | 0;
  b ^= a; b = (b - ((a << 14) | (a >>> 18))) | 0;
  c ^= b; c = (c - ((b << 24) | (b >>> 8))) | 0;
  return c >>> 0;
}

export function hash4(kx: number, ky: number, kz: number, kw: number): number {
  let a = (0xdeadbeef + (4 << 2) + 13) | 0;
  let b = a;
  let c = a;
  a = (a + kx) | 0;
  b = (b + ky) | 0;
  c = (c + kz) | 0;
  // mix(a, b, c)
  a = (a - c) | 0; a ^= (c << 4) | (c >>> 28); c = (c + b) | 0;
  b = (b - a) | 0; b ^= (a << 6) | (a >>> 26); a = (a + c) | 0;
  c = (c - b) | 0; c ^= (b << 8) | (b >>> 24); b = (b + a) | 0;
  a = (a - c) | 0; a ^= (c << 16) | (c >>> 16); c = (c + b) | 0;
  b = (b - a) | 0; b ^= (a << 19) | (a >>> 13); a = (a + c) | 0;
  c = (c - b) | 0; c ^= (b << 4) | (b >>> 28); b = (b + a) | 0;
  a = (a + kw) | 0;
  c ^= b; c = (c - ((b << 14) | (b >>> 18))) | 0;
  a ^= c; a = (a - ((c << 11) | (c >>> 21))) | 0;
  b ^= a; b = (b - ((a << 25) | (a >>> 7))) | 0;
  c ^= b; c = (c - ((b << 16) | (b >>> 16))) | 0;
  a ^= c; a = (a - ((c << 4) | (c >>> 28))) | 0;
  b ^= a; b = (b - ((a << 14) | (a >>> 18))) | 0;
  c ^= b; c = (c - ((b << 24) | (b >>> 8))) | 0;
  return c >>> 0;
}

/* hash_float(k): hash of the float32 bit patterns. */
export function hashFloat(kx: number): number {
  return hash1(floatAsUint(kx));
}
export function hashFloat2(x: number, y: number): number {
  return hash2(floatAsUint(x), floatAsUint(y));
}
export function hashFloat3(x: number, y: number, z: number): number {
  return hash3(floatAsUint(x), floatAsUint(y), floatAsUint(z));
}
export function hashFloat4(x: number, y: number, z: number, w: number): number {
  return hash4(floatAsUint(x), floatAsUint(y), floatAsUint(z), floatAsUint(w));
}

/** uint_to_float_01: float(k) / float(0xFFFFFFFFu) (the divisor rounds to 2^32 in float32). */
export function uintToFloat01(k: number): number {
  return f(f(k >>> 0) / 4294967296);
}

export function hashToFloat(kx: number, ky?: number, kz?: number, kw?: number): number {
  return uintToFloat01(hash(kx, ky, kz, kw));
}

export function hashFloatToFloat(k: number): number {
  return uintToFloat01(hashFloat(k));
}
export function hashFloat2ToFloat(x: number, y: number): number {
  return uintToFloat01(hashFloat2(x, y));
}
export function hashFloat3ToFloat(x: number, y: number, z: number): number {
  return uintToFloat01(hashFloat3(x, y, z));
}
export function hashFloat4ToFloat(x: number, y: number, z: number, w: number): number {
  return uintToFloat01(hashFloat4(x, y, z, w));
}

export type Vec2 = [number, number];
export type Vec3 = [number, number, number];
export type Vec4 = [number, number, number, number];

export function hashFloat2ToFloat2(x: number, y: number): Vec2 {
  return [hashFloat2ToFloat(x, y), hashFloat3ToFloat(x, y, 1)];
}
export function hashFloat3ToFloat2(x: number, y: number, z: number): Vec2 {
  return [hashFloat3ToFloat(x, y, z), hashFloat3ToFloat(z, x, y)];
}
export function hashFloat4ToFloat2(x: number, y: number, z: number, w: number): Vec2 {
  return [hashFloat4ToFloat(x, y, z, w), hashFloat4ToFloat(z, x, w, y)];
}
export function hashFloatToFloat3(k: number): Vec3 {
  return [hashFloatToFloat(k), hashFloat2ToFloat(k, 1), hashFloat2ToFloat(k, 2)];
}
export function hashFloat2ToFloat3(x: number, y: number): Vec3 {
  return [hashFloat2ToFloat(x, y), hashFloat3ToFloat(x, y, 1), hashFloat3ToFloat(x, y, 2)];
}
export function hashFloat3ToFloat3(x: number, y: number, z: number): Vec3 {
  return [
    hashFloat3ToFloat(x, y, z),
    hashFloat4ToFloat(x, y, z, 1),
    hashFloat4ToFloat(x, y, z, 2),
  ];
}
export function hashFloat4ToFloat3(x: number, y: number, z: number, w: number): Vec3 {
  return [
    hashFloat4ToFloat(x, y, z, w),
    hashFloat4ToFloat(z, x, w, y),
    hashFloat4ToFloat(w, z, y, x),
  ];
}
export function hashFloat4ToFloat4(x: number, y: number, z: number, w: number): Vec4 {
  return [
    hashFloat4ToFloat(x, y, z, w),
    hashFloat4ToFloat(w, x, y, z),
    hashFloat4ToFloat(z, w, x, y),
    hashFloat4ToFloat(y, z, w, x),
  ];
}

/* -------------------------------------------------------------------------------------------- */
/* Perlin noise                                                                                 */
/* -------------------------------------------------------------------------------------------- */

/** fade(): `t*t*t` is float, the polynomial uses double literals -> double product -> float. */
function fade(t: number): number {
  return f(f(f(t * t) * t) * (t * (t * 6.0 - 15.0) + 10.0));
}

/** Template mix<float>: (1 - x) * v0 + x * v1, all float. */
function mixf(v0: number, v1: number, x: number): number {
  return f(f(f(1 - x) * v0) + f(x * v1));
}

function mix2(v0: number, v1: number, v2: number, v3: number, x: number, y: number): number {
  const x1 = f(1.0 - x);
  // (1.0 - y) is double -> first product in double; second term is float*float.
  return f((1.0 - y) * f(f(v0 * x1) + f(v1 * x)) + f(y * f(f(v2 * x1) + f(v3 * x))));
}

function mix3(
  v0: number, v1: number, v2: number, v3: number,
  v4: number, v5: number, v6: number, v7: number,
  x: number, y: number, z: number,
): number {
  const x1 = f(1.0 - x);
  const y1 = f(1.0 - y);
  const z1 = f(1.0 - z);
  const a = f(f(y1 * f(f(v0 * x1) + f(v1 * x))) + f(y * f(f(v2 * x1) + f(v3 * x))));
  const b = f(f(y1 * f(f(v4 * x1) + f(v5 * x))) + f(y * f(f(v6 * x1) + f(v7 * x))));
  return f(f(z1 * a) + f(z * b));
}

function grad1(h32: number, x: number): number {
  const h = h32 & 15;
  const g = 1 + (h & 7);
  return f((h & 8 ? -g : g) * x);
}

function grad2(h32: number, x: number, y: number): number {
  const h = h32 & 7;
  const u = h < 4 ? x : y;
  const v = 2.0 * (h < 4 ? y : x); // exact in float
  return f((h & 1 ? -u : u) + (h & 2 ? -v : v));
}

function grad3(h32: number, x: number, y: number, z: number): number {
  const h = h32 & 15;
  const u = h < 8 ? x : y;
  const vt = h === 12 || h === 14 ? x : z;
  const v = h < 4 ? y : vt;
  return f((h & 1 ? -u : u) + (h & 2 ? -v : v));
}

function grad4(h32: number, x: number, y: number, z: number, w: number): number {
  const h = h32 & 31;
  const u = h < 24 ? x : y;
  const v = h < 16 ? y : z;
  const s = h < 8 ? z : w;
  return f(f((h & 1 ? -u : u) + (h & 2 ? -v : v)) + (h & 4 ? -s : s));
}

function perlinNoise1(px: number): number {
  const xf = Math.floor(px);
  const X = xf | 0;
  const fx = f(px - xf);
  const u = fade(fx);
  return mixf(grad1(hash1(X), fx), grad1(hash1(X + 1), f(fx - 1.0)), u);
}

function perlinNoise2(px: number, py: number): number {
  const xf = Math.floor(px);
  const yf = Math.floor(py);
  const X = xf | 0;
  const Y = yf | 0;
  const fx = f(px - xf);
  const fy = f(py - yf);
  const u = fade(fx);
  const v = fade(fy);
  const fx1 = f(fx - 1.0);
  const fy1 = f(fy - 1.0);
  return mix2(
    grad2(hash2(X, Y), fx, fy),
    grad2(hash2(X + 1, Y), fx1, fy),
    grad2(hash2(X, Y + 1), fx, fy1),
    grad2(hash2(X + 1, Y + 1), fx1, fy1),
    u,
    v,
  );
}

function perlinNoise3(px: number, py: number, pz: number): number {
  const xf = Math.floor(px);
  const yf = Math.floor(py);
  const zf = Math.floor(pz);
  const X = xf | 0;
  const Y = yf | 0;
  const Z = zf | 0;
  const fx = f(px - xf);
  const fy = f(py - yf);
  const fz = f(pz - zf);
  const u = fade(fx);
  const v = fade(fy);
  const w = fade(fz);
  const fx1 = f(fx - 1);
  const fy1 = f(fy - 1);
  const fz1 = f(fz - 1);
  return mix3(
    grad3(hash3(X, Y, Z), fx, fy, fz),
    grad3(hash3(X + 1, Y, Z), fx1, fy, fz),
    grad3(hash3(X, Y + 1, Z), fx, fy1, fz),
    grad3(hash3(X + 1, Y + 1, Z), fx1, fy1, fz),
    grad3(hash3(X, Y, Z + 1), fx, fy, fz1),
    grad3(hash3(X + 1, Y, Z + 1), fx1, fy, fz1),
    grad3(hash3(X, Y + 1, Z + 1), fx, fy1, fz1),
    grad3(hash3(X + 1, Y + 1, Z + 1), fx1, fy1, fz1),
    u,
    v,
    w,
  );
}

function perlinNoise4(px: number, py: number, pz: number, pw: number): number {
  const xf = Math.floor(px);
  const yf = Math.floor(py);
  const zf = Math.floor(pz);
  const wf = Math.floor(pw);
  const X = xf | 0;
  const Y = yf | 0;
  const Z = zf | 0;
  const W = wf | 0;
  const fx = f(px - xf);
  const fy = f(py - yf);
  const fz = f(pz - zf);
  const fw = f(pw - wf);
  const u = fade(fx);
  const v = fade(fy);
  const t = fade(fz);
  const s = fade(fw);
  const fx1 = f(fx - 1);
  const fy1 = f(fy - 1);
  const fz1 = f(fz - 1);
  const fw1 = f(fw - 1);
  const a = mix3(
    grad4(hash4(X, Y, Z, W), fx, fy, fz, fw),
    grad4(hash4(X + 1, Y, Z, W), fx1, fy, fz, fw),
    grad4(hash4(X, Y + 1, Z, W), fx, fy1, fz, fw),
    grad4(hash4(X + 1, Y + 1, Z, W), fx1, fy1, fz, fw),
    grad4(hash4(X, Y, Z + 1, W), fx, fy, fz1, fw),
    grad4(hash4(X + 1, Y, Z + 1, W), fx1, fy, fz1, fw),
    grad4(hash4(X, Y + 1, Z + 1, W), fx, fy1, fz1, fw),
    grad4(hash4(X + 1, Y + 1, Z + 1, W), fx1, fy1, fz1, fw),
    u, v, t,
  );
  const b = mix3(
    grad4(hash4(X, Y, Z, W + 1), fx, fy, fz, fw1),
    grad4(hash4(X + 1, Y, Z, W + 1), fx1, fy, fz, fw1),
    grad4(hash4(X, Y + 1, Z, W + 1), fx, fy1, fz, fw1),
    grad4(hash4(X + 1, Y + 1, Z, W + 1), fx1, fy1, fz, fw1),
    grad4(hash4(X, Y, Z + 1, W + 1), fx, fy, fz1, fw1),
    grad4(hash4(X + 1, Y, Z + 1, W + 1), fx1, fy, fz1, fw1),
    grad4(hash4(X, Y + 1, Z + 1, W + 1), fx, fy1, fz1, fw1),
    grad4(hash4(X + 1, Y + 1, Z + 1, W + 1), fx1, fy1, fz1, fw1),
    u, v, t,
  );
  return mixf(a, b, s);
}

/** math::mod(p, 100000.0f) + precision_correction (fmod is exact, JS % matches fmod). */
function wrapCoord(p: number): number {
  const pc = Math.abs(p) >= 1000000.0 ? 0.5 : 0.0;
  return f(f(p % 100000.0) + pc);
}

const SCALE_1D = f(0.25);
const SCALE_2D = f(0.6616);
const SCALE_3D = f(0.982);
const SCALE_4D = f(0.8344);

/** Perlin noise in [-1, 1] for a 1-4 component position (float32 values). */
export function perlinSigned(p: readonly number[]): number {
  switch (p.length) {
    case 1:
      return f(perlinNoise1(wrapCoord(f(p[0]))) * SCALE_1D);
    case 2:
      return f(perlinNoise2(wrapCoord(f(p[0])), wrapCoord(f(p[1]))) * SCALE_2D);
    case 3:
      return f(
        perlinNoise3(wrapCoord(f(p[0])), wrapCoord(f(p[1])), wrapCoord(f(p[2]))) * SCALE_3D,
      );
    default:
      return f(
        perlinNoise4(
          wrapCoord(f(p[0])),
          wrapCoord(f(p[1])),
          wrapCoord(f(p[2])),
          wrapCoord(f(p[3])),
        ) * SCALE_4D,
      );
  }
}

/** Perlin noise in [0, 1]. */
export function perlin(p: readonly number[]): number {
  return f(f(perlinSigned(p) / 2) + 0.5);
}

/* ---- fractals -------------------------------------------------------------------------------- */

function scaled(p: readonly number[], s: number): number[] {
  const out = new Array<number>(p.length);
  for (let i = 0; i < p.length; i++) out[i] = f(s * p[i]);
  return out;
}

function scaleInPlace(p: number[], s: number): void {
  for (let i = 0; i < p.length; i++) p[i] = f(p[i] * s);
}

export function perlinFbm(
  p: readonly number[],
  detail: number,
  roughness: number,
  lacunarity: number,
  normalize: boolean,
): number {
  let fscale = 1;
  let amp = 1;
  let maxamp = 0;
  let sum = 0;
  const n = Math.trunc(detail);
  for (let i = 0; i <= n; i++) {
    const t = perlinSigned(scaled(p, fscale));
    sum = f(sum + f(t * amp));
    maxamp = f(maxamp + amp);
    amp = f(amp * roughness);
    fscale = f(fscale * lacunarity);
  }
  const rmd = f(detail - Math.floor(detail));
  if (rmd !== 0) {
    const t = perlinSigned(scaled(p, fscale));
    const sum2 = f(sum + f(t * amp));
    return normalize
      ? mixf(
          f(f(f(0.5 * sum) / maxamp) + 0.5),
          f(f(f(0.5 * sum2) / f(maxamp + amp)) + 0.5),
          rmd,
        )
      : mixf(sum, sum2, rmd);
  }
  return normalize ? f(f(f(0.5 * sum) / maxamp) + 0.5) : sum;
}

export function perlinMultiFractal(
  pIn: readonly number[],
  detail: number,
  roughness: number,
  lacunarity: number,
): number {
  const p = pIn.slice();
  let value = 1;
  let pwr = 1;
  const n = Math.trunc(detail);
  for (let i = 0; i <= n; i++) {
    value = f(value * f(f(pwr * perlinSigned(p)) + 1));
    pwr = f(pwr * roughness);
    scaleInPlace(p, lacunarity);
  }
  const rmd = f(detail - Math.floor(detail));
  if (rmd !== 0) {
    value = f(value * f(f(f(rmd * pwr) * perlinSigned(p)) + 1));
  }
  return value;
}

export function perlinHeteroTerrain(
  pIn: readonly number[],
  detail: number,
  roughness: number,
  lacunarity: number,
  offset: number,
): number {
  const p = pIn.slice();
  let pwr = roughness;
  let value = f(offset + perlinSigned(p));
  scaleInPlace(p, lacunarity);
  const n = Math.trunc(detail);
  for (let i = 1; i <= n; i++) {
    const increment = f(f(f(perlinSigned(p) + offset) * pwr) * value);
    value = f(value + increment);
    pwr = f(pwr * roughness);
    scaleInPlace(p, lacunarity);
  }
  const rmd = f(detail - Math.floor(detail));
  if (rmd !== 0) {
    const increment = f(f(f(perlinSigned(p) + offset) * pwr) * value);
    value = f(value + f(rmd * increment));
  }
  return value;
}

const WEIGHT_EPS = f(0.001);

export function perlinHybridMultiFractal(
  pIn: readonly number[],
  detail: number,
  roughness: number,
  lacunarity: number,
  offset: number,
  gain: number,
): number {
  const p = pIn.slice();
  let pwr = 1;
  let value = 0;
  let weight = 1;
  const n = Math.trunc(detail);
  for (let i = 0; weight > WEIGHT_EPS && i <= n; i++) {
    weight = Math.min(weight, 1);
    const signal = f(f(perlinSigned(p) + offset) * pwr);
    pwr = f(pwr * roughness);
    value = f(value + f(weight * signal));
    weight = f(weight * f(gain * signal));
    scaleInPlace(p, lacunarity);
  }
  const rmd = f(detail - Math.floor(detail));
  if (rmd !== 0 && weight > WEIGHT_EPS) {
    weight = Math.min(weight, 1);
    const signal = f(f(perlinSigned(p) + offset) * pwr);
    value = f(value + f(f(rmd * weight) * signal));
  }
  return value;
}

export function perlinRidgedMultiFractal(
  pIn: readonly number[],
  detail: number,
  roughness: number,
  lacunarity: number,
  offset: number,
  gain: number,
): number {
  const p = pIn.slice();
  let pwr = roughness;
  let signal = f(offset - Math.abs(perlinSigned(p)));
  signal = f(signal * signal);
  let value = signal;
  let weight: number;
  const n = Math.trunc(detail);
  for (let i = 1; i <= n; i++) {
    scaleInPlace(p, lacunarity);
    weight = Math.min(Math.max(f(signal * gain), 0), 1);
    signal = f(offset - Math.abs(perlinSigned(p)));
    signal = f(signal * signal);
    signal = f(signal * weight);
    value = f(value + f(signal * pwr));
    pwr = f(pwr * roughness);
  }
  return value;
}

export type NoiseType =
  | "FBM"
  | "MULTIFRACTAL"
  | "HYBRID_MULTIFRACTAL"
  | "HETERO_TERRAIN"
  | "RIDGED_MULTIFRACTAL";
export type NoiseDimensions = "1D" | "2D" | "3D" | "4D";

/** perlin_select. */
export function perlinSelect(
  p: readonly number[],
  detail: number,
  roughness: number,
  lacunarity: number,
  offset: number,
  gain: number,
  type: NoiseType,
  normalize: boolean,
): number {
  switch (type) {
    case "MULTIFRACTAL":
      return perlinMultiFractal(p, detail, roughness, lacunarity);
    case "FBM":
      return perlinFbm(p, detail, roughness, lacunarity, normalize);
    case "HYBRID_MULTIFRACTAL":
      return perlinHybridMultiFractal(p, detail, roughness, lacunarity, offset, gain);
    case "RIDGED_MULTIFRACTAL":
      return perlinRidgedMultiFractal(p, detail, roughness, lacunarity, offset, gain);
    case "HETERO_TERRAIN":
      return perlinHeteroTerrain(p, detail, roughness, lacunarity, offset);
    default:
      return 0;
  }
}

/* ---- random offsets (seeds for distortion / color channels) --------------------------------- */

/** random_float_offset / random_floatN_offset: components in [100, 200]. */
export function randomOffset(dims: number, seed: number): number[] {
  if (dims === 1) return [f(100 + f(hashFloatToFloat(seed) * 100))];
  const out = new Array<number>(dims);
  for (let i = 0; i < dims; i++) out[i] = f(100 + f(hashFloat2ToFloat(seed, i) * 100));
  return out;
}

const offsetCache = new Map<number, number[]>();
function cachedOffset(dims: number, seed: number): number[] {
  const key = dims * 16 + seed;
  let v = offsetCache.get(key);
  if (!v) {
    v = randomOffset(dims, seed);
    offsetCache.set(key, v);
  }
  return v;
}

function addVec(a: readonly number[], b: readonly number[]): number[] {
  const out = new Array<number>(a.length);
  for (let i = 0; i < a.length; i++) out[i] = f(a[i] + b[i]);
  return out;
}

/** perlin_distortion: per component `perlin_signed(position + offset(i)) * strength`. */
function perlinDistortion(p: readonly number[], strength: number): number[] {
  const d = p.length;
  const out = new Array<number>(d);
  for (let i = 0; i < d; i++) {
    out[i] = f(perlinSigned(addVec(p, cachedOffset(d, i))) * strength);
  }
  return out;
}

/** perlin_fractal_distorted. */
export function perlinFractalDistorted(
  position: readonly number[],
  detail: number,
  roughness: number,
  lacunarity: number,
  offset: number,
  gain: number,
  distortion: number,
  type: NoiseType,
  normalize: boolean,
): number {
  const p = addVec(position, perlinDistortion(position, distortion));
  return perlinSelect(p, detail, roughness, lacunarity, offset, gain, type, normalize);
}

/** Offset seeds used for the G and B channels, per dimension count (1D..4D). */
const COLOR_SEEDS: ReadonlyArray<readonly [number, number]> = [
  [1, 2],
  [2, 3],
  [3, 4],
  [4, 5],
];

/** perlin_float3_fractal_distorted. */
export function perlinFloat3FractalDistorted(
  position: readonly number[],
  detail: number,
  roughness: number,
  lacunarity: number,
  offset: number,
  gain: number,
  distortion: number,
  type: NoiseType,
  normalize: boolean,
): Vec3 {
  const d = position.length;
  const p = addVec(position, perlinDistortion(position, distortion));
  const [sg, sb] = COLOR_SEEDS[d - 1];
  return [
    perlinSelect(p, detail, roughness, lacunarity, offset, gain, type, normalize),
    perlinSelect(addVec(p, cachedOffset(d, sg)), detail, roughness, lacunarity, offset, gain, type, normalize),
    perlinSelect(addVec(p, cachedOffset(d, sb)), detail, roughness, lacunarity, offset, gain, type, normalize),
  ];
}

/* ---- Noise Texture node -------------------------------------------------------------------- */

export interface NoiseTextureParams {
  dimensions: NoiseDimensions;
  type: NoiseType;
  normalize: boolean;
  vector: readonly [number, number, number] | readonly number[];
  w: number;
  scale: number;
  detail: number;
  roughness: number;
  lacunarity: number;
  /** Used by HYBRID_MULTIFRACTAL, RIDGED_MULTIFRACTAL, HETERO_TERRAIN. */
  offset: number;
  /** Used by HYBRID_MULTIFRACTAL, RIDGED_MULTIFRACTAL. */
  gain: number;
  distortion: number;
}

function noisePosition(p: NoiseTextureParams): number[] {
  const s = f(p.scale);
  const v = p.vector;
  switch (p.dimensions) {
    case "1D":
      return [f(f(p.w) * s)];
    case "2D":
      return [f(f(v[0]) * s), f(f(v[1]) * s)];
    case "3D":
      return [f(f(v[0]) * s), f(f(v[1]) * s), f(f(v[2]) * s)];
    default:
      return [f(f(v[0]) * s), f(f(v[1]) * s), f(f(v[2]) * s), f(f(p.w) * s)];
  }
}

/** Noise Texture node (geometry nodes multi-function). Fac == color[0] (Blender does the same). */
export function noiseTexture(p: NoiseTextureParams): { fac: number; color: Vec3 } {
  const color = perlinFloat3FractalDistorted(
    noisePosition(p),
    Math.min(Math.max(f(p.detail), 0), 15),
    Math.max(f(p.roughness), 0),
    f(p.lacunarity),
    f(p.offset),
    f(p.gain),
    f(p.distortion),
    p.type,
    p.normalize,
  );
  return { fac: color[0], color };
}

/** Noise Texture node, Fac output only (3x cheaper than noiseTexture when Color is unused). */
export function noiseTextureFac(p: NoiseTextureParams): number {
  return perlinFractalDistorted(
    noisePosition(p),
    Math.min(Math.max(f(p.detail), 0), 15),
    Math.max(f(p.roughness), 0),
    f(p.lacunarity),
    f(p.offset),
    f(p.gain),
    f(p.distortion),
    p.type,
    p.normalize,
  );
}

/* ---- White Noise Texture node -------------------------------------------------------------- */

export function whiteNoiseTexture(params: {
  dimensions: NoiseDimensions;
  vector: readonly number[];
  w: number;
}): { value: number; color: Vec3 } {
  const v = params.vector;
  const w = params.w;
  switch (params.dimensions) {
    case "1D":
      return { value: hashFloatToFloat(w), color: hashFloatToFloat3(w) };
    case "2D":
      return { value: hashFloat2ToFloat(v[0], v[1]), color: hashFloat2ToFloat3(v[0], v[1]) };
    case "3D":
      return {
        value: hashFloat3ToFloat(v[0], v[1], v[2]),
        color: hashFloat3ToFloat3(v[0], v[1], v[2]),
      };
    default:
      return {
        value: hashFloat4ToFloat(v[0], v[1], v[2], w),
        color: hashFloat4ToFloat3(v[0], v[1], v[2], w),
      };
  }
}

/* -------------------------------------------------------------------------------------------- */
/* Random Value node (node_fn_random_value.cc)                                                  */
/*                                                                                              */
/* `id` is the implicit "ID / Index" field: the int "id" attribute on the Point / Instance       */
/* domain if it exists, otherwise the element index (always the index on other domains).        */
/* Note the argument order differs: FLOAT/VECTOR hash (seed, id[, axis]); INT/BOOL hash (id, seed)*/
/* -------------------------------------------------------------------------------------------- */

export function randomValueFloat(min: number, max: number, id: number, seed: number): number {
  const value = hashToFloat(seed, id);
  return f(f(value * f(f(max) - f(min))) + f(min));
}

export function randomValueVector(
  min: readonly number[],
  max: readonly number[],
  id: number,
  seed: number,
): Vec3 {
  const out: Vec3 = [0, 0, 0];
  for (let i = 0; i < 3; i++) {
    out[i] = f(f(hashToFloat(seed, id, i) * f(f(max[i]) - f(min[i]))) + f(min[i]));
  }
  return out;
}

export function randomValueInt(min: number, max: number, id: number, seed: number): number {
  let lo = min | 0;
  let hi = max | 0;
  if (lo > hi) {
    const t = lo;
    lo = hi;
    hi = t;
  }
  const h = hash2(id, seed);
  const range = (hi - lo + 1) >>> 0;
  const modulo = range === 0 ? h : h % range;
  return ((lo >>> 0) + modulo) | 0;
}

export function randomValueBool(probability: number, id: number, seed: number): boolean {
  return hashToFloat(id, seed) <= f(probability);
}

/* -------------------------------------------------------------------------------------------- */
/* RandomNumberGenerator (BLI_rand.hh)                                                           */
/* -------------------------------------------------------------------------------------------- */

/** BLI_noise_hash_uchar_512 (first half; the second half repeats it). Used by seed_random. */
const HASH_UCHAR_256 = new Uint8Array([
  0xa2, 0xa0, 0x19, 0x3b, 0xf8, 0xeb, 0xaa, 0xee, 0xf3, 0x1c, 0x67, 0x28, 0x1d, 0xed, 0x00, 0xde,
  0x95, 0x2e, 0xdc, 0x3f, 0x3a, 0x82, 0x35, 0x4d, 0x6c, 0xba, 0x36, 0xd0, 0xf6, 0x0c, 0x79, 0x32,
  0xd1, 0x59, 0xf4, 0x08, 0x8b, 0x63, 0x89, 0x2f, 0xb8, 0xb4, 0x97, 0x83, 0xf2, 0x8f, 0x18, 0xc7,
  0x51, 0x14, 0x65, 0x87, 0x48, 0x20, 0x42, 0xa8, 0x80, 0xb5, 0x40, 0x13, 0xb2, 0x22, 0x7e, 0x57,
  0xbc, 0x7f, 0x6b, 0x9d, 0x86, 0x4c, 0xc8, 0xdb, 0x7c, 0xd5, 0x25, 0x4e, 0x5a, 0x55, 0x74, 0x50,
  0xcd, 0xb3, 0x7a, 0xbb, 0xc3, 0xcb, 0xb6, 0xe2, 0xe4, 0xec, 0xfd, 0x98, 0x0b, 0x96, 0xd3, 0x9e,
  0x5c, 0xa1, 0x64, 0xf1, 0x81, 0x61, 0xe1, 0xc4, 0x24, 0x72, 0x49, 0x8c, 0x90, 0x4b, 0x84, 0x34,
  0x38, 0xab, 0x78, 0xca, 0x1f, 0x01, 0xd7, 0x93, 0x11, 0xc1, 0x58, 0xa9, 0x31, 0xf9, 0x44, 0x6d,
  0xbf, 0x33, 0x9c, 0x5f, 0x09, 0x94, 0xa3, 0x85, 0x06, 0xc6, 0x9a, 0x1e, 0x7b, 0x46, 0x15, 0x30,
  0x27, 0x2b, 0x1b, 0x71, 0x3c, 0x5b, 0xd6, 0x6f, 0x62, 0xac, 0x4f, 0xc2, 0xc0, 0x0e, 0xb1, 0x23,
  0xa7, 0xdf, 0x47, 0xb0, 0x77, 0x69, 0x05, 0xe9, 0xe6, 0xe7, 0x76, 0x73, 0x0f, 0xfe, 0x6e, 0x9b,
  0x56, 0xef, 0x12, 0xa5, 0x37, 0xfc, 0xae, 0xd9, 0x03, 0x8e, 0xdd, 0x10, 0xb9, 0xce, 0xc9, 0x8d,
  0xda, 0x2a, 0xbd, 0x68, 0x17, 0x9f, 0xbe, 0xd4, 0x0a, 0xcc, 0xd2, 0xe8, 0x43, 0x3d, 0x70, 0xb7,
  0x02, 0x7d, 0x99, 0xd8, 0x0d, 0x60, 0x8a, 0x04, 0x2c, 0x3e, 0x92, 0xe5, 0xaf, 0x53, 0x07, 0xe0,
  0x29, 0xa6, 0xc5, 0xe3, 0xf5, 0xf7, 0x4a, 0x41, 0x26, 0x6a, 0x16, 0x5e, 0x52, 0x2d, 0x21, 0xad,
  0xf0, 0x91, 0xff, 0xea, 0x54, 0xfa, 0x66, 0x1a, 0x45, 0x39, 0xcf, 0x75, 0xa4, 0x88, 0xfb, 0x5d,
]);

/* Multiplier 0x5DEECE66D split into 24-bit limbs. */
const MUL_LO = 0xece66d;
const MUL_HI = 0x5de;
const TWO24 = 0x1000000;

/**
 * drand48-style LCG: x = (0x5DEECE66D * x + 0xB) mod 2^48. The 48-bit state is kept as two
 * exact 24-bit limbs in doubles (all intermediate products < 2^53), no BigInt on the hot path.
 */
export class RandomNumberGenerator {
  private lo = 0; // low 24 bits
  private hi = 0; // high 24 bits

  constructor(seed = 0) {
    this.seed(seed);
  }

  /** x = (uint64(seed) << 16) | 0x330E. */
  seed(seed: number): void {
    const s = seed >>> 0;
    this.lo = ((s & 0xff) << 16) | 0x330e;
    this.hi = s >>> 8;
  }

  /** seed_random: seed with a randomized hash of the value. */
  seedRandom(seed: number): void {
    let s = seed >>> 0;
    this.seed((s + HASH_UCHAR_256[s & 255]) >>> 0);
    s = this.getUint32();
    this.seed((s + HASH_UCHAR_256[s & 255]) >>> 0);
    s = this.getUint32();
    this.seed((s + HASH_UCHAR_256[s & 255]) >>> 0);
  }

  private step(): void {
    const p0 = this.lo * MUL_LO + 0xb;
    const newLo = p0 % TWO24;
    const carry = (p0 - newLo) / TWO24;
    const p1 = carry + this.lo * MUL_HI + this.hi * MUL_LO;
    this.lo = newLo;
    this.hi = p1 % TWO24;
  }

  /** uint32(x >> 17): only 31 significant bits. */
  getUint32(): number {
    this.step();
    return this.hi * 128 + (this.lo >>> 17);
  }

  /** int32(x >> 17): always non-negative. */
  getInt32(): number {
    return this.getUint32();
  }

  /** Random value in [0, maxExclusive). */
  getInt32Max(maxExclusive: number): number {
    return this.getInt32() % maxExclusive;
  }

  getUint64(): bigint {
    const a = BigInt(this.getUint32());
    const b = BigInt(this.getUint32());
    return (a << 32n) | b;
  }

  /** [0, 1). */
  getDouble(): number {
    return this.getInt32() / 0x80000000;
  }

  /** float(int32) / 0x80000000 in float32 (can round to exactly 1.0 for the largest values). */
  getFloat(): number {
    return f(f(this.getInt32()) / 0x80000000);
  }

  getBarycentricCoordinates(): Vec3 {
    let r1 = this.getFloat();
    let r2 = this.getFloat();
    if (f(r1 + r2) > 1) {
      r1 = f(1 - r1);
      r2 = f(1 - r2);
    }
    return [r1, r2, f(f(1 - r1) - r2)];
  }

  /** Round value to an integer randomly, e.g. 4.9 is more likely to round to 5 than 4.6. */
  roundProbabilistic(x: number): number {
    const xf = f(x);
    const roundUpProbability = f(xf - Math.floor(xf));
    const roundUp = roundUpProbability > this.getFloat();
    return Math.trunc(xf) + (roundUp ? 1 : 0);
  }

  /** cosf/sinf are approximated with double Math.cos/sin rounded to float (may differ by 1ulp). */
  getUnitFloat2(): Vec2 {
    const a = f(f(Math.PI * 2.0) * this.getFloat());
    return [f(Math.cos(a)), f(Math.sin(a))];
  }

  getUnitFloat3(): Vec3 {
    const z = f(f(2 * this.getFloat()) - 1);
    let r = f(1 - f(z * z));
    if (r > 0) {
      const a = f(f(Math.PI * 2.0) * this.getFloat());
      r = f(Math.sqrt(r));
      return [f(r * f(Math.cos(a))), f(r * f(Math.sin(a))), z];
    }
    return [0, 0, 1];
  }

  getTriangleSample(v1: readonly number[], v2: readonly number[], v3: readonly number[]): Vec2 {
    let u = this.getFloat();
    let v = this.getFloat();
    if (f(u + v) > 1) {
      u = f(1 - u);
      v = f(1 - v);
    }
    const out: Vec2 = [0, 0];
    for (let i = 0; i < 2; i++) {
      out[i] = f(f(v1[i] + f(f(v2[i] - v1[i]) * u)) + f(f(v3[i] - v1[i]) * v));
    }
    return out;
  }

  getTriangleSample3d(v1: readonly number[], v2: readonly number[], v3: readonly number[]): Vec3 {
    let u = this.getFloat();
    let v = this.getFloat();
    if (f(u + v) > 1) {
      u = f(1 - u);
      v = f(1 - v);
    }
    const out: Vec3 = [0, 0, 0];
    for (let i = 0; i < 3; i++) {
      out[i] = f(f(v1[i] + f(f(v2[i] - v1[i]) * u)) + f(f(v3[i] - v1[i]) * v));
    }
    return out;
  }

  /** Simulate getting n random values. */
  skip(n: number): void {
    for (let i = 0; i < n; i++) this.step();
  }

  shuffle<T>(values: T[]): void {
    for (let i = values.length - 1; i >= 2; i--) {
      const j = this.getInt32Max(i);
      if (i !== j) {
        const t = values[i];
        values[i] = values[j];
        values[j] = t;
      }
    }
  }
}

/* -------------------------------------------------------------------------------------------- */
/* Distribute Points on Faces helpers (see top-of-file description)                              */
/* -------------------------------------------------------------------------------------------- */

/** `params.extract_input<int>("Seed") * 5383843` with int32 wrap-around. */
export function distributeSeed(seedInput: number): number {
  return Math.imul(seedInput | 0, 5383843);
}

/** Seed of the per-triangle RNG: `noise::hash(tri_i, seed)`. */
export function cornerTriSeed(triIndex: number, seed: number): number {
  return hash2(triIndex, seed);
}

/** area_tri_v3 in float32: 0.5 * |(v1-v2) x (v2-v3)|. */
export function areaTri(v1: readonly number[], v2: readonly number[], v3: readonly number[]): number {
  const n1x = f(v1[0] - v2[0]), n1y = f(v1[1] - v2[1]), n1z = f(v1[2] - v2[2]);
  const n2x = f(v2[0] - v3[0]), n2y = f(v2[1] - v3[1]), n2z = f(v2[2] - v3[2]);
  const nx = f(f(n1y * n2z) - f(n1z * n2y));
  const ny = f(f(n1z * n2x) - f(n1x * n2z));
  const nz = f(f(n1x * n2y) - f(n1y * n2x));
  const len = f(Math.sqrt(f(f(f(nx * nx) + f(ny * ny)) + f(nz * nz))));
  return f(len * 0.5);
}

/** Number of points on a triangle: RNG(hash(tri_i, seed)).round_probabilistic(area * density). */
export function triPointCount(area: number, density: number, triIndex: number, seed: number): number {
  const rng = new RandomNumberGenerator(cornerTriSeed(triIndex, seed));
  return rng.roundProbabilistic(f(f(area) * f(density)));
}

/** Per-triangle density from per-corner densities: (d0 + d1 + d2) / 3.0f. */
export function triDensityFromCorners(d0: number, d1: number, d2: number): number {
  return f(f(f(f(d0) + f(d1)) + f(d2)) / 3);
}

/** mix3(bary, v0, v1, v2) = bary.x*v0 + bary.y*v1 + bary.z*v2 (float32, per component). */
export function baryMix(
  bary: readonly number[],
  v0: readonly number[],
  v1: readonly number[],
  v2: readonly number[],
): Vec3 {
  const out: Vec3 = [0, 0, 0];
  for (let i = 0; i < 3; i++) {
    out[i] = f(f(f(bary[0] * v0[i]) + f(bary[1] * v1[i])) + f(bary[2] * v2[i]));
  }
  return out;
}

/** Stable point id: int(hash(hash_float(bary), tri_i)). */
export function distributePointId(bary: readonly number[], triIndex: number): number {
  return hash2(hashFloat3(bary[0], bary[1], bary[2]), triIndex) | 0;
}

/** is_quad_flip_v3_first_third_fast. */
export function isQuadFlipFirstThird(
  v1: readonly number[],
  v2: readonly number[],
  v3: readonly number[],
  v4: readonly number[],
): boolean {
  const d12 = [f(v2[0] - v1[0]), f(v2[1] - v1[1]), f(v2[2] - v1[2])];
  const d13 = [f(v3[0] - v1[0]), f(v3[1] - v1[1]), f(v3[2] - v1[2])];
  const d14 = [f(v4[0] - v1[0]), f(v4[1] - v1[1]), f(v4[2] - v1[2])];
  const ax = f(f(d12[1] * d13[2]) - f(d12[2] * d13[1]));
  const ay = f(f(d12[2] * d13[0]) - f(d12[0] * d13[2]));
  const az = f(f(d12[0] * d13[1]) - f(d12[1] * d13[0]));
  const bx = f(f(d14[1] * d13[2]) - f(d14[2] * d13[1]));
  const by = f(f(d14[2] * d13[0]) - f(d14[0] * d13[2]));
  const bz = f(f(d14[0] * d13[1]) - f(d14[1] * d13[0]));
  return f(f(f(ax * bx) + f(ay * by)) + f(az * bz)) > 0;
}

/**
 * Mesh::corner_tris() for triangles and quads (exact). Faces are given as vertex index loops;
 * returns triangles as *corner* indices (corner = running index over all face loops) plus the
 * face index of each triangle. N-gons fall back to a fan (Blender uses BLI_polyfill: NOT exact).
 */
export function meshCornerTris(
  positions: ReadonlyArray<readonly number[]>,
  faces: ReadonlyArray<readonly number[]>,
): { cornerTris: Vec3[]; triFaces: number[]; cornerVerts: number[] } {
  const cornerTris: Vec3[] = [];
  const triFaces: number[] = [];
  const cornerVerts: number[] = [];
  for (let fi = 0; fi < faces.length; fi++) {
    const face = faces[fi];
    const start = cornerVerts.length;
    for (const v of face) cornerVerts.push(v);
    if (face.length === 3) {
      cornerTris.push([start, start + 1, start + 2]);
      triFaces.push(fi);
    } else if (face.length === 4) {
      const a: Vec3 = [start, start + 1, start + 2];
      const b: Vec3 = [start, start + 2, start + 3];
      if (
        isQuadFlipFirstThird(
          positions[face[0]],
          positions[face[1]],
          positions[face[2]],
          positions[face[3]],
        )
      ) {
        a[2] = b[2];
        b[0] = a[1];
      }
      cornerTris.push(a, b);
      triFaces.push(fi, fi);
    } else {
      for (let k = 1; k + 1 < face.length; k++) {
        cornerTris.push([start, start + k, start + k + 1]);
        triFaces.push(fi);
      }
    }
  }
  return { cornerTris, triFaces, cornerVerts };
}

export interface DistributeRandomResult {
  positions: Vec3[];
  baryCoords: Vec3[];
  triIndices: number[];
  ids: number[];
}

/**
 * Distribute Points on Faces, RANDOM mode, for one mesh.
 * @param density constant density, or per-corner densities (already max(.,0) and 0 for
 *                unselected corners), which triggers the averaged per-triangle path.
 * @param seedInput the node's Seed input (multiplied by 5383843 internally).
 */
export function distributePointsRandom(
  positions: ReadonlyArray<readonly number[]>,
  cornerVerts: ReadonlyArray<number>,
  cornerTris: ReadonlyArray<readonly number[]>,
  density: number | ArrayLike<number>,
  seedInput: number,
): DistributeRandomResult {
  const seed = distributeSeed(seedInput);
  const counts = new Array<number>(cornerTris.length);
  const constant = typeof density === "number" ? Math.max(f(density), 0) : 0;
  for (let t = 0; t < cornerTris.length; t++) {
    const tri = cornerTris[t];
    const d =
      typeof density === "number"
        ? constant
        : triDensityFromCorners(density[tri[0]], density[tri[1]], density[tri[2]]);
    const area = areaTri(
      positions[cornerVerts[tri[0]]],
      positions[cornerVerts[tri[1]]],
      positions[cornerVerts[tri[2]]],
    );
    counts[t] = triPointCount(area, d, t, seed);
  }
  const out: DistributeRandomResult = { positions: [], baryCoords: [], triIndices: [], ids: [] };
  for (let t = 0; t < cornerTris.length; t++) {
    const n = counts[t];
    if (n <= 0) continue;
    const tri = cornerTris[t];
    const p0 = positions[cornerVerts[tri[0]]];
    const p1 = positions[cornerVerts[tri[1]]];
    const p2 = positions[cornerVerts[tri[2]]];
    const rng = new RandomNumberGenerator(cornerTriSeed(t, seed));
    rng.skip(1);
    for (let i = 0; i < n; i++) {
      const bary = rng.getBarycentricCoordinates();
      out.positions.push(baryMix(bary, p0, p1, p2));
      out.baryCoords.push(bary);
      out.triIndices.push(t);
      out.ids.push(distributePointId(bary, t));
    }
  }
  return out;
}
