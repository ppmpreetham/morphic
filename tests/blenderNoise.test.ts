/* eslint-disable @typescript-eslint/no-explicit-any -- reference fixtures are untyped JSON baked from Blender */
import { readFileSync } from "node:fs"
import { fileURLToPath } from "node:url"
import { describe, expect, it } from "vitest"
import {
  RandomNumberGenerator,
  distributePointsRandom,
  hash,
  meshCornerTris,
  noiseTexture,
  noiseTextureFac,
  randomValueBool,
  randomValueFloat,
  randomValueInt,
  randomValueVector,
  whiteNoiseTexture,
  type NoiseDimensions,
  type NoiseType,
} from "../src/engine/blender/noise"

// Reference values baked from Blender 5.1 by tools/blender/bake_noise_reference.py.
const ref = JSON.parse(
  readFileSync(fileURLToPath(new URL("./fixtures/noise_reference.json", import.meta.url)), "utf8"),
)

const points: number[][] = ref.points
const ws: number[] = ref.w
const myids: number[] = ref.myid

const TOL = 1e-5
const maxErr: Record<string, number> = {}
function track(group: string, a: number, b: number): number {
  const e = Math.abs(a - b)
  maxErr[group] = Math.max(maxErr[group] ?? 0, e)
  return e
}

describe("blender noise parity", () => {
  it("jenkins hash sanity", () => {
    // Values are stable properties of lookup3 with Blender's init constant.
    expect(hash(0)).toBe(hash(0))
    expect(hash(1, 2)).not.toBe(hash(2, 1))
    expect(hash(-1)).toBe(hash(0xffffffff))
  })

  describe("noise texture", () => {
    for (const [ci, c] of (ref.noise as any[]).entries()) {
      const name = `#${ci} ${c.dimensions} ${c.type} norm=${c.normalize} detail=${c.detail} dist=${c.distortion}`
      it(name, () => {
        let worst = 0
        for (let i = 0; i < points.length; i++) {
          const params = {
            dimensions: c.dimensions as NoiseDimensions,
            type: c.type as NoiseType,
            normalize: c.normalize,
            vector: points[i],
            w: ws[i],
            scale: c.scale,
            detail: c.detail,
            roughness: c.roughness,
            lacunarity: c.lacunarity,
            offset: c.offset,
            gain: c.gain,
            distortion: c.distortion,
          }
          const out = noiseTexture(params)
          const fac = noiseTextureFac(params)
          // Relative tolerance for unnormalized fractals whose magnitude can be large.
          const scale = Math.max(1, Math.abs(c.fac[i]))
          worst = Math.max(worst, track("noise", out.fac, c.fac[i]) / scale)
          worst = Math.max(worst, track("noise", fac, c.fac[i]) / scale)
          for (let k = 0; k < 3; k++) {
            const s = Math.max(1, Math.abs(c.color[i][k]))
            worst = Math.max(worst, track("noise", out.color[k], c.color[i][k]) / s)
          }
        }
        expect(worst).toBeLessThan(TOL)
      })
    }
  })

  it("white noise texture", () => {
    for (const c of ref.white_noise as any[]) {
      for (let i = 0; i < points.length; i++) {
        const out = whiteNoiseTexture({ dimensions: c.dimensions, vector: points[i], w: ws[i] })
        expect(track("white", out.value, c.value[i])).toBe(0)
        for (let k = 0; k < 3; k++) expect(track("white", out.color[k], c.color[i][k])).toBe(0)
      }
    }
  })

  it("random value", () => {
    for (const c of ref.random_value as any[]) {
      for (let i = 0; i < points.length; i++) {
        // ID input: either the explicit "myid" attribute, or the index (no "id" attribute).
        const id = c.use_id ? myids[i] : i
        const expected = c.value[i]
        switch (c.data_type) {
          case "FLOAT":
            expect(track("random", randomValueFloat(c.min, c.max, id, c.seed), expected)).toBe(0)
            break
          case "INT":
            expect(randomValueInt(c.min, c.max, id, c.seed)).toBe(expected)
            break
          case "FLOAT_VECTOR": {
            const v = randomValueVector(c.min, c.max, id, c.seed)
            for (let k = 0; k < 3; k++) expect(track("random", v[k], expected[k])).toBe(0)
            break
          }
          case "BOOLEAN":
            expect(randomValueBool(c.probability, id, c.seed)).toBe(expected)
            break
        }
      }
    }
  })

  it("rng basics", () => {
    // Compare the limb-split LCG against a straightforward BigInt implementation of BLI_rand.hh.
    for (const seed of [0, 1, 123, 0x7fffffff, 0xffffffff, 5383843]) {
      const rng = new RandomNumberGenerator(seed)
      let x = (BigInt(seed >>> 0) << 16n) | 0x330en
      for (let i = 0; i < 200; i++) {
        x = (0x5deece66dn * x + 0xbn) & 0xffffffffffffn
        expect(rng.getUint32()).toBe(Number(x >> 17n))
      }
    }
    // lrand48 after srand48(0) (glibc): 366850414 = 0.170828036 * 2^31.
    expect(new RandomNumberGenerator(0).getUint32()).toBe(366850414)
    const r = new RandomNumberGenerator(123)
    for (let i = 0; i < 1000; i++) {
      const x = r.getFloat()
      expect(x).toBeGreaterThanOrEqual(0)
      expect(x).toBeLessThanOrEqual(1)
    }
  })

  describe("distribute points on faces (random)", () => {
    for (const [ci, c] of (ref.distribute as any[]).entries()) {
      it(`#${ci} ${c.mesh} density=${c.density ?? c.density_field} seed=${c.seed}`, () => {
        const verts: number[][] = c.verts.map((v: number[]) => v.map(Math.fround))
        const { cornerTris, cornerVerts } = meshCornerTris(verts, c.faces)
        let density: number | number[]
        if (c.density_field) {
          // density = (x + 2) * 8 evaluated per corner, clamped at 0.
          density = cornerVerts.map((v) =>
            Math.max(Math.fround(Math.fround(verts[v][0] + 2) * 8), 0),
          )
        } else {
          density = c.density
        }
        const out = distributePointsRandom(verts, cornerVerts, cornerTris, density, c.seed)
        expect(out.positions.length).toBe(c.positions.length)
        for (let i = 0; i < out.positions.length; i++) {
          for (let k = 0; k < 3; k++) {
            expect(track("distribute", out.positions[i][k], c.positions[i][k])).toBeLessThan(TOL)
          }
          expect(out.ids[i]).toBe(c.ids[i])
        }
      })
    }
  })

  it("report max errors", () => {
    console.log("max abs error per group:", JSON.stringify(maxErr))
  })
})
