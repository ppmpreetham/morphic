/**
 * Exact ports of Blender color utilities used by the Mix / Mix RGB, Color Ramp, curve mapping
 * (Float / RGB / Vector Curves), Gamma and Blackbody nodes. float32 via Math.fround (`f`).
 *
 * Sources: blenkernel/intern/material.cc (ramp_blend), blenlib/intern/math_color.cc,
 * blenkernel/intern/colorband.cc (BKE_colorband_evaluate), blenkernel/intern/key.cc
 * (key_curve_position_weights), blenkernel/intern/colortools.cc (curvemap_make_table,
 * BKE_curvemap_evaluateF), blenkernel/intern/curve.cc (forward differencing, correct_bezpart),
 * imbuf/intern/colormanagement.cc (blackbody).
 */
import type { Vec3 } from "../types"

const f = Math.fround
const FLT_EPSILON = 1.1920928955078125e-7

export type Color4 = [number, number, number, number]

/* ---- HSV / HSL ------------------------------------------------------------------------------- */

export function rgbToHsv(rIn: number, gIn: number, bIn: number): Vec3 {
  let r = f(rIn)
  let g = f(gIn)
  let b = f(bIn)
  let k = 0
  if (g < b) {
    const t = g
    g = b
    b = t
    k = -1
  }
  let minGB = b
  if (r < g) {
    const t = r
    r = g
    g = t
    k = f(f(-2 / 6) - k)
    minGB = Math.min(g, b)
  }
  const chroma = f(r - minGB)
  const h = Math.abs(f(k + f(f(g - b) / f(f(6 * chroma) + 1e-20))))
  const s = f(chroma / f(r + 1e-20))
  return [h, s, r]
}

export function hsvToRgb(h: number, s: number, v: number): Vec3 {
  const clamp01 = (x: number) => Math.min(Math.max(x, 0), 1)
  const nr = clamp01(f(Math.abs(f(f(h * 6) - 3)) - 1))
  const ng = clamp01(f(2 - Math.abs(f(f(h * 6) - 2))))
  const nb = clamp01(f(2 - Math.abs(f(f(h * 6) - 4))))
  return [
    f(f(f(f(nr - 1) * s) + 1) * v),
    f(f(f(f(ng - 1) * s) + 1) * v),
    f(f(f(f(nb - 1) * s) + 1) * v),
  ]
}

export function rgbToHsl(rIn: number, gIn: number, bIn: number): Vec3 {
  const r = f(rIn)
  const g = f(gIn)
  const b = f(bIn)
  const cmax = Math.max(r, g, b)
  const cmin = Math.min(r, g, b)
  let h: number
  let s: number
  const l = Math.min(1, f(f(cmax + cmin) / 2))
  if (cmax === cmin) {
    h = 0
    s = 0
  } else {
    const d = f(cmax - cmin)
    s = l > 0.5 ? f(d / f(f(2 - cmax) - cmin)) : f(d / f(cmax + cmin))
    if (cmax === r) {
      h = f(f(f(g - b) / d) + (g < b ? 6 : 0))
    } else if (cmax === g) {
      h = f(f(f(b - r) / d) + 2)
    } else {
      h = f(f(f(r - g) / d) + 4)
    }
  }
  h = f(h / 6)
  return [h, s, l]
}

export function hslToRgb(h: number, s: number, l: number): Vec3 {
  const clamp01 = (x: number) => Math.min(Math.max(x, 0), 1)
  const nr = clamp01(f(Math.abs(f(f(h * 6) - 3)) - 1))
  const ng = clamp01(f(2 - Math.abs(f(f(h * 6) - 2))))
  const nb = clamp01(f(2 - Math.abs(f(f(h * 6) - 4))))
  const chroma = f(f(1 - Math.abs(f(f(2 * l) - 1))) * s)
  return [f(f(f(nr - 0.5) * chroma) + l), f(f(f(ng - 0.5) * chroma) + l), f(f(f(nb - 0.5) * chroma) + l)]
}

/* ---- ramp_blend (Mix Color / Mix RGB) -------------------------------------------------------- */

/** Applies Blender's ramp_blend in place: r_col = blend(r_col, col, fac). Alpha only for MIX. */
export function rampBlend(type: string, rCol: Color4, facIn: number, col: Color4): Color4 {
  const fac = f(facIn)
  const facm = f(1 - fac)
  const r = rCol.map(f) as Color4
  const c = col.map(f) as Color4
  switch (type) {
    case "MIX":
      for (let i = 0; i < 4; i += 1) r[i] = f(f(facm * r[i]) + f(fac * c[i]))
      break
    case "ADD":
      for (let i = 0; i < 3; i += 1) r[i] = f(r[i] + f(fac * c[i]))
      break
    case "MULTIPLY":
      for (let i = 0; i < 3; i += 1) r[i] = f(r[i] * f(facm + f(fac * c[i])))
      break
    case "SCREEN":
      for (let i = 0; i < 3; i += 1) r[i] = f(1 - f(f(facm + f(fac * f(1 - c[i]))) * f(1 - r[i])))
      break
    case "OVERLAY":
      for (let i = 0; i < 3; i += 1) {
        if (r[i] < 0.5) {
          r[i] = f(r[i] * f(facm + f(f(2 * fac) * c[i])))
        } else {
          r[i] = f(1 - f(f(facm + f(f(2 * fac) * f(1 - c[i]))) * f(1 - r[i])))
        }
      }
      break
    case "SUBTRACT":
      for (let i = 0; i < 3; i += 1) r[i] = f(r[i] - f(fac * c[i]))
      break
    case "DIVIDE":
      for (let i = 0; i < 3; i += 1) {
        if (c[i] !== 0) r[i] = f(f(facm * r[i]) + f(f(fac * r[i]) / c[i]))
      }
      break
    case "DIFFERENCE":
      for (let i = 0; i < 3; i += 1) r[i] = f(f(facm * r[i]) + f(fac * Math.abs(f(r[i] - c[i]))))
      break
    case "EXCLUSION":
      for (let i = 0; i < 3; i += 1) {
        r[i] = Math.max(f(f(facm * r[i]) + f(fac * f(f(r[i] + c[i]) - f(f(2 * r[i]) * c[i])))), 0)
      }
      break
    case "DARKEN":
      for (let i = 0; i < 3; i += 1) r[i] = f(f(Math.min(r[i], c[i]) * fac) + f(r[i] * facm))
      break
    case "LIGHTEN":
      for (let i = 0; i < 3; i += 1) r[i] = f(f(Math.max(r[i], c[i]) * fac) + f(r[i] * facm))
      break
    case "DODGE":
      for (let i = 0; i < 3; i += 1) {
        if (r[i] !== 0) {
          let tmp = f(1 - f(fac * c[i]))
          if (tmp <= 0) {
            r[i] = 1
          } else if ((tmp = f(r[i] / tmp)) > 1) {
            r[i] = 1
          } else {
            r[i] = tmp
          }
        }
      }
      break
    case "BURN":
      for (let i = 0; i < 3; i += 1) {
        let tmp = f(facm + f(fac * c[i]))
        if (tmp <= 0) {
          r[i] = 0
        } else if ((tmp = f(1 - f(f(1 - r[i]) / tmp))) < 0) {
          r[i] = 0
        } else if (tmp > 1) {
          r[i] = 1
        } else {
          r[i] = tmp
        }
      }
      break
    case "HUE": {
      const colHsv = rgbToHsv(c[0], c[1], c[2])
      if (colHsv[1] !== 0) {
        const rHsv = rgbToHsv(r[0], r[1], r[2])
        const tmp = hsvToRgb(colHsv[0], rHsv[1], rHsv[2])
        for (let i = 0; i < 3; i += 1) r[i] = f(f(facm * r[i]) + f(fac * tmp[i]))
      }
      break
    }
    case "SATURATION": {
      const rHsv = rgbToHsv(r[0], r[1], r[2])
      if (rHsv[1] !== 0) {
        const colHsv = rgbToHsv(c[0], c[1], c[2])
        const rgb = hsvToRgb(rHsv[0], f(f(facm * rHsv[1]) + f(fac * colHsv[1])), rHsv[2])
        r[0] = rgb[0]
        r[1] = rgb[1]
        r[2] = rgb[2]
      }
      break
    }
    case "VALUE": {
      const rHsv = rgbToHsv(r[0], r[1], r[2])
      const colHsv = rgbToHsv(c[0], c[1], c[2])
      const rgb = hsvToRgb(rHsv[0], rHsv[1], f(f(facm * rHsv[2]) + f(fac * colHsv[2])))
      r[0] = rgb[0]
      r[1] = rgb[1]
      r[2] = rgb[2]
      break
    }
    case "COLOR": {
      const colHsv = rgbToHsv(c[0], c[1], c[2])
      if (colHsv[1] !== 0) {
        const rHsv = rgbToHsv(r[0], r[1], r[2])
        const tmp = hsvToRgb(colHsv[0], colHsv[1], rHsv[2])
        for (let i = 0; i < 3; i += 1) r[i] = f(f(facm * r[i]) + f(fac * tmp[i]))
      }
      break
    }
    case "SOFT_LIGHT": {
      for (let i = 0; i < 3; i += 1) {
        const scr = f(1 - f(f(1 - c[i]) * f(1 - r[i])))
        r[i] = f(f(facm * r[i]) + f(fac * f(f(f(f(1 - r[i]) * c[i]) * r[i]) + f(r[i] * scr))))
      }
      break
    }
    case "LINEAR_LIGHT":
      for (let i = 0; i < 3; i += 1) {
        if (c[i] > 0.5) {
          r[i] = f(r[i] + f(fac * f(2 * f(c[i] - 0.5))))
        } else {
          r[i] = f(r[i] + f(fac * f(f(2 * c[i]) - 1)))
        }
      }
      break
    default:
      break
  }
  return r
}

/* ---- Luminance / Blackbody / Gamma ----------------------------------------------------------- */

/** IMB_colormanagement_get_luminance with the default (Rec.709) OCIO luma coefficients. */
export function luminance(c: readonly number[]) {
  return f(f(f(f(0.2126) * f(c[0])) + f(f(0.7152) * f(c[1]))) + f(f(0.0722) * f(c[2])))
}

const BLACKBODY_R = [
  [1.61919106e3, -2.05010916e-3, 5.02995757],
  [2.48845471e3, -1.11330907e-3, 3.22621544],
  [3.34143193e3, -4.86551192e-4, 1.76486769],
  [4.09461742e3, -1.27446582e-4, 7.25731635e-1],
  [4.67028036e3, 2.91258199e-5, 1.26703442e-1],
  [4.59509185e3, 2.87495649e-5, 1.5034502e-1],
  [3.7871745e3, 9.35907826e-6, 3.99075871e-1],
].map((row) => row.map(f))
const BLACKBODY_G = [
  [-4.88999748e2, 6.04330754e-4, -7.55807526e-2],
  [-7.55994277e2, 3.16730098e-4, 4.78306139e-1],
  [-1.02363977e3, 1.2022347e-4, 9.36662319e-1],
  [-1.26571316e3, 4.87340896e-6, 1.27054498],
  [-1.42529332e3, -4.01150431e-5, 1.43972784],
  [-1.17554822e3, -2.16378048e-5, 1.30408023],
  [-5.00799571e2, -4.59832026e-6, 1.09098763],
].map((row) => row.map(f))
const BLACKBODY_B = [
  [5.96945309e-11, -4.85742887e-8, -9.70622247e-5, -4.07936148e-3],
  [2.40430366e-11, 5.55021075e-8, -1.98503712e-4, 2.89312858e-2],
  [-1.40949732e-11, 1.89878968e-7, -3.56632824e-4, 9.10767778e-2],
  [-3.61460868e-11, 2.84822009e-7, -4.93211319e-4, 1.5672344e-1],
  [-1.97075738e-11, 1.75359352e-7, -2.50542825e-4, -2.22783266e-2],
  [-1.61997957e-13, -1.64216008e-8, 3.86216271e-4, -7.38077418e-1],
  [6.72650283e-13, -2.73078809e-8, 4.24098264e-4, -7.52335691e-1],
].map((row) => row.map(f))

/** IMB_colormanagement_blackbody_temperature_to_rgb (scene linear == Rec.709, clamped >= 0). */
export function blackbody(tIn: number): Vec3 {
  const t = f(tIn)
  let rgb: Vec3
  if (t >= 12000) {
    rgb = [f(0.8262954810464208), f(0.9945080501520986), f(1.566307710274283)]
  } else if (t < 800) {
    rgb = [f(5.413294490189271), f(-0.20319390035873933), f(-0.0822535242887164)]
  } else {
    const i =
      t >= 6365 ? 6 : t >= 3315 ? 5 : t >= 1902 ? 4 : t >= 1449 ? 3 : t >= 1167 ? 2 : t >= 965 ? 1 : 0
    const r = BLACKBODY_R[i]
    const g = BLACKBODY_G[i]
    const b = BLACKBODY_B[i]
    const tInv = f(1 / t)
    rgb = [
      f(f(f(r[0] * tInv) + f(r[1] * t)) + r[2]),
      f(f(f(g[0] * tInv) + f(g[1] * t)) + g[2]),
      f(f(f(f(f(f(b[0] * t) + b[1]) * t) + b[2]) * t) + b[3]),
    ]
  }
  return [Math.max(rgb[0], 0), Math.max(rgb[1], 0), Math.max(rgb[2], 0)]
}

/** math::safe_pow as used by the Gamma node. */
export function gammaColor(color: readonly number[], gammaIn: number): Vec3 {
  const gamma = f(gammaIn)
  const pow = (x: number) => {
    x = f(x)
    return x < 0 || (x === 0 && gamma <= 0) ? x : f(Math.pow(x, gamma))
  }
  return [pow(color[0]), pow(color[1]), pow(color[2])]
}

/* ---- Color Ramp (BKE_colorband_evaluate) ----------------------------------------------------- */

export interface ColorRampData {
  interpolation?: string
  hue_interpolation?: string
  color_mode?: string
  elements?: Array<{ position: number; color: number[] }>
}

interface CBData {
  r: number
  g: number
  b: number
  a: number
  pos: number
}

function keyCurvePositionWeights(t: number, type: "CARDINAL" | "BSPLINE"): number[] {
  const t2 = f(t * t)
  const t3 = f(t2 * t)
  if (type === "CARDINAL") {
    const fc = f(0.71)
    return [
      f(f(f(-fc * t3) + f(f(2 * fc) * t2)) - f(fc * t)),
      f(f(f(f(2 - fc) * t3) + f(f(fc - 3) * t2)) + 1),
      f(f(f(f(fc - 2) * t3) + f(f(3 - f(2 * fc)) * t2)) + f(fc * t)),
      f(f(fc * t3) - f(fc * t2)),
    ]
  }
  const s6 = f(0.16666666)
  const s23 = f(0.66666666)
  return [
    f(f(f(f(-s6 * t3) + f(0.5 * t2)) - f(0.5 * t)) + s6),
    f(f(f(0.5 * t3) - t2) + s23),
    f(f(f(f(-0.5 * t3) + f(0.5 * t2)) + f(0.5 * t)) + s6),
    f(s6 * t3),
  ]
}

function hueInterp(ipotypeHue: string, mfac: number, fac: number, h1In: number, h2In: number) {
  const hueMod = (h: number) => (h < 1 ? h : f(h - 1))
  const interp = (a: number, b: number) => f(f(mfac * a) + f(fac * b))
  const h1 = hueMod(h1In)
  const h2 = hueMod(h2In)
  let mode = 0
  switch (ipotypeHue) {
    case "NEAR":
      if (h1 < h2 && f(h2 - h1) > 0.5) mode = 1
      else if (h1 > h2 && f(h2 - h1) < -0.5) mode = 2
      break
    case "FAR":
      if (h1 === h2) mode = 1
      else if (h1 < h2 && f(h2 - h1) < 0.5) mode = 1
      else if (h1 > h2 && f(h2 - h1) > -0.5) mode = 2
      break
    case "CCW":
      if (h1 > h2) mode = 2
      break
    case "CW":
      if (h1 < h2) mode = 1
      break
    default:
      break
  }
  switch (mode) {
    case 1:
      return hueMod(interp(f(h1 + 1), h2))
    case 2:
      return hueMod(interp(h1, f(h2 + 1)))
    default:
      return interp(h1, h2)
  }
}

export function colorRampEvaluate(ramp: ColorRampData | undefined, inValue: number): Color4 {
  const elements = [...(ramp?.elements ?? [])]
    .map((element) => ({
      r: f(element.color[0] ?? 0),
      g: f(element.color[1] ?? 0),
      b: f(element.color[2] ?? 0),
      a: f(element.color[3] ?? 1),
      pos: f(element.position),
    }))
    .sort((x, y) => x.pos - y.pos)
  const tot = elements.length
  if (tot === 0) {
    return [0, 0, 0, 0]
  }
  const value = f(inValue)
  const colorMode = ramp?.color_mode ?? "RGB"
  const ipotype = colorMode === "RGB" ? (ramp?.interpolation ?? "LINEAR") : "LINEAR"
  const simple = ipotype === "LINEAR" || ipotype === "EASE" || ipotype === "CONSTANT"
  const out = (c: CBData): Color4 => [c.r, c.g, c.b, c.a]

  if (tot === 1) {
    return out(elements[0])
  }
  if (value <= elements[0].pos && simple) {
    return out(elements[0])
  }
  let a = 0
  for (; a < tot; a += 1) {
    if (elements[a].pos > value) break
  }
  let cbd1: CBData
  let cbd2: CBData
  if (a === tot) {
    cbd2 = elements[a - 1]
    cbd1 = { ...cbd2, pos: 1 }
  } else if (a === 0) {
    cbd1 = elements[0]
    cbd2 = { ...cbd1, pos: 0 }
  } else {
    cbd1 = elements[a]
    cbd2 = elements[a - 1]
  }
  if (a === tot && simple) {
    return out(cbd2)
  }
  if (ipotype === "CONSTANT") {
    return out(cbd2)
  }
  let fac: number
  if (cbd2.pos !== cbd1.pos) {
    fac = f(f(value - cbd1.pos) / f(cbd2.pos - cbd1.pos))
  } else {
    fac = a !== tot ? 0 : 1
  }
  if (ipotype === "B_SPLINE" || ipotype === "CARDINAL") {
    // Interpolate from right to left: 3 2 1 0. cbd0 / cbd3 are neighbours in the element array.
    const cbd0 = a >= tot - 1 ? cbd1 : elements[a + 1]
    const cbd3 = a < 2 ? cbd2 : elements[a - 2]
    fac = Math.min(Math.max(fac, 0), 1)
    const t = keyCurvePositionWeights(fac, ipotype === "CARDINAL" ? "CARDINAL" : "BSPLINE")
    const channel = (key: "r" | "g" | "b" | "a") =>
      Math.min(
        Math.max(
          f(f(f(f(t[3] * cbd3[key]) + f(t[2] * cbd2[key])) + f(t[1] * cbd1[key])) + f(t[0] * cbd0[key])),
          0,
        ),
        1,
      )
    return [channel("r"), channel("g"), channel("b"), channel("a")]
  }
  if (ipotype === "EASE") {
    const fac2 = f(fac * fac)
    fac = f(f(3 * fac2) - f(f(2 * fac2) * fac))
  }
  const mfac = f(1 - fac)
  const lerp = (x: number, y: number) => f(f(mfac * x) + f(fac * y))
  const hue = ramp?.hue_interpolation ?? "NEAR"
  if (colorMode === "HSV" || colorMode === "HSL") {
    const toSpace = colorMode === "HSV" ? rgbToHsv : rgbToHsl
    const fromSpace = colorMode === "HSV" ? hsvToRgb : hslToRgb
    const col1 = toSpace(cbd1.r, cbd1.g, cbd1.b)
    const col2 = toSpace(cbd2.r, cbd2.g, cbd2.b)
    const h = hueInterp(hue, mfac, fac, col1[0], col2[0])
    const rgb = fromSpace(h, lerp(col1[1], col2[1]), lerp(col1[2], col2[2]))
    return [rgb[0], rgb[1], rgb[2], lerp(cbd1.a, cbd2.a)]
  }
  return [lerp(cbd1.r, cbd2.r), lerp(cbd1.g, cbd2.g), lerp(cbd1.b, cbd2.b), lerp(cbd1.a, cbd2.a)]
}

/* ---- Curve mapping (colortools.cc) ----------------------------------------------------------- */

export interface CurveMappingData {
  clip_min_x?: number
  clip_min_y?: number
  clip_max_x?: number
  clip_max_y?: number
  use_clip?: boolean
  extend?: string
  curves?: Array<{ points: Array<{ location: number[]; handle_type?: string }> }>
}

const CM_RESOL = 32
const CM_TABLE = 256
const CM_TABLEDIV = f(1 / 256)

type HandleType = "AUTO" | "AUTO_ANIM" | "VECT"

interface BezTriple {
  vec: [number[], number[], number[]]
  h1: HandleType
  h2: HandleType
}

function calchandleCurvemap(bezt: BezTriple, prev: BezTriple | null, next: BezTriple | null) {
  const p2 = bezt.vec[1]
  let p1: number[]
  let p3: number[]
  if (prev === null) {
    const nextPoint = next!.vec[1]
    p1 = [f(f(2 * p2[0]) - nextPoint[0]), f(f(2 * p2[1]) - nextPoint[1])]
  } else {
    p1 = prev.vec[1]
  }
  if (next === null) {
    const prevPoint = prev!.vec[1]
    p3 = [f(f(2 * p2[0]) - prevPoint[0]), f(f(2 * p2[1]) - prevPoint[1])]
  } else {
    p3 = next.vec[1]
  }
  const dvecA = [f(p2[0] - p1[0]), f(p2[1] - p1[1])]
  const dvecB = [f(p3[0] - p2[0]), f(p3[1] - p2[1])]
  let lenA = f(Math.hypot(dvecA[0], dvecA[1]))
  let lenB = f(Math.hypot(dvecB[0], dvecB[1]))
  if (lenA === 0) lenA = 1
  if (lenB === 0) lenB = 1

  const isAuto = (h: HandleType) => h === "AUTO" || h === "AUTO_ANIM"
  if (isAuto(bezt.h1) || isAuto(bezt.h2)) {
    const tvec = [f(f(dvecB[0] / lenB) + f(dvecA[0] / lenA)), f(f(dvecB[1] / lenB) + f(dvecA[1] / lenA))]
    const len = f(f(Math.hypot(tvec[0], tvec[1])) * f(2.5614))
    if (len !== 0) {
      if (isAuto(bezt.h1)) {
        lenA = f(lenA / len)
        bezt.vec[0][0] = f(p2[0] + f(tvec[0] * -lenA))
        bezt.vec[0][1] = f(p2[1] + f(tvec[1] * -lenA))
        if (bezt.h1 === "AUTO_ANIM" && next && prev) {
          const ydiff1 = f(prev.vec[1][1] - bezt.vec[1][1])
          const ydiff2 = f(next.vec[1][1] - bezt.vec[1][1])
          if ((ydiff1 <= 0 && ydiff2 <= 0) || (ydiff1 >= 0 && ydiff2 >= 0)) {
            bezt.vec[0][1] = bezt.vec[1][1]
          } else if (ydiff1 <= 0) {
            bezt.vec[0][1] = Math.max(prev.vec[1][1], bezt.vec[0][1])
          } else {
            bezt.vec[0][1] = Math.min(prev.vec[1][1], bezt.vec[0][1])
          }
        }
      }
      if (isAuto(bezt.h2)) {
        lenB = f(lenB / len)
        bezt.vec[2][0] = f(p2[0] + f(tvec[0] * lenB))
        bezt.vec[2][1] = f(p2[1] + f(tvec[1] * lenB))
        if (bezt.h2 === "AUTO_ANIM" && next && prev) {
          const ydiff1 = f(prev.vec[1][1] - bezt.vec[1][1])
          const ydiff2 = f(next.vec[1][1] - bezt.vec[1][1])
          if ((ydiff1 <= 0 && ydiff2 <= 0) || (ydiff1 >= 0 && ydiff2 >= 0)) {
            bezt.vec[2][1] = bezt.vec[1][1]
          } else if (ydiff1 <= 0) {
            bezt.vec[2][1] = Math.min(next.vec[1][1], bezt.vec[2][1])
          } else {
            bezt.vec[2][1] = Math.max(next.vec[1][1], bezt.vec[2][1])
          }
        }
      }
    }
  }
  if (bezt.h1 === "VECT") {
    bezt.vec[0][0] = f(p2[0] + f(dvecA[0] * f(-1 / 3)))
    bezt.vec[0][1] = f(p2[1] + f(dvecA[1] * f(-1 / 3)))
  }
  if (bezt.h2 === "VECT") {
    bezt.vec[2][0] = f(p2[0] + f(dvecB[0] * f(1 / 3)))
    bezt.vec[2][1] = f(p2[1] + f(dvecB[1] * f(1 / 3)))
  }
}

function correctBezpart(v1: number[], v2: number[], v3: number[], v4: number[]) {
  const h1 = [f(v1[0] - v2[0]), f(v1[1] - v2[1])]
  const h2 = [f(v4[0] - v3[0]), f(v4[1] - v3[1])]
  const len = f(v4[0] - v1[0])
  const len1 = Math.abs(h1[0])
  const len2 = Math.abs(h2[0])
  if (f(len1 + len2) === 0) return
  if (f(len1 + len2) > len) {
    const fac = f(len / f(len1 + len2))
    v2[0] = f(v1[0] - f(fac * h1[0]))
    v2[1] = f(v1[1] - f(fac * h1[1]))
    v3[0] = f(v4[0] - f(fac * h2[0]))
    v3[1] = f(v4[1] - f(fac * h2[1]))
  }
}

function forwardDiffBezier(q0: number, q1: number, q2: number, q3: number, out: number[], offset: number, it: number) {
  let fl = f(it)
  const rt0 = q0
  const rt1 = f(f(3 * f(q1 - q0)) / fl)
  fl = f(fl * fl)
  const rt2 = f(f(3 * f(f(q0 - f(2 * q1)) + q2)) / fl)
  fl = f(fl * it)
  const rt3 = f(f(f(q3 - q0) + f(3 * f(q1 - q2))) / fl)
  let a0 = rt0
  let a1 = f(f(rt1 + rt2) + rt3)
  let a2 = f(f(2 * rt2) + f(6 * rt3))
  const a3 = f(6 * rt3)
  for (let a = 0; a <= it; a += 1) {
    out[offset + a * 2] = a0
    a0 = f(a0 + a1)
    a1 = f(a1 + a2)
    a2 = f(a2 + a3)
  }
}

interface CurveMapTable {
  mintable: number
  maxtable: number
  range: number
  extIn: [number, number]
  extOut: [number, number]
  table: Array<[number, number]>
}

export class CurveMapping {
  private readonly extrapolate: boolean
  private readonly clip: boolean
  private readonly clipr: { xmin: number; xmax: number; ymin: number; ymax: number }
  private readonly tables: CurveMapTable[]

  constructor(data: CurveMappingData | undefined, defaultCurves: number, defaultClip: [number, number, number, number]) {
    this.extrapolate = (data?.extend ?? "EXTRAPOLATED") === "EXTRAPOLATED"
    this.clip = data?.use_clip ?? true
    this.clipr = {
      xmin: f(data?.clip_min_x ?? defaultClip[0]),
      ymin: f(data?.clip_min_y ?? defaultClip[1]),
      xmax: f(data?.clip_max_x ?? defaultClip[2]),
      ymax: f(data?.clip_max_y ?? defaultClip[3]),
    }
    const curves = data?.curves ?? []
    this.tables = []
    for (let i = 0; i < Math.max(curves.length, defaultCurves); i += 1) {
      const points =
        curves[i]?.points ??
        [
          { location: [defaultClip[0], defaultClip[1]], handle_type: "AUTO" },
          { location: [defaultClip[2], defaultClip[3]], handle_type: "AUTO" },
        ]
      this.tables.push(this.makeTable(points))
    }
  }

  private calcExtend(cuma: Pick<CurveMapTable, "extIn" | "extOut">, x: number, first: number[], last: number[]) {
    if (x <= first[0]) {
      if (!this.extrapolate) return first[1]
      if (cuma.extIn[0] === 0) return f(first[1] + f(cuma.extIn[1] * 10000))
      return f(first[1] + f(f(cuma.extIn[1] * f(x - first[0])) / cuma.extIn[0]))
    }
    if (x >= last[0]) {
      if (!this.extrapolate) return last[1]
      if (cuma.extOut[0] === 0) return f(last[1] - f(cuma.extOut[1] * 10000))
      return f(last[1] + f(f(cuma.extOut[1] * f(x - last[0])) / cuma.extOut[0]))
    }
    return 0
  }

  private makeTable(points: Array<{ location: number[]; handle_type?: string }>): CurveMapTable {
    let mintable = this.clipr.xmin
    let maxtable = this.clipr.xmax
    const totpoint = Math.max(points.length, 2)
    const bezt: BezTriple[] = []
    if (points.length >= 2) {
      for (const point of points) {
        const x = f(point.location[0])
        const y = f(point.location[1])
        mintable = Math.min(mintable, x)
        maxtable = Math.max(maxtable, x)
        const handle: HandleType =
          point.handle_type === "VECTOR" ? "VECT" : point.handle_type === "AUTO_CLAMPED" ? "AUTO_ANIM" : "AUTO"
        bezt.push({ vec: [[0, 0, 0], [x, y, 0], [0, 0, 0]], h1: handle, h2: handle })
      }
    } else {
      mintable = 0
      maxtable = 0
      for (let i = 0; i < 2; i += 1) bezt.push({ vec: [[0, 0, 0], [0, 0, 0], [0, 0, 0]], h1: "AUTO", h2: "AUTO" })
    }
    const tableRange = f(maxtable - mintable)

    let prev: BezTriple | null = null
    for (let a = 0; a < totpoint; a += 1) {
      const next = a !== totpoint - 1 ? bezt[a + 1] : null
      calchandleCurvemap(bezt[a], prev, next)
      prev = bezt[a]
    }

    if (totpoint > 2) {
      const len3 = (v: number[]) => f(Math.sqrt(f(f(f(v[0] * v[0]) + f(v[1] * v[1])) + f(v[2] * v[2]))))
      if (bezt[0].h2 === "AUTO") {
        const b0 = bezt[0]
        const hlen = len3([f(b0.vec[1][0] - b0.vec[2][0]), f(b0.vec[1][1] - b0.vec[2][1]), 0])
        const vec = [...bezt[1].vec[0]]
        vec[0] = Math.max(vec[0], b0.vec[1][0])
        vec[0] = f(vec[0] - b0.vec[1][0])
        vec[1] = f(vec[1] - b0.vec[1][1])
        vec[2] = f(vec[2] - b0.vec[1][2])
        const nlen = len3(vec)
        if (nlen > FLT_EPSILON) {
          const s = f(hlen / nlen)
          for (let i = 0; i < 3; i += 1) vec[i] = f(vec[i] * s)
          for (let i = 0; i < 3; i += 1) {
            b0.vec[2][i] = f(vec[i] + b0.vec[1][i])
            b0.vec[0][i] = f(b0.vec[1][i] - vec[i])
          }
        }
      }
      const a = totpoint - 1
      if (bezt[a].h2 === "AUTO") {
        const ba = bezt[a]
        const hlen = len3([f(ba.vec[1][0] - ba.vec[0][0]), f(ba.vec[1][1] - ba.vec[0][1]), 0])
        const vec = [...bezt[a - 1].vec[2]]
        vec[0] = Math.min(vec[0], ba.vec[1][0])
        vec[0] = f(vec[0] - ba.vec[1][0])
        vec[1] = f(vec[1] - ba.vec[1][1])
        vec[2] = f(vec[2] - ba.vec[1][2])
        const nlen = len3(vec)
        if (nlen > FLT_EPSILON) {
          const s = f(hlen / nlen)
          for (let i = 0; i < 3; i += 1) vec[i] = f(vec[i] * s)
          for (let i = 0; i < 3; i += 1) {
            ba.vec[0][i] = f(vec[i] + ba.vec[1][i])
            ba.vec[2][i] = f(ba.vec[1][i] - vec[i])
          }
        }
      }
    }

    const total = (totpoint - 1) * CM_RESOL
    const allpoints = new Array<number>(total * 2).fill(0)
    for (let a = 0; a < totpoint - 1; a += 1) {
      const start = bezt[a].vec
      const end = bezt[a + 1].vec
      correctBezpart(start[1], start[2], end[0], end[1])
      const offset = a * 2 * CM_RESOL
      forwardDiffBezier(start[1][0], start[2][0], end[0][0], end[1][0], allpoints, offset, CM_RESOL - 1)
      forwardDiffBezier(start[1][1], start[2][1], end[0][1], end[1][1], allpoints, offset + 1, CM_RESOL - 1)
    }

    const extIn: [number, number] = [f(bezt[0].vec[0][0] - bezt[0].vec[1][0]), f(bezt[0].vec[0][1] - bezt[0].vec[1][1])]
    const extInRange = f(Math.sqrt(f(f(extIn[0] * extIn[0]) + f(extIn[1] * extIn[1]))))
    extIn[0] = f(extIn[0] / extInRange)
    extIn[1] = f(extIn[1] / extInRange)
    const last = bezt[totpoint - 1]
    const extOut: [number, number] = [f(last.vec[1][0] - last.vec[2][0]), f(last.vec[1][1] - last.vec[2][1])]
    const extOutRange = f(Math.sqrt(f(f(extOut[0] * extOut[0]) + f(extOut[1] * extOut[1]))))
    extOut[0] = f(extOut[0] / extOutRange)
    extOut[1] = f(extOut[1] / extOutRange)

    const range = f(CM_TABLEDIV * tableRange)
    const lastIndex = total - 1
    const firstpoint = [allpoints[0], allpoints[1]]
    const lastpoint = [allpoints[lastIndex * 2], allpoints[lastIndex * 2 + 1]]
    const table: Array<[number, number]> = []
    let p = 0
    for (let a = 0; a <= CM_TABLE; a += 1) {
      const curX = f(mintable + f(range * a))
      while (curX >= allpoints[p * 2] && p !== lastIndex) p += 1
      let y: number
      if (p === 0 || (p === lastIndex && curX >= allpoints[p * 2])) {
        if (Math.abs(f(curX - allpoints[p * 2])) <= 1e-6) {
          y = allpoints[p * 2 + 1]
        } else {
          y = this.calcExtend({ extIn, extOut }, curX, firstpoint, lastpoint)
        }
      } else {
        let fac1 = f(allpoints[p * 2] - allpoints[p * 2 - 2])
        const fac2 = f(allpoints[p * 2] - curX)
        fac1 = fac1 > FLT_EPSILON ? f(fac2 / fac1) : 0
        y = f(f(fac1 * allpoints[p * 2 - 1]) + f(f(1 - fac1) * allpoints[p * 2 + 1]))
      }
      table.push([curX, y])
    }
    return { mintable, maxtable, range: f(1 / range), extIn, extOut, table }
  }

  /** BKE_curvemap_evaluateF (no clipping). */
  evaluateCurve(index: number, valueIn: number) {
    const cuma = this.tables[index]
    if (!cuma) return f(valueIn)
    const value = f(valueIn)
    let fi = f(f(value - cuma.mintable) * cuma.range)
    const i = Math.trunc(fi)
    if (fi < 0 || fi > CM_TABLE) {
      return this.calcExtend(cuma, value, cuma.table[0], cuma.table[CM_TABLE])
    }
    if (i < 0) return cuma.table[0][1]
    if (i >= CM_TABLE) return cuma.table[CM_TABLE][1]
    fi = f(fi - i)
    return f(f(f(1 - fi) * cuma.table[i][1]) + f(fi * cuma.table[i + 1][1]))
  }

  /** BKE_curvemapping_evaluateF (with CUMA_DO_CLIP clamping). */
  evaluateClipped(index: number, value: number) {
    let result = this.evaluateCurve(index, value)
    if (this.clip) {
      if (result < this.clipr.ymin) result = this.clipr.ymin
      else if (result > this.clipr.ymax) result = this.clipr.ymax
    }
    return result
  }
}
