/**
 * Images for Image Info / Image Texture, from the scene descriptor's `images` (written by
 * tools/blender/gn_scene.py). Port of node_geo_image_info.cc and node_geo_image_texture.cc.
 *
 * Blender samples a float RGBA buffer. Float images (and byte images Blender has already
 * converted) ship that buffer directly; byte images ship raw bytes, converted here like
 * IMB_float_from_byte: byte / 255, color space -> scene linear, premultiplied unless the
 * alpha is channel packed.
 */

export interface SceneImagePayload {
  width: number
  height: number
  /** ImBuf planes: 32 / 16 mean the image has alpha. */
  planes: number
  is_float: boolean
  alpha_mode: "STRAIGHT" | "PREMUL" | "CHANNEL_PACKED" | "NONE"
  colorspace: string
  is_data: boolean
  source: string
  frame_count: number
  fps: number
  pixels_u8?: string
  pixels_f32?: string
}

export interface SampledImage {
  payload: SceneImagePayload
  width: number
  height: number
  /** Linear RGBA floats, row by row from the bottom. Null when the pixels weren't exported. */
  pixels: Float32Array | null
}

function decodeBase64(text: string): Uint8Array {
  if (typeof atob === "function") {
    const binary = atob(text)
    const bytes = new Uint8Array(binary.length)
    for (let i = 0; i < binary.length; i += 1) bytes[i] = binary.charCodeAt(i)
    return bytes
  }
  const nodeBuffer = (globalThis as { Buffer?: { from(t: string, e: string): Uint8Array } }).Buffer
  return nodeBuffer ? new Uint8Array(nodeBuffer.from(text, "base64")) : new Uint8Array(0)
}

/** sRGB EOTF (the OCIO "sRGB" display transform Blender uses for byte images). */
function srgbToLinear(c: number) {
  return c < 0.04045 ? (c < 0 ? 0 : c * (1 / 12.92)) : Math.pow((c + 0.055) * (1 / 1.055), 2.4)
}

const LINEAR_SPACES = new Set(["Linear Rec.709", "Linear", "Linear CIE-XYZ E", "Non-Color", "Raw", "Generic Data"])

const cache = new WeakMap<SceneImagePayload, SampledImage>()

export function sampledImage(payload: SceneImagePayload): SampledImage {
  const cached = cache.get(payload)
  if (cached) return cached
  const count = payload.width * payload.height
  let pixels: Float32Array | null = null
  if (payload.pixels_f32) {
    const bytes = decodeBase64(payload.pixels_f32)
    pixels = new Float32Array(bytes.buffer, bytes.byteOffset, Math.min(count * 4, bytes.byteLength >> 2)).slice()
  } else if (payload.pixels_u8) {
    const bytes = decodeBase64(payload.pixels_u8)
    pixels = new Float32Array(count * 4)
    const toLinear = !payload.is_data && !LINEAR_SPACES.has(payload.colorspace)
    const premultiply = payload.alpha_mode !== "CHANNEL_PACKED"
    for (let i = 0; i < count; i += 1) {
      const o = i * 4
      const a = bytes[o + 3] / 255
      for (let k = 0; k < 3; k += 1) {
        const value = bytes[o + k] / 255
        const linear = toLinear ? srgbToLinear(value) : value
        pixels[o + k] = premultiply ? linear * a : linear
      }
      pixels[o + 3] = a
    }
  }
  const image = { payload, width: payload.width, height: payload.height, pixels }
  cache.set(payload, image)
  return image
}

export function imageHasAlpha(payload: SceneImagePayload) {
  return payload.planes === 32 || payload.planes === 16
}

// --- Image Texture lookups (ImageFieldsFunction) -------------------------------------------

export type ImageInterpolation = "Linear" | "Closest" | "Cubic" | "Smart"
export type ImageExtension = "REPEAT" | "EXTEND" | "CLIP" | "MIRROR"

const f32 = Math.fround

function wrapPeriodic(x: number, width: number) {
  x %= width
  return x < 0 ? x + width : x
}
const wrapClamp = (x: number, width: number) => Math.min(Math.max(x, 0), width - 1)
function wrapMirror(x: number, width: number) {
  const m = Math.abs(x + (x < 0 ? 1 : 0)) % (2 * width)
  return m >= width ? 2 * width - m - 1 : m
}

/** frac() from the node: integer part toward -inf in `out[0]`, fraction returned. */
function frac(x: number, out: number[]) {
  const i = Math.trunc(x) - (x < 0 ? 1 : 0)
  out[0] = i
  return f32(x - i)
}

function pixel(image: SampledImage, px: number, py: number, out: number[], weight: number) {
  if (px < 0 || py < 0 || px >= image.width || py >= image.height || !image.pixels) return
  const o = (px + py * image.width) * 4
  out[0] += image.pixels[o] * weight
  out[1] += image.pixels[o + 1] * weight
  out[2] += image.pixels[o + 2] * weight
  out[3] += image.pixels[o + 3] * weight
}

const tmp = [0]

function closest(image: SampledImage, x: number, y: number, extension: ImageExtension, out: number[]) {
  const { width, height } = image
  const tx = frac(f32(x * width), tmp)
  let ix = tmp[0]
  const ty = frac(f32(y * height), tmp)
  let iy = tmp[0]
  switch (extension) {
    case "REPEAT":
      pixel(image, wrapPeriodic(ix, width), wrapPeriodic(iy, height), out, 1)
      return
    case "CLIP":
    case "EXTEND":
      // CLIP's early-outs in Blender never trigger (frac is in [0, 1)); it then falls through.
      if (extension === "CLIP" && (tx < 0 || ty < 0 || tx > 1 || ty > 1 || ix < 0 || iy < 0 || ix > width || iy > height)) return
      ix = wrapClamp(ix, width)
      iy = wrapClamp(iy, height)
      pixel(image, ix, iy, out, 1)
      return
    case "MIRROR":
      pixel(image, wrapMirror(ix, width), wrapMirror(iy, height), out, 1)
      return
  }
}

function linear(image: SampledImage, x: number, y: number, extension: ImageExtension, out: number[]) {
  const { width, height } = image
  const nfx = frac(f32(f32(x * width) - 0.5), tmp)
  let pix = tmp[0]
  const nfy = frac(f32(f32(y * height) - 0.5), tmp)
  let piy = tmp[0]
  let nix: number
  let niy: number
  switch (extension) {
    case "CLIP":
      nix = pix + 1
      niy = piy + 1
      break
    case "EXTEND":
      nix = wrapClamp(pix + 1, width)
      niy = wrapClamp(piy + 1, height)
      pix = wrapClamp(pix, width)
      piy = wrapClamp(piy, height)
      break
    case "MIRROR":
      nix = wrapMirror(pix + 1, width)
      niy = wrapMirror(piy + 1, height)
      pix = wrapMirror(pix, width)
      piy = wrapMirror(piy, height)
      break
    default:
      pix = wrapPeriodic(pix, width)
      piy = wrapPeriodic(piy, height)
      nix = wrapPeriodic(pix + 1, width)
      niy = wrapPeriodic(piy + 1, height)
  }
  const ptx = f32(1 - nfx)
  const pty = f32(1 - nfy)
  pixel(image, pix, piy, out, ptx * pty)
  pixel(image, nix, piy, out, nfx * pty)
  pixel(image, pix, niy, out, ptx * nfy)
  pixel(image, nix, niy, out, nfx * nfy)
}

function cubicWeights(t: number): [number, number, number, number] {
  return [
    (((-1 / 6) * t + 0.5) * t - 0.5) * t + 1 / 6,
    (0.5 * t - 1) * t * t + 2 / 3,
    ((-0.5 * t + 0.5) * t + 0.5) * t + 1 / 6,
    (1 / 6) * t * t * t,
  ]
}

function cubic(image: SampledImage, x: number, y: number, extension: ImageExtension, out: number[]) {
  const { width, height } = image
  const tx = frac(f32(f32(x * width) - 0.5), tmp)
  let pix = tmp[0]
  const ty = frac(f32(f32(y * height) - 0.5), tmp)
  let piy = tmp[0]
  let xs: number[]
  let ys: number[]
  switch (extension) {
    case "REPEAT":
      pix = wrapPeriodic(pix, width)
      piy = wrapPeriodic(piy, height)
      xs = [wrapPeriodic(pix - 1, width), pix, wrapPeriodic(pix + 1, width), wrapPeriodic(pix + 2, width)]
      ys = [wrapPeriodic(piy - 1, height), piy, wrapPeriodic(piy + 1, height), wrapPeriodic(piy + 2, height)]
      break
    case "CLIP":
      xs = [pix - 1, pix, pix + 1, pix + 2]
      ys = [piy - 1, piy, piy + 1, piy + 2]
      break
    case "EXTEND":
      xs = [wrapClamp(pix - 1, width), wrapClamp(pix, width), wrapClamp(pix + 1, width), wrapClamp(pix + 2, width)]
      ys = [wrapClamp(piy - 1, height), wrapClamp(piy, height), wrapClamp(piy + 1, height), wrapClamp(piy + 2, height)]
      break
    case "MIRROR":
      xs = [wrapMirror(pix - 1, width), wrapMirror(pix, width), wrapMirror(pix + 1, width), wrapMirror(pix + 2, width)]
      ys = [wrapMirror(piy - 1, height), wrapMirror(piy, height), wrapMirror(piy + 1, height), wrapMirror(piy + 2, height)]
      break
    default:
      return
  }
  const u = cubicWeights(tx)
  const v = cubicWeights(ty)
  for (let j = 0; j < 4; j += 1) for (let i = 0; i < 4; i += 1) pixel(image, xs[i], ys[j], out, v[j] * u[i])
}

/** Color (linear, premultiplied as Blender's ColorGeometry4f) and alpha at UV (x, y). */
export function sampleImage(
  image: SampledImage,
  x: number,
  y: number,
  interpolation: ImageInterpolation,
  extension: ImageExtension,
): [number, number, number, number] {
  const out = [0, 0, 0, 0]
  if (image.width <= 0 || image.height <= 0) return [0, 0, 0, 0]
  if (interpolation === "Closest") closest(image, x, y, extension, out)
  else if (interpolation === "Cubic" || interpolation === "Smart") cubic(image, x, y, extension, out)
  else linear(image, x, y, extension, out)
  const alphaMode = image.payload.is_data ? "CHANNEL_PACKED" : image.payload.alpha_mode
  if (alphaMode === "STRAIGHT") {
    out[0] *= out[3]
    out[1] *= out[3]
    out[2] *= out[3]
  } else if (alphaMode === "NONE") {
    out[3] = 1
  }
  return out as [number, number, number, number]
}
