/**
 * Procedural texture nodes evaluated as fields (Voronoi, Gradient, Wave, Magic, Checker, Brick,
 * Gabor) plus Radial Tiling. Geometry nodes apply no texture mapping; an unlinked texture Vector
 * is the Position field. Math lives in src/engine/blender/{voronoi,textures,radialTiling}.ts.
 */
import { radialTiling, radialTilingSegmentId } from "../blender/radialTiling"
import {
  brickColor,
  brickTexture,
  checkerFac,
  gabor2d,
  gabor3d,
  gradientTexture,
  magicFac,
  magicTexture,
  waveTexture,
} from "../blender/textures"
import { voronoiNode, type VoronoiFeature, type VoronoiMetric } from "../blender/voronoi"
import type { NodeContext } from "../context"
import { createField, positionField, type Field, type FieldContext } from "../fields"
import type { BlenderNode, Vec3 } from "../types"
import { findInput, readFloatIn, readVecIn } from "./mathNodes"
import { registerNode } from "./registry"

function upper(value: unknown, fallback: string) {
  return String(value ?? fallback).toUpperCase()
}

/** Texture Vector input: implicit Position field when unlinked. */
function textureVector(ctx: NodeContext, node: BlenderNode): Field<Vec3> {
  const socket = findInput(node, "Vector")
  if (!socket || socket.links.length === 0) {
    return positionField
  }
  return readVecIn(ctx, node, "Vector")
}

/** Float input with implicit conversions; `fallback` when the node has no such socket. */
function floatIn(ctx: NodeContext, node: BlenderNode, name: string, fallback: number): Field<number> {
  if (!findInput(node, name)) {
    return createField<number>(name, "float", () => fallback)
  }
  return readFloatIn(ctx, node, name)
}

type FC = FieldContext

export function registerProceduralTextures() {
  registerNode("TEX_VORONOI", (ctx, node, socketId) => {
    const vector = textureVector(ctx, node)
    const w = floatIn(ctx, node, "W", 0)
    const scale = floatIn(ctx, node, "Scale", 5)
    const detail = floatIn(ctx, node, "Detail", 0)
    const roughness = floatIn(ctx, node, "Roughness", 0.5)
    const lacunarity = floatIn(ctx, node, "Lacunarity", 2)
    const smoothness = floatIn(ctx, node, "Smoothness", 1)
    const exponent = floatIn(ctx, node, "Exponent", 0.5)
    const randomness = floatIn(ctx, node, "Randomness", 1)
    const dimsRaw = Number(String(node.voronoi_dimensions ?? "3D").charAt(0))
    const dims = (dimsRaw >= 1 && dimsRaw <= 4 ? dimsRaw : 3) as 1 | 2 | 3 | 4
    const feature = upper(node.feature, "F1") as VoronoiFeature
    const metric = upper(node.distance, "EUCLIDEAN") as VoronoiMetric
    const normalize = Boolean(node.normalize)
    const evaluate = (index: number, context: FC) =>
      voronoiNode(
        {
          dimensions: dims,
          feature,
          metric,
          normalize,
          vector: vector.evaluate(index, context),
          w: w.evaluate(index, context),
          scale: scale.evaluate(index, context),
          detail: detail.evaluate(index, context),
          roughness: roughness.evaluate(index, context),
          lacunarity: lacunarity.evaluate(index, context),
          smoothness: smoothness.evaluate(index, context),
          exponent: exponent.evaluate(index, context),
          randomness: randomness.evaluate(index, context),
        },
        socketId === "Color",
      )
    switch (socketId) {
      case "Color":
        return createField<Vec3>("Voronoi Color", "vec3", (index, context) => evaluate(index, context).color)
      case "Position":
        return createField<Vec3>("Voronoi Position", "vec3", (index, context) => evaluate(index, context).position)
      case "W":
        return createField<number>("Voronoi W", "float", (index, context) => evaluate(index, context).w)
      case "Radius":
        return createField<number>("Voronoi Radius", "float", (index, context) => evaluate(index, context).radius)
      default:
        return createField<number>("Voronoi Distance", "float", (index, context) => evaluate(index, context).distance)
    }
  })

  registerNode("TEX_GRADIENT", (ctx, node, socketId) => {
    const vector = textureVector(ctx, node)
    const type = upper(node.gradient_type, "LINEAR")
    if (socketId === "Color") {
      return createField<Vec3>("Gradient Color", "vec3", (index, context) => {
        const fac = gradientTexture(type, vector.evaluate(index, context))
        return [fac, fac, fac]
      })
    }
    return createField<number>("Gradient", "float", (index, context) => gradientTexture(type, vector.evaluate(index, context)))
  })

  registerNode("TEX_WAVE", (ctx, node, socketId) => {
    const vector = textureVector(ctx, node)
    const scale = floatIn(ctx, node, "Scale", 5)
    const distortion = floatIn(ctx, node, "Distortion", 0)
    const detail = floatIn(ctx, node, "Detail", 2)
    const detailScale = floatIn(ctx, node, "Detail Scale", 1)
    const detailRoughness = floatIn(ctx, node, "Detail Roughness", 0.5)
    const phase = floatIn(ctx, node, "Phase Offset", 0)
    const waveType = upper(node.wave_type, "BANDS")
    const bandsDirection = upper(node.bands_direction, "X")
    const ringsDirection = upper(node.rings_direction, "X")
    const profile = upper(node.wave_profile, "SIN")
    const evaluate = (index: number, context: FC) =>
      waveTexture({
        waveType,
        bandsDirection,
        ringsDirection,
        profile,
        vector: vector.evaluate(index, context),
        scale: scale.evaluate(index, context),
        distortion: distortion.evaluate(index, context),
        detail: detail.evaluate(index, context),
        detailScale: detailScale.evaluate(index, context),
        detailRoughness: detailRoughness.evaluate(index, context),
        phase: phase.evaluate(index, context),
      })
    if (socketId === "Color") {
      return createField<Vec3>("Wave Color", "vec3", (index, context) => {
        const fac = evaluate(index, context)
        return [fac, fac, fac]
      })
    }
    return createField<number>("Wave", "float", evaluate)
  })

  registerNode("TEX_MAGIC", (ctx, node, socketId) => {
    const vector = textureVector(ctx, node)
    const scale = floatIn(ctx, node, "Scale", 5)
    const distortion = floatIn(ctx, node, "Distortion", 1)
    const depth = Number(node.turbulence_depth ?? 2)
    const evaluate = (index: number, context: FC) =>
      magicTexture(vector.evaluate(index, context), scale.evaluate(index, context), distortion.evaluate(index, context), depth)
    if (socketId === "Fac") {
      return createField<number>("Magic Fac", "float", (index, context) => magicFac(evaluate(index, context)))
    }
    return createField<Vec3>("Magic Color", "vec3", evaluate)
  })

  registerNode("TEX_CHECKER", (ctx, node, socketId) => {
    const vector = textureVector(ctx, node)
    const scale = floatIn(ctx, node, "Scale", 5)
    const color1 = readVecIn(ctx, node, "Color1")
    const color2 = readVecIn(ctx, node, "Color2")
    const fac = (index: number, context: FC) => checkerFac(vector.evaluate(index, context), scale.evaluate(index, context))
    if (socketId === "Color") {
      return createField<Vec3>("Checker Color", "vec3", (index, context) =>
        fac(index, context) === 1 ? color1.evaluate(index, context) : color2.evaluate(index, context),
      )
    }
    return createField<number>("Checker", "float", fac)
  })

  registerNode("TEX_BRICK", (ctx, node, socketId) => {
    const vector = textureVector(ctx, node)
    const color1 = readVecIn(ctx, node, "Color1")
    const color2 = readVecIn(ctx, node, "Color2")
    const mortar = readVecIn(ctx, node, "Mortar")
    const scale = floatIn(ctx, node, "Scale", 5)
    const mortarSize = floatIn(ctx, node, "Mortar Size", 0.02)
    const mortarSmooth = floatIn(ctx, node, "Mortar Smooth", 0.1)
    const bias = floatIn(ctx, node, "Bias", 0)
    const brickWidth = floatIn(ctx, node, "Brick Width", 0.5)
    const rowHeight = floatIn(ctx, node, "Row Height", 0.25)
    const evaluate = (index: number, context: FC) =>
      brickTexture({
        vector: vector.evaluate(index, context),
        scale: scale.evaluate(index, context),
        mortarSize: mortarSize.evaluate(index, context),
        mortarSmooth: mortarSmooth.evaluate(index, context),
        bias: bias.evaluate(index, context),
        brickWidth: brickWidth.evaluate(index, context),
        rowHeight: rowHeight.evaluate(index, context),
        offsetAmount: Number(node.offset ?? 0.5),
        offsetFrequency: Number(node.offset_frequency ?? 2),
        squashAmount: Number(node.squash ?? 1),
        squashFrequency: Number(node.squash_frequency ?? 2),
      })
    if (socketId === "Color") {
      return createField<Vec3>("Brick Color", "vec3", (index, context) => {
        const [tint, m] = evaluate(index, context)
        return brickColor(tint, m, color1.evaluate(index, context), color2.evaluate(index, context), mortar.evaluate(index, context))
      })
    }
    return createField<number>("Brick Fac", "float", (index, context) => evaluate(index, context)[1])
  })

  registerNode("TEX_GABOR", (ctx, node, socketId) => {
    const vector = textureVector(ctx, node)
    const scale = floatIn(ctx, node, "Scale", 5)
    const frequency = floatIn(ctx, node, "Frequency", 2)
    const anisotropy = floatIn(ctx, node, "Anisotropy", 1)
    const is3d = upper(node.gabor_type, "2D") === "3D"
    const orientation2d = floatIn(ctx, node, "Orientation 2D", Math.PI / 4)
    const orientation3d = findInput(node, "Orientation 3D")
      ? readVecIn(ctx, node, "Orientation 3D")
      : createField<Vec3>("Orientation", "vec3", () => [Math.SQRT2, Math.SQRT2, 0])
    const evaluate = (index: number, context: FC) => {
      const v = vector.evaluate(index, context)
      const s = scale.evaluate(index, context)
      const fr = frequency.evaluate(index, context)
      const an = anisotropy.evaluate(index, context)
      return is3d ? gabor3d(v, s, fr, an, orientation3d.evaluate(index, context)) : gabor2d(v, s, fr, an, orientation2d.evaluate(index, context))
    }
    const key = socketId === "Phase" ? "phase" : socketId === "Intensity" ? "intensity" : "value"
    return createField<number>(`Gabor ${key}`, "float", (index, context) => evaluate(index, context)[key])
  })

  registerNode(["RADIAL_TILING", "ShaderNodeRadialTiling"], (ctx, node, socketId) => {
    // Not a texture: an unlinked Vector is the socket value (no implicit position field).
    const vector = readVecIn(ctx, node, "Vector")
    const sides = floatIn(ctx, node, "Sides", 5)
    const roundness = floatIn(ctx, node, "Roundness", 0)
    const normalize = Boolean(node.normalize)
    const sidesAt = (index: number, context: FC) => Math.max(Math.fround(sides.evaluate(index, context)), 2)
    if (socketId === "Segment ID") {
      return createField<number>("Segment ID", "float", (index, context) => {
        const v = vector.evaluate(index, context)
        return radialTilingSegmentId(sidesAt(index, context), [v[0], v[1]])
      })
    }
    const evaluate = (index: number, context: FC) => {
      const v = vector.evaluate(index, context)
      return radialTiling(
        socketId === "Segment Coordinates",
        socketId === "Segment Width",
        normalize,
        sidesAt(index, context),
        Math.min(Math.max(Math.fround(roundness.evaluate(index, context)), 0), 1),
        [v[0], v[1]],
      )
    }
    if (socketId === "Segment Coordinates") {
      return createField<Vec3>("Segment Coordinates", "vec3", (index, context) => {
        const out = evaluate(index, context)
        return [out[1], out[0], 0]
      })
    }
    const component = socketId === "Segment Width" ? 2 : 3
    return createField<number>(socketId, "float", (index, context) => evaluate(index, context)[component])
  })
}
