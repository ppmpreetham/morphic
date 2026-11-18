import { createField, positionField, type Field } from "../fields"
import { readFloatField, readInput, readVec3Field, type NodeContext } from "../context"
import {
  noiseTexture,
  noiseTextureFac,
  whiteNoiseTexture,
  type NoiseDimensions,
  type NoiseType,
} from "../blender/noise"
import type { BlenderNode, Vec3 } from "../types"
import { registerProceduralTextures } from "./proceduralTextureNodes"
import { registerNode } from "./registry"

/** Texture nodes default their Vector input to the evaluated Position field. */
export function textureVector(ctx: NodeContext, node: BlenderNode): Field<Vec3> {
  const socket = readInput(node, "Vector")
  if (!socket || socket.links.length === 0) {
    return positionField
  }
  return readVec3Field(ctx, node, "Vector")
}

function dimensions(value: unknown, fallback: NoiseDimensions): NoiseDimensions {
  const text = String(value ?? fallback).toUpperCase()
  return text === "1D" || text === "2D" || text === "3D" || text === "4D" ? text : fallback
}

function optionalFloat(ctx: NodeContext, node: BlenderNode, name: string, fallback: number) {
  const socket = readInput(node, name)
  if (!socket || socket.name !== name) {
    return createField<number>(name, "float", () => fallback)
  }
  return readFloatField(ctx, node, name)
}

export function registerTextureNodes() {
  registerProceduralTextures()
  registerNode("TEX_NOISE", (ctx, node, socketId) => {
    const vector = textureVector(ctx, node)
    const w = optionalFloat(ctx, node, "W", 0)
    const scale = optionalFloat(ctx, node, "Scale", 5)
    const detail = optionalFloat(ctx, node, "Detail", 2)
    const roughness = optionalFloat(ctx, node, "Roughness", 0.5)
    const lacunarity = optionalFloat(ctx, node, "Lacunarity", 2)
    const offset = optionalFloat(ctx, node, "Offset", 0)
    const gain = optionalFloat(ctx, node, "Gain", 1)
    const distortion = optionalFloat(ctx, node, "Distortion", 0)
    const dims = dimensions(node.noise_dimensions, "3D")
    const type = String(node.noise_type ?? "FBM").toUpperCase() as NoiseType
    const normalize = node.normalize === undefined ? true : Boolean(node.normalize)

    const params = (index: number, context: Parameters<Field<number>["evaluate"]>[1]) => ({
      dimensions: dims,
      type,
      normalize,
      vector: vector.evaluate(index, context),
      w: w.evaluate(index, context),
      scale: scale.evaluate(index, context),
      detail: detail.evaluate(index, context),
      roughness: roughness.evaluate(index, context),
      lacunarity: lacunarity.evaluate(index, context),
      offset: offset.evaluate(index, context),
      gain: gain.evaluate(index, context),
      distortion: distortion.evaluate(index, context),
    })

    if (socketId === "Color") {
      return createField<Vec3>("Noise Color", "vec3", (index, context) =>
        noiseTexture(params(index, context)).color,
      )
    }
    return createField<number>("Noise Fac", "float", (index, context) =>
      noiseTextureFac(params(index, context)),
    )
  })

  registerNode("TEX_WHITE_NOISE", (ctx, node, socketId) => {
    const vector = textureVector(ctx, node)
    const w = optionalFloat(ctx, node, "W", 0)
    const dims = dimensions(node.noise_dimensions, "3D")
    if (socketId === "Color") {
      return createField<Vec3>("White Noise Color", "vec3", (index, context) =>
        whiteNoiseTexture({ dimensions: dims, vector: vector.evaluate(index, context), w: w.evaluate(index, context) }).color,
      )
    }
    return createField<number>("White Noise", "float", (index, context) =>
      whiteNoiseTexture({ dimensions: dims, vector: vector.evaluate(index, context), w: w.evaluate(index, context) }).value,
    )
  })
}
