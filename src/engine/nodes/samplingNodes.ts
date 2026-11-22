import { BufferGeometry, Float32BufferAttribute } from "three"
import { createEmptyGeoState, createPointsGeometry, ensureAttribute, fromThreeGeometry } from "../geo"
import { createField, floatField } from "../fields"
import { readInput, readVec3Field } from "../context"
import type { BlenderNode, GeoState, Vec3 } from "../types"
import { registerNode } from "./registry"
import { readSocketString, stringValue } from "./zoneSupport"
import { imageHasAlpha, sampledImage, sampleImage, type ImageExtension, type ImageInterpolation } from "../image"
import { sceneImage } from "../scene"
import type { FieldContext } from "../fields"
import { registerSamplingFieldNodes } from "./samplingFieldNodes"

export function registerSamplingNodes() {
  const register = registerNode

  // Geometry sampling (Sample Index/Nearest/Surface/UV, Raycast, Proximity).
  registerSamplingFieldNodes(register)

  register("IMAGE", (_ctx, node) => stringValue(typeof node.image === "string" ? node.image : ""))

  // node_geo_image_info.cc: outputs keep their defaults (zero) without an image.
  register("IMAGE_INFO", (ctx, node, socketId) => {
    const image = sceneImage(ctx, readImageName(ctx, node))
    switch (socketId) {
      case "Width":
        return floatField(image?.width ?? 0)
      case "Height":
        return floatField(image?.height ?? 0)
      case "Has Alpha":
        return createField("Has Alpha", "bool", () => (image ? imageHasAlpha(image) : false))
      case "Frame Count":
        return floatField(image ? image.frame_count : 0)
      case "FPS":
        return floatField(image ? image.fps : 0)
      default:
        return floatField(0)
    }
  })

  // node_geo_image_texture.cc: transparent black without an image.
  register("IMAGE_TEXTURE", (ctx, node, socketId) => {
    const payload = sceneImage(ctx, readImageName(ctx, node))
    const vectorField = readVec3Field(ctx, node, "Vector")
    const interpolation = String(node.interpolation ?? "Linear") as ImageInterpolation
    const extension = String(node.extension ?? "REPEAT") as ImageExtension
    const image = payload ? sampledImage(payload) : null
    const sample = (index: number, context: FieldContext) => {
      if (!image) return [0, 0, 0, 0]
      const v = vectorField.evaluate(index, context)
      return sampleImage(image, Math.fround(v[0]), Math.fround(v[1]), interpolation, extension)
    }
    if (socketId === "Alpha") return createField("Image Alpha", "float", (i, c) => sample(i, c)[3])
    return createField("Image Color", "vec3", (i, c) => sample(i, c).slice(0, 3) as Vec3)
  })

  register(["IMPORT_OBJ", "IMPORT_PLY", "IMPORT_STL"], (ctx, node) => {
    const sourceName = readImportSource(ctx, node)
    const parsed = parseMeshText(sourceName, node.type.replace("IMPORT_", "").toLowerCase())
    if (!parsed) {
      return createEmptyGeoState(`${node.name} Empty`)
    }
    return parsed
  })

  register(["IMPORT_CSV"], (ctx, node) => {
    const text = readImportSource(ctx, node)
    const rows = text.split(/\r?\n/).filter((row) => row.trim().length > 0)
    const columns = rows[0]?.split(",").length ?? 0
    const count = Math.max(0, rows.length - 1)
    const points = createPointsGeometry(node.name, count, new Float32Array(count * 3), new Float32Array(count))

    for (let row = 1; row < rows.length; row += 1) {
      const cells = rows[row].split(",")
      for (let column = 0; column < Math.min(3, cells.length); column += 1) {
        ensureAttribute(points, "point", `column_${column}`, "float").data[row - 1] = Number(cells[column] ?? 0)
      }
    }
    void columns
    return points
  })

  // The browser can't read files: Import Text outputs an empty string, like Blender for a missing file.
  register(["IMPORT_TEXT"], () => stringValue(""))

  register(["IMPORT_VDB"], (_ctx, node) => {
    const result = createEmptyGeoState(`${node.name} VDB`)
    return result
  })
}

function readImageName(ctx: Parameters<Parameters<typeof registerNode>[1]>[0], node: BlenderNode) {
  return readSocketString(ctx, readInput(node, "Image"))
}

function readImportSource(ctx: Parameters<Parameters<typeof registerNode>[1]>[0], node: BlenderNode) {
  for (const identifier of ["Path", "File Path", "Text"]) {
    const socket = readInput(node, identifier)
    if (!socket) {
      continue
    }
    const value = socket.value
    if (typeof value === "string" && value.length > 0) {
      return value
    }
    const link = socket.links[0]
    if (link) {
      const linked = ctx.evaluateOutput(link.node, link.socket)
      if (linked && typeof linked === "object" && "metadata" in linked) {
        return String((linked as GeoState).metadata.name ?? "")
      }
    }
  }
  return ""
}

function parseMeshText(text: string, format: string): GeoState | null {
  if (!text) {
    return null
  }

  const vertices: number[] = []
  const indices: number[] = []

  try {
    if (format === "obj") {
      for (const line of text.split(/\r?\n/)) {
        if (line.startsWith("v ")) {
          const parts = line.slice(2).trim().split(/\s+/).map(Number)
          vertices.push(parts[0] ?? 0, parts[1] ?? 0, parts[2] ?? 0)
        } else if (line.startsWith("f ")) {
          const parts = line.slice(2).trim().split(/\s+/)
          const vertexIndices = parts.map((part) => Number(part.split("/")[0]) - 1)
          for (let offset = 1; offset < vertexIndices.length - 1; offset += 1) {
            indices.push(vertexIndices[0] ?? 0, vertexIndices[offset] ?? 0, vertexIndices[offset + 1] ?? 0)
          }
        }
      }
    } else if (format === "stl") {
      const triangles = text.split("endloop")
      for (const chunk of triangles) {
        const matches = [...chunk.matchAll(/vertex\s+([-\d.eE+]+)\s+([-\d.eE+]+)\s+([-\d.eE+]+)/g)]
        if (matches.length >= 3) {
          for (let index = 0; index < 3; index += 1) {
            const match = matches[index]
            vertices.push(Number(match[1]), Number(match[2]), Number(match[3]))
          }
          const base = vertices.length / 3 - 3
          indices.push(base, base + 1, base + 2)
        }
      }
    } else if (format === "ply") {
      let headerEnd = text.indexOf("end_header")
      if (headerEnd === -1) {
        return null
      }
      headerEnd += "end_header".length
      let vertexCount = 0
      let faceCount = 0
      for (const line of text.slice(0, headerEnd).split(/\r?\n/)) {
        if (line.startsWith("element vertex")) {
          vertexCount = Number(line.split(/\s+/)[2] ?? 0)
        } else if (line.startsWith("element face")) {
          faceCount = Number(line.split(/\s+/)[2] ?? 0)
        }
      }
      const lines = text.slice(headerEnd).trim().split(/\r?\n/)
      for (let index = 0; index < vertexCount && index < lines.length; index += 1) {
        const parts = lines[index].split(/\s+/).map(Number)
        vertices.push(parts[0] ?? 0, parts[1] ?? 0, parts[2] ?? 0)
      }
      for (let index = 0; index < faceCount; index += 1) {
        const line = lines[vertexCount + index]
        if (!line) {
          break
        }
        const parts = line.split(/\s+/).map(Number)
        const count = parts[0] ?? 0
        for (let offset = 1; offset < count - 1; offset += 1) {
          indices.push(parts[1] ?? 0, parts[1 + offset] ?? 0, parts[2 + offset] ?? 0)
        }
      }
    }
  } catch {
    return null
  }

  if (vertices.length === 0) {
    return null
  }

  const geometry = new BufferGeometry()
  geometry.setAttribute("position", new Float32BufferAttribute(vertices, 3))
  if (indices.length > 0) {
    geometry.setIndex(indices)
  }
  return fromThreeGeometry(format.toUpperCase(), geometry)
}

