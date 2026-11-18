/**
 * Geometry operation nodes (materials, delete/separate, duplicate, sort, split to instances,
 * bounding box, convex hull, points conversions ...), ported from
 * blender/source/blender/nodes/geometry/nodes. Registered from registerMeshNodes().
 */
import {
  boundsWithoutInstances,
  componentIsEmpty,
  foreachRealGeometry,
  meshMaterials,
  realizeInstancesBlender,
  setMeshMaterials,
  splitGeometry,
} from "../componentOps"
import { createField } from "../fields"
import { cloneGeoState, createEmptyGeoState, sampleAttribute } from "../geo"
import { componentShell } from "../mesh"
import { boundingBoxMesh } from "../meshEdit"
import {
  evaluateFieldArray,
  pushSelectionDebug,
  readGeometry,
  readLinkedGeometries,
  readStringValue,
} from "../context"
import type { GeoState, Vec3 } from "../types"
import { registerNode } from "./registry"
import { createStringField } from "../values"
import { meshBoolean, type BooleanOperation, type BooleanSolver } from "../meshBoolean"
import { unwrapUVs } from "../uvUnwrap"
import { subdivideMeshBlender } from "../meshSubdiv"
import { triangulateBlender, type NgonMethod, type QuadMethod } from "../meshTriangulate"
import { convexHullFromPoints, mergeByDistanceBlender, mergePointCloudByDistance } from "../meshTopo"
import { positionsOf } from "../meshOps"
import { evaluateCurves } from "../curves"
import { boolIn, floatIn, hasInput, vec3In } from "./inputDefaults"

function materialSelection(mesh: GeoState, material: string): boolean[] {
  const materials = meshMaterials(mesh)
  const slots: number[] = []
  materials.forEach((name, i) => {
    if (name === material) slots.push(i)
  })
  const count = mesh.domains.face.count
  if (slots.length === 0) return new Array(count).fill(false)
  const indices = mesh.domains.face.attributes.material_index
  return Array.from({ length: count }, (_, f) => slots.includes(indices ? Number(indices.data[f]) : 0))
}

/** assign_material_to_id_geometry for mesh faces. */
function assignMaterial(mesh: GeoState, selection: boolean[], material: string): GeoState {
  const result = cloneGeoState(mesh)
  const count = mesh.domains.face.count
  const full = selection.every(Boolean)
  let materials = meshMaterials(mesh).slice()
  if (!full && materials.length === 0) materials = [""]
  let index = materials.indexOf(material)
  if (index < 0) {
    index = materials.length
    materials.push(material)
  }
  const data = new Int32Array(count)
  const existing = mesh.domains.face.attributes.material_index
  for (let f = 0; f < count; f += 1) {
    data[f] = full || selection[f] ? index : existing ? Number(existing.data[f]) : 0
  }
  result.domains.face.attributes.material_index = { name: "material_index", kind: "int", itemSize: 1, data }
  setMeshMaterials(result, materials)
  return result
}

export function registerMeshOpsNodes() {
  const register = registerNode

  // Material input: materials travel by name (the exporter writes node.material = name).
  register("INPUT_MATERIAL", (_ctx, node) => {
    const name = typeof node.material === "string" ? node.material : ""
    return createStringField(node.label || "Material", () => name)
  })

  register("SET_MATERIAL", (ctx, node) => {
    const geometry = readGeometry(ctx, node, "Geometry")
    const material = readStringValue(ctx, node, "Material")
    const selectionField = boolIn(ctx, node, "Selection", true)
    return foreachRealGeometry(geometry, (set) => {
      if (set.mesh && set.mesh.domains.face.count > 0) {
        const selection = evaluateFieldArray(selectionField, set.mesh.domains.face.count, set.mesh, "face").map(Boolean)
        pushSelectionDebug(ctx, node, "face", selection)
        set.mesh = assignMaterial(set.mesh, selection, material)
      }
      for (const key of ["points", "curve"] as const) {
        const component = set[key]
        if (!component) continue
        const copy = cloneGeoState(component)
        setMeshMaterials(copy, [material])
        set[key] = copy
      }
    })
  })

  register("SET_MATERIAL_INDEX", (ctx, node) => {
    const geometry = readGeometry(ctx, node, "Geometry")
    const selectionField = boolIn(ctx, node, "Selection", true)
    const valueField = floatIn(ctx, node, "Material Index", 0)
    return foreachRealGeometry(geometry, (set) => {
      const mesh = set.mesh
      if (!mesh || mesh.domains.face.count === 0) return
      const count = mesh.domains.face.count
      const selection = evaluateFieldArray(selectionField, count, mesh, "face").map(Boolean)
      const values = evaluateFieldArray(valueField, count, mesh, "face").map((v) => Math.max(0, Math.round(Number(v))))
      pushSelectionDebug(ctx, node, "face", selection)
      const result = cloneGeoState(mesh)
      const data = new Int32Array(count)
      const existing = mesh.domains.face.attributes.material_index
      for (let f = 0; f < count; f += 1) data[f] = selection[f] ? values[f] : existing ? Number(existing.data[f]) : 0
      result.domains.face.attributes.material_index = { name: "material_index", kind: "int", itemSize: 1, data }
      set.mesh = result
    })
  })

  register("MATERIAL_REPLACE", (ctx, node) => {
    const geometry = readGeometry(ctx, node, "Geometry")
    const oldName = readStringValue(ctx, node, "Old")
    const newName = readStringValue(ctx, node, "New")
    return foreachRealGeometry(geometry, (set) => {
      if (!set.mesh) return
      const materials = meshMaterials(set.mesh)
      if (!materials.includes(oldName)) return
      const copy = cloneGeoState(set.mesh)
      setMeshMaterials(copy, materials.map((name) => (name === oldName ? newName : name)))
      set.mesh = copy
    })
  })

  register("MATERIAL_SELECTION", (ctx, node) => {
    const material = readStringValue(ctx, node, "Material")
    const cache = new WeakMap<GeoState, boolean[]>()
    return createField(`Material Selection (${material})`, "bool", (index, context) => {
      const state = context.state
      if (!state || state.kind !== "mesh") return false
      let faces = cache.get(state)
      if (!faces) {
        faces = materialSelection(state, material)
        cache.set(state, faces)
      }
      if (context.domain === "face") return faces[index] ?? false
      const topology = state.topology
      if (!topology) return false
      if (context.domain === "corner") {
        let face = 0
        while (face + 1 < topology.faceOffsets.length && topology.faceOffsets[face + 1] <= index) face += 1
        return faces[face] ?? false
      }
      const proxy = { ...state, domains: { ...state.domains, face: { count: faces.length, attributes: { __sel: { name: "__sel", kind: "bool" as const, itemSize: 1, data: Uint32Array.from(faces, Number) } } } } }
      return Boolean(sampleAttribute(proxy, "face", "__sel", context.domain, index))
    })
  })

  register("INPUT_MATERIAL_INDEX", () =>
    createField("Material Index", "float", (index, context) => {
      const state = context.state
      if (!state || state.kind !== "mesh") return 0
      if (!state.domains.face.attributes.material_index) return 0
      const value = sampleAttribute(state, "face", "material_index", context.domain, index)
      return typeof value === "number" ? Math.round(value) : 0
    }),
  )

  register("SET_SHADE_SMOOTH", (ctx, node) => {
    const geometry = readGeometry(ctx, node, hasInput(node, "Geometry") ? "Geometry" : "Mesh")
    const domain = String(node.domain ?? "FACE").toUpperCase() === "EDGE" ? "edge" : "face"
    const name = domain === "face" ? "sharp_face" : "sharp_edge"
    const selectionField = boolIn(ctx, node, "Selection", true)
    const smoothField = boolIn(ctx, node, "Shade Smooth", true)
    return foreachRealGeometry(geometry, (set) => {
      const mesh = set.mesh
      if (!mesh) return
      const count = mesh.domains[domain].count
      if (count === 0) return
      const selection = evaluateFieldArray(selectionField, count, mesh, domain).map(Boolean)
      const smooth = evaluateFieldArray(smoothField, count, mesh, domain).map(Boolean)
      pushSelectionDebug(ctx, node, domain, selection)
      const result = cloneGeoState(mesh)
      const existing = mesh.domains[domain].attributes[name]
      const data = new Uint32Array(count)
      for (let i = 0; i < count; i += 1) data[i] = selection[i] ? Number(!smooth[i]) : existing ? Number(existing.data[i]) : 0
      if (data.every((v) => v === 0)) delete result.domains[domain].attributes[name]
      else result.domains[domain].attributes[name] = { name, kind: "bool", itemSize: 1, data }
      set.mesh = result
    })
  })

  register("SET_MESH_NORMAL", (ctx, node) => {
    const geometry = readGeometry(ctx, node, "Mesh")
    const mode = String(node.mode ?? "SHARPNESS").toUpperCase()
    return foreachRealGeometry(geometry, (set) => {
      const mesh = set.mesh
      if (!mesh) return
      const result = cloneGeoState(mesh)
      if (mode === "SHARPNESS") {
        const edges = evaluateFieldArray(boolIn(ctx, node, "Edge Sharpness", false), mesh.domains.edge.count, mesh, "edge").map(Boolean)
        const faces = evaluateFieldArray(boolIn(ctx, node, "Face Sharpness", false), mesh.domains.face.count, mesh, "face").map(Boolean)
        for (const [domain, name, values] of [["edge", "sharp_edge", edges], ["face", "sharp_face", faces]] as const) {
          if (!values.some(Boolean)) delete result.domains[domain].attributes[name]
          else result.domains[domain].attributes[name] = { name, kind: "bool", itemSize: 1, data: Uint32Array.from(values, Number) }
        }
        if (boolIn(ctx, node, "Remove Custom", true).evaluate(0, { state: null, domain: "point" })) {
          for (const store of Object.values(result.domains)) delete store.attributes.custom_normal
        }
      } else {
        const domainName = String(node.domain ?? "CORNER").toLowerCase()
        const domain = (mode === "FREE" && ["point", "face", "corner"].includes(domainName) ? domainName : "corner") as "point" | "face" | "corner"
        const normals = evaluateFieldArray(vec3In(ctx, node, "Custom Normal", [0, 0, 1]), mesh.domains[domain].count, mesh, domain)
        for (const store of Object.values(result.domains)) delete store.attributes.custom_normal
        const data = new Float32Array(normals.length * 3)
        normals.forEach((n, i) => data.set(n, i * 3))
        result.domains[domain].attributes.custom_normal = { name: "custom_normal", kind: "vec3", itemSize: 3, data }
      }
      set.mesh = result
    })
  })

  register("CONVEX_HULL", (ctx, node) => {
    const geometry = readGeometry(ctx, node, "Geometry")
    return foreachRealGeometry(geometry, (set) => {
      const points: Vec3[] = []
      const any = Boolean(set.mesh || set.points || set.curve)
      if (set.mesh) points.push(...positionsOf(set.mesh))
      if (set.points) points.push(...positionsOf(set.points))
      if (set.curve) for (const ev of evaluateCurves(set.curve)) points.push(...ev.positions)
      set.points = undefined
      set.curve = undefined
      set.mesh = any ? convexHullFromPoints(points, `${node.name} Hull`) : undefined
    })
  })

  register("MERGE_BY_DISTANCE", (ctx, node) => {
    const geometry = readGeometry(ctx, node, "Geometry")
    const selectionField = boolIn(ctx, node, "Selection", true)
    const distance = Math.max(0, floatIn(ctx, node, "Distance", 0.001).evaluate(0, { state: null, domain: "point" }))
    return foreachRealGeometry(geometry, (set) => {
      if (set.points) {
        const selection = evaluateFieldArray(selectionField, set.points.domains.point.count, set.points, "point").map(Boolean)
        set.points = mergePointCloudByDistance(set.points, selection, distance)
      }
      if (set.mesh) {
        const selection = evaluateFieldArray(selectionField, set.mesh.domains.point.count, set.mesh, "point").map(Boolean)
        pushSelectionDebug(ctx, node, "point", selection)
        set.mesh = mergeByDistanceBlender(set.mesh, selection, distance)
      }
    })
  })

  register("TRIANGULATE", (ctx, node) => {
    const geometry = readGeometry(ctx, node, "Mesh")
    const selectionField = boolIn(ctx, node, "Selection", true)
    const menu = (name: string, fallback: string) => {
      const socket = node.inputs.find((s) => s.name === name)
      return String(socket?.value ?? fallback).trim().replace(/[^A-Za-z0-9]+/g, "_").toUpperCase()
    }
    const quad = menu("Quad Method", String(node.quad_method ?? "Shortest Diagonal")) as QuadMethod
    const ngon = menu("N-gon Method", String(node.ngon_method ?? "Beauty")) as NgonMethod
    return foreachRealGeometry(geometry, (set) => {
      const mesh = set.mesh
      if (!mesh || !mesh.topology || mesh.domains.face.count === 0) return
      const selection = evaluateFieldArray(selectionField, mesh.domains.face.count, mesh, "face").map(Boolean)
      pushSelectionDebug(ctx, node, "face", selection)
      set.mesh = triangulateBlender(mesh, selection, quad, ngon)
    })
  })

  register("SUBDIVISION_SURFACE", (ctx, node) => {
    const geometry = readGeometry(ctx, node, "Mesh")
    const level = Math.max(0, Math.round(floatIn(ctx, node, "Level", 1).evaluate(0, { state: null, domain: "point" })))
    if (level === 0) return geometry
    const limitSurface = boolIn(ctx, node, "Limit Surface", true).evaluate(0, { state: null, domain: "point" })
    const menu = (name: string, fallback: string) => {
      const socket = node.inputs.find((item) => item.name === name)
      return String(socket?.value ?? fallback).trim().replace(/[^A-Za-z0-9]+/g, "_").toUpperCase()
    }
    const boundary = menu("Boundary Smooth", String(node.boundary_smooth ?? "All"))
    const edgeCreaseField = floatIn(ctx, node, "Edge Crease", 0)
    const vertexCreaseField = floatIn(ctx, node, "Vertex Crease", 0)
    return foreachRealGeometry(geometry, (set) => {
      const mesh = set.mesh
      if (!mesh || !mesh.topology || mesh.domains.face.count === 0) return
      set.mesh = subdivideMeshBlender(mesh, {
        level,
        smooth: true,
        limitSurface,
        boundarySmooth: boundary === "ALL" ? "ALL" : "PRESERVE_CORNERS",
        edgeCrease: evaluateFieldArray(edgeCreaseField, mesh.domains.edge.count, mesh, "edge").map(Number),
        vertexCrease: evaluateFieldArray(vertexCreaseField, mesh.domains.point.count, mesh, "point").map(Number),
      })
    })
  })

  register("UV_UNWRAP", (ctx, node) => {
    const selectionField = boolIn(ctx, node, "Selection", true)
    const seamField = boolIn(ctx, node, "Seam", false)
    const cache = new WeakMap<GeoState, Float32Array>()
    return createField("UV Unwrap", "vec3", (index, context) => {
      const state = context.state
      if (!state || state.kind !== "mesh" || !state.topology) return [0, 0, 0] as Vec3
      let uv = cache.get(state)
      if (!uv) {
        const faces = evaluateFieldArray(selectionField, state.domains.face.count, state, "face").map(Boolean)
        const seams = evaluateFieldArray(seamField, state.domains.edge.count, state, "edge").map(Boolean)
        uv = unwrapUVs(state, faces, seams)
        cache.set(state, uv)
      }
      if (context.domain === "corner") return [uv[index * 3], uv[index * 3 + 1], 0] as Vec3
      const proxy = { ...state, domains: { ...state.domains, corner: { count: state.domains.corner.count, attributes: { __uv: { name: "__uv", kind: "vec3" as const, itemSize: 3, data: uv } } } } }
      const value = sampleAttribute(proxy, "corner", "__uv", context.domain, index)
      return (Array.isArray(value) ? [value[0], value[1], 0] : [0, 0, 0]) as Vec3
    })
  })

  register("MESH_BOOLEAN", (ctx, node) => {
    const operation = String(node.operation ?? "DIFFERENCE").toUpperCase() as BooleanOperation
    const solver = String(node.solver ?? "FLOAT").toUpperCase() as BooleanSolver
    const meshesOf = (name: string) =>
      readLinkedGeometries(ctx, node, name).map((geometry) => realizeInstancesBlender(geometry)).flatMap((geometry) => {
        const mesh = splitGeometry(geometry).mesh
        return mesh ? [mesh] : []
      })
    const first = operation === "DIFFERENCE" ? meshesOf("Mesh 1") : []
    const inputs = [...first, ...meshesOf("Mesh 2")]
    if (inputs.length === 0) return createEmptyGeoState(node.name)
    return meshBoolean(inputs, operation, solver, {
      selfIntersection: boolIn(ctx, node, "Self Intersection", false).evaluate(0, { state: null, domain: "point" }),
      holeTolerant: boolIn(ctx, node, "Hole Tolerant", false).evaluate(0, { state: null, domain: "point" }),
    })
  })

  register("BOUNDING_BOX", (ctx, node, socketId) => {
    const geometry = readGeometry(ctx, node, "Geometry")
    const useRadius = boolIn(ctx, node, "Use Radius", true).evaluate(0, { state: null, domain: "point" })
    if (socketId === "Min" || socketId === "Max") {
      const bounds = boundsWithoutInstances(geometry, useRadius)
      const value = bounds ? (socketId === "Min" ? bounds.min : bounds.max) : [0, 0, 0]
      return createField(`Bounds ${socketId}`, "vec3", () => [value[0], value[1], value[2]] as [number, number, number])
    }
    return foreachRealGeometry(geometry, (set) => {
      const bounds = boundsWithoutInstances(realOnly(set), useRadius)
      set.points = undefined
      set.curve = undefined
      set.mesh = bounds ? boundingBoxMeshFor(bounds.min, bounds.max) : undefined
    })
  })
}

function realOnly(set: { mesh?: GeoState; points?: GeoState; curve?: GeoState }): GeoState {
  const parts = [set.mesh, set.points, set.curve].filter((c): c is GeoState => Boolean(c) && !componentIsEmpty(c))
  if (parts.length === 0) return createEmptyGeoState("Bounds")
  return parts.length === 1 ? parts[0] : componentShell("Bounds", parts)
}

function boundingBoxMeshFor(min: number[], max: number[]): GeoState {
  return boundingBoxMesh("Bounding Box", [min[0], min[1], min[2]], [max[0], max[1], max[2]])
}
