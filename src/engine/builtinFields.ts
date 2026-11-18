/**
 * Built-in geometry field inputs with Blender semantics (blenkernel/intern/geometry_fields.cc,
 * geometry_component_mesh.cc and the input nodes).
 */
import { createField, type Field } from "./fields"
import { readAdaptedTuple } from "./attributeAccess"
import { adaptFieldArray } from "./domainAdapt"
import { meshCornerNormals, meshEdgeNormals, meshFaceNormals, meshVertNormals } from "./meshNormals"
import type { DomainName, GeoState, Vec3 } from "./types"

/** ID input: the "id" attribute on the point/instance domain, the index otherwise. */
export const idInputField: Field<number> = createField("ID", "float", (index, context) => {
  const state = context.state
  if (!state || (context.domain !== "point" && context.domain !== "instance")) return index
  const attribute = state.domains[context.domain].attributes.id
  if (!attribute) return index
  return Math.trunc(Number(attribute.data[index * attribute.itemSize] ?? 0))
})

/** Radius input: the "radius" attribute (missing -> 0, like an AttributeFieldInput). */
export const radiusInputField: Field<number> = createField("Radius", "float", (index, context) => {
  const state = context.state
  if (!state) return 0
  for (const domain of ["point", "edge", "face", "corner", "instance"] as DomainName[]) {
    const attribute = state.domains[domain].attributes.radius
    if (!attribute) continue
    const tuple = readAdaptedTuple(state, attribute, domain, context.domain, index)
    return tuple ? Number(tuple[0] ?? 0) : 0
  }
  return 0
})

function invertedBoolAttributeField(label: string, name: string, domain: DomainName): Field<boolean> {
  const cache = new WeakMap<GeoState, Map<DomainName, boolean[] | null>>()
  return createField(label, "bool", (index, context) => {
    const state = context.state
    if (!state) return true
    let entries = cache.get(state)
    if (!entries) {
      entries = new Map()
      cache.set(state, entries)
    }
    let values = entries.get(context.domain)
    if (values === undefined) {
      const count = state.domains[domain].count
      const attribute = state.domains[domain].attributes[name]
      const base: boolean[] = []
      // Adapt the stored flag (any/all rules apply to "sharp"), then invert.
      for (let i = 0; i < count; i += 1) base.push(Boolean(attribute && Number(attribute.data[i * attribute.itemSize] ?? 0) !== 0))
      const adapted = state.kind === "mesh" ? (adaptFieldArray(state, base, "bool", domain, context.domain) as boolean[] | null) : null
      values = adapted ? adapted.map((v) => !v) : null
      entries.set(context.domain, values)
    }
    return values ? Boolean(values[index]) : false
  })
}

/** Is Face Smooth: !sharp_face (face domain). */
export const faceSmoothField = invertedBoolAttributeField("Is Face Smooth", "sharp_face", "face")
/** Is Edge Smooth: !sharp_edge (edge domain). */
export const edgeSmoothField = invertedBoolAttributeField("Is Edge Smooth", "sharp_edge", "edge")

/** Mesh normals (NormalFieldInput) for meshes; zero for other non-curve geometry. */
export function meshNormalField(trueNormals = false): Field<Vec3> {
  return createField(trueNormals ? "True Normal" : "Normal", "vec3", (index, context) => {
    const state = context.state
    if (!state || state.kind !== "mesh") return [0, 0, 0] as Vec3
    switch (context.domain) {
      case "point":
        return meshVertNormals(state)[index] ?? ([0, 0, 0] as Vec3)
      case "edge":
        return meshEdgeNormals(state)[index] ?? ([0, 0, 0] as Vec3)
      case "face":
        return meshFaceNormals(state)[index] ?? ([0, 0, 0] as Vec3)
      case "corner": {
        if (trueNormals) {
          const face = state.topology ? faceOfCorner(state, index) : 0
          return meshFaceNormals(state)[face] ?? ([0, 0, 0] as Vec3)
        }
        return meshCornerNormals(state)[index] ?? ([0, 0, 0] as Vec3)
      }
      default:
        return [0, 0, 0] as Vec3
    }
  })
}

function faceOfCorner(state: GeoState, corner: number) {
  const offsets = state.topology!.faceOffsets
  let lo = 0
  let hi = offsets.length - 1
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1
    if (offsets[mid] <= corner) lo = mid
    else hi = mid - 1
  }
  return lo
}
