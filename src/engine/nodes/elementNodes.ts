/**
 * Element-level geometry nodes: Delete Geometry, Separate Geometry, Duplicate Elements,
 * Sort Elements and Split to Instances. Ported from blender/source/blender/nodes/geometry/nodes
 * (node_geo_delete_geometry.cc, node_geo_separate_geometry.cc, node_geo_duplicate_elements.cc,
 * node_geo_sort_elements.cc, node_geo_split_to_instances.cc) and geometry/intern/separate_geometry.cc.
 * Registered from registerMeshNodes().
 */
import { hash } from "../blender/noise"
import {
  buildGeometry,
  componentIsEmpty,
  foreachRealGeometry,
  instanceFieldState,
  modifyTopLevel,
  splitGeometry,
  type GeometrySet,
} from "../componentOps"
import { evaluateOnCurves } from "../curves"
import { createField, type Field } from "../fields"
import { createEmptyGeoState, createInstanceGeometry, readNamedAttribute } from "../geo"
import {
  curvesKeepPoints,
  curvesReorderPoints,
  gatherCurves,
  gatherInstances,
  gatherPoints,
  meshFromEdgeMap,
  meshFromFaceMap,
  meshFromVertexMap,
  meshReorderEdges,
  meshReorderFaces,
  meshReorderVerts,
} from "../geometryEdit"
import { meshCopySelection, type DeleteMode } from "../meshOps"
import { evaluateFieldArray, readGeometry, type NodeContext } from "../context"
import type { AttributeBuffer, BlenderNode, DomainName, GeoState } from "../types"
import { registerNode } from "./registry"
import { boolIn, floatIn } from "./inputDefaults"

type ElementDomain = DomainName | "curve"

function nodeDomain(node: BlenderNode): ElementDomain {
  switch (String(node.domain ?? "POINT").toUpperCase()) {
    case "EDGE":
      return "edge"
    case "FACE":
      return "face"
    case "CORNER":
      return "corner"
    case "CURVE":
    case "SPLINE":
      return "curve"
    case "INSTANCE":
      return "instance"
    default:
      return "point"
  }
}

/** Evaluates a field on a component's domain (curve domain via per-curve proxies). */
function evalOn<T>(field: Field<T>, component: GeoState, domain: ElementDomain): T[] {
  if (domain === "curve") return evaluateOnCurves(field, component)
  if (domain === "instance") {
    return evaluateFieldArray(field, component.domains.instance.count, instanceFieldState(component), "instance")
  }
  return evaluateFieldArray(field, component.domains[domain].count, component, domain)
}

function domainSize(component: GeoState, domain: ElementDomain) {
  return domain === "curve" ? (component.curves?.length ?? 0) : component.domains[domain].count
}

function indicesOf(mask: boolean[]) {
  const out: number[] = []
  mask.forEach((value, i) => {
    if (value) out.push(i)
  })
  return out
}

// ---------------------------------------------------------------------------
// Separate / Delete
// ---------------------------------------------------------------------------

/** geometry::separate_geometry, keeping elements where `keep` is true. */
function separateSet(set: GeometrySet, domain: ElementDomain, mode: DeleteMode, keepField: Field<boolean>) {
  if (set.points && domain === "point") {
    const keep = evalOn(keepField, set.points, "point").map(Boolean)
    if (!keep.every(Boolean)) set.points = gatherPoints(set.points, indicesOf(keep))
  }
  if (set.mesh && (domain === "point" || domain === "edge" || domain === "face")) {
    const keep = evalOn(keepField, set.mesh, domain).map(Boolean)
    if (!keep.every(Boolean)) set.mesh = meshCopySelection(set.mesh, keep, domain, mode)
  }
  if (set.curve && (domain === "point" || domain === "curve")) {
    const keep = evalOn(keepField, set.curve, domain).map(Boolean)
    if (!keep.every(Boolean)) {
      set.curve = domain === "point" ? curvesKeepPoints(set.curve, keep) : gatherCurves(set.curve, indicesOf(keep))
    }
  }
}

function separate(geometry: GeoState, domain: ElementDomain, mode: DeleteMode, keepField: Field<boolean>): GeoState {
  if (domain === "instance") {
    return modifyTopLevel(geometry, {
      instances: (instances) => {
        const keep = evalOn(keepField, instances, "instance").map(Boolean)
        return keep.every(Boolean) ? instances : gatherInstances(instances, indicesOf(keep))
      },
    })
  }
  return foreachRealGeometry(geometry, (set) => separateSet(set, domain, mode, keepField))
}

function invert(field: Field<boolean>): Field<boolean> {
  return createField(`not ${field.label}`, "bool", (index, context) => !field.evaluate(index, context))
}

// ---------------------------------------------------------------------------
// Duplicate
// ---------------------------------------------------------------------------

const DUPLICATE_INDEX = "__duplicate_index"

function duplicateMap(selection: boolean[], counts: number[]) {
  const map: number[] = []
  const copy: number[] = []
  selection.forEach((selected, i) => {
    if (!selected) return
    const count = Math.max(0, counts[i])
    for (let k = 0; k < count; k += 1) {
      map.push(i)
      copy.push(k)
    }
  })
  return { map, copy }
}

/** Stores the duplicate index and hashes stable ids (copy_stable_id_*). */
function finishDuplicate(state: GeoState, domain: DomainName, copy: number[], idDomain: DomainName = domain) {
  state.domains[domain].attributes[DUPLICATE_INDEX] = { name: DUPLICATE_INDEX, kind: "int", itemSize: 1, data: Int32Array.from(copy) }
  const ids = state.domains[idDomain].attributes.id
  if (ids && idDomain === domain) {
    const data = new Int32Array(copy.length)
    copy.forEach((k, i) => {
      const id = Number(ids.data[i])
      data[i] = k === 0 ? id : hash(id >>> 0, k >>> 0) | 0
    })
    state.domains[domain].attributes.id = { ...ids, data } as AttributeBuffer
  }
  return state
}

function duplicate(ctx: NodeContext, node: BlenderNode, geometry: GeoState): GeoState {
  const domain = nodeDomain(node)
  const selectionField = boolIn(ctx, node, "Selection", true)
  const amountField = floatIn(ctx, node, "Amount", 1)
  const plan = (component: GeoState, d: ElementDomain) => {
    const selection = evalOn(selectionField, component, d).map(Boolean)
    const counts = evalOn(amountField, component, d).map((v) => Math.round(Number(v)))
    return duplicateMap(selection, counts)
  }
  if (domain === "instance") {
    return modifyTopLevel(geometry, {
      instances: (instances) => {
        const { map, copy } = plan(instances, "instance")
        return finishDuplicate(gatherInstances(instances, map), "instance", copy)
      },
    })
  }
  return foreachRealGeometry(geometry, (set) => {
    if (domain === "point") {
      if (set.points) {
        const { map, copy } = plan(set.points, "point")
        set.points = map.length ? finishDuplicate(gatherPoints(set.points, map), "point", copy) : undefined
      }
      if (set.mesh) {
        const { map, copy } = plan(set.mesh, "point")
        set.mesh = map.length ? finishDuplicate(meshFromVertexMap(set.mesh, map), "point", copy) : undefined
      }
      if (set.curve) {
        const curve = set.curve
        const { map, copy } = plan(curve, "point")
        if (!map.length) {
          set.curve = undefined
        } else {
          // Every duplicate becomes a single-point curve of its source curve's type.
          const pointCurve: number[] = []
          ;(curve.curves ?? []).forEach((spline, c) => {
            for (let p = 0; p < spline.count; p += 1) pointCurve[spline.start + p] = c
          })
          const result = gatherPoints(curve, map)
          result.kind = "curve"
          result.curves = map.map((p, i) => ({ ...(curve.curves ?? [])[pointCurve[p]], start: i, count: 1 }))
          set.curve = finishDuplicate(result, "point", copy)
        }
      }
    } else if (domain === "edge") {
      if (!set.mesh) {
        set.points = set.curve = set.mesh = undefined
        return
      }
      const { map, copy } = plan(set.mesh, "edge")
      set.mesh = map.length ? finishDuplicate(meshFromEdgeMap(set.mesh, map), "edge", copy) : undefined
    } else if (domain === "face") {
      set.points = undefined
      set.curve = undefined
      if (!set.mesh) return
      const { map, copy } = plan(set.mesh, "face")
      set.mesh = map.length ? finishDuplicate(meshFromFaceMap(set.mesh, map), "face", copy) : undefined
    } else if (domain === "curve") {
      set.points = undefined
      set.mesh = undefined
      if (!set.curve) return
      const curve = set.curve
      const { map, copy } = plan(curve, "curve")
      if (!map.length) {
        set.curve = undefined
        return
      }
      const result = gatherCurves(curve, map)
      // Curve-domain duplicate index lives on the points of each copied curve.
      const pointCopy: number[] = []
      map.forEach((c, i) => {
        for (let p = 0; p < (curve.curves ?? [])[c].count; p += 1) pointCopy.push(copy[i])
      })
      set.curve = finishDuplicate(result, "point", pointCopy)
    }
  })
}

// ---------------------------------------------------------------------------
// Sort
// ---------------------------------------------------------------------------

/** sorted_indices from node_geo_sort_elements.cc (new -> old map or null when unchanged). */
function sortedIndices(selection: boolean[], groups: number[], weights: number[], groupSingle: boolean, weightSingle: boolean) {
  const size = selection.length
  if (size === 0 || (groupSingle && weightSingle)) return null
  const mask = indicesOf(selection)
  if (mask.length === 0) return null
  let gathered: number[]
  if (groupSingle) {
    gathered = mask.slice().sort((a, b) => (weights[a] === weights[b] ? a - b : weights[a] - weights[b]))
  } else {
    const ids = [...new Set(mask.map((i) => groups[i]))].sort((a, b) => a - b)
    const groupIndex = new Map(ids.map((id, k) => [id, k]))
    const buckets: number[][] = ids.map(() => [])
    mask.forEach((i, pos) => buckets[groupIndex.get(groups[i])!].push(pos))
    if (!weightSingle) {
      for (const bucket of buckets) {
        bucket.sort((a, b) => {
          const wa = weights[mask[a]]
          const wb = weights[mask[b]]
          return wa === wb ? a - b : wa - wb
        })
      }
    }
    gathered = buckets.flat().map((pos) => mask[pos])
  }
  const indices = Array.from({ length: size }, (_, i) => i)
  mask.forEach((position, k) => {
    indices[position] = gathered[k]
  })
  if (indices.every((v, i) => v === i)) return null
  return indices
}

function isSingle(values: number[]) {
  return values.every((v) => v === values[0])
}

function sortElements(ctx: NodeContext, node: BlenderNode, geometry: GeoState): GeoState {
  const domain = nodeDomain(node)
  const selectionField = boolIn(ctx, node, "Selection", true)
  const groupField = floatIn(ctx, node, "Group ID", 0)
  const weightField = floatIn(ctx, node, "Sort Weight", 0)
  const groupLinked = (node.inputs.find((s) => s.name === "Group ID")?.links.length ?? 0) > 0
  const weightLinked = (node.inputs.find((s) => s.name === "Sort Weight")?.links.length ?? 0) > 0
  const order = (component: GeoState, d: ElementDomain) => {
    const selection = evalOn(selectionField, component, d).map(Boolean)
    const groups = evalOn(groupField, component, d).map((v) => Math.round(Number(v)))
    const weights = evalOn(weightField, component, d).map(Number)
    return sortedIndices(selection, groups, weights, !groupLinked || isSingle(groups), !weightLinked || isSingle(weights))
  }
  if (domain === "instance") {
    return modifyTopLevel(geometry, {
      instances: (instances) => {
        const indices = order(instances, "instance")
        return indices ? gatherInstances(instances, indices) : instances
      },
    })
  }
  return foreachRealGeometry(geometry, (set) => {
    if (set.mesh && domain !== "curve" && domain !== "corner") {
      const indices = order(set.mesh, domain)
      if (indices) {
        set.mesh =
          domain === "point"
            ? meshReorderVerts(set.mesh, indices)
            : domain === "edge"
              ? meshReorderEdges(set.mesh, indices)
              : meshReorderFaces(set.mesh, indices)
      }
    }
    if (set.points && domain === "point") {
      const indices = order(set.points, "point")
      if (indices) set.points = gatherPoints(set.points, indices)
    }
    if (set.curve && (domain === "point" || domain === "curve")) {
      const indices = order(set.curve, domain)
      if (indices) set.curve = domain === "curve" ? gatherCurves(set.curve, indices) : curvesReorderPoints(set.curve, indices)
    }
  })
}

// ---------------------------------------------------------------------------
// Split to Instances
// ---------------------------------------------------------------------------

const SPLIT_GROUP_ID = "__split_group_id"

function splitToInstances(ctx: NodeContext, node: BlenderNode, geometry: GeoState): GeoState {
  const domain = nodeDomain(node)
  const selectionField = boolIn(ctx, node, "Selection", true)
  const groupField = floatIn(ctx, node, "Group ID", 0)
  const src = splitGeometry(geometry)
  const groups = new Map<number, GeometrySet>()
  const split = (component: GeoState, d: ElementDomain, make: (indices: number[], mask: boolean[]) => Partial<GeometrySet>) => {
    const selection = evalOn(selectionField, component, d).map(Boolean)
    const ids = evalOn(groupField, component, d).map((v) => Math.round(Number(v)))
    const order: number[] = []
    const members = new Map<number, number[]>()
    selection.forEach((selected, i) => {
      if (!selected) return
      if (!members.has(ids[i])) {
        members.set(ids[i], [])
        order.push(ids[i])
      }
      members.get(ids[i])!.push(i)
    })
    for (const id of order) {
      const indices = members.get(id)!
      const mask = new Array(domainSize(component, d)).fill(false)
      indices.forEach((i) => (mask[i] = true))
      const set = groups.get(id) ?? {}
      Object.assign(set, make(indices, mask))
      groups.set(id, set)
    }
  }
  if (src.mesh && (domain === "point" || domain === "edge" || domain === "face")) {
    const mesh = src.mesh
    split(mesh, domain, (_indices, mask) => ({ mesh: meshCopySelection(mesh, mask, domain as DomainName, "ALL") }))
  }
  if (src.points && domain === "point") {
    const points = src.points
    split(points, "point", (indices) => ({ points: gatherPoints(points, indices) }))
  }
  if (src.curve && (domain === "point" || domain === "curve")) {
    const curve = src.curve
    split(curve, domain, (indices, mask) => ({ curve: domain === "point" ? curvesKeepPoints(curve, mask) : gatherCurves(curve, indices) }))
  }
  if (src.instances && domain === "instance") {
    const instances = src.instances
    split(instances, "instance", (indices) => ({ instances: gatherInstances(instances, indices) }))
  }
  const ids = [...groups.keys()]
  if (ids.length === 0) return createEmptyGeoState(node.name)
  const transforms = new Float32Array(ids.length * 16)
  for (let i = 0; i < ids.length; i += 1) transforms.set([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], i * 16)
  const result = createInstanceGeometry(
    node.name,
    transforms,
    Uint32Array.from(ids, (_, i) => i),
    ids.map((id, i) => ({ key: `${node.name}:group:${i}`, geometry: buildGeometry(groups.get(id)!, `${node.name} ${id}`) })),
  )
  result.domains.instance.attributes[SPLIT_GROUP_ID] = { name: SPLIT_GROUP_ID, kind: "int", itemSize: 1, data: Int32Array.from(ids) }
  return result
}

function attributeOutput(name: string, label: string) {
  return createField(label, "float", (index, context) => {
    const state = context.state
    if (!state) return 0
    const value = readNamedAttribute(state, context.domain, name, index)
    return typeof value === "number" ? Math.round(value) : 0
  })
}

export function registerElementNodes() {
  registerNode("DELETE_GEOMETRY", (ctx, node) => {
    const mode = String(node.mode ?? "ALL").toUpperCase() as DeleteMode
    const keep = invert(boolIn(ctx, node, "Selection", true))
    return separate(readGeometry(ctx, node, "Geometry"), nodeDomain(node), mode, keep)
  })

  registerNode("SEPARATE_GEOMETRY", (ctx, node, socketId) => {
    const selection = boolIn(ctx, node, "Selection", true)
    const keep = socketId === "Inverted" ? invert(selection) : selection
    return separate(readGeometry(ctx, node, "Geometry"), nodeDomain(node), "ALL", keep)
  })

  registerNode("DUPLICATE_ELEMENTS", (ctx, node, socketId) => {
    if (socketId === "Duplicate Index") return attributeOutput(DUPLICATE_INDEX, "Duplicate Index")
    const geometry = readGeometry(ctx, node, "Geometry")
    const result = duplicate(ctx, node, geometry)
    return componentIsEmpty(result) && result.kind !== "instances" ? createEmptyGeoState(node.name) : result
  })

  registerNode("SORT_ELEMENTS", (ctx, node) => sortElements(ctx, node, readGeometry(ctx, node, "Geometry")))

  registerNode("SPLIT_TO_INSTANCES", (ctx, node, socketId) => {
    if (socketId === "Group ID") return attributeOutput(SPLIT_GROUP_ID, "Group ID")
    return splitToInstances(ctx, node, readGeometry(ctx, node, "Geometry"))
  })
}
