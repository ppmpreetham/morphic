/**
 * Geometry-set plumbing shared by geometry nodes, ported from Blender:
 *   - geometry/intern/foreach_geometry.cc (foreach_real_geometry)
 *   - geometry/intern/realize_instances.cc (realize_instances with selection/depth,
 *     instance attribute propagation and id hashing)
 *
 * The runtime stores a Blender GeometrySet as a single GeoState: one component of kind
 * mesh / points / curve / instances, or a "component shell" (instances geometry with
 * metadata.componentShell) whose references are the components. `splitGeometry` /
 * `buildGeometry` convert between that and an explicit GeometrySet record.
 *
 * Usage for other node families:
 *   - `foreachRealGeometry(state, (set) => { set.mesh = op(set.mesh) })` applies an operation
 *     to the real components of the top level and of every instance reference (recursively),
 *     like Blender's geometry::foreach_real_geometry. The callback may add instances
 *     (`set.instances`), which are joined after the existing instances.
 *   - `mapRealComponents(state, { mesh, points, curve })` is the same with one function per
 *     component type.
 *   - `modifyTopLevel(state, { mesh, points, curve, instances })` only touches the top-level
 *     components (Set Position / Set ID style nodes).
 *   - `instanceFieldState(instances)` returns a state whose instance domain also exposes
 *     "position" (the instance translations) for field evaluation on the instance domain.
 */
import { Matrix4 } from "three"
import { hash } from "./blender/noise"
import { evaluateCurves, interpolateToEvaluated } from "./curves"
import { cloneGeoState, createEmptyGeoState, ensureAttribute } from "./geo"
import {
  componentShell,
  geometryComponents,
  joinCurves,
  joinInstances,
  joinMeshes,
  joinPointClouds,
  transformGeometryInPlace,
} from "./mesh"
import type { AttributeBuffer, AttributeKind, GeoState, InstanceReference, NumericArray } from "./types"

export interface GeometrySet {
  mesh?: GeoState
  points?: GeoState
  curve?: GeoState
  instances?: GeoState
}

const IDENTITY = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]

export function componentIsEmpty(state: GeoState | undefined): boolean {
  if (!state || state.kind === "empty") return true
  if (state.kind === "instances") return state.domains.instance.count === 0
  if (state.kind === "curve") return state.domains.point.count === 0 || (state.curves?.length ?? 0) === 0
  return state.domains.point.count === 0
}

/** Splits a runtime geometry into its components (Blender GeometrySet). */
export function splitGeometry(state: GeoState): GeometrySet {
  const set: GeometrySet = {}
  for (const component of geometryComponents(state)) {
    switch (component.kind) {
      case "mesh":
        set.mesh = set.mesh ? joinMeshes(component.label, [set.mesh, component]) : component
        break
      case "points":
        set.points = set.points ? joinPointClouds(component.label, [set.points, component]) : component
        break
      case "curve":
        set.curve = set.curve ? joinCurves(component.label, [set.curve, component]) : component
        break
      case "instances":
        set.instances = set.instances ? joinInstances(component.label, [set.instances, component]) : component
        break
      default:
        break
    }
  }
  return set
}

/** Builds a runtime geometry from components; empty components are dropped. */
export function buildGeometry(set: GeometrySet, label = "Geometry"): GeoState {
  const components = [set.mesh, set.points, set.curve, set.instances].filter(
    (component): component is GeoState => !componentIsEmpty(component),
  )
  if (components.length === 0) return createEmptyGeoState(label)
  if (components.length === 1) return components[0]
  return componentShell(label, components)
}

/** Returns a copy of `instances` whose references are mapped through `fn` (each unique once). */
export function mapInstanceReferences(instances: GeoState, fn: (geometry: GeoState) => GeoState): GeoState {
  const cache = new Map<GeoState, GeoState>()
  const references: InstanceReference[] = instances.references.map((reference) => {
    let mapped = cache.get(reference.geometry)
    if (!mapped) {
      mapped = fn(reference.geometry)
      cache.set(reference.geometry, mapped)
    }
    return { ...reference, geometry: mapped }
  })
  return { ...instances, references }
}

/**
 * Blender's geometry::foreach_real_geometry: `fn` receives a set holding the real components
 * (no instances) of the top-level geometry and of every instance reference. Instances the
 * callback adds are joined after the instances that were already there.
 */
export function foreachRealGeometry(state: GeoState, fn: (set: GeometrySet) => void): GeoState {
  const cache = new Map<GeoState, GeoState>()
  const recurse = (geometry: GeoState): GeoState => {
    const cached = cache.get(geometry)
    if (cached) return cached
    const set = splitGeometry(geometry)
    const existing = set.instances
    const real: GeometrySet = { mesh: set.mesh, points: set.points, curve: set.curve }
    fn(real)
    let instances = existing ? mapInstanceReferences(existing, recurse) : undefined
    if (real.instances && !componentIsEmpty(real.instances)) {
      instances = instances ? joinInstances(instances.label, [instances, real.instances]) : real.instances
    }
    const result = buildGeometry({ mesh: real.mesh, points: real.points, curve: real.curve, instances }, geometry.label)
    cache.set(geometry, result)
    return result
  }
  return recurse(state)
}

export interface ComponentHandlers {
  mesh?: (mesh: GeoState) => GeoState | undefined
  points?: (points: GeoState) => GeoState | undefined
  curve?: (curve: GeoState) => GeoState | undefined
  instances?: (instances: GeoState) => GeoState | undefined
}

/** foreachRealGeometry with one handler per real component type. */
export function mapRealComponents(state: GeoState, handlers: Omit<ComponentHandlers, "instances">): GeoState {
  return foreachRealGeometry(state, (set) => {
    if (set.mesh && handlers.mesh) set.mesh = handlers.mesh(set.mesh)
    if (set.points && handlers.points) set.points = handlers.points(set.points)
    if (set.curve && handlers.curve) set.curve = handlers.curve(set.curve)
  })
}

/** Applies handlers to the top-level components only (no recursion into instances). */
export function modifyTopLevel(state: GeoState, handlers: ComponentHandlers): GeoState {
  const set = splitGeometry(state)
  if (set.mesh && handlers.mesh) set.mesh = handlers.mesh(set.mesh)
  if (set.points && handlers.points) set.points = handlers.points(set.points)
  if (set.curve && handlers.curve) set.curve = handlers.curve(set.curve)
  if (set.instances && handlers.instances) set.instances = handlers.instances(set.instances)
  return buildGeometry(set, state.label)
}

/**
 * Instances evaluate fields on the instance domain. Blender's Position input there is the
 * instance translation; expose it as an instance "position" attribute on a shallow proxy.
 */
export function instanceFieldState(instances: GeoState): GeoState {
  if (instances.domains.instance.attributes.position) return instances
  const count = instances.domains.instance.count
  const transform = instances.domains.instance.attributes.transform
  const position = new Float32Array(count * 3)
  for (let i = 0; i < count; i += 1) {
    position[i * 3] = Number(transform?.data[i * 16 + 12] ?? 0)
    position[i * 3 + 1] = Number(transform?.data[i * 16 + 13] ?? 0)
    position[i * 3 + 2] = Number(transform?.data[i * 16 + 14] ?? 0)
  }
  return {
    ...instances,
    domains: {
      ...instances.domains,
      instance: {
        count,
        attributes: {
          ...instances.domains.instance.attributes,
          position: { name: "position", kind: "vec3", itemSize: 3, data: position },
        },
      },
    },
  }
}

/** Instance transform matrices (column-major, 16 per instance). */
export function instanceTransforms(instances: GeoState): Float32Array {
  const count = instances.domains.instance.count
  const attribute = instances.domains.instance.attributes.transform
  const out = new Float32Array(count * 16)
  for (let i = 0; i < count; i += 1) {
    if (attribute) out.set(attribute.data.subarray(i * 16, i * 16 + 16), i * 16)
    else out.set(IDENTITY, i * 16)
  }
  return out
}

/** Instance attribute names that are runtime bookkeeping, never propagated. */
export const INSTANCE_BUILTINS = new Set(["transform", "reference_index", "instance_transform", ".reference_index", "position"])

// ---------------------------------------------------------------------------
// Realize Instances
// ---------------------------------------------------------------------------

export interface RealizeOptions {
  /** Top-level instance selection (default: all). */
  selection?: boolean[]
  /** Per top-level instance depth; Infinity (or undefined) realizes every level. */
  depths?: number[]
}

interface Fallback {
  kind: AttributeKind
  itemSize: number
  value: number[]
}

interface RealizeTask {
  component: GeoState
  transform: number[]
  fallbacks: Map<string, Fallback>
  id: number
}

interface KeptInstances {
  instances: GeoState
  transform: number[]
  fallbacks: Map<string, Fallback>
}

function multiply(a: ArrayLike<number>, b: ArrayLike<number>): number[] {
  return new Matrix4().fromArray(Array.from(a)).multiply(new Matrix4().fromArray(Array.from(b))).elements.slice()
}

function readItem(attribute: AttributeBuffer, index: number): number[] {
  const out: number[] = []
  for (let c = 0; c < attribute.itemSize; c += 1) out.push(Number(attribute.data[index * attribute.itemSize + c] ?? 0))
  return out
}

function isIdentity(m: ArrayLike<number>) {
  for (let i = 0; i < 16; i += 1) if (Math.abs(m[i] - IDENTITY[i]) > 0) return false
  return true
}

function newArray(kind: AttributeKind, length: number): NumericArray {
  if (kind === "int") return new Int32Array(length)
  if (kind === "bool") return new Uint32Array(length)
  return new Float32Array(length)
}

/** Adds instance attribute fallbacks that the component itself does not have. */
function applyFallbacks(component: GeoState, fallbacks: Map<string, Fallback>) {
  const domain = "point" as const
  const store = component.kind === "instances" ? component.domains.instance : component.domains[domain]
  for (const [name, fallback] of fallbacks) {
    if (name === "id") continue
    const exists = Object.values(component.domains).some((d) => d.attributes[name])
    if (exists) continue
    const count = store.count
    const data = newArray(fallback.kind, count * fallback.itemSize)
    for (let i = 0; i < count; i += 1) {
      for (let c = 0; c < fallback.itemSize; c += 1) data[i * fallback.itemSize + c] = fallback.value[c] ?? 0
    }
    store.attributes[name] = { name, kind: fallback.kind, itemSize: fallback.itemSize, data } as AttributeBuffer
  }
}

function hasRealized(state: GeoState): boolean {
  return state.kind === "instances" && !componentIsEmpty(state)
}

/**
 * Blender's realize_instances (node: Realize Instances). Selected top-level instances are
 * realized down to their depth; others stay instances. Instance attributes propagate to the
 * realized point domain; an "id" attribute is created when any input has one, hashing the
 * nested instance ids like Blender (`noise::hash(parent_id, id)`).
 */
export function realizeInstancesBlender(state: GeoState, options: RealizeOptions = {}): GeoState {
  const top = splitGeometry(state)
  if (!top.instances || !hasRealized(top.instances)) return state
  const topCount = top.instances.domains.instance.count
  const depths = Array.from({ length: topCount }, (_, i) => {
    const depth = options.depths?.[i]
    return depth === undefined ? Infinity : depth
  })
  const selected = Array.from({ length: topCount }, (_, i) => (options.selection ? Boolean(options.selection[i]) : true) && depths[i] !== 0)

  // Does anything reachable carry an id attribute? (create_id_attribute)
  let createId = false
  const scanIds = (geometry: GeoState, depth: number, maxDepth: number) => {
    for (const component of geometryComponents(geometry)) {
      if (component.kind === "instances") {
        if (depth >= maxDepth) continue
        if (component.domains.instance.attributes.id) createId = true
        for (const reference of component.references) scanIds(reference.geometry, depth + 1, maxDepth)
      } else if (Object.values(component.domains).some((d) => d.attributes.id)) {
        createId = true
      }
    }
  }
  {
    const topComponents = [top.mesh, top.points, top.curve].filter((c): c is GeoState => Boolean(c))
    for (const component of topComponents) if (Object.values(component.domains).some((d) => d.attributes.id)) createId = true
    const instances = top.instances
    let anySelected = false
    for (let i = 0; i < topCount; i += 1) {
      if (!selected[i]) continue
      anySelected = true
      const reference = instances.references[Number(instances.domains.instance.attributes.reference_index?.data[i] ?? 0)]
      if (reference) scanIds(reference.geometry, 1, depths[i])
    }
    if (anySelected && instances.domains.instance.attributes.id) createId = true
  }

  const meshTasks: RealizeTask[] = []
  const pointTasks: RealizeTask[] = []
  const curveTasks: RealizeTask[] = []
  const kept: KeptInstances[] = []

  // Unselected top-level instances are kept first (propagate_instances_to_keep).
  if (selected.some((s) => !s)) {
    kept.push({ instances: subsetInstances(top.instances, selected.map((s) => !s)), transform: IDENTITY, fallbacks: new Map() })
  }

  const gatherInstances = (
    instances: GeoState,
    currentDepth: number,
    targetDepth: number,
    transform: number[],
    fallbacks: Map<string, Fallback>,
    baseId: number,
  ) => {
    const transforms = instanceTransforms(instances)
    const referenceIndex = instances.domains.instance.attributes.reference_index
    const storedIds = instances.domains.instance.attributes.id
    const instanceAttributes = Object.entries(instances.domains.instance.attributes).filter(
      ([name]) => !INSTANCE_BUILTINS.has(name),
    )
    const isTop = currentDepth === 0
    for (let i = 0; i < instances.domains.instance.count; i += 1) {
      if (isTop && !selected[i]) continue
      const childTarget = isTop ? depths[i] : targetDepth
      const reference = instances.references[Number(referenceIndex?.data[i] ?? 0)]
      if (!reference) continue
      const nextFallbacks = new Map(fallbacks)
      for (const [name, attribute] of instanceAttributes) {
        if (name === "id") continue
        nextFallbacks.set(name, { kind: attribute.kind, itemSize: attribute.itemSize, value: readItem(attribute, i) })
      }
      let id = 0
      if (createId) {
        const local = storedIds ? Number(storedIds.data[i]) : i
        id = hash(baseId >>> 0, local >>> 0) | 0
      }
      gather(
        reference.geometry,
        currentDepth + 1,
        childTarget,
        multiply(transform, transforms.subarray(i * 16, i * 16 + 16)),
        nextFallbacks,
        id,
      )
    }
  }

  const gather = (
    geometry: GeoState,
    currentDepth: number,
    targetDepth: number,
    transform: number[],
    fallbacks: Map<string, Fallback>,
    id: number,
  ) => {
    const set = splitGeometry(geometry)
    // Component order follows Blender's GeometryComponent::Type enum: Mesh, PointCloud, Instance, Curve.
    if (set.mesh && !componentIsEmpty(set.mesh)) meshTasks.push({ component: set.mesh, transform, fallbacks, id })
    if (set.points && !componentIsEmpty(set.points)) pointTasks.push({ component: set.points, transform, fallbacks, id })
    if (set.instances && !componentIsEmpty(set.instances)) {
      if (currentDepth === targetDepth) {
        kept.push({ instances: set.instances, transform, fallbacks })
      } else {
        gatherInstances(set.instances, currentDepth, targetDepth, transform, fallbacks, id)
      }
    }
    if (set.curve && !componentIsEmpty(set.curve)) curveTasks.push({ component: set.curve, transform, fallbacks, id })
  }

  gather(state, 0, Infinity, IDENTITY, new Map(), 0)

  const realizeTasks = (tasks: RealizeTask[], join: (label: string, parts: GeoState[]) => GeoState) => {
    if (tasks.length === 0) return undefined
    const parts = tasks.map((task) => {
      const copy = cloneGeoState(task.component)
      if (!isIdentity(task.transform)) transformGeometryInPlace(copy, task.transform)
      applyFallbacks(copy, task.fallbacks)
      if (createId && tasks.length > 1) {
        const store = copy.domains.point
        const stored = store.attributes.id
        const ids = new Int32Array(store.count)
        for (let i = 0; i < store.count; i += 1) {
          ids[i] = hash(task.id >>> 0, (stored ? Number(stored.data[i]) : i) >>> 0) | 0
        }
        store.attributes.id = { name: "id", kind: "int", itemSize: 1, data: ids }
      }
      return copy
    })
    if (parts.length === 1) return parts[0]
    return join(`${state.label} Realized`, parts)
  }

  const result: GeometrySet = {
    mesh: realizeTasks(meshTasks, joinMaterialMeshes),
    points: realizeTasks(pointTasks, joinPointClouds),
    curve: realizeTasks(curveTasks, joinCurves),
  }
  if (kept.length > 0) {
    const parts = kept.map((entry) => {
      const copy: GeoState = {
        ...entry.instances,
        domains: { ...entry.instances.domains, instance: { count: entry.instances.domains.instance.count, attributes: { ...entry.instances.domains.instance.attributes } } },
      }
      const transforms = instanceTransforms(copy)
      if (!isIdentity(entry.transform)) {
        for (let i = 0; i < copy.domains.instance.count; i += 1) {
          transforms.set(multiply(entry.transform, transforms.subarray(i * 16, i * 16 + 16)), i * 16)
        }
      }
      copy.domains.instance.attributes.transform = { name: "transform", kind: "mat4", itemSize: 16, data: transforms }
      applyFallbacks(copy, entry.fallbacks)
      return copy
    })
    result.instances = compactReferences(parts.length === 1 ? parts[0] : joinInstances(`${state.label} Instances`, parts))
  }
  const out = buildGeometry(result, state.label)
  return out
}

/** Keeps the selected instances (attributes and references preserved). */
export function subsetInstances(instances: GeoState, keep: boolean[]): GeoState {
  const indices: number[] = []
  keep.forEach((k, i) => {
    if (k) indices.push(i)
  })
  const result = createEmptyGeoState(instances.label)
  result.kind = "instances"
  result.references = instances.references
  result.metadata = { ...instances.metadata, captured: instances.metadata.captured.slice(), sourceNodes: instances.metadata.sourceNodes.slice() }
  result.domains.instance.count = indices.length
  for (const [name, attribute] of Object.entries(instances.domains.instance.attributes)) {
    const data = newArray(attribute.kind, indices.length * attribute.itemSize)
    indices.forEach((from, to) => {
      for (let c = 0; c < attribute.itemSize; c += 1) data[to * attribute.itemSize + c] = attribute.data[from * attribute.itemSize + c]
    })
    result.domains.instance.attributes[name] = { ...attribute, data }
  }
  ensureAttribute(result, "instance", "transform", "mat4")
  return result
}

// ---------------------------------------------------------------------------
// Materials (mesh material slots + material_index)
// ---------------------------------------------------------------------------

/** Material slot names of a mesh (Blender's mesh->mat). */
export function meshMaterials(mesh: GeoState): string[] {
  const materials = mesh.metadata.materials
  if (materials) return materials
  if (mesh.metadata.materialName) return [mesh.metadata.materialName]
  // Blender's mesh primitives start with one empty material slot (ensure_default_slot);
  // assume that for meshes with faces whose slots were never set.
  return mesh.kind === "mesh" && mesh.domains.face.count > 0 ? [""] : []
}

export function setMeshMaterials(mesh: GeoState, materials: string[]) {
  ;mesh.metadata.materials = materials
  mesh.metadata.materialName = materials.find((name) => name !== "") ?? undefined
}

/**
 * Joins meshes like Blender's join/realize: material slots are merged into one ordered set
 * and each part's material_index is remapped into it.
 */
export function joinMaterialMeshes(label: string, parts: GeoState[]): GeoState {
  // Meshes without materials contribute one empty slot (Blender's nullptr material).
  const all: string[] = []
  const remaps = parts.map((part) => {
    const materials = meshMaterials(part)
    return (materials.length > 0 ? materials : [""]).map((name) => {
      let index = all.indexOf(name)
      if (index < 0) {
        index = all.length
        all.push(name)
      }
      return index
    })
  })
  const prepared = parts.map((part, i) => {
    const remap = remaps[i]
    if (remap.every((to, from) => to === from)) return part
    const copy = { ...part, domains: { ...part.domains, face: { count: part.domains.face.count, attributes: { ...part.domains.face.attributes } } } }
    const source = part.domains.face.attributes.material_index
    const data = new Int32Array(part.domains.face.count)
    for (let f = 0; f < data.length; f += 1) {
      const local = source ? Number(source.data[f]) : 0
      data[f] = remap[Math.min(Math.max(local, 0), remap.length - 1)] ?? 0
    }
    copy.domains.face.attributes.material_index = { name: "material_index", kind: "int", itemSize: 1, data }
    return copy
  })
  const joined = joinMeshes(label, prepared)
  if (all.some((name) => name !== "")) setMeshMaterials(joined, all)
  return joined
}

// ---------------------------------------------------------------------------
// Bounds (GeometrySet::compute_boundbox_without_instances)
// ---------------------------------------------------------------------------

export interface Bounds3 {
  min: [number, number, number]
  max: [number, number, number]
}

function padInto(bounds: Bounds3 | null, x: number, y: number, z: number, r: number): Bounds3 {
  const b = bounds ?? { min: [Infinity, Infinity, Infinity], max: [-Infinity, -Infinity, -Infinity] }
  b.min[0] = Math.min(b.min[0], x - r)
  b.min[1] = Math.min(b.min[1], y - r)
  b.min[2] = Math.min(b.min[2], z - r)
  b.max[0] = Math.max(b.max[0], x + r)
  b.max[1] = Math.max(b.max[1], y + r)
  b.max[2] = Math.max(b.max[2], z + r)
  return b
}

/** Bounds of the real (non-instance) components; curves use evaluated positions. */
export function boundsWithoutInstances(state: GeoState, useRadius: boolean): Bounds3 | null {
  let bounds: Bounds3 | null = null
  const set = splitGeometry(state)
  if (set.points && !componentIsEmpty(set.points)) {
    const p = set.points.domains.point.attributes.position?.data
    const radius = set.points.domains.point.attributes.radius?.data
    for (let i = 0; i < set.points.domains.point.count; i += 1) {
      const r = useRadius ? Number(radius?.[i] ?? 0.01) : 0
      bounds = padInto(bounds, p?.[i * 3] ?? 0, p?.[i * 3 + 1] ?? 0, p?.[i * 3 + 2] ?? 0, r)
    }
  }
  if (set.mesh && !componentIsEmpty(set.mesh)) {
    const p = set.mesh.domains.point.attributes.position?.data
    for (let i = 0; i < set.mesh.domains.point.count; i += 1) {
      bounds = padInto(bounds, p?.[i * 3] ?? 0, p?.[i * 3 + 1] ?? 0, p?.[i * 3 + 2] ?? 0, 0)
    }
  }
  if (set.curve && !componentIsEmpty(set.curve)) {
    const curve = set.curve
    const radius = curve.domains.point.attributes.radius
    evaluateCurves(curve).forEach((ev, splineIndex) => {
      const spline = curve.curves![splineIndex]
      let radii: number[] | null = null
      if (useRadius && radius) {
        const src = Array.from({ length: spline.count }, (_, k) => [Number(radius.data[spline.start + k])])
        radii = interpolateToEvaluated(ev, src).map((v) => v[0])
      }
      ev.positions.forEach((p, k) => {
        const r = useRadius ? (radii ? radii[k] ?? 0.01 : 0.01) : 0
        bounds = padInto(bounds, p[0], p[1], p[2], r)
      })
    })
  }
  return bounds
}

// ---------------------------------------------------------------------------
// Instance references / joining
// ---------------------------------------------------------------------------

/**
 * Merges references that point at the same geometry and drops unused ones
 * (Instances::add_reference dedup + remove_unused_references).
 */
export function compactReferences(instances: GeoState): GeoState {
  if (instances.kind !== "instances" || instances.metadata.componentShell) return instances
  const count = instances.domains.instance.count
  const referenceIndex = instances.domains.instance.attributes.reference_index
  const unique: InstanceReference[] = []
  const byGeometry = new Map<GeoState, number>()
  const handles = new Int32Array(count)
  for (let i = 0; i < count; i += 1) {
    const reference = instances.references[Number(referenceIndex?.data[i] ?? 0)]
    if (!reference) {
      handles[i] = 0
      continue
    }
    let handle = byGeometry.get(reference.geometry)
    if (handle === undefined) {
      handle = unique.length
      unique.push(reference)
      byGeometry.set(reference.geometry, handle)
    }
    handles[i] = handle
  }
  return {
    ...instances,
    references: unique,
    domains: {
      ...instances.domains,
      instance: {
        count,
        attributes: {
          ...instances.domains.instance.attributes,
          reference_index: { name: "reference_index", kind: "int", itemSize: 1, data: handles },
        },
      },
    },
  }
}

/** Blender's join_geometries: components of each type are merged into one. */
export function joinGeometries(label: string, inputs: GeoState[]): GeoState {
  const meshes: GeoState[] = []
  const points: GeoState[] = []
  const curves: GeoState[] = []
  const instances: GeoState[] = []
  for (const input of inputs) {
    const set = splitGeometry(input)
    if (set.mesh && !componentIsEmpty(set.mesh)) meshes.push(set.mesh)
    if (set.points && !componentIsEmpty(set.points)) points.push(set.points)
    if (set.curve && !componentIsEmpty(set.curve)) curves.push(set.curve)
    if (set.instances && !componentIsEmpty(set.instances)) instances.push(set.instances)
  }
  const result: GeometrySet = {}
  if (meshes.length) result.mesh = meshes.length === 1 ? meshes[0] : joinMaterialMeshes(label, meshes)
  if (points.length) result.points = points.length === 1 ? points[0] : joinPointClouds(label, points)
  if (curves.length) result.curve = curves.length === 1 ? curves[0] : joinCurves(label, curves)
  if (instances.length) result.instances = instances.length === 1 ? instances[0] : compactReferences(joinInstances(label, instances))
  return buildGeometry(result, label)
}
