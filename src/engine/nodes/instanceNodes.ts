/**
 * Instance and geometry-set nodes, ported from blender/source/blender/nodes/geometry/nodes:
 * node_geo_{set_position,set_id,join_geometry,realize_instances,instance_on_points,
 * translate/rotate/scale_instances,set_instance_transform,input_instance_*,instances_to_points,
 * geometry_to_instance,separate_components}.cc
 */
import { Euler, Matrix4, Vector3 } from "three"
import {
  boundsWithoutInstances,
  buildGeometry,
  compactReferences,
  componentIsEmpty,
  foreachRealGeometry,
  instanceFieldState,
  instanceTransforms,
  joinGeometries,
  modifyTopLevel,
  realizeInstancesBlender,
  splitGeometry,
} from "../componentOps"
import { HANDLE_BASIS, splineData } from "../curves"
import { createField, positionField, type Field } from "../fields"
import {
  cloneGeoState,
  composeTransformMatrix,
  createEmptyGeoState,
  createInstanceGeometry,
  createPointsGeometry,
  ensureAttribute,
  sampleAttribute,
} from "../geo"
import {
  emptyFieldContext,
  evaluateFieldArray,
  pushSelectionDebug,
  readGeometry,
  readInput,
  readLinkedGeometries,
  readLinkedValue,
  readVec3Field,
  type NodeContext,
} from "../context"
import { joinInstances, refreshTriangulation } from "../mesh"
import type { AttributeBuffer, AttributeKind, BlenderNode, DomainName, GeoState, NumericArray, Vec3 } from "../types"
import { createMatrixValue, isFieldValue, isMatrixValue } from "../values"
import { registerNode } from "./registry"
import { boolIn, floatIn, hasInput, vec3In } from "./inputDefaults"

type AnyField = Field<boolean | number | Vec3>

function newArray(kind: AttributeKind, length: number): NumericArray {
  if (kind === "int") return new Int32Array(length)
  if (kind === "bool") return new Uint32Array(length)
  return new Float32Array(length)
}

/** Evaluates a vec3 input whose implicit default is the Position field (e.g. Set Position). */
function readPositionLike(ctx: NodeContext, node: BlenderNode, name: string): Field<Vec3> {
  const linked = readLinkedValue(ctx, readInput(node, name))
  return linked && isFieldValue(linked) ? readVec3Field(ctx, node, name) : positionField
}

/** try_capture_field_on_geometry for one attribute (unselected keep old value / default 0). */
function captureAttribute(
  state: GeoState,
  domain: DomainName,
  name: string,
  kind: AttributeKind,
  selection: boolean[],
  values: Array<number | boolean | number[]>,
) {
  const store = state.domains[domain]
  const existing = store.attributes[name]
  const itemSize = kind === "vec3" ? 3 : kind === "vec2" ? 2 : kind === "mat4" ? 16 : 1
  const data = newArray(kind, store.count * itemSize)
  if (existing && existing.itemSize === itemSize) data.set(existing.data.subarray(0, store.count * itemSize))
  for (let i = 0; i < store.count; i += 1) {
    if (!selection[i]) continue
    const value = values[i]
    if (Array.isArray(value)) {
      for (let c = 0; c < itemSize; c += 1) data[i * itemSize + c] = Number(value[c] ?? 0)
    } else {
      data[i * itemSize] = kind === "int" ? Math.round(Number(value)) : Number(value)
    }
  }
  store.attributes[name] = { name, kind, itemSize, data } as AttributeBuffer
}

// ---------------------------------------------------------------------------
// Set Position
// ---------------------------------------------------------------------------

function setPointPositions(
  source: GeoState,
  selectionField: Field<boolean>,
  position: Field<Vec3>,
  offset: Field<Vec3>,
): GeoState {
  const count = source.domains.point.count
  const selection = evaluateFieldArray(selectionField, count, source, "point").map(Boolean)
  const positions = evaluateFieldArray(position, count, source, "point")
  const offsets = evaluateFieldArray(offset, count, source, "point")
  const result = cloneGeoState(source)
  const attribute = ensureAttribute(result, "point", "position", "vec3")
  const old = attribute.data.slice()

  if (source.kind === "curve" && (source.curves ?? []).some((spline) => spline.type === "BEZIER")) {
    // Handles move with their points (node_geo_set_position.cc: set_curves_position).
    const left = new Float32Array(count * 3)
    const right = new Float32Array(count * 3)
    const storedLeft = source.domains.point.attributes.handle_left
    const storedRight = source.domains.point.attributes.handle_right
    if (storedLeft) left.set(storedLeft.data.subarray(0, count * 3))
    if (storedRight) right.set(storedRight.data.subarray(0, count * 3))
    ;(source.curves ?? []).forEach((spline, splineIndex) => {
      if (spline.type !== "BEZIER") return
      const data = splineData(source, splineIndex)
      for (let k = 0; k < spline.count; k += 1) {
        left.set(data.handlesLeft[k], (spline.start + k) * 3)
        right.set(data.handlesRight[k], (spline.start + k) * 3)
      }
    })
    for (let i = 0; i < count; i += 1) {
      if (!selection[i]) continue
      for (let c = 0; c < 3; c += 1) {
        const delta = positions[i][c] + offsets[i][c] - old[i * 3 + c]
        left[i * 3 + c] += delta
        right[i * 3 + c] += delta
      }
    }
    result.domains.point.attributes.handle_left = { name: "handle_left", kind: "vec3", itemSize: 3, data: left }
    result.domains.point.attributes.handle_right = { name: "handle_right", kind: "vec3", itemSize: 3, data: right }
    delete result.domains.point.attributes[HANDLE_BASIS]
  }

  for (let i = 0; i < count; i += 1) {
    if (!selection[i]) continue
    attribute.data[i * 3] = positions[i][0] + offsets[i][0]
    attribute.data[i * 3 + 1] = positions[i][1] + offsets[i][1]
    attribute.data[i * 3 + 2] = positions[i][2] + offsets[i][2]
  }
  delete result.domains.point.attributes.normal
  if (result.kind === "mesh") refreshTriangulation(result)
  return result
}

function setInstancePositions(
  source: GeoState,
  selectionField: Field<boolean>,
  position: Field<Vec3>,
  offset: Field<Vec3>,
): GeoState {
  const fieldState = instanceFieldState(source)
  const count = source.domains.instance.count
  const selection = evaluateFieldArray(selectionField, count, fieldState, "instance").map(Boolean)
  const positions = evaluateFieldArray(position, count, fieldState, "instance")
  const offsets = evaluateFieldArray(offset, count, fieldState, "instance")
  const transforms = instanceTransforms(source)
  for (let i = 0; i < count; i += 1) {
    if (!selection[i]) continue
    for (let c = 0; c < 3; c += 1) transforms[i * 16 + 12 + c] = positions[i][c] + offsets[i][c]
  }
  return withTransforms(source, transforms)
}

function withTransforms(instances: GeoState, transforms: Float32Array): GeoState {
  return {
    ...instances,
    domains: {
      ...instances.domains,
      instance: {
        count: instances.domains.instance.count,
        attributes: {
          ...instances.domains.instance.attributes,
          transform: { name: "transform", kind: "mat4", itemSize: 16, data: transforms },
        },
      },
    },
  }
}

// ---------------------------------------------------------------------------
// Instance on Points
// ---------------------------------------------------------------------------

const NON_PROPAGATED = new Set([
  "position",
  "reference_index",
  "transform",
  "normal",
  "handle_left",
  "handle_right",
  "handle_type_left",
  "handle_type_right",
  "nurbs_weight",
  "tilt",
  "material_index",
  "sharp_face",
  "sharp_edge",
])

function instancesFromComponent(
  component: GeoState,
  instance: GeoState,
  fields: {
    selection: Field<boolean>
    pick: Field<boolean>
    index: Field<number>
    rotation: Field<Vec3>
    scale: Field<Vec3>
  },
  label: string,
): GeoState | null {
  const count = component.domains.point.count
  const selection = evaluateFieldArray(fields.selection, count, component, "point").map(Boolean)
  const selected: number[] = []
  selection.forEach((s, i) => {
    if (s) selected.push(i)
  })
  if (selected.length === 0) return null
  const pick = evaluateFieldArray(fields.pick, count, component, "point").map(Boolean)
  const indices = evaluateFieldArray(fields.index, count, component, "point").map((v) => Math.round(Number(v)))
  const rotations = evaluateFieldArray(fields.rotation, count, component, "point")
  const scales = evaluateFieldArray(fields.scale, count, component, "point")
  const positions = component.domains.point.attributes.position?.data

  const references: GeoState[] = []
  const addReference = (geometry: GeoState) => {
    const existing = references.indexOf(geometry)
    if (existing >= 0) return existing
    references.push(geometry)
    return references.length - 1
  }
  const srcInstances = splitGeometry(instance).instances
  const srcTransforms = srcInstances ? instanceTransforms(srcInstances) : null
  const handleMapping = srcInstances ? srcInstances.references.map((reference) => addReference(reference.geometry)) : []
  const fullHandle = addReference(instance)
  const emptyHandle = addReference(createEmptyGeoState(`${label} Empty Reference`))

  const transforms = new Float32Array(selected.length * 16)
  const handles = new Uint32Array(selected.length)
  selected.forEach((i, k) => {
    const position: Vec3 = positions ? [positions[i * 3], positions[i * 3 + 1], positions[i * 3 + 2]] : [0, 0, 0]
    const matrix = composeTransformMatrix(position, rotations[i], scales[i])
    let handle = emptyHandle
    if (pick[i]) {
      if (srcInstances && srcTransforms) {
        const n = srcInstances.domains.instance.count
        const index = ((indices[i] % Math.max(n, 1)) + Math.max(n, 1)) % Math.max(n, 1)
        if (index < n) {
          const srcHandle = Number(srcInstances.domains.instance.attributes.reference_index?.data[index] ?? 0)
          handle = handleMapping[srcHandle] ?? emptyHandle
          matrix.multiply(new Matrix4().fromArray(Array.from(srcTransforms.subarray(index * 16, index * 16 + 16))))
        }
      }
    } else {
      handle = fullHandle
    }
    transforms.set(matrix.elements, k * 16)
    handles[k] = handle
  })

  const result = createInstanceGeometry(
    label,
    transforms,
    handles,
    references.map((geometry, index) => ({ key: `${label}:reference:${index}`, geometry })),
  )

  // Propagate point-domain attributes (other domains are interpolated to points).
  const seen = new Set<string>()
  for (const domain of ["point", "edge", "face", "corner"] as DomainName[]) {
    for (const [name, attribute] of Object.entries(component.domains[domain].attributes)) {
      if (seen.has(name) || NON_PROPAGATED.has(name) || name.startsWith(".") || name.startsWith("__")) continue
      if (name === "radius" && component.kind !== "mesh") continue
      seen.add(name)
      const itemSize = attribute.itemSize
      const data = newArray(attribute.kind, selected.length * itemSize)
      selected.forEach((i, k) => {
        const value = domain === "point" ? null : sampleAttribute(component, domain, name, "point", i)
        for (let c = 0; c < itemSize; c += 1) {
          if (domain === "point") {
            data[k * itemSize + c] = attribute.data[i * itemSize + c]
          } else if (Array.isArray(value)) {
            data[k * itemSize + c] = Number(value[c] ?? 0)
          } else {
            const scalar = Number(value ?? 0)
            data[k * itemSize + c] = attribute.kind === "int" ? Math.round(scalar) : scalar
          }
        }
      })
      result.domains.instance.attributes[name] = { name, kind: attribute.kind, itemSize, data } as AttributeBuffer
    }
  }
  return result
}

// ---------------------------------------------------------------------------
// Matrix fields (Set Instance Transform)
// ---------------------------------------------------------------------------

type MatrixField = (index: number, state: GeoState) => number[]

function readMatrixField(ctx: NodeContext, node: BlenderNode, name: string): MatrixField {
  const socket = readInput(node, name)
  const link = socket?.links[0]
  if (!link) return () => new Matrix4().elements.slice()
  const source = ctx.nodesByName.get(link.node)
  const type = source?.type
  if (source && (type === "INPUT_INSTANCE_TRANSFORM" || source.bl_idname === "GeometryNodeInstanceTransform")) {
    return (index, state) => {
      const transforms = state.domains.instance.attributes.transform
      return transforms ? Array.from(transforms.data.subarray(index * 16, index * 16 + 16)) : new Matrix4().elements.slice()
    }
  }
  if (source && (type === "COMBINE_TRANSFORM" || source.bl_idname === "FunctionNodeCombineTransform")) {
    const translation = readVec3Field(ctx, source, "Translation")
    const rotation = readVec3Field(ctx, source, "Rotation")
    const scale = readVec3Field(ctx, source, "Scale")
    return (index, state) => {
      const context = { state, domain: "instance" as const }
      return composeTransformMatrix(
        translation.evaluate(index, context),
        rotation.evaluate(index, context),
        scale.evaluate(index, context),
      ).elements.slice()
    }
  }
  const value = ctx.evaluateOutput(link.node, link.socket)
  if (value && isMatrixValue(value)) return () => value.elements.slice()
  return () => new Matrix4().elements.slice()
}

/** Blender's mat3_normalized_to_eul: of the two Euler solutions pick the smaller one. */
function matrixToEulerXYZ(m: ArrayLike<number>): Vec3 {
  const cols = [0, 1, 2].map((c) => {
    const v = [m[c * 4], m[c * 4 + 1], m[c * 4 + 2]]
    const l = Math.hypot(v[0], v[1], v[2]) || 1
    return v.map((x) => x / l)
  })
  const cy = Math.hypot(cols[0][0], cols[0][1])
  if (cy > 16 * 1.1920929e-7) {
    const e1: Vec3 = [Math.atan2(cols[1][2], cols[2][2]), Math.atan2(-cols[0][2], cy), Math.atan2(cols[0][1], cols[0][0])]
    const e2: Vec3 = [Math.atan2(-cols[1][2], -cols[2][2]), Math.atan2(-cols[0][2], -cy), Math.atan2(-cols[0][1], -cols[0][0])]
    const s1 = Math.abs(e1[0]) + Math.abs(e1[1]) + Math.abs(e1[2])
    const s2 = Math.abs(e2[0]) + Math.abs(e2[1]) + Math.abs(e2[2])
    return s1 > s2 ? e2 : e1
  }
  return [Math.atan2(-cols[2][1], cols[1][1]), Math.atan2(-cols[0][2], cy), 0]
}

function decompose(state: GeoState | null, index: number) {
  const attribute = state?.domains.instance.attributes.transform
  const m = attribute ? Array.from(attribute.data.subarray(index * 16, index * 16 + 16)) : new Matrix4().elements.slice()
  const matrix = new Matrix4().fromArray(m)
  let scale: Vec3 = [0, 1, 2].map((c) => Math.hypot(m[c * 4], m[c * 4 + 1], m[c * 4 + 2])) as Vec3
  if (matrix.determinant() < 0) scale = scale.map((v) => -v) as Vec3
  return { rotation: matrixToEulerXYZ(m), scale }
}

// ---------------------------------------------------------------------------
// Registration
// ---------------------------------------------------------------------------

export function registerInstanceNodes() {
  const register = registerNode

  register("SET_POSITION", (ctx, node) => {
    const geometry = readGeometry(ctx, node, "Geometry")
    const selection = boolIn(ctx, node, "Selection", true)
    const position = readPositionLike(ctx, node, "Position")
    const offset = vec3In(ctx, node, "Offset", [0, 0, 0])
    return modifyTopLevel(geometry, {
      mesh: (mesh) => setPointPositions(mesh, selection, position, offset),
      points: (points) => setPointPositions(points, selection, position, offset),
      curve: (curve) => setPointPositions(curve, selection, position, offset),
      instances: (instances) => setInstancePositions(instances, selection, position, offset),
    })
  })

  register("SET_ID", (ctx, node) => {
    const geometry = readGeometry(ctx, node, "Geometry")
    const selectionField = boolIn(ctx, node, "Selection", true)
    const idField = floatIn(ctx, node, "ID", 0)
    const apply = (component: GeoState, domain: DomainName) => {
      const count = component.domains[domain].count
      if (count === 0) return component
      const fieldState = domain === "instance" ? instanceFieldState(component) : component
      const selection = evaluateFieldArray(selectionField, count, fieldState, domain).map(Boolean)
      const ids = evaluateFieldArray(idField, count, fieldState, domain).map((v) => Math.round(Number(v)))
      pushSelectionDebug(ctx, node, domain, selection)
      const result = cloneGeoState(component)
      captureAttribute(result, domain, "id", "int", selection, ids)
      return result
    }
    return modifyTopLevel(geometry, {
      mesh: (c) => apply(c, "point"),
      points: (c) => apply(c, "point"),
      curve: (c) => apply(c, "point"),
      instances: (c) => apply(c, "instance"),
    })
  })

  register("SET_POINT_RADIUS", (ctx, node) => {
    const geometry = readGeometry(ctx, node, "Points")
    const selectionField = boolIn(ctx, node, "Selection", true)
    const radiusField = floatIn(ctx, node, "Radius", 0.05)
    return foreachRealGeometry(geometry, (set) => {
      if (!set.points) return
      const points = set.points
      const count = points.domains.point.count
      const selection = evaluateFieldArray(selectionField, count, points, "point").map(Boolean)
      const radii = evaluateFieldArray(radiusField, count, points, "point").map(Number)
      const result = cloneGeoState(points)
      captureAttribute(result, "point", "radius", "float", selection, radii)
      set.points = result
    })
  })

  register("JOIN_GEOMETRY", (ctx, node) => joinGeometries(node.name, readLinkedGeometries(ctx, node, "Geometry")))

  register("REALIZE_INSTANCES", (ctx, node) => {
    const geometry = readGeometry(ctx, node, "Geometry")
    const top = splitGeometry(geometry).instances
    if (!top || componentIsEmpty(top)) return geometry
    const fieldState = instanceFieldState(top)
    const count = top.domains.instance.count
    const selection = evaluateFieldArray(boolIn(ctx, node, "Selection", true), count, fieldState, "instance").map(Boolean)
    const realizeAll = hasInput(node, "Realize All")
      ? evaluateFieldArray(boolIn(ctx, node, "Realize All", true), count, fieldState, "instance").map(Boolean)
      : new Array(count).fill(true)
    const depthValues = hasInput(node, "Depth")
      ? evaluateFieldArray(floatIn(ctx, node, "Depth", 0), count, fieldState, "instance").map((v) => Math.max(0, Math.round(Number(v))))
      : new Array(count).fill(0)
    const depths = realizeAll.map((all, i) => (all ? Infinity : depthValues[i]))
    pushSelectionDebug(ctx, node, "instance", selection)
    return realizeInstancesBlender(geometry, { selection, depths })
  })

  register("INSTANCE_ON_POINTS", (ctx, node) => {
    const geometry = readGeometry(ctx, node, "Points")
    const instance = readGeometry(ctx, node, "Instance")
    const fields = {
      selection: boolIn(ctx, node, "Selection", true),
      pick: boolIn(ctx, node, "Pick Instance", false),
      index: floatIn(ctx, node, "Instance Index", 0),
      rotation: vec3In(ctx, node, "Rotation", [0, 0, 0]),
      scale: vec3In(ctx, node, "Scale", [1, 1, 1]),
    }
    const result = foreachRealGeometry(geometry, (set) => {
      const parts: GeoState[] = []
      for (const component of [set.mesh, set.points, set.curve]) {
        if (!component || componentIsEmpty(component)) continue
        const instances = instancesFromComponent(component, instance, fields, node.name)
        if (instances) parts.push(instances)
      }
      set.mesh = undefined
      set.points = undefined
      set.curve = undefined
      if (parts.length > 0) set.instances = parts.length === 1 ? parts[0] : compactReferences(joinInstances(node.name, parts))
    })
    const out = splitGeometry(result)
    if (out.instances) out.instances = compactReferences(out.instances)
    return buildGeometry(out, node.name)
  })

  const modifyInstances = (
    ctx: NodeContext,
    node: BlenderNode,
    fn: (transform: Matrix4, index: number, fieldState: GeoState) => Matrix4,
  ) => {
    const geometry = readGeometry(ctx, node, "Instances")
    return modifyTopLevel(geometry, {
      instances: (instances) => {
        const fieldState = instanceFieldState(instances)
        const count = instances.domains.instance.count
        const selection = evaluateFieldArray(boolIn(ctx, node, "Selection", true), count, fieldState, "instance").map(Boolean)
        pushSelectionDebug(ctx, node, "instance", selection)
        const transforms = instanceTransforms(instances)
        for (let i = 0; i < count; i += 1) {
          if (!selection[i]) continue
          const current = new Matrix4().fromArray(Array.from(transforms.subarray(i * 16, i * 16 + 16)))
          transforms.set(fn(current, i, fieldState).elements, i * 16)
        }
        return withTransforms(instances, transforms)
      },
    })
  }

  register("TRANSLATE_INSTANCES", (ctx, node) => {
    const translation = vec3In(ctx, node, "Translation", [0, 0, 0])
    const local = boolIn(ctx, node, "Local Space", true)
    return modifyInstances(ctx, node, (m, i, state) => {
      const context = { state, domain: "instance" as const }
      const t = translation.evaluate(i, context)
      if (local.evaluate(i, context)) return m.multiply(new Matrix4().makeTranslation(t[0], t[1], t[2]))
      m.elements[12] += t[0]
      m.elements[13] += t[1]
      m.elements[14] += t[2]
      return m
    })
  })

  register("ROTATE_INSTANCES", (ctx, node) => {
    const rotation = vec3In(ctx, node, "Rotation", [0, 0, 0])
    const pivot = vec3In(ctx, node, "Pivot Point", [0, 0, 0])
    const local = boolIn(ctx, node, "Local Space", true)
    return modifyInstances(ctx, node, (m, i, state) => {
      const context = { state, domain: "instance" as const }
      const r = rotation.evaluate(i, context)
      const p = new Vector3(...pivot.evaluate(i, context))
      let rotationMatrix: Matrix4
      let usedPivot: Vector3
      if (local.evaluate(i, context)) {
        const x = new Vector3().setFromMatrixColumn(m, 0).normalize()
        const y = new Vector3().setFromMatrixColumn(m, 1).normalize()
        const z = new Vector3().setFromMatrixColumn(m, 2).normalize()
        rotationMatrix = new Matrix4()
          .makeRotationAxis(z, r[2])
          .multiply(new Matrix4().makeRotationAxis(y, r[1]))
          .multiply(new Matrix4().makeRotationAxis(x, r[0]))
        usedPivot = p.clone().applyMatrix4(m)
      } else {
        usedPivot = p
        rotationMatrix = new Matrix4().makeRotationFromEuler(new Euler(r[0], r[1], r[2], "ZYX"))
      }
      m.elements[12] -= usedPivot.x
      m.elements[13] -= usedPivot.y
      m.elements[14] -= usedPivot.z
      const out = rotationMatrix.multiply(m)
      out.elements[12] += usedPivot.x
      out.elements[13] += usedPivot.y
      out.elements[14] += usedPivot.z
      return out
    })
  })

  register("SCALE_INSTANCES", (ctx, node) => {
    const scale = vec3In(ctx, node, "Scale", [1, 1, 1])
    const center = vec3In(ctx, node, "Center", [0, 0, 0])
    const local = boolIn(ctx, node, "Local Space", true)
    return modifyInstances(ctx, node, (m, i, state) => {
      const context = { state, domain: "instance" as const }
      const s = scale.evaluate(i, context)
      const p = center.evaluate(i, context)
      const scaleAround = new Matrix4()
        .makeTranslation(p[0], p[1], p[2])
        .multiply(new Matrix4().makeScale(s[0], s[1], s[2]))
        .multiply(new Matrix4().makeTranslation(-p[0], -p[1], -p[2]))
      return local.evaluate(i, context) ? m.multiply(scaleAround) : scaleAround.multiply(m)
    })
  })

  register("SET_INSTANCE_TRANSFORM", (ctx, node) => {
    const matrix = readMatrixField(ctx, node, "Transform")
    return modifyInstances(ctx, node, (_m, i, state) => new Matrix4().fromArray(matrix(i, state)))
  })

  register("INPUT_INSTANCE_ROTATION", () =>
    createField("Instance Rotation", "vec3", (index, context) => decompose(context.state, index).rotation),
  )

  register("INPUT_INSTANCE_SCALE", () =>
    createField("Instance Scale", "vec3", (index, context) => decompose(context.state, index).scale),
  )

  register("INPUT_INSTANCE_TRANSFORM", () => createMatrixValue("Instance Transform", new Matrix4().elements.slice()))

  register("INPUT_INSTANCE_BOUNDS", (ctx, node, socketId: string) => {
    const useRadius = boolIn(ctx, node, "Use Radius", true).evaluate(0, emptyFieldContext())
    const cache = new WeakMap<GeoState, Vec3>()
    const max = socketId === "Max"
    return createField(`Instance Bounds ${socketId}`, "vec3", (index, context) => {
      const state = context.state
      if (!state || state.kind !== "instances") return [0, 0, 0] as Vec3
      const reference = state.references[Number(state.domains.instance.attributes.reference_index?.data[index] ?? 0)]
      if (!reference) return [0, 0, 0] as Vec3
      let value = cache.get(reference.geometry)
      if (!value) {
        const bounds = boundsWithoutInstances(reference.geometry, useRadius)
        value = bounds ? ((max ? bounds.max : bounds.min).slice() as Vec3) : [0, 0, 0]
        cache.set(reference.geometry, value)
      }
      return value
    })
  })

  register("INSTANCES_TO_POINTS", (ctx, node) => {
    const geometry = readGeometry(ctx, node, "Instances")
    const instances = splitGeometry(geometry).instances
    if (!instances || componentIsEmpty(instances)) return createEmptyGeoState(node.name)
    const fieldState = instanceFieldState(instances)
    const count = instances.domains.instance.count
    const selection = evaluateFieldArray(boolIn(ctx, node, "Selection", true), count, fieldState, "instance").map(Boolean)
    const positions = evaluateFieldArray(readPositionLike(ctx, node, "Position"), count, fieldState, "instance")
    const radii = evaluateFieldArray(floatIn(ctx, node, "Radius", 0.05), count, fieldState, "instance").map(Number)
    pushSelectionDebug(ctx, node, "instance", selection)
    const selected: number[] = []
    selection.forEach((s, i) => {
      if (s) selected.push(i)
    })
    if (selected.length === 0) return createEmptyGeoState(node.name)
    const flat = new Float32Array(selected.length * 3)
    const radius = new Float32Array(selected.length)
    selected.forEach((i, k) => {
      flat.set(positions[i], k * 3)
      radius[k] = radii[i]
    })
    const points = createPointsGeometry(node.name, selected.length, flat, radius)
    for (const [name, attribute] of Object.entries(instances.domains.instance.attributes)) {
      if (["transform", "reference_index", "position", "radius"].includes(name)) continue
      const data = newArray(attribute.kind, selected.length * attribute.itemSize)
      selected.forEach((i, k) => {
        for (let c = 0; c < attribute.itemSize; c += 1) data[k * attribute.itemSize + c] = attribute.data[i * attribute.itemSize + c]
      })
      points.domains.point.attributes[name] = { ...attribute, data }
    }
    return points
  })

  register("GEOMETRY_TO_INSTANCE", (ctx, node) => {
    const geometries = readLinkedGeometries(ctx, node, "Geometry")
    if (geometries.length === 0) return createEmptyGeoState(node.name)
    const references: GeoState[] = []
    const handles = new Uint32Array(geometries.length)
    geometries.forEach((geometry, i) => {
      let handle = references.indexOf(geometry)
      if (handle < 0) {
        handle = references.length
        references.push(geometry)
      }
      handles[i] = handle
    })
    const transforms = new Float32Array(geometries.length * 16)
    for (let i = 0; i < geometries.length; i += 1) transforms.set(new Matrix4().elements, i * 16)
    return createInstanceGeometry(
      node.name,
      transforms,
      handles,
      references.map((geometry, index) => ({ key: `${node.name}:reference:${index}`, geometry })),
    )
  })

  register("SEPARATE_COMPONENTS", (ctx, node, socketId) => {
    const set = splitGeometry(readGeometry(ctx, node, "Geometry"))
    const pick =
      socketId === "Mesh"
        ? set.mesh
        : socketId === "Curve"
          ? set.curve
          : socketId === "Point Cloud"
            ? set.points
            : socketId === "Instances"
              ? set.instances
              : undefined
    return pick ?? createEmptyGeoState(`${node.name} ${socketId}`)
  })
}

export type { AnyField }
