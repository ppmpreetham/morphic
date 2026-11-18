import { Matrix4 } from "three"
import {
  cloneGeoState,
  createCurveGeometry,
  createEmptyGeoState,
  createInstanceGeometry,
  ensureAttribute,
} from "../geo"
import {
  createField,
  floatField,
  idField,
  indexField,
  normalField,
  positionField,
  vec3Field,
  type Field,
} from "../fields"
import {
  emptyFieldContext,
  legacyEvaluate,
  readBoolField,
  readFloatField,
  readGroupInputValue,
  readGeometry,
  readInput,
  readLinkedValue,
  readOutput,
  readStringValue,
  setGroupInputValue,
  type NodeContext,
} from "../context"
import type { BlenderNode, BlenderNodeTree, BlenderSocket, GeoState, Vec3 } from "../types"
import {
  createMatrixValue,
  decomposeMatrix,
  isSceneObjectValue,
  type RuntimeValue,
} from "../values"
import { joinAny, realizeAll, transformGeometryInPlace } from "../mesh"
import { joinGeometries } from "../operators"
import {
  activeCameraValue,
  cameraProjection,
  collectionGeometry,
  getScene,
  identityMatrix,
  isSameObject,
  resolveObject,
  sceneFrame,
  sceneObject,
  selfObjectValue,
  type RuntimeSceneObject,
  type SceneCameraPayload,
} from "../scene"
import { registerNode } from "./registry"
import {
  convertToSocketType,
  evaluateSingle,
  inputValue,
  readSocketString,
  runtimeString,
  outputDefault,
  socketDefault,
  stringValue,
} from "./zoneSupport"
import { evaluateClosurePassThrough, registerZoneNodes } from "./zoneNodes"


function outputSocketOf(node: BlenderNode, socketId: string) {
  return readOutput(node, socketId) ?? node.outputs[0]
}

function singleFloat(value: number, label = String(value)) {
  return createField<number>(label, "float", () => value)
}

function singleBool(value: boolean) {
  return createField<boolean>(String(value), "bool", () => value)
}

// ---------------------------------------------------------------------------
// Node groups
// ---------------------------------------------------------------------------

interface InterfaceItem {
  name: string
  identifier: string
  in_out: "INPUT" | "OUTPUT"
  socket_type: string
  default_value?: unknown
  default_input?: string
  hide_value?: boolean
}

function interfaceOf(tree: BlenderNodeTree): InterfaceItem[] | null {
  const items = (tree as BlenderNodeTree & { interface?: InterfaceItem[] }).interface
  return Array.isArray(items) ? items : null
}

/** Implicit field used when a group input with a "default input" is left unlinked. */
function implicitFieldInput(defaultInput: string | undefined): RuntimeValue | null {
  switch (defaultInput) {
    case "POSITION":
      return positionField
    case "NORMAL":
      return normalField
    case "INDEX":
      return indexField
    case "ID_OR_INDEX":
      return idField
    default:
      return null
  }
}

function resolveGroupTree(ctx: NodeContext, node: BlenderNode): BlenderNodeTree | null {
  const candidates = [node.node_tree, node.label, node.name].filter((value): value is string => Boolean(value))
  for (const name of candidates) {
    const tree = ctx.treeRegistry.get(name)
    if (tree) return tree
  }
  return null
}

function activeGroupOutput(tree: BlenderNodeTree) {
  const outputs = tree.nodes.filter((candidate) => candidate.type === "GROUP_OUTPUT")
  return outputs.find((candidate) => candidate.is_active_output === true) ?? outputs[0] ?? null
}

/** Evaluation context for a node group's tree (shares scene globals and zone nesting). */
function createGroupContext(
  parent: NodeContext,
  tree: BlenderNodeTree,
  groupInputValues: Map<string, RuntimeValue>,
): NodeContext {
  const cache = new Map<string, RuntimeValue>()
  const child: NodeContext & { cache: Map<string, RuntimeValue> } = {
    ...parent,
    cache,
    tree,
    nodesByName: new Map(tree.nodes.map((candidate) => [candidate.name, candidate])),
    groupInputValues,
    treeStack: [...parent.treeStack, tree.name],
    evaluateOutput: (nodeName, socketId) => {
      const key = `${nodeName}:${socketId}`
      const cached = cache.get(key)
      if (cached) return cached
      const value = legacyEvaluate(child, nodeName, socketId)
      cache.set(key, value)
      return value
    },
  }
  return child
}

const groupContexts = new WeakMap<object, Map<string, NodeContext>>()

function executeGroup(ctx: NodeContext, node: BlenderNode, socketId: string): RuntimeValue {
  const outputSocket = outputSocketOf(node, socketId)
  const tree = resolveGroupTree(ctx, node)
  if (!tree || ctx.treeStack.includes(tree.name)) {
    return outputDefault(outputSocket, node.name)
  }
  const groupOutput = activeGroupOutput(tree)
  if (!groupOutput || !outputSocket) {
    return outputDefault(outputSocket, node.name)
  }

  // One child context per group node and parent context, so all outputs share evaluations.
  let perParent = groupContexts.get(ctx.evaluateOutput)
  if (!perParent) {
    perParent = new Map()
    groupContexts.set(ctx.evaluateOutput, perParent)
  }
  let child = perParent.get(node.name)
  if (!child) {
    const values = new Map<string, RuntimeValue>()
    const items = interfaceOf(tree)?.filter((item) => item.in_out === "INPUT")
    const groupInput = tree.nodes.find((candidate) => candidate.type === "GROUP_INPUT")
    const sockets: Array<{ identifier: string; name: string; type: string; item?: InterfaceItem }> = items
      ? items.map((item) => ({
          identifier: item.identifier,
          name: item.name,
          type: groupInput?.outputs.find((s) => s.identifier === item.identifier)?.type ?? "",
          item,
        }))
      : (groupInput?.outputs ?? [])
          .filter((socket) => socket.identifier !== "__extend__")
          .map((socket) => ({ identifier: socket.identifier, name: socket.name, type: socket.type }))
    sockets.forEach((entry, index) => {
      const parentSocket =
        node.inputs.find((socket) => socket.identifier === entry.identifier) ??
        node.inputs.find((socket) => socket.name === entry.name && socket.identifier !== "__extend__")
      const socketType = parentSocket?.type ?? entry.type
      let value: RuntimeValue
      const linked = readLinkedValue(ctx, parentSocket)
      if (linked) {
        value = convertToSocketType(linked, socketType)
      } else {
        value = implicitFieldInput(entry.item?.default_input) ?? groupSocketDefault(ctx, parentSocket, node.name)
      }
      setGroupInputValue(values, { name: entry.name, identifier: entry.identifier } as BlenderSocket, index, value)
    })
    child = createGroupContext(ctx, tree, values)
    perParent.set(node.name, child)
  }

  const target =
    groupOutput.inputs.find((socket) => socket.identifier === outputSocket.identifier) ??
    groupOutput.inputs.find((socket) => socket.name === outputSocket.name && socket.identifier !== "__extend__")
  if (!target) {
    return outputDefault(outputSocket, node.name)
  }
  return convertToSocketType(inputValue(child, groupOutput, target), outputSocket.type)
}

/** Unlinked group socket: its value, an object reference resolved through the scene, or empty data. */
function groupSocketDefault(ctx: NodeContext, socket: BlenderSocket | undefined, label: string): RuntimeValue {
  if (socket?.type === "GEOMETRY") {
    return createEmptyGeoState(`${label} Empty`)
  }
  if (socket?.type === "OBJECT") {
    return objectOrNull(resolveObject(ctx, typeof socket.value === "string" ? socket.value : null))
  }
  if ((socket?.type as string) === "COLLECTION") {
    return stringValue(typeof socket?.value === "string" ? socket.value : "")
  }
  return socketDefault(socket, label)
}

function executeGroupInput(ctx: NodeContext, node: BlenderNode, socketId: string): RuntimeValue {
  const override = readGroupInputValue(ctx, node, socketId)
  if (override) {
    return override
  }
  // Root tree (the modifier): the first geometry input receives the object's geometry, other
  // inputs use the interface defaults (the modifier's default values).
  const outputSocket = outputSocketOf(node, socketId)
  const items = interfaceOf(ctx.tree)?.filter((item) => item.in_out === "INPUT") ?? []
  const item = items.find((candidate) => candidate.identifier === outputSocket?.identifier)
  if (outputSocket?.type === "GEOMETRY") {
    const firstGeometry = node.outputs.find((socket) => socket.type === "GEOMETRY")
    return firstGeometry === outputSocket ? ctx.globals.geometryInput : createEmptyGeoState(`${node.name} Empty`)
  }
  const implicit = implicitFieldInput(item?.default_input)
  if (implicit) return implicit
  const value = item && "default_value" in item ? item.default_value : outputSocket?.value
  const socket = { ...outputSocket, value } as BlenderSocket
  return groupSocketDefault(ctx, socket, node.name)
}

// ---------------------------------------------------------------------------
// Reroutes and muted nodes (node_tree_update.cc internal links + LazyFunctionForMutedNode)
// ---------------------------------------------------------------------------

const MUTE_PRIORITY: Record<string, Record<string, number>> = {
  RGBA: { RGBA: 4, VALUE: 3, INT: 2, BOOLEAN: 1 },
  VECTOR: { VECTOR: 4, VALUE: 3, INT: 2, BOOLEAN: 1 },
  VALUE: { VALUE: 5, INT: 4, BOOLEAN: 3, RGBA: 2, VECTOR: 1 },
  INT: { INT: 5, VALUE: 4, BOOLEAN: 3, RGBA: 2, VECTOR: 1 },
  BOOLEAN: { BOOLEAN: 5, INT: 4, VALUE: 3, RGBA: 2, VECTOR: 1 },
  ROTATION: { ROTATION: 3, VECTOR: 2, VALUE: 1 },
}

function internalLinkPriority(from: string, to: string) {
  const table = MUTE_PRIORITY[to]
  if (table) return table[from] ?? -1
  return from === to ? 1 : -1
}

function executeReroute(ctx: NodeContext, node: BlenderNode, socketId: string): RuntimeValue {
  const mutedInputs = node.muted_inputs as BlenderSocket[] | undefined
  if (!node.mute || !mutedInputs) {
    const outputSocket = node.outputs[0]
    const linked = readLinkedValue(ctx, node.inputs[0])
    return linked ? convertToSocketType(linked, outputSocket?.type) : outputDefault(outputSocket, node.name)
  }
  const outputSocket = outputSocketOf(node, socketId)
  if (!outputSocket || outputSocket.enabled === false) {
    return outputDefault(outputSocket, node.name)
  }
  if (node.bl_idname === "NodeEvaluateClosure") {
    // Evaluate Closure links outputs to inputs of the same name (internally_linked_input).
    return evaluateClosurePassThrough(ctx, { ...node, inputs: mutedInputs }, outputSocket)
  }
  let selected: BlenderSocket | null = null
  let selectedPriority = -1
  let selectedLinked = false
  for (const input of mutedInputs) {
    if (input.enabled === false || input.identifier.startsWith("__extend__")) continue
    const priority = internalLinkPriority(input.type, outputSocket.type)
    if (priority < 0) continue
    const linked = input.links.length > 0
    if (priority > selectedPriority || (linked && !selectedLinked)) {
      selected = input
      selectedPriority = priority
      selectedLinked = linked
    }
  }
  if (!selected) {
    return outputDefault(outputSocket, node.name)
  }
  // Multi-input sockets of muted nodes pass only their first link.
  const linked = readLinkedValue(ctx, selected)
  const value = linked ?? socketDefault(selected, node.name)
  return convertToSocketType(value, outputSocket.type)
}

// ---------------------------------------------------------------------------
// Scene inputs
// ---------------------------------------------------------------------------

/** "No object" marker: Blender's null object pointer. */
const NULL_OBJECT_LABEL = "\u0000null-object"

function nullObject(): RuntimeSceneObject {
  return {
    kind: "scene_object",
    label: NULL_OBJECT_LABEL,
    geometry: createEmptyGeoState("No Object"),
    location: [0, 0, 0],
    rotation: [0, 0, 0],
    scale: [0, 0, 0],
    matrix: identityMatrix(),
  }
}

function objectOrNull(object: RuntimeSceneObject | null): RuntimeSceneObject {
  return object ?? nullObject()
}

/** Object input of a node: linked object value or the socket's object reference (by name). */
function readObjectInput(ctx: NodeContext, node: BlenderNode, socketName: string): RuntimeSceneObject | null {
  const socket = readInput(node, socketName)
  const linked = readLinkedValue(ctx, socket)
  if (linked) {
    if (!isSceneObjectValue(linked) || linked.label === NULL_OBJECT_LABEL) return null
    return linked as RuntimeSceneObject
  }
  return resolveObject(ctx, typeof socket?.value === "string" ? socket.value : null)
}

function relativeTransform(ctx: NodeContext, matrix: number[]) {
  const self = selfObjectValue(ctx)
  return new Matrix4().copy(new Matrix4().fromArray(self.matrix)).invert().multiply(new Matrix4().fromArray(matrix))
}

function transformedCopy(geometry: GeoState, matrix: Matrix4) {
  const copy = cloneGeoState(geometry)
  for (const component of copy.metadata.componentShell ? copy.references.map((r) => r.geometry) : [copy]) {
    transformGeometryInPlace(component, matrix.elements)
  }
  return copy
}

function executeObjectInfo(ctx: NodeContext, node: BlenderNode, socketId: string): RuntimeValue {
  const outputSocket = outputSocketOf(node, socketId)
  const object = readObjectInput(ctx, node, "Object")
  if (!object) {
    if (socketId === "Transform") return createMatrixValue("Transform", identityMatrix())
    return outputDefault(outputSocket, node.name)
  }
  const relative = String(node.transform_space ?? "ORIGINAL") === "RELATIVE"
  const transform = relative ? relativeTransform(ctx, object.matrix) : new Matrix4().fromArray(object.matrix)
  const decomposed = decomposeMatrix(transform.elements)
  switch (socketId) {
    case "Transform":
      return createMatrixValue(`${object.label} Transform`, transform.elements.slice())
    case "Location":
      return vec3Field(decomposed.location)
    case "Rotation":
      return vec3Field(decomposed.rotation)
    case "Scale":
      return vec3Field(decomposed.scale)
    default:
      break
  }
  if (isSameObject(object, selfObjectValue(ctx))) {
    // "Geometry cannot be retrieved from the modifier object".
    return createEmptyGeoState(`${node.name} Empty`)
  }
  const asInstance = evaluateSingle(readBoolField(ctx, node, "As Instance"))
  if (asInstance) {
    const instanceTransform = relative ? transform : new Matrix4()
    const instances = createInstanceGeometry(
      `${node.name} Instance`,
      Float32Array.from(instanceTransform.elements),
      new Uint32Array([0]),
      [{ key: `${object.label}:object`, geometry: object.geometry }],
    )
    instances.metadata.name = object.label
    return instances
  }
  const geometry = relative ? transformedCopy(object.geometry, transform) : object.geometry
  return geometry
}

function readCollectionName(ctx: NodeContext, node: BlenderNode, socketName: string) {
  const socket = readInput(node, socketName)
  const linked = readLinkedValue(ctx, socket)
  if (linked) return runtimeString(linked)
  return typeof socket?.value === "string" ? socket.value : null
}

function collectionContainsObject(ctx: NodeContext, name: string, objectName: string, seen = new Set<string>()): boolean {
  const scene = getScene(ctx)
  const collection = scene?.collections[name]
  if (!collection || seen.has(name)) return false
  seen.add(name)
  if (collection.objects.includes(objectName)) return true
  return collection.children.some((child) => collectionContainsObject(ctx, child, objectName, seen))
}

function naturalCompare(a: string, b: string) {
  return a.localeCompare(b, undefined, { numeric: true, sensitivity: "base" })
}

function executeCollectionInfo(ctx: NodeContext, node: BlenderNode): RuntimeValue {
  const scene = getScene(ctx)
  const name = readCollectionName(ctx, node, "Collection")
  const collection = name ? scene?.collections[name] : undefined
  if (!scene || !name || !collection) {
    // Without a scene descriptor the runtime falls back to ExecutionOptions.collectionGeometries.
    if (!scene && ctx.globals.collectionGeometries.length > 0) {
      return joinGeometries(node.name, ctx.globals.collectionGeometries)
    }
    return createEmptyGeoState(`${node.name} Empty`)
  }
  const self = selfObjectValue(ctx)
  if (self.sceneName && collectionContainsObject(ctx, name, self.sceneName)) {
    // "Collection contains current object".
    return createEmptyGeoState(`${node.name} Empty`)
  }
  const relative = String(node.transform_space ?? "ORIGINAL") === "RELATIVE"
  const selfInverse = new Matrix4().fromArray(self.matrix).invert()
  const separate = evaluateSingle(readBoolField(ctx, node, "Separate Children"))
  const offset = collection.instance_offset
  let result: GeoState
  if (separate) {
    const reset = evaluateSingle(readBoolField(ctx, node, "Reset Children"))
    const entries: Array<{ name: string; geometry: GeoState; transform: Matrix4 }> = []
    for (const childName of collection.children) {
      const child = scene.collections[childName]
      const geometry = collectionGeometry(scene, childName)
      if (!child || !geometry) continue
      let transform = new Matrix4()
      if (!reset) {
        const [x, y, z] = child.instance_offset
        transform = relative
          ? selfInverse.clone().multiply(new Matrix4().makeTranslation(x, y, z))
          : new Matrix4().makeTranslation(x - offset[0], y - offset[1], z - offset[2])
      }
      entries.push({ name: childName, geometry, transform })
    }
    for (const objectName of collection.objects) {
      const object = sceneObject(scene, objectName)
      if (!object) continue
      let transform = new Matrix4()
      if (!reset) {
        if (relative) {
          transform = selfInverse.clone()
        } else {
          transform.makeTranslation(-offset[0], -offset[1], -offset[2])
        }
        transform.multiply(new Matrix4().fromArray(object.matrix))
      }
      entries.push({ name: objectName, geometry: object.geometry, transform })
    }
    entries.sort((a, b) => naturalCompare(a.name, b.name))
    result = createInstanceGeometry(
      `${node.name} Instances`,
      Float32Array.from(entries.flatMap((entry) => entry.transform.elements)),
      Uint32Array.from(entries.map((_, index) => index)),
      entries.map((entry) => ({ key: `${name}:${entry.name}`, geometry: entry.geometry })),
    )
  } else {
    const geometry = collectionGeometry(scene, name) ?? createEmptyGeoState(name)
    let transform = new Matrix4()
    if (relative) {
      transform = selfInverse.clone().multiply(new Matrix4().makeTranslation(offset[0], offset[1], offset[2]))
    }
    result = createInstanceGeometry(
      `${node.name} Instance`,
      Float32Array.from(transform.elements),
      new Uint32Array([0]),
      [{ key: `${name}:collection`, geometry }],
    )
  }
  result.metadata.name = name
  return result
}

const DEFAULT_CAMERA: SceneCameraPayload = {
  type: "PERSP",
  lens: 50,
  sensor_width: 36,
  sensor_height: 24,
  sensor_fit: "AUTO",
  shift_x: 0,
  shift_y: 0,
  clip_start: 0.1,
  clip_end: 1000,
  ortho_scale: 6,
  focus_distance: 10,
}

function executeCameraInfo(ctx: NodeContext, node: BlenderNode, socketId: string): RuntimeValue {
  const outputSocket = outputSocketOf(node, socketId)
  const object = readObjectInput(ctx, node, "Camera")
  const camera = object?.camera ?? (object?.isCamera && !getScene(ctx) ? DEFAULT_CAMERA : null)
  if (!camera) {
    if (socketId === "Projection Matrix") return createMatrixValue("Projection", identityMatrix())
    return outputDefault(outputSocket, node.name)
  }
  const isOrtho = camera.type === "ORTHO"
  switch (socketId) {
    case "Projection Matrix":
      return createMatrixValue("Camera Projection", cameraProjection(getScene(ctx), camera))
    case "Focal Length":
      return singleFloat(Math.max(camera.lens, 1e-9))
    case "Sensor":
      return vec3Field([camera.sensor_width, camera.sensor_height, 0])
    case "Shift":
      return vec3Field([camera.shift_x, camera.shift_y, 0])
    case "Clip Start":
      return singleFloat(camera.clip_start)
    case "Clip End":
      return singleFloat(Math.max(camera.clip_end, camera.clip_start + 1e-3))
    case "Focus Distance":
      return singleFloat(Math.max(camera.focus_distance, 1e-5))
    case "Is Orthographic":
      return singleBool(isOrtho)
    case "Orthographic Scale":
      return singleFloat(Math.max(camera.ortho_scale, 1e-9))
    default:
      return outputDefault(outputSocket, node.name)
  }
}

function executeBoneInfo(ctx: NodeContext, node: BlenderNode, socketId: string): RuntimeValue {
  const outputSocket = outputSocketOf(node, socketId)
  const armature = readObjectInput(ctx, node, "Armature")
  const boneName = readSocketString(ctx, readInput(node, "Bone Name"))
  const bone = boneName ? armature?.bones?.[boneName] : undefined
  if (!armature || !bone) {
    if (outputSocket?.type === "MATRIX") return createMatrixValue(socketId, identityMatrix())
    return outputDefault(outputSocket, node.name)
  }
  const relative = String(node.transform_space ?? "ORIGINAL") === "RELATIVE"
  const geometryTransform = relative ? relativeTransform(ctx, armature.matrix) : new Matrix4()
  const pose = geometryTransform.clone().multiply(new Matrix4().fromArray(bone.pose))
  const rest = geometryTransform.clone().multiply(new Matrix4().fromArray(bone.rest))
  const parent = bone.parent ? armature.bones?.[bone.parent] : undefined
  const parentPose = parent ? new Matrix4().fromArray(parent.pose) : new Matrix4()
  const parentRest = parent ? new Matrix4().fromArray(parent.rest) : new Matrix4()
  switch (socketId) {
    case "Pose":
      return createMatrixValue("Pose", pose.elements.slice())
    case "Rest Pose":
      return createMatrixValue("Rest Pose", rest.elements.slice())
    case "Local Pose": {
      const local = rest.clone().invert().multiply(parentRest).multiply(parentPose.clone().invert()).multiply(pose)
      return createMatrixValue("Local Pose", local.elements.slice())
    }
    case "Transform Pose":
      return createMatrixValue("Transform Pose", (bone.basis ?? identityMatrix()).slice())
    default:
      return singleFloat(bone.length)
  }
}

// ---------------------------------------------------------------------------
// Grease Pencil (layers of curves). The runtime has no grease pencil component: a grease pencil
// geometry is an empty GeoState whose layers are kept in a side table. Generic nodes that copy
// geometry drop the layers (Join Geometry keeps the other components only).
// ---------------------------------------------------------------------------

interface GreasePencilLayer {
  name: string
  transform: number[]
  curves: GeoState | null
}

const greasePencilLayers = new WeakMap<GeoState, GreasePencilLayer[]>()

function createGreasePencil(label: string, layers: GreasePencilLayer[], name?: string) {
  const geometry = createEmptyGeoState(label)
  geometry.metadata.name = name
  greasePencilLayers.set(geometry, layers)
  return geometry
}

export function greasePencilOf(geometry: GeoState) {
  return greasePencilLayers.get(geometry) ?? null
}

function curveDomainSelection(field: Field<boolean>, curves: GeoState) {
  return (curves.curves ?? []).map((spline) => Boolean(field.evaluate(spline.start, { state: curves, domain: "point" })))
}

function keepSplines(curves: GeoState, keep: boolean[]): GeoState {
  if (keep.every(Boolean)) return curves
  const splines = curves.curves ?? []
  const pointIndices: number[] = []
  const newSplines: NonNullable<GeoState["curves"]> = []
  splines.forEach((spline, index) => {
    if (!keep[index]) return
    newSplines.push({ ...spline, start: pointIndices.length })
    for (let p = 0; p < spline.count; p += 1) pointIndices.push(spline.start + p)
  })
  const result = createEmptyGeoState(curves.label)
  result.kind = "curve"
  result.domains.point.count = pointIndices.length
  for (const [name, attribute] of Object.entries(curves.domains.point.attributes)) {
    const target = ensureAttribute(result, "point", name, attribute.kind)
    pointIndices.forEach((from, to) => {
      for (let c = 0; c < attribute.itemSize; c += 1) target.data[to * attribute.itemSize + c] = attribute.data[from * attribute.itemSize + c]
    })
  }
  result.curves = newSplines
  return result
}

function componentsOf(geometry: GeoState) {
  return geometry.metadata.componentShell ? geometry.references.map((reference) => reference.geometry) : [geometry]
}

function registerGreasePencilNodes() {
  const register = registerNode

  register("CURVES_TO_GREASE_PENCIL", (ctx, node) => {
    const geometry = readGeometry(ctx, node, "Curves")
    const selection = readBoolField(ctx, node, "Selection")
    const instancesAsLayers = evaluateSingle(readBoolField(ctx, node, "Instances as Layers"))
    const components = componentsOf(geometry)
    if (instancesAsLayers) {
      const instances = components.find((component) => component.kind === "instances")
      if (!instances || instances.domains.instance.count === 0) return createEmptyGeoState(`${node.name} Empty`)
      const transforms = instances.domains.instance.attributes.transform
      const handles = instances.domains.instance.attributes.reference_index
      const layers: GreasePencilLayer[] = []
      for (let i = 0; i < instances.domains.instance.count; i += 1) {
        if (!selection.evaluate(i, { state: instances, domain: "instance" })) continue
        const reference = instances.references[Number(handles?.data[i] ?? 0)]
        const realized = reference ? realizeAll(reference.geometry) : null
        const curves = realized ? componentsOf(realized).find((component) => component.kind === "curve") ?? null : null
        layers.push({
          name: reference?.geometry.metadata.name ?? reference?.key ?? `Layer ${i}`,
          transform: Array.from(transforms?.data.subarray(i * 16, i * 16 + 16) ?? identityMatrix()),
          curves,
        })
      }
      return layers.length ? createGreasePencil(`${node.name} Grease Pencil`, layers, geometry.metadata.name) : createEmptyGeoState(`${node.name} Empty`)
    }
    const curves = components.find((component) => component.kind === "curve")
    if (!curves) return createEmptyGeoState(`${node.name} Empty`)
    const kept = keepSplines(curves, curveDomainSelection(selection, curves))
    return createGreasePencil(
      `${node.name} Grease Pencil`,
      [{ name: geometry.metadata.name ?? "", transform: identityMatrix(), curves: kept }],
      geometry.metadata.name,
    )
  })

  register("GREASE_PENCIL_TO_CURVES", (ctx, node) => {
    const geometry = readGeometry(ctx, node, "Grease Pencil")
    const layers = greasePencilOf(geometry)
    if (!layers || layers.length === 0) return createEmptyGeoState(`${node.name} Empty`)
    const selection = readBoolField(ctx, node, "Selection")
    const selected = layers.filter((_, index) => Boolean(selection.evaluate(index, { state: null, domain: "point" })))
    if (selected.length === 0) return createEmptyGeoState(`${node.name} Empty`)
    const references: GeoState[] = []
    let emptyHandle = -1
    const handles: number[] = []
    for (const layer of selected) {
      if (!layer.curves) {
        if (emptyHandle < 0) {
          emptyHandle = references.length
          references.push(createEmptyGeoState("Empty Layer"))
        }
        handles.push(emptyHandle)
        continue
      }
      const curves = cloneGeoState(layer.curves)
      curves.metadata.name = layer.name
      handles.push(references.length)
      references.push(curves)
    }
    const instances = createInstanceGeometry(
      `${node.name} Layers`,
      Float32Array.from(selected.flatMap((layer) => layer.transform)),
      Uint32Array.from(handles),
      references.map((reference, index) => ({ key: `${node.name}:layer${index}`, geometry: reference })),
    )
    instances.metadata.name = geometry.metadata.name
    const layersAsInstances = evaluateSingle(readBoolField(ctx, node, "Layers as Instances"))
    return layersAsInstances ? instances : realizeAll(instances)
  })

  register("MERGE_LAYERS", (ctx, node) => {
    const geometry = readGeometry(ctx, node, "Grease Pencil")
    const layers = greasePencilOf(geometry)
    if (!layers || layers.length === 0) return geometry
    // Merge All: every layer's strokes are moved into the first layer's space.
    const base = new Matrix4().fromArray(layers[0].transform)
    const baseInverse = base.clone().invert()
    const parts = layers
      .filter((layer) => layer.curves)
      .map((layer) => {
        const copy = cloneGeoState(layer.curves!)
        transformGeometryInPlace(copy, baseInverse.clone().multiply(new Matrix4().fromArray(layer.transform)).elements)
        return copy
      })
    const merged = parts.length ? joinAny(`${node.name} Merged`, parts) : null
    return createGreasePencil(
      `${node.name} Grease Pencil`,
      [{ name: layers[0].name, transform: layers[0].transform, curves: merged }],
      geometry.metadata.name,
    )
  })

  register(["SET_GREASE_PENCIL_COLOR", "SET_GREASE_PENCIL_DEPTH_MODE", "SET_GREASE_PENCIL_SOFTNESS", "GeometryNodeSetGreasePencilDepth"], (ctx, node) => {
    // Color, softness and depth order are stroke/material display data; layer geometry is unchanged.
    const geometry = readGeometry(ctx, node, "Grease Pencil")
    const layers = greasePencilOf(geometry)
    return layers ? createGreasePencil(`${node.name} Grease Pencil`, layers, geometry.metadata.name) : geometry
  })

  // Layer selection fields only select on the grease pencil layer domain.
  register("INPUT_NAMED_LAYER_SELECTION", () => singleBool(false))
}

// ---------------------------------------------------------------------------
// Images: the browser has no image data unless ExecutionOptions provide it. Image Texture and
// Image Info output Blender's defaults when the image is missing.
// ---------------------------------------------------------------------------

function registerImageNodes() {
  const register = registerNode
  register("IMAGE", (_ctx, node) => stringValue(String(node.image ?? "")))
  register("IMAGE_INFO", (_ctx, node, socketId) => outputDefault(outputSocketOf(node, socketId), node.name))
  register("IMAGE_TEXTURE", (_ctx, node, socketId) => outputDefault(outputSocketOf(node, socketId), node.name))
}

/**
 * Registrations that must win over other family modules (the registry is first-wins), called
 * first by registerAllNodes.
 */
export function registerIoOverrides() {
  registerGreasePencilNodes()
  registerImageNodes()
}

export function registerIoNodes() {
  const register = registerNode

  registerZoneNodes()

  register("GROUP", executeGroup)
  register("GROUP_INPUT", executeGroupInput)
  register("REROUTE", executeReroute)

  // String to Curves needs font outlines (Blender's bfont); the runtime has none, so glyphs are
  // approximated by boxes. An empty string gives no instances, like Blender.
  register("STRING_TO_CURVES", (ctx, node, socketId) => {
    const text = readSocketString(ctx, readInput(node, "String"))
    const size = Math.max(0.001, readFloatField(ctx, node, "Size").evaluate(0, emptyFieldContext()))

    if (socketId === "Remainder") {
      return stringValue("")
    }
    if (socketId === "Line" || socketId === "Word") {
      return floatField(0)
    }
    if (socketId === "Pivot Point") {
      return vec3Field([0, 0, 0])
    }
    const characters = [...text].filter((character) => character !== " ")
    if (characters.length === 0) {
      return createEmptyGeoState(`${node.name} Empty`)
    }
    return createCharacterInstances(node.name, text, size)
  })

  register("INPUT_OBJECT", (ctx, node) => objectOrNull(resolveObject(ctx, typeof node.object === "string" ? node.object : null)))
  register("INPUT_COLLECTION", (_ctx, node) => stringValue(typeof node.collection === "string" ? node.collection : ""))

  register("INPUT_FONT", (ctx, node) => {
    const fontName = String(readInput(node, "Name")?.value ?? node.label ?? "Bfont")
    const carrier = createEmptyGeoState(`${node.name} Font`)
    carrier.metadata.name = fontName
    void ctx
    return carrier
  })

  register("OBJECT_INFO", executeObjectInfo)
  register("COLLECTION_INFO", (ctx, node) => executeCollectionInfo(ctx, node))
  register(["SELF_OBJECT", "INPUT_SELF_OBJECT"], (ctx) => selfObjectValue(ctx))
  register(["INPUT_ACTIVE_CAMERA", "ACTIVE_CAMERA"], (ctx) => objectOrNull(activeCameraValue(ctx)))
  register(["CAMERA_INFO", "GeometryNodeCameraInfo"], executeCameraInfo)
  register(["BONE_INFO", "GeometryNodeBoneInfo"], executeBoneInfo)
  register(["INPUT_SCENE_TIME", "SCENE_TIME"], (ctx, _node, socketId) => {
    const time = sceneFrame(ctx)
    return socketId === "Frame" ? singleFloat(time.frame, "Frame") : singleFloat(time.seconds, "Seconds")
  })
  register(["IS_VIEWPORT", "INPUT_IS_VIEWPORT"], (ctx) => singleBool(getScene(ctx)?.is_viewport ?? ctx.globals.isViewport))

  register("WARNING", (ctx, node) => readBoolField(ctx, node, "Show"))

  register(["ENABLE_OUTPUT", "NodeEnableOutput"], (ctx, node, socketId) => {
    const outputSocket = outputSocketOf(node, socketId)
    const enabled = evaluateSingle(readBoolField(ctx, node, "Enable"))
    if (!enabled) {
      return outputDefault(outputSocket, node.name)
    }
    const valueSocket = node.inputs.find((socket) => socket.identifier === "Value")
    return inputValue(ctx, node, valueSocket)
  })

  register("SET_GEOMETRY_NAME", (ctx, node) => {
    const geometry = cloneGeoState(readGeometry(ctx, node, "Geometry"))
    geometry.metadata.name = readStringValue(ctx, node, "Name")
    return geometry
  })

  // Tool-context nodes. In a modifier Blender reports "Node must be run as tool" and outputs
  // default values (empty geometry for the Set nodes). The runtime is a modifier context.
  register(
    [
      "TOOL_3D_CURSOR",
      "TOOL_ACTIVE_ELEMENT",
      "TOOL_FACE_SET",
      "TOOL_SELECTION",
      "TOOL_SET_FACE_SET",
      "TOOL_SET_SELECTION",
      "TOOL_SELECTION_SET",
      "TOOL_MOUSE_POSITION",
      "MOUSE_POSITION",
      "VIEWPORT_TRANFORM",
      "VIEWPORT_TRANSFORM",
    ],
    (_ctx, node, socketId) => {
      const outputSocket = outputSocketOf(node, socketId)
      if (outputSocket?.type === "MATRIX") return createMatrixValue(socketId, identityMatrix())
      return outputDefault(outputSocket, node.name)
    },
  )

  // Gizmo nodes only attach edit hints; their Transform output carries no geometry components.
  register(["GIZMO_DIAL", "GIZMO_LINEAR", "GIZMO_TRANSFORM"], (_ctx, node) => createEmptyGeoState(`${node.name} Gizmo`))

  register("MENU_SWITCH", (ctx, node, socketId) => {
    const outputSocket = outputSocketOf(node, socketId)
    const menu = readSocketString(ctx, readInput(node, "Menu"))
    const items = node.inputs.filter((socket) => socket.identifier.startsWith("Item_"))
    const selected = items.find((socket) => socket.name === menu)
    if (socketId !== "Output") {
      // Per-item boolean outputs: whether that item is the selected one.
      return singleBool(Boolean(selected) && outputSocket.name === menu)
    }
    if (!selected) {
      return outputDefault(outputSocket, node.name)
    }
    return convertToSocketType(inputValue(ctx, node, selected), outputSocket.type)
  })

  // Bake (not baked) and Viewer pass their items through.
  register("BAKE", (ctx, node, socketId) => {
    const socket = node.inputs.find((input) => input.identifier === socketId)
    return socket ? inputValue(ctx, node, socket) : outputDefault(outputSocketOf(node, socketId), node.name)
  })
}

function createCharacterInstances(label: string, text: string, size: number) {
  const characters = [...text]
  const unitBox = createCurveGeometry(`${label} Character`, [
    {
      points: [
        [0, 0, 0],
        [size * 0.5, 0, 0],
        [size * 0.5, size, 0],
        [0, size, 0],
      ] as Vec3[],
      cyclic: true,
    },
  ])
  const offsets: number[] = []
  characters.forEach((character, index) => {
    if (character !== " ") offsets.push(index * size * 0.6)
  })
  const transforms = new Float32Array(offsets.length * 16)
  offsets.forEach((x, index) => transforms.set(new Matrix4().makeTranslation(x, 0, 0).elements, index * 16))
  return createInstanceGeometry(
    `${label} Instances`,
    transforms,
    new Uint32Array(offsets.length),
    [{ key: `${label}:character`, geometry: unitBox }],
  )
}
