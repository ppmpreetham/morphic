import { Matrix4 } from "three"
import {
  cloneGeoState,
  createCurveGeometry,
  createEmptyGeoState,
  ensureAttribute,
} from "../geo"
import { boolField, floatField, vec3Field } from "../fields"
import {
  emptyFieldContext,
  evaluateFieldArray,
  fallbackRuntimeValueForSocket,
  interfaceSockets,
  matchInterfaceSocket,
  readBoolField,
  readFloatField,
  readGeometry,
  readInput,
  readLinkedValue,
  readOutput,
  readRuntimeSocketValue,
  readSceneObject,
  readStringValue,
  setGroupInputValue,
} from "../context"
import type { BlenderNode, BlenderNodeTree, GeoState, Vec3 } from "../types"
import { createMatrixValue, createSceneObjectValue, isFieldValue, type RuntimeValue } from "../values"
import type { NodeContext } from "../context"
import { joinGeometries } from "../operators"
import { registerNode } from "./registry"
import { legacyEvaluate } from "../context"

function readStringList(ctx: NodeContext, node: BlenderNode, socketIdentifier: string) {
  const socket = readInput(node, socketIdentifier)
  return (
    socket?.links
      .map((link) => ctx.evaluateOutput(link.node, link.socket))
      .map((value) => stringifyValue(value))
      .filter((value) => value !== null) ?? []
  )
}

function stringifyValue(value: RuntimeValue): string | null {
  if (isFieldValue(value)) {
    const evaluated = value.evaluate(0, emptyFieldContext())
    if (typeof evaluated === "boolean") {
      return evaluated ? "True" : "False"
    }
    if (Array.isArray(evaluated)) {
      return evaluated.map((entry) => Number(entry).toFixed(3)).join(", ")
    }
    return String(Number(evaluated))
  }
  if (typeof value === "object" && value && "label" in value) {
    return String(value.label)
  }
  return null
}

function zoneBodyNodes(ctx: NodeContext, outputNodeName: string): Set<string> {
  // Collect nodes between the paired zone input and this zone output by walking dependencies.
  const body = new Set<string>()
  const visit = (nodeName: string) => {
    if (body.has(nodeName)) {
      return
    }
    body.add(nodeName)
    const node = ctx.nodesByName.get(nodeName)
    node?.inputs.forEach((input) => input.links.forEach((link) => visit(link.node)))
  }

  const outputNode = ctx.nodesByName.get(outputNodeName)
  outputNode?.inputs.forEach((input) => input.links.forEach((link) => visit(link.node)))
  return body
}

export function registerIoNodes() {
  const register = registerNode

  register("STRING_JOIN", (ctx, node) => {
    void readLinkedValue(ctx, readInput(node, "Delimiter"))
    const delimiter = String(readInput(node, "Delimiter")?.value ?? "")
    const parts = readStringList(ctx, node, "Strings")
    const result = createEmptyGeoState(node.name)
    result.metadata.name = parts.join(delimiter)
    return result
  })

  register("STRING_TO_CURVES", (ctx, node, socketId) => {
    const text = String(readInput(node, "String")?.value ?? node.label ?? "Text")
    const size = Math.max(0.001, readFloatField(ctx, node, "Size").evaluate(0, emptyFieldContext()))

    if (socketId === "Remainder") {
      const result = createEmptyGeoState(`${node.name} Remainder`)
      result.metadata.name = ""
      return result
    }
    if (socketId === "Line" || socketId === "Word") {
      return floatField(0)
    }
    if (socketId === "Pivot Point") {
      return vec3Field([0, 0, 0])
    }
    if (socketId === "Instances") {
      const characters = [...text]
      const splines = characters.flatMap((character, index) =>
        character === " "
          ? []
          : [
              {
                points: [
                  [index * size * 0.6, 0, 0],
                  [index * size * 0.6 + size * 0.5, 0, 0],
                  [index * size * 0.6 + size * 0.5, size, 0],
                  [index * size * 0.6, size, 0],
                ] as Vec3[],
                cyclic: true,
              },
            ],
      )
      return createCurveGeometry(`${node.name} Curves`, splines)
    }

    // Curve Instances output: one instance per character via geometry + transforms.
    const characters = [...text].filter((character) => character !== " ")
    return createCharacterInstances(node.name, characters.length, text, size)
  })

  register("INPUT_OBJECT", (ctx, node) => {
    const objectName = String(readInput(node, "Name")?.value ?? node.label ?? "")
    const fromGlobals = ctx.globals.objects[objectName]
    if (fromGlobals) {
      return fromGlobals
    }
    return createSceneObjectValue(objectName || `${node.name} Object`)
  })

  register("INPUT_FONT", (ctx, node) => {
    const fontName = String(readInput(node, "Name")?.value ?? node.label ?? "Bfont")
    const carrier = createEmptyGeoState(`${node.name} Font`)
    carrier.metadata.name = fontName
    void ctx
    return carrier
  })

  register("INPUT_COLLECTION", (ctx, node) => {
    const collectionName = String(readInput(node, "Name")?.value ?? node.label ?? "")
    const geometries = ctx.globals.collections[collectionName] ?? ctx.globals.collectionGeometries
    const joined = joinGeometryStates(`${collectionName} Collection`, geometries)
    return joined
  })

  register("COLLECTION_CHILDREN", (ctx, node, socketId) => {
    const collectionName = String(readInput(node, "Collection")?.value ?? node.label ?? "")
    const recursive = Boolean(readInput(node, "Recursive")?.value)
    void recursive
    if (socketId === "Objects") {
      const objects = Object.values(ctx.globals.objects).filter(
        (object) => !collectionName || object.label.startsWith(collectionName),
      )
      const list = objects.length
        ? objects.map((object) => object as unknown as RuntimeValue)
        : ([createSceneObjectValue("Child Object")] as RuntimeValue[])
      return list[0]
    }
    const geometries = ctx.globals.collections[collectionName] ?? []
    return geometries.length ? joinGeometryStates("Children", geometries) : createEmptyGeoState("Children")
  })

  register("BONE_INFO", (_ctx, _node, socketId) => {
    switch (socketId) {
      case "Pose":
      case "Local Pose":
      case "Transform Pose":
      case "Rest Pose":
        return createMatrixValue(socketId, new Matrix4().elements.slice())
      default:
        return floatField(1, "Bone Rest Length")
    }
  })

  register("CAMERA_INFO", (ctx, node, socketId) => {
    const camera = readSceneObject(ctx, node, "Camera", ctx.globals.activeCamera)
    switch (socketId) {
      case "Location":
        return vec3Field(camera.location)
      case "Rotation":
        return vec3Field(camera.rotation)
      case "Scale":
        return vec3Field(camera.scale)
      case "Projection Matrix":
        return createMatrixValue("Camera Projection", ctx.globals.viewport.projection)
      case "Focal Length":
        return floatField(50, "Focal Length")
      case "Sensor":
        return vec3Field([36, 24, 0])
      case "Shift":
        return vec3Field([0, 0, 0])
      case "Clip Start":
        return floatField(0.1)
      case "Clip End":
        return floatField(1000)
      case "Focus Distance":
        return floatField(10)
      case "Is Orthographic":
        return boolField(ctx.globals.viewport.isOrthographic)
      default:
        return floatField(1, "Orthographic Scale")
    }
  })

  register("WARNING", (ctx, node, socketId) => {
    const show = Boolean(readInput(node, "Show")?.value ?? true)
    if (socketId === "Show") {
      return boolField(show)
    }
    return passthrough(ctx, node, socketId)
  })

  register("ENABLE_OUTPUT", (ctx, node, socketId) => {
    const enableSocket = readInput(node, "Enable")
    const enabled = Boolean(enableSocket?.value ?? true)
    if (!enabled || socketId.includes("__extend__")) {
      return fallbackRuntimeValueForSocket(readOutput(node, socketId), node.name)
    }
    return passthrough(ctx, node, socketId)
  })

  register("SET_GEOMETRY_NAME", (ctx, node) => {
    const geometry = cloneGeoState(readGeometry(ctx, node, "Geometry"))
    geometry.metadata.name = readStringValue(ctx, node, "Name")
    return geometry
  })

  register("TOOL_3D_CURSOR", (_ctx, _node, socketId) =>
    socketId === "Rotation" ? vec3Field([0, 0, 0]) : vec3Field([0, 0, 0]),
  )

  register(["TOOL_ACTIVE_ELEMENT", "TOOL_FACE_SET", "TOOL_SELECTION"], () =>
    boolField(true),
  )

  register(["TOOL_SET_FACE_SET", "TOOL_SET_SELECTION"], (ctx, node) =>
    cloneGeoState(readGeometry(ctx, node, "Geometry")),
  )

  register(["GIZMO_DIAL", "GIZMO_LINEAR", "GIZMO_TRANSFORM"], (ctx, node) => {
    const geometry = readGeometry(ctx, node, "Geometry")
    void node
    return geometry
  })

  register("MENU_SWITCH", (ctx, node, socketId) => {
    const menuValue = Math.max(0, Math.round(readFloatField(ctx, node, "Menu").evaluate(0, emptyFieldContext())))
    const candidates = interfaceSockets(node.inputs).filter(
      (socket) => !["Menu", "__extend__"].includes(socket.identifier),
    )
    const selected = candidates[Math.min(menuValue, Math.max(0, candidates.length - 1))]
    if (!selected) {
      return fallbackRuntimeValueForSocket(readOutput(node, socketId), node.name)
    }
    const linked = readLinkedValue(ctx, selected)
    return linked ?? readRuntimeSocketValue(ctx, node, selected)
  })

  register("REPEAT_OUTPUT", (ctx, node, socketId) => executeRepeatZone(ctx, node, socketId))
  register("SIMULATION_OUTPUT", (ctx, node, socketId) => executeSimulationZone(ctx, node, socketId))
  register(["FOREACH_GEOMETRY_ELEMENT_OUTPUT"], (ctx, node, socketId) =>
    executeForeachZone(ctx, node, socketId),
  )

  register("BAKE", (ctx, node, socketId) => passthrough(ctx, node, socketId))

  register("CLOSURE", (ctx, node) => {
    const groupTree = resolveGroupTree(ctx, node)
    const inputs = groupTree
      ? interfaceSockets(groupTree.nodes.find((candidate) => candidate.type === "GROUP_INPUT")?.outputs ?? [])
          .map((socket) => socket.name)
      : []
    return {
      kind: "closure",
      label: node.name,
      treeName: groupTree?.name ?? "",
      inputs,
    }
  })

  register("EVALUATE_CLOSURE", (ctx, node, socketId) => evaluateClosure(ctx, node, socketId))

  register("COMBINE_BUNDLE", (ctx, node) => {
    const entries: Record<string, RuntimeValue> = {}
    for (const socket of interfaceSockets(node.inputs)) {
      if (socket.identifier === "__extend__") {
        continue
      }
      entries[socket.name] = readRuntimeSocketValue(ctx, node, socket)
    }
    return {
      kind: "bundle",
      label: node.name,
      entries,
    }
  })

  register("GET_BUNDLE_ITEM", (ctx, node, socketId) => {
    const bundleSocket = readLinkedValue(ctx, readInput(node, "Bundle"))
    const path = readStringValue(ctx, node, "Path")
    const entry =
      bundleSocket && typeof bundleSocket === "object" && "entries" in bundleSocket
        ? (bundleSocket.entries as Record<string, RuntimeValue>)[path]
        : null
    if (socketId === "Exists") {
      return boolField(Boolean(entry))
    }
    return entry ?? fallbackRuntimeValueForSocket(readOutput(node, "Item"), node.name)
  })

  register("STORE_BUNDLE_ITEM", (ctx, node) => {
    const bundleSocket = readLinkedValue(ctx, readInput(node, "Bundle"))
    const baseEntries =
      bundleSocket && typeof bundleSocket === "object" && "entries" in bundleSocket
        ? { ...(bundleSocket.entries as Record<string, RuntimeValue>) }
        : {}
    const path = readStringValue(ctx, node, "Path")
    const item = readRuntimeSocketValue(ctx, node, readInput(node, "Item"))
    baseEntries[path] = item
    return {
      kind: "bundle",
      label: `${node.name} Bundle`,
      entries: baseEntries,
    }
  })

  register("SEPARATE_BUNDLE", (ctx, node, socketId) => {
    const bundleSocket = readLinkedValue(ctx, readInput(node, "Bundle"))
    const entries =
      bundleSocket && typeof bundleSocket === "object" && "entries" in bundleSocket
        ? (bundleSocket.entries as Record<string, RuntimeValue>)
        : {}
    const named = Object.entries(entries).find(([key]) => key === socketId)
    return (
      named?.[1] ?? fallbackRuntimeValueForSocket(readOutput(node, socketId), node.name)
    )
  })

  register("JOIN_BUNDLE", (ctx, node) => {
    const entries: Record<string, RuntimeValue> = {}
    const bundles = node.inputs
      .filter((input) => input.identifier !== "__extend__")
      .map((input) => readLinkedValue(ctx, input))
    for (const bundle of bundles) {
      if (bundle && typeof bundle === "object" && "entries" in bundle) {
        Object.assign(entries, bundle.entries)
      }
    }
    return {
      kind: "bundle",
      label: `${node.name} Joined`,
      entries,
    }
  })

  register("GET_GEOMETRY_BUNDLE", (ctx, node, socketId) => {
    const geometry = readGeometry(ctx, node, "Geometry")
    if (socketId === "Bundle") {
      return {
        kind: "bundle",
        label: `${geometry.label} Bundle`,
        entries: { Geometry: geometry },
      }
    }
    return geometry
  })

  register("SET_GEOMETRY_BUNDLE", (ctx, node) => {
    const geometry = readGeometry(ctx, node, "Geometry")
    const bundle = readLinkedValue(ctx, readInput(node, "Bundle"))
    if (bundle && typeof bundle === "object" && "entries" in bundle) {
      const bundled = (bundle.entries as Record<string, RuntimeValue>).Geometry
      if (bundled) {
        return bundled
      }
    }
    return geometry
  })
}

function createCharacterInstances(label: string, count: number, text: string, size: number) {
  void text
  const unitBox = createEmptyGeoState(`${label} Character`)
  unitBox.kind = "points"
  unitBox.domains.point.count = 4
  ensureAttribute(unitBox, "point", "position", "vec3").data.set(
    new Float32Array([0, 0, 0, size * 0.5, 0, 0, size * 0.5, size, 0, 0, size, 0]),
  )

  const transforms = new Float32Array(count * 16)
  const referenceIndices = new Uint32Array(count)
  for (let index = 0; index < count; index += 1) {
    const matrix = new Matrix4().makeTranslation(index * size * 0.6, 0, 0)
    transforms.set(matrix.elements, index * 16)
    referenceIndices[index] = 0
  }

  const instances = createEmptyGeoState(`${label} Instances`)
  instances.kind = "instances"
  instances.references = [{ key: `${label}:character`, geometry: unitBox }]
  instances.domains.instance.count = count
  ensureAttribute(instances, "instance", "transform", "mat4").data.set(transforms)
  ensureAttribute(instances, "instance", "reference_index", "int").data.set(referenceIndices)
  return instances
}

function joinGeometryStates(label: string, states: GeoState[]) {
  return joinGeometries(label, states)
}

function passthrough(ctx: NodeContext, node: BlenderNode, socketId: string): RuntimeValue {
  const namedInput = readInput(node, socketId)
  const linked =
    readLinkedValue(ctx, namedInput) ??
    // Fall back to the first input that actually carries a link.
    node.inputs
      .map((input) => readLinkedValue(ctx, input))
      .find((value) => value !== null)
  if (linked) {
    return linked
  }
  return fallbackRuntimeValueForSocket(namedInput, node.name)
}

function resolveGroupTree(ctx: NodeContext, node: BlenderNode): BlenderNodeTree | null {
  const candidates = [
    node.node_tree,
    ctx.treeRegistry.has(node.name) ? node.name : null,
    ctx.treeRegistry.has(node.label) ? node.label : null,
  ].filter((value): value is string => Boolean(value))
  for (const name of candidates) {
    const tree = ctx.treeRegistry.get(name)
    if (tree && !ctx.treeStack.includes(tree.name)) {
      return tree
    }
  }
  return null
}

function evaluateClosure(ctx: NodeContext, node: BlenderNode, socketId: string): RuntimeValue {
  const closureSocket = readLinkedValue(ctx, readInput(node, "Closure"))
  const treeName =
    closureSocket && typeof closureSocket === "object" && "treeName" in closureSocket
      ? String(closureSocket.treeName)
      : ""
  const tree = treeName ? ctx.treeRegistry.get(treeName) : null
  if (!tree) {
    return fallbackRuntimeValueForSocket(readOutput(node, socketId), node.name)
  }

  const groupInputNode = tree.nodes.find((candidate) => candidate.type === "GROUP_INPUT")
  const groupOutputNode = tree.nodes.find((candidate) => candidate.type === "GROUP_OUTPUT")
  if (!groupInputNode || !groupOutputNode) {
    return fallbackRuntimeValueForSocket(readOutput(node, socketId), node.name)
  }

  const values = new Map<string, RuntimeValue>()
  interfaceSockets(groupInputNode.outputs).forEach((nestedSocket, index) => {
    const parentSocket = matchInterfaceSocket(interfaceSockets(node.inputs), nestedSocket, index + 1)
    setGroupInputValue(values, nestedSocket, index, readRuntimeSocketValue(ctx, node, parentSocket))
  })

  const childCtx = createContextForGroup(ctx, tree, values)
  const outputSocket = readOutput(node, socketId) ?? node.outputs.find((output) => output.name !== "") ?? node.outputs[0]
  const nestedSocket = matchInterfaceSocket(groupOutputNode.inputs, outputSocket, 0)
  return readLinkedValue(childCtx, nestedSocket) ?? fallbackRuntimeValueForSocket(outputSocket, node.name)
}

function createContextForGroup(
  parentCtx: NodeContext,
  tree: BlenderNodeTree,
  groupInputValues: Map<string, RuntimeValue>,
): NodeContext {
  const cache = new Map<string, RuntimeValue>()
  const childCtx: NodeContext = {
    tree,
    treeRegistry: parentCtx.treeRegistry,
    nodesByName: new Map(tree.nodes.map((node) => [node.name, node])),
    groupInputValues,
    treeStack: [...parentCtx.treeStack, tree.name],
    globals: parentCtx.globals,
    selections: parentCtx.selections,
    evaluateOutput: (nodeName, socketId) => {
      const key = `${nodeName}:${socketId}`
      const cached = cache.get(key)
      if (cached) {
        return cached
      }
      const value = legacyEvaluate(childCtx, nodeName, socketId)
      cache.set(key, value)
      return value
    },
  }
  return childCtx
}

function executeRepeatZone(ctx: NodeContext, node: BlenderNode, socketId: string): RuntimeValue {
  const iterations = Math.max(
    0,
    Math.round(readFloatField(ctx, node, "Iterations").evaluate(0, emptyFieldContext())),
  )
  const bodyNodes = zoneBodyNodes(ctx, node.name)

  const stateValues = new Map<string, RuntimeValue>()
  for (const input of interfaceSockets(node.inputs)) {
    if (input.identifier === "Iterations") {
      continue
    }
    stateValues.set(input.identifier, readRuntimeSocketValue(ctx, node, input))
  }

  let iterationIndex = 0
  for (let step = 0; step < iterations; step += 1) {
    iterationIndex = step
    const repeatInput = findZoneInputNode(ctx, node.name)
    if (!repeatInput) {
      break
    }
    const nextValues = new Map<string, RuntimeValue>()
    for (const [identifier, value] of stateValues) {
      nextValues.set(identifier, value)
    }

    // Evaluate the body once per iteration with fresh caches.
    const bodyCache = new Map<string, RuntimeValue>()
    const bodyCtx: NodeContext = {
      ...ctx,
      groupInputValues: nextValues,
      evaluateOutput: (nodeName, outputSocket) => {
        const key = `${nodeName}:${outputSocket}`
        const cached = bodyCache.get(key)
        if (cached) {
          return cached
        }
          const value = legacyEvaluate({ ...bodyCtx }, nodeName, outputSocket)
        bodyCache.set(key, value)
        return value
      },
    }

    const outputNode = ctx.nodesByName.get(node.name)
    outputNode?.inputs.forEach((input) => {
      if (input.identifier === "Iterations") {
        return
      }
      const linkedSources = input.links
        .map((link) => bodyCtx.evaluateOutput(link.node, link.socket))
        .filter(Boolean)
      if (linkedSources.length > 0) {
        nextValues.set(input.identifier, linkedSources[0])
      }
    })

    for (const [identifier, value] of nextValues) {
      stateValues.set(identifier, value)
    }
    void bodyNodes
  }

  const outputSocket = readOutput(node, socketId) ?? node.outputs[0]
  const value = stateValues.get(outputSocket.identifier)
  if (value) {
    return value
  }
  if (outputSocket.identifier === "Iteration") {
    return floatField(iterationIndex)
  }
  return fallbackRuntimeValueForSocket(outputSocket, node.name)
}

function findZoneInputNode(ctx: NodeContext, outputNodeName: string): BlenderNode | null {
  for (const node of ctx.tree.nodes) {
    if (node.type === "REPEAT_INPUT" || node.type === "SIMULATION_INPUT") {
      const outputNode = ctx.nodesByName.get(outputNodeName)
      const referencesInput = outputNode?.inputs.some((input) =>
        input.links.some((link) => link.node === node.name),
      )
      if (referencesInput) {
        return node
      }
    }
  }
  return null
}

function executeSimulationZone(ctx: NodeContext, node: BlenderNode, socketId: string): RuntimeValue {
  const zoneKey = `${ctx.tree.name}:${node.name}`
  const store = getSimulationStore()
  const frameKey = Math.round(ctx.globals.frame)
  const previous = store.get(zoneKey)?.get(frameKey - 1)

  const values = new Map<string, RuntimeValue>()
  for (const input of interfaceSockets(node.inputs)) {
    if (input.identifier === "Skip" || input.identifier === "Delta Time") {
      continue
    }
    const priorValue = previous?.get(input.identifier)
    values.set(input.identifier, priorValue ?? readRuntimeSocketValue(ctx, node, input))
  }

  store.set(zoneKey, (store.get(zoneKey) ?? new Map()).set(frameKey, values))

  if (socketId === "Delta Time") {
    return floatField(1 / 24)
  }
  const outputSocket = readOutput(node, socketId) ?? node.outputs[0]
  return values.get(outputSocket.identifier) ?? fallbackRuntimeValueForSocket(outputSocket, node.name)
}

const simulationStores = new WeakMap<object, Map<string, Map<number, Map<string, RuntimeValue>>>>()

function getSimulationStore() {
  return simulationStores.get(simulationOwner) ?? simulationStores.set(simulationOwner, new Map()).get(simulationOwner)!
}
const simulationOwner = {}

function executeForeachZone(ctx: NodeContext, node: BlenderNode, socketId: string): RuntimeValue {
  const inputNode = ctx.tree.nodes.find(
    (candidate) => candidate.type === "FOREACH_GEOMETRY_ELEMENT_INPUT" &&
      ctx.nodesByName.get(node.name)?.inputs.some((input) =>
        input.links.some((link) => link.node === candidate.name),
      ),
  )
  if (!inputNode) {
    return fallbackRuntimeValueForSocket(readOutput(node, socketId), node.name)
  }

  const geometry = readGeometry(ctx, inputNode, "Geometry")
  const selection = evaluateFieldArray(
    readBoolField(ctx, inputNode, "Selection"),
    geometry.domains.point.count,
    geometry,
    "point",
  ).map(Boolean)
  const elementCount = selection.filter(Boolean).length

  const generatedParts: GeoState[] = []
  for (let index = 0; index < elementCount; index += 1) {
    const element = extractSingleElement(geometry, index)
    generatedParts.push(element)
  }

  if (socketId === "Index") {
    return floatField(elementCount - 1)
  }
  return joinGeometries(`${node.name} Elements`, generatedParts)
}

function extractSingleElement(geometry: GeoState, index: number): GeoState {
  const single = createEmptyGeoState(`${geometry.label}[${index}]`)
  single.kind = geometry.kind === "empty" ? "points" : geometry.kind
  single.domains.point.count = 1

  for (const [name, attribute] of Object.entries(geometry.domains.point.attributes)) {
    const target = ensureAttribute(single, "point", name, attribute.kind)
    for (let offset = 0; offset < attribute.itemSize; offset += 1) {
      target.data[offset] = attribute.data[index * attribute.itemSize + offset] ?? 0
    }
  }
  return single
}
