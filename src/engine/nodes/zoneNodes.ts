/**
 * Zones (Repeat, Simulation, For Each Geometry Element, Closure) and bundles.
 * Ported from blender/source/blender/nodes/intern/geometry_nodes_*_zone.cc and
 * nodes/geometry/nodes/node_geo_{simulation,*_bundle}.cc.
 */
import { Matrix4 } from "three"
import { createField, namedAttributeField, type Field } from "../fields"
import { cloneGeoState, createEmptyGeoState, ensureAttribute, writeAttributeValue } from "../geo"
import { componentShell, geometryComponents, joinAny } from "../mesh"
import { meshFromMasks } from "../meshOps"
import {
  evaluateFieldArray,
  readBoolField,
  readFloatField,
  readInput,
  readLinkedValue,
  readOutput,
  type NodeContext,
} from "../context"
import type { BlenderNode, BlenderNodeTree, BlenderSocket, DomainName, GeoState, Vec3 } from "../types"
import { isBundleValue, isClosureValue, isFieldValue, isGeometryValue, type BundleValue, type ClosureValue, type RuntimeValue } from "../values"
import { sceneFrame } from "../scene"
import { registerNode } from "./registry"
import {
  convertToSocketType,
  createBodyContext,
  emptyBundle,
  evaluateSingle,
  inputValue,
  nodeItems,
  pairedInputNode,
  readSocketString,
  outputDefault,
  socketDefault,
  zoneBodyNodes,
  zoneStackOf,
} from "./zoneSupport"

const DOMAIN_FROM_BLENDER: Record<string, DomainName> = {
  POINT: "point",
  EDGE: "edge",
  FACE: "face",
  CORNER: "corner",
  INSTANCE: "instance",
  CURVE: "point",
}

function outputSocketOf(node: BlenderNode, socketId: string) {
  return readOutput(node, socketId) ?? node.outputs[0]
}

// ---------------------------------------------------------------------------
// Repeat zone (geometry_nodes_repeat_zone.cc)
// ---------------------------------------------------------------------------

function executeRepeat(ctx: NodeContext, node: BlenderNode, socketId: string): RuntimeValue {
  const outputSocket = outputSocketOf(node, socketId)
  const repeatInput = pairedInputNode(ctx, node, "REPEAT_INPUT")
  if (!repeatInput) {
    return outputDefault(outputSocket, node.name)
  }
  const items = node.outputs.filter((socket) => socket.identifier !== "__extend__")
  const iterations = Math.max(0, Math.trunc(evaluateSingle(readFloatField(ctx, repeatInput, "Iterations"))))

  let state = new Map<string, RuntimeValue>()
  for (const item of items) {
    const socket = repeatInput.inputs.find((input) => input.identifier === item.identifier)
    state.set(item.identifier, inputValue(ctx, repeatInput, socket))
  }

  const body = zoneBodyNodes(ctx, repeatInput.name, node.name)
  for (let iteration = 0; iteration < iterations; iteration += 1) {
    const current = state
    const bodyCtx = createBodyContext(
      ctx,
      body,
      repeatInput.name,
      (id) => {
        if (id === "Iteration") return createField<number>(String(iteration), "float", () => iteration)
        return current.get(id) ?? outputDefault(readOutput(repeatInput, id), repeatInput.name)
      },
      "repeat",
    )
    const next = new Map<string, RuntimeValue>()
    for (const item of items) {
      const socket = node.inputs.find((input) => input.identifier === item.identifier)
      next.set(item.identifier, inputValue(bodyCtx, node, socket))
    }
    state = next
  }
  return state.get(outputSocket.identifier) ?? outputDefault(outputSocket, node.name)
}

/** Reached only when something outside the zone reads the input node: iteration 0 values. */
function executeRepeatInput(ctx: NodeContext, node: BlenderNode, socketId: string): RuntimeValue {
  if (socketId === "Iteration") return createField<number>("0", "float", () => 0)
  const socket = node.inputs.find((input) => input.identifier === socketId)
  return inputValue(ctx, node, socket)
}

// ---------------------------------------------------------------------------
// Simulation zone (node_geo_simulation.cc + MOD_nodes.cc simulation params)
// ---------------------------------------------------------------------------

interface SimulationZoneCache {
  frames: Map<number, Map<string, RuntimeValue>>
}

const simulationCaches = new WeakMap<object, Map<string, SimulationZoneCache>>()
const MAX_CACHED_FRAMES = 1000

function simulationCacheFor(ctx: NodeContext, node: BlenderNode): SimulationZoneCache {
  // Keyed by the root tree object: editing the graph produces a new tree and a fresh cache.
  const root = ctx.treeRegistry.get(ctx.treeStack[0]) ?? ctx.tree
  let perRoot = simulationCaches.get(root)
  if (!perRoot) {
    perRoot = new Map()
    simulationCaches.set(root, perRoot)
  }
  const key = `${ctx.treeStack.join("/")}::${node.name}`
  let cache = perRoot.get(key)
  if (!cache) {
    cache = { frames: new Map() }
    perRoot.set(key, cache)
  }
  return cache
}

/** Converts zone values to a stored simulation state (fields are captured on the last geometry). */
function bakeSimulationState(
  node: BlenderNode,
  values: Map<string, RuntimeValue>,
): Map<string, RuntimeValue> {
  const items = node.outputs.filter((socket) => socket.identifier !== "__extend__")
  const stateItems = nodeItems(node, "state_items")
  const result = new Map<string, RuntimeValue>()
  let lastGeometry: string | null = null
  const geometries = new Map<string, GeoState>()
  items.forEach((item) => {
    const value = values.get(item.identifier)
    if (value && isGeometryValue(value)) {
      geometries.set(item.identifier, cloneGeoState(value))
    }
  })
  items.forEach((item, index) => {
    const value = values.get(item.identifier) ?? outputDefault(item, node.name)
    if (item.type === "GEOMETRY") {
      lastGeometry = item.identifier
      result.set(item.identifier, geometries.get(item.identifier) ?? createEmptyGeoState(`${node.name} Empty`))
      return
    }
    const lastGeometryState = lastGeometry ? geometries.get(lastGeometry) ?? null : null
    if (isFieldValue(value) && (fieldDependsOnContext(value) || (lastGeometryState && fieldVariesOn(value, lastGeometryState)))) {
      const name = `.sim_${node.name}_${item.identifier}`
      const domain = DOMAIN_FROM_BLENDER[stateItems[index]?.attribute_domain ?? "POINT"] ?? "point"
      if (lastGeometry) {
        const geometry = geometries.get(lastGeometry)
        if (geometry) captureOnComponents(geometry, value, domain, name)
      }
      result.set(item.identifier, namedAttributeField(name, zeroOf(value)))
      return
    }
    if (isFieldValue(value)) {
      const single = evaluateSingle(value)
      result.set(item.identifier, createField(value.label, value.valueKind, () => single))
      return
    }
    result.set(item.identifier, value)
  })
  return result
}

function zeroOf(field: Field<boolean | number | Vec3>): Field<boolean | number | Vec3> {
  if (field.valueKind === "vec3") return createField<Vec3>("0", "vec3", () => [0, 0, 0])
  if (field.valueKind === "bool") return createField<boolean>("false", "bool", () => false)
  return createField<number>("0", "float", () => 0)
}

/**
 * Heuristic: a field whose values differ by index on a probe geometry depends on context.
 * Constant fields are stored as single values, like Blender's PrimitiveBakeItem.
 */
function fieldDependsOnContext(field: Field<boolean | number | Vec3>) {
  try {
    const a = field.evaluate(0, { state: null, domain: "point" })
    const b = field.evaluate(1, { state: null, domain: "point" })
    return JSON.stringify(a) !== JSON.stringify(b)
  } catch {
    return true
  }
}

/** Whether a field gives different values over the elements of a geometry (e.g. attribute reads). */
function fieldVariesOn(field: Field<boolean | number | Vec3>, geometry: GeoState) {
  const targets = geometry.metadata.componentShell ? geometry.references.map((r) => r.geometry) : [geometry]
  for (const target of targets) {
    const domain: DomainName = target.kind === "instances" ? "instance" : "point"
    const count = target.domains[domain].count
    if (count === 0) continue
    const first = JSON.stringify(field.evaluate(0, { state: target, domain }))
    for (let index = 1; index < count; index += 1) {
      if (JSON.stringify(field.evaluate(index, { state: target, domain })) !== first) return true
    }
  }
  return false
}

function captureOnComponents(
  geometry: GeoState,
  field: Field<boolean | number | Vec3>,
  domain: DomainName,
  name: string,
) {
  const targets = geometry.metadata.componentShell ? geometry.references.map((r) => r.geometry) : [geometry]
  for (const target of targets) {
    const actualDomain = target.kind === "instances" && domain === "point" ? "instance" : domain
    const count = target.domains[actualDomain].count
    if (count === 0) continue
    const kind = field.valueKind === "vec3" ? "vec3" : field.valueKind === "bool" ? "bool" : "float"
    const attribute = ensureAttribute(target, actualDomain, name, kind)
    const values = evaluateFieldArray(field, count, target, actualDomain)
    values.forEach((value, index) => writeAttributeValue(attribute, index, value))
  }
}

function executeSimulation(ctx: NodeContext, node: BlenderNode, socketId: string): RuntimeValue {
  const outputSocket = outputSocketOf(node, socketId)
  const simInput = pairedInputNode(ctx, node, "SIMULATION_INPUT")
  const stack = zoneStackOf(ctx)
  if (!simInput || stack.includes("repeat") || stack.includes("foreach") || stack.includes("closure")) {
    // "Simulation must not be in a loop or closure".
    return outputDefault(outputSocket, node.name)
  }
  const states = simulateFrame(ctx, node, simInput)
  return states.output.get(outputSocket.identifier) ?? outputDefault(outputSocket, node.name)
}

interface FrameEvaluation {
  input: Map<string, RuntimeValue>
  deltaTime: number
  output: Map<string, RuntimeValue>
}

const frameEvaluations = new WeakMap<object, Map<string, FrameEvaluation>>()

function simulateFrame(ctx: NodeContext, node: BlenderNode, simInput: BlenderNode): FrameEvaluation {
  // One evaluation per context so the input and output nodes agree.
  let perCtx = frameEvaluations.get(ctx.evaluateOutput)
  if (!perCtx) {
    perCtx = new Map()
    frameEvaluations.set(ctx.evaluateOutput, perCtx)
  }
  const existing = perCtx.get(node.name)
  if (existing) return existing

  const { frame, fps, frameStart, frameEnd } = sceneFrame(ctx)
  const cache = simulationCacheFor(ctx, node)
  const items = node.outputs.filter((socket) => socket.identifier !== "__extend__")

  const initialValues = () => {
    const values = new Map<string, RuntimeValue>()
    for (const item of items) {
      const socket = simInput.inputs.find((input) => input.identifier === item.identifier)
      values.set(item.identifier, inputValue(ctx, simInput, socket))
    }
    return values
  }

  let evaluation: FrameEvaluation
  const cached = cache.frames.get(frame)
  if (frame <= frameStart) {
    cache.frames.clear()
  }
  if (frame < frameStart || frame > frameEnd) {
    // Outside the simulation range without a cache: both sides pass through.
    const passed = bakeSimulationState(node, initialValues())
    evaluation = { input: passed, deltaTime: 0, output: passed }
  } else if (cached && frame > frameStart) {
    evaluation = { input: cached, deltaTime: 0, output: cached }
  } else {
    const previousFrames = [...cache.frames.keys()].filter((f) => f < frame)
    const previous = previousFrames.length ? Math.max(...previousFrames) : null
    let input: Map<string, RuntimeValue>
    let deltaTime = 0
    if (previous === null) {
      input = bakeSimulationState(node, initialValues())
    } else {
      input = cache.frames.get(previous)!
      deltaTime = Math.min(1, frame - previous) / fps
    }
    const output = evaluateSimulationBody(ctx, node, simInput, input, deltaTime)
    cache.frames.set(frame, output)
    if (cache.frames.size > MAX_CACHED_FRAMES) {
      cache.frames.delete(Math.min(...cache.frames.keys()))
    }
    evaluation = { input, deltaTime, output }
  }
  perCtx.set(node.name, evaluation)
  return evaluation
}

function evaluateSimulationBody(
  ctx: NodeContext,
  node: BlenderNode,
  simInput: BlenderNode,
  input: Map<string, RuntimeValue>,
  deltaTime: number,
) {
  const body = zoneBodyNodes(ctx, simInput.name, node.name)
  const bodyCtx = createBodyContext(
    ctx,
    body,
    simInput.name,
    (id) => {
      if (id === "Delta Time") return createField<number>(String(deltaTime), "float", () => deltaTime)
      return input.get(id) ?? outputDefault(readOutput(simInput, id), simInput.name)
    },
    "simulation",
  )
  const skip = evaluateSingle(readBoolField(bodyCtx, node, "Skip"))
  if (skip) {
    return input
  }
  const items = node.outputs.filter((socket) => socket.identifier !== "__extend__")
  const values = new Map<string, RuntimeValue>()
  for (const item of items) {
    const socket = node.inputs.find((candidate) => candidate.identifier === item.identifier)
    values.set(item.identifier, inputValue(bodyCtx, node, socket))
  }
  return bakeSimulationState(node, values)
}

function executeSimulationInput(ctx: NodeContext, node: BlenderNode, socketId: string): RuntimeValue {
  const outputNode = ctx.tree.nodes.find((candidate) => candidate.name === node.paired_output)
  const outputSocket = outputSocketOf(node, socketId)
  const stack = zoneStackOf(ctx)
  if (!outputNode || stack.includes("repeat") || stack.includes("foreach") || stack.includes("closure")) {
    return outputDefault(outputSocket, node.name)
  }
  const evaluation = simulateFrame(ctx, outputNode, node)
  if (socketId === "Delta Time") {
    const dt = evaluation.deltaTime
    return createField<number>(String(dt), "float", () => dt)
  }
  return evaluation.input.get(outputSocket.identifier) ?? outputDefault(outputSocket, node.name)
}

// ---------------------------------------------------------------------------
// For Each Geometry Element (geometry_nodes_foreach_geometry_element_zone.cc)
// ---------------------------------------------------------------------------

interface ForeachComponent {
  geometry: GeoState
  domain: DomainName
  indices: number[]
  inputValues: Map<string, RuntimeValue[]>
  elements: GeoState[] | null
}

/** Domain size in Blender terms (curves CURVE domain counts splines). */
function iterationCount(component: GeoState, domain: string) {
  if (domain === "CURVE") return component.kind === "curve" ? component.curves?.length ?? 0 : 0
  const engineDomain = DOMAIN_FROM_BLENDER[domain] ?? "point"
  if (component.kind === "instances") return engineDomain === "instance" ? component.domains.instance.count : 0
  if (engineDomain === "instance") return 0
  if (component.kind === "points" && engineDomain !== "point") return 0
  if (component.kind === "curve" && engineDomain !== "point") return 0
  return component.domains[engineDomain].count
}

/** Component order of a GeometrySet: mesh, point cloud, instances, curves. */
function orderedComponents(geometry: GeoState) {
  const order: Record<string, number> = { mesh: 0, points: 1, instances: 2, volume: 3, curve: 4, empty: 5 }
  return geometryComponents(geometry).slice().sort((a, b) => (order[a.kind] ?? 9) - (order[b.kind] ?? 9))
}

function extractElement(component: GeoState, domain: string, index: number): GeoState | null {
  const label = `${component.label}[${index}]`
  if (component.kind === "mesh" && component.topology) {
    const topology = component.topology
    const vertCount = component.domains.point.count
    const edgeCount = component.domains.edge.count
    const faceCount = component.domains.face.count
    const keepVerts = new Array<boolean>(vertCount).fill(false)
    const keepEdges = new Array<boolean>(edgeCount).fill(false)
    const keepFaces = new Array<boolean>(faceCount).fill(false)
    if (domain === "POINT") {
      keepVerts[index] = true
    } else if (domain === "EDGE") {
      keepEdges[index] = true
      keepVerts[topology.edgePointIndices[index * 2]] = true
      keepVerts[topology.edgePointIndices[index * 2 + 1]] = true
    } else if (domain === "FACE") {
      keepFaces[index] = true
      const start = topology.faceOffsets[index]
      const end = index + 1 < faceCount ? topology.faceOffsets[index + 1] : topology.cornerPointIndices.length
      const cornerEdges = topology.cornerEdgeIndices
      for (let corner = start; corner < end; corner += 1) {
        keepVerts[topology.cornerPointIndices[corner]] = true
        if (cornerEdges) keepEdges[cornerEdges[corner]] = true
      }
    } else {
      return null
    }
    const element = meshFromMasks(component, keepVerts, keepEdges, keepFaces)
    element.label = label
    return element
  }
  if (component.kind === "points" && domain === "POINT") {
    const element = createEmptyGeoState(label)
    element.kind = "points"
    copyDomainElements(element, component, "point", [index])
    return element
  }
  if (component.kind === "curve") {
    const splines = component.curves ?? []
    if (domain === "POINT") {
      const spline = splines.find((s) => index >= s.start && index < s.start + s.count)
      const element = createEmptyGeoState(label)
      element.kind = "curve"
      copyDomainElements(element, component, "point", [index])
      element.curves = [{ ...(spline ?? { cyclic: false }), start: 0, count: 1, cyclic: false }]
      return element
    }
    if (domain === "CURVE") {
      const spline = splines[index]
      if (!spline) return null
      const element = createEmptyGeoState(label)
      element.kind = "curve"
      const points = Array.from({ length: spline.count }, (_, i) => spline.start + i)
      copyDomainElements(element, component, "point", points)
      element.curves = [{ ...spline, start: 0 }]
      return element
    }
    return null
  }
  if (component.kind === "instances" && domain === "INSTANCE") {
    const element = createEmptyGeoState(label)
    element.kind = "instances"
    copyDomainElements(element, component, "instance", [index])
    const referenceIndex = component.domains.instance.attributes.reference_index
    const reference = component.references[Number(referenceIndex?.data[index] ?? 0)]
    element.references = reference ? [reference] : []
    if (element.domains.instance.attributes.reference_index) {
      element.domains.instance.attributes.reference_index.data[0] = 0
    }
    return element
  }
  return null
}

function copyDomainElements(target: GeoState, source: GeoState, domain: DomainName, indices: number[]) {
  target.domains[domain].count = indices.length
  for (const [name, attribute] of Object.entries(source.domains[domain].attributes)) {
    const copy = ensureAttribute(target, domain, name, attribute.kind)
    indices.forEach((from, to) => {
      for (let c = 0; c < attribute.itemSize; c += 1) {
        copy.data[to * attribute.itemSize + c] = attribute.data[from * attribute.itemSize + c]
      }
    })
  }
}

function evaluateOnIterationDomain(
  field: Field<boolean | number | Vec3>,
  component: GeoState,
  domain: string,
  count: number,
) {
  if (domain === "CURVE") {
    // Curve-domain fields are evaluated at each spline's first point (per-spline proxy).
    const splines = component.curves ?? []
    return splines.map((spline) => field.evaluate(spline.start, { state: component, domain: "point" }))
  }
  return evaluateFieldArray(field, count, component, DOMAIN_FROM_BLENDER[domain] ?? "point")
}

function singleField(value: boolean | number | Vec3, kind: Field<unknown>["valueKind"]): RuntimeValue {
  return createField(String(value), kind, () => value)
}

function executeForeach(ctx: NodeContext, node: BlenderNode, socketId: string): RuntimeValue {
  const outputSocket = outputSocketOf(node, socketId)
  const inputNode = pairedInputNode(ctx, node, "FOREACH_GEOMETRY_ELEMENT_INPUT")
  if (!inputNode) return outputDefault(outputSocket, node.name)
  const result = evaluateForeach(ctx, node, inputNode)
  return result.get(outputSocket.identifier) ?? outputDefault(outputSocket, node.name)
}

const foreachResults = new WeakMap<object, Map<string, Map<string, RuntimeValue>>>()

function evaluateForeach(ctx: NodeContext, node: BlenderNode, inputNode: BlenderNode): Map<string, RuntimeValue> {
  let perCtx = foreachResults.get(ctx.evaluateOutput)
  if (!perCtx) {
    perCtx = new Map()
    foreachResults.set(ctx.evaluateOutput, perCtx)
  }
  const cached = perCtx.get(node.name)
  if (cached) return cached

  const domain = String(node.domain ?? "POINT").toUpperCase()
  const linkedGeometry = readLinkedValue(ctx, readInput(inputNode, "Geometry"))
  const mainGeometry = linkedGeometry && isGeometryValue(linkedGeometry) ? linkedGeometry : createEmptyGeoState(node.name)
  const selectionField = readBoolField(ctx, inputNode, "Selection")
  const inputItemSockets = inputNode.inputs.filter((socket) => socket.identifier.startsWith("Input_"))
  const itemFields = inputItemSockets.map((socket) => convertToSocketType(inputValue(ctx, inputNode, socket), socket.type))

  const elementSocket = inputNode.outputs.find((socket) => socket.identifier === "Element")
  const createElements = Boolean(elementSocket && elementSocket.enabled !== false && elementSocket.links.length > 0)

  // Gather iteration components.
  const components: ForeachComponent[] = []
  for (const component of orderedComponents(mainGeometry)) {
    const count = iterationCount(component, domain)
    if (count <= 0) continue
    const selection = evaluateOnIterationDomain(selectionField, component, domain, count).map(Boolean)
    const indices: number[] = []
    selection.forEach((selected, index) => {
      if (selected) indices.push(index)
    })
    const inputValues = new Map<string, RuntimeValue[]>()
    inputItemSockets.forEach((socket, itemIndex) => {
      const field = itemFields[itemIndex]
      if (!isFieldValue(field)) {
        inputValues.set(socket.identifier, indices.map(() => field))
        return
      }
      const values = evaluateOnIterationDomain(field, component, domain, count)
      inputValues.set(
        socket.identifier,
        indices.map((index) => singleField(values[index], field.valueKind)),
      )
    })
    const elements = createElements
      ? indices.map((index) => extractElement(component, domain, index) ?? createEmptyGeoState(node.name))
      : null
    components.push({ geometry: component, domain: DOMAIN_FROM_BLENDER[domain] ?? "point", indices, inputValues, elements })
  }

  // Evaluate the body once per element.
  const body = zoneBodyNodes(ctx, inputNode.name, node.name)
  const mainSockets = node.inputs.filter((socket) => socket.identifier.startsWith("Main_"))
  const generationSockets = node.inputs.filter((socket) => socket.identifier.startsWith("Generation_"))
  const generationItems = nodeItems(node, "generation_items")
  type Iteration = { component: ForeachComponent; position: number; main: RuntimeValue[]; generation: RuntimeValue[] }
  const iterations: Iteration[] = []
  for (const component of components) {
    component.indices.forEach((elementIndex, position) => {
      const bodyCtx = createBodyContext(
        ctx,
        body,
        inputNode.name,
        (id) => {
          if (id === "Index") return singleField(elementIndex, "float")
          if (id === "Element") return component.elements?.[position] ?? createEmptyGeoState(`${node.name} Element`)
          const values = component.inputValues.get(id)
          if (values) return values[position]
          return outputDefault(readOutput(inputNode, id), inputNode.name)
        },
        "foreach",
      )
      iterations.push({
        component,
        position,
        main: mainSockets.map((socket) => inputValue(bodyCtx, node, socket)),
        generation: generationSockets.map((socket) => inputValue(bodyCtx, node, socket)),
      })
    })
  }

  const result = new Map<string, RuntimeValue>()

  // Main items: one attribute per item on the iterated domain of the main geometry.
  const outputComponents = orderedComponents(mainGeometry).map((component) => cloneGeoState(component))
  mainSockets.forEach((socket, itemIndex) => {
    const name = `.foreach_${node.name}_${socket.identifier}`
    const kind = socket.type === "VECTOR" || socket.type === "RGBA" || socket.type === "ROTATION" ? "vec3" : socket.type === "BOOLEAN" ? "bool" : "float"
    components.forEach((component) => {
      const target = outputComponents[orderedComponents(mainGeometry).indexOf(component.geometry)]
      if (!target) return
      const attributeDomain = domain === "CURVE" ? "point" : component.domain
      const attribute = ensureAttribute(target, attributeDomain, name, kind)
      const perElement = new Map<number, boolean | number | Vec3>()
      iterations
        .filter((iteration) => iteration.component === component)
        .forEach((iteration) => {
          const value = iteration.main[itemIndex]
          perElement.set(
            component.indices[iteration.position],
            isFieldValue(value) ? evaluateSingle(convertToSocketType(value, socket.type) as Field<boolean | number | Vec3>) : 0,
          )
        })
      if (domain === "CURVE") {
        ;(target.curves ?? []).forEach((spline, splineIndex) => {
          const value = perElement.get(splineIndex)
          if (value === undefined) return
          for (let p = spline.start; p < spline.start + spline.count; p += 1) writeAttributeValue(attribute, p, value)
        })
      } else {
        perElement.forEach((value, index) => writeAttributeValue(attribute, index, value))
      }
    })
    const fallback = kind === "vec3" ? createField<Vec3>("0", "vec3", () => [0, 0, 0]) : kind === "bool" ? createField<boolean>("false", "bool", () => false) : createField<number>("0", "float", () => 0)
    result.set(socket.identifier, namedAttributeField(name, fallback as Field<boolean | number | Vec3>))
  })
  const mainOutput =
    outputComponents.length === 0
      ? mainGeometry
      : outputComponents.length === 1 && !mainGeometry.metadata.componentShell
        ? outputComponents[0]
        : componentShell(mainGeometry.label, outputComponents)
  result.set("Geometry", mainOutput)

  // Generation items: groups of a geometry followed by fields captured on it.
  let groupGeometry: { socket: string; parts: GeoState[] } | null = null
  const finishGroup = () => {
    if (!groupGeometry) return
    result.set(groupGeometry.socket, joinAny(`${node.name} Generated`, groupGeometry.parts))
  }
  generationSockets.forEach((socket, itemIndex) => {
    if (socket.type === "GEOMETRY") {
      finishGroup()
      groupGeometry = {
        socket: socket.identifier,
        parts: iterations.map((iteration) => {
          const value = iteration.generation[itemIndex]
          return value && isGeometryValue(value) ? cloneGeoState(value) : createEmptyGeoState(node.name)
        }),
      }
      return
    }
    const current = groupGeometry as { socket: string; parts: GeoState[] } | null
    if (!current) {
      result.set(socket.identifier, outputDefault(node.outputs.find((o) => o.identifier === socket.identifier), node.name))
      return
    }
    const name = `.foreach_${node.name}_${socket.identifier}`
    const captureDomain = DOMAIN_FROM_BLENDER[String(generationItems[itemIndex]?.domain ?? "POINT")] ?? "point"
    iterations.forEach((iteration, i) => {
      const value = iteration.generation[itemIndex]
      if (!isFieldValue(value)) return
      captureOnComponents(current.parts[i], convertToSocketType(value, socket.type) as Field<boolean | number | Vec3>, captureDomain, name)
    })
    const kind = socket.type === "VECTOR" || socket.type === "RGBA" || socket.type === "ROTATION" ? "vec3" : socket.type === "BOOLEAN" ? "bool" : "float"
    const fallback = kind === "vec3" ? createField<Vec3>("0", "vec3", () => [0, 0, 0]) : kind === "bool" ? createField<boolean>("false", "bool", () => false) : createField<number>("0", "float", () => 0)
    result.set(socket.identifier, namedAttributeField(name, fallback as Field<boolean | number | Vec3>))
  })
  finishGroup()

  perCtx.set(node.name, result)
  return result
}

function executeForeachInput(ctx: NodeContext, node: BlenderNode, socketId: string): RuntimeValue {
  // Read from outside the zone: Blender gives defaults.
  void ctx
  return outputDefault(outputSocketOf(node, socketId), node.name)
}

// ---------------------------------------------------------------------------
// Closures (geometry_nodes_closure_zone.cc)
// ---------------------------------------------------------------------------

export interface ZoneClosureValue extends ClosureValue {
  zone?: {
    ctx: NodeContext
    inputNode: BlenderNode | null
    outputNode: BlenderNode
  }
  /** Legacy representation: a closure backed by a node group. */
  tree?: BlenderNodeTree
}

function executeClosureOutput(ctx: NodeContext, node: BlenderNode): RuntimeValue {
  const inputNode = pairedInputNode(ctx, node, "NodeClosureInput")
  const closure: ZoneClosureValue = {
    kind: "closure",
    label: node.name,
    treeName: "",
    inputs: nodeItems(node, "input_items").map((item) => item.name),
    zone: { ctx, inputNode, outputNode: node },
  }
  return closure
}

/** evaluate_closure_node_internally_linked_input: the input item with the output's name. */
export function evaluateClosurePassThrough(ctx: NodeContext, node: BlenderNode, outputSocket: BlenderSocket): RuntimeValue {
  const input = node.inputs.find(
    (socket) => socket.identifier !== "Closure" && socket.identifier !== "__extend__" && socket.name === outputSocket.name,
  )
  if (!input) return outputDefault(outputSocket, node.name)
  const geometryMismatch = (input.type === "GEOMETRY") !== (outputSocket.type === "GEOMETRY")
  if (geometryMismatch) return outputDefault(outputSocket, node.name)
  return convertToSocketType(inputValue(ctx, node, input), outputSocket.type)
}

function executeEvaluateClosure(ctx: NodeContext, node: BlenderNode, socketId: string): RuntimeValue {
  const outputSocket = outputSocketOf(node, socketId)
  const closure = readLinkedValue(ctx, readInput(node, "Closure"))
  if (!closure || !isClosureValue(closure) || !(closure as ZoneClosureValue).zone) {
    // No closure: behaves like a muted node, passing inputs with the same name through.
    return evaluateClosurePassThrough(ctx, node, outputSocket)
  }
  const { ctx: closureCtx, inputNode, outputNode } = (closure as ZoneClosureValue).zone!
  const target = outputNode.inputs.find(
    (socket) => socket.identifier !== "__extend__" && socket.name === outputSocket.name,
  )
  if (!target) {
    return outputDefault(outputSocket, node.name)
  }
  const evaluateInputs = node.inputs.filter((socket) => socket.identifier !== "Closure" && socket.identifier !== "__extend__")
  const resolveInput = (id: string): RuntimeValue => {
    const closureSocket = inputNode?.outputs.find((socket) => socket.identifier === id)
    const provided = evaluateInputs.find((socket) => socket.name === closureSocket?.name)
    if (provided) {
      return convertToSocketType(inputValue(ctx, node, provided), closureSocket?.type)
    }
    return socketDefault(closureSocket, inputNode?.name ?? node.name)
  }
  const body = inputNode ? zoneBodyNodes(closureCtx, inputNode.name, outputNode.name) : new Set<string>()
  const bodyCtx = createBodyContext(closureCtx, body, inputNode?.name ?? "\u0000", resolveInput, "closure")
  return convertToSocketType(inputValue(bodyCtx, outputNode, target), outputSocket.type)
}

function executeClosureInput(_ctx: NodeContext, node: BlenderNode, socketId: string): RuntimeValue {
  return outputDefault(outputSocketOf(node, socketId), node.name)
}

// ---------------------------------------------------------------------------
// Bundles (node_geo_*_bundle.cc)
// ---------------------------------------------------------------------------

function asBundle(value: RuntimeValue | null): BundleValue | null {
  return value && isBundleValue(value) ? value : null
}

function splitPath(path: string) {
  const parts = path.split("/")
  return parts.every((part) => part.length > 0) ? parts : null
}

function lookupPath(bundle: BundleValue, path: string): RuntimeValue | null {
  const parts = splitPath(path)
  if (!parts) return null
  let current: RuntimeValue | undefined = bundle
  for (const part of parts) {
    if (!current || !isBundleValue(current)) return null
    current = current.entries[part]
  }
  return current ?? null
}

function storePath(bundle: BundleValue, path: string, value: RuntimeValue): BundleValue {
  const parts = splitPath(path)
  if (!parts) return bundle
  const [head, ...rest] = parts
  const entries = { ...bundle.entries }
  if (rest.length === 0) {
    entries[head] = value
  } else {
    const child = asBundle(entries[head] ?? null) ?? emptyBundle(head)
    entries[head] = storePath(child, rest.join("/"), value)
  }
  return { kind: "bundle", label: bundle.label, entries }
}

function removePath(bundle: BundleValue, path: string): BundleValue {
  const parts = splitPath(path)
  if (!parts) return bundle
  const [head, ...rest] = parts
  const entries = { ...bundle.entries }
  if (rest.length === 0) {
    delete entries[head]
  } else {
    const child = asBundle(entries[head] ?? null)
    if (child) entries[head] = removePath(child, rest.join("/"))
  }
  return { kind: "bundle", label: bundle.label, entries }
}

/** Geometry bundles: a geometry set's attached bundle (kept per geometry object). */
const geometryBundles = new WeakMap<GeoState, BundleValue>()

export function registerZoneNodes() {
  const register = registerNode

  register("REPEAT_OUTPUT", executeRepeat)
  register("REPEAT_INPUT", executeRepeatInput)
  register("SIMULATION_OUTPUT", executeSimulation)
  register("SIMULATION_INPUT", executeSimulationInput)
  register("FOREACH_GEOMETRY_ELEMENT_OUTPUT", executeForeach)
  register("FOREACH_GEOMETRY_ELEMENT_INPUT", executeForeachInput)
  register(["CLOSURE", "NodeClosureOutput"], (ctx, node) => executeClosureOutput(ctx, node))
  register("NodeClosureInput", executeClosureInput)
  register(["EVALUATE_CLOSURE", "NodeEvaluateClosure"], executeEvaluateClosure)

  register(["COMBINE_BUNDLE", "NodeCombineBundle"], (ctx, node) => {
    const entries: Record<string, RuntimeValue> = {}
    for (const socket of node.inputs) {
      if (socket.identifier === "__extend__" || !socket.name) continue
      entries[socket.name] = inputValue(ctx, node, socket)
    }
    return { kind: "bundle", label: node.name, entries }
  })

  register(["SEPARATE_BUNDLE", "NodeSeparateBundle"], (ctx, node, socketId) => {
    const outputSocket = outputSocketOf(node, socketId)
    const bundle = asBundle(readLinkedValue(ctx, readInput(node, "Bundle")))
    const value = bundle?.entries[outputSocket.name]
    return value ? convertToSocketType(value, outputSocket.type) : outputDefault(outputSocket, node.name)
  })

  register(["JOIN_BUNDLE", "NodeJoinBundle"], (ctx, node) => {
    const socket = readInput(node, "Bundle")
    const bundles = (socket?.links ?? [])
      .map((link) => asBundle(ctx.evaluateOutput(link.node, link.socket)))
      .filter((bundle): bundle is BundleValue => bundle !== null)
    if (bundles.length === 0) return emptyBundle(node.name)
    const entries: Record<string, RuntimeValue> = { ...bundles[0].entries }
    for (const bundle of bundles.slice(1)) {
      for (const [key, value] of Object.entries(bundle.entries)) {
        if (!(key in entries)) entries[key] = value
      }
    }
    return { kind: "bundle", label: node.name, entries }
  })

  register(["GET_BUNDLE_ITEM", "NodeGetBundleItem"], (ctx, node, socketId) => {
    const outputSocket = outputSocketOf(node, socketId)
    const bundle = asBundle(readLinkedValue(ctx, readInput(node, "Bundle")))
    if (!bundle) {
      return outputDefault(outputSocket, node.name)
    }
    const path = readSocketString(ctx, readInput(node, "Path"))
    const value = lookupPath(bundle, path)
    if (socketId === "Bundle") {
      const remove = evaluateSingle(readBoolField(ctx, node, "Remove"))
      return value && remove ? removePath(bundle, path) : bundle
    }
    if (socketId === "Exists") {
      const exists = value !== null
      return createField<boolean>(String(exists), "bool", () => exists)
    }
    return value ? convertToSocketType(value, outputSocket.type) : outputDefault(outputSocket, node.name)
  })

  register(["STORE_BUNDLE_ITEM", "NodeStoreBundleItem"], (ctx, node) => {
    const bundle = asBundle(readLinkedValue(ctx, readInput(node, "Bundle"))) ?? emptyBundle(node.name)
    const path = readSocketString(ctx, readInput(node, "Path"))
    const itemSocket = node.inputs.find((socket) => socket.identifier === "Item")
    return storePath(bundle, path, inputValue(ctx, node, itemSocket))
  })

  register(["GET_GEOMETRY_BUNDLE", "GeometryNodeGetGeometryBundle"], (ctx, node, socketId) => {
    const linked = readLinkedValue(ctx, readInput(node, "Geometry"))
    const geometry = linked && isGeometryValue(linked) ? linked : createEmptyGeoState(node.name)
    const bundle = geometryBundles.get(geometry) ?? null
    const remove = evaluateSingle(readBoolField(ctx, node, "Remove"))
    if (socketId === "Bundle") {
      return bundle ?? emptyBundle(node.name)
    }
    if (remove && bundle) {
      return { ...geometry }
    }
    return geometry
  })

  register(["SET_GEOMETRY_BUNDLE", "GeometryNodeSetGeometryBundle"], (ctx, node) => {
    const linked = readLinkedValue(ctx, readInput(node, "Geometry"))
    const geometry: GeoState = linked && isGeometryValue(linked) ? { ...linked } : createEmptyGeoState(node.name)
    const bundle = asBundle(readLinkedValue(ctx, readInput(node, "Bundle")))
    if (bundle) geometryBundles.set(geometry, bundle)
    return geometry
  })
}

/** Exposed for nodes that preserve a geometry's bundle when copying it. */
export function geometryBundleOf(geometry: GeoState) {
  return geometryBundles.get(geometry) ?? null
}

export const IDENTITY_TRANSFORM = new Matrix4().elements.slice()
