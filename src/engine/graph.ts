import {
  ConeGeometry,
  CylinderGeometry,
  Euler,
  IcosahedronGeometry,
  Matrix4,
  PlaneGeometry,
  Ray,
  SphereGeometry,
  Vector3,
} from "three"
import { MeshBVH } from "three-mesh-bvh"
import {
  alignRotationToVectorField,
  booleanMathField,
  boolField,
  compareField,
  combineXYZField,
  componentField,
  createField,
  curveHandleField,
  curveTiltField,
  edgeBoundaryField,
  edgeSmoothField,
  faceGroupBoundariesField,
  facePlanarField,
  faceSmoothField,
  floatField,
  hasNeighborField,
  idField,
  indexField,
  indexOfNearestField,
  invertRotationField,
  mapRangeField,
  namedAttributeField,
  namedAttributeExistsField,
  normalField,
  offsetCornerInFaceField,
  positionField,
  randomFloatField,
  randomVectorField,
  rotateRotationField,
  rotateVectorField,
  scalarMathField,
  splineCyclicField,
  splineResolutionField,
  splineParameterField,
  switchFloatField,
  switchVec3Field,
  tangentField,
  type Field,
  vec3Field,
  vectorMathField,
  mixFloatField,
  mixVec3Field,
} from "./fields"
import { clamp } from "./math"
import {
  cloneGeoState,
  composeTransformMatrix,
  createCubeGeometry,
  createCurveGeometry,
  createEmptyGeoState,
  createInstanceGeometry,
  createMeshGeometry,
  createPointsGeometry,
  ensureAttribute,
  fromThreeGeometry,
  readAttributeValue,
  realizeInstances,
  toThreeGeometry,
  writeAttributeValue,
} from "./geo"
import {
  attributeKindFromDataType,
  boundingBoxGeometry,
  booleanSdfGrid,
  computeBounds,
  createCircleCurveGeometry,
  createLineCurveGeometry,
  curveToMesh,
  deleteGeometry,
  distributePointsOnFaces,
  extrudeMesh,
  fillCurve,
  filletSdfGrid,
  gridToMesh,
  joinGeometries,
  meshBoolean,
  meshToCurve,
  meshToSdfGrid,
  pointsToCurves,
  pointsToVertices,
  removeNamedAttribute,
  renameNamedAttribute,
  resampleCurve,
  reverseCurve,
  separateGeometry,
  setCurveRadius,
  setCurveTilt,
  setMaterialName,
  setShadeSmooth,
  setSplineCyclic,
  setSplineResolution,
  storeNamedAttribute,
  subdivideMesh,
  transferNamedAttribute,
  trimCurve,
} from "./operators"
import { transformPositionsOnGpu, storePreparedPositions, takePreparedPositions } from "./gpu/kernels"
import {
  buildSelectionMask,
  captureFieldOnGeometry,
  emptyFieldContext,
  evaluateFieldArray,
  evaluateSplineFieldArray,
  fallbackFieldForSocket,
  fallbackRuntimeValueForSocket,
  fieldAttributeKind,
  interfaceSockets,
  matchInterfaceSocket,
  normalizeDomainName,
  outputKey,
  pushSelectionDebug,
  readBoolField,
  readFloatField,
  readGeometry,
  readGroupInputValue,
  readInput,
  readLinkedGeometries,
  readLinkedValue,
  readOutput,
  readRuntimeSocketValue,
  readSceneObject,
  readSdfGrid,
  readStringValue,
  readValueField,
  readVec3Field,
  resolveDomain,
  socketIndexInInterface,
  socketValueKind,
  setGroupInputValue,
  coerceVector,
  type NodeContext,
} from "./context"
import {
  createMatrixValue,
  createSceneObjectValue,
  isFieldValue,
  isGeometryValue,
  isSceneObjectValue,
  isSdfGridValue,
  type RuntimeValue,
  type SceneObjectValue,
} from "./values"
import { getNodeExecutor, registeredNodeTypes } from "./nodes/registry"
import { registerAllNodes } from "./nodes"
import type {
  BlenderNode,
  BlenderNodeTree,
  DomainName,
  GeoState,
  SdfGridValue,
  SelectionDebugInfo,
  Vec3,
} from "./types"

registerAllNodes()

interface RuntimeContext extends NodeContext {
  cache: Map<string, RuntimeValue>
}

export interface ExecutionResult {
  geometry: GeoState
  executionOrder: BlenderNode[]
  unsupportedNodes: BlenderNode[]
  selections: SelectionDebugInfo[]
}

export interface ExecutionOptions {
  geometryInput?: GeoState
  timeSeconds?: number
  frame?: number
  nodeTrees?: BlenderNodeTree[]
  collectionGeometries?: GeoState[]
  activeCamera?: Partial<Omit<SceneObjectValue, "kind" | "geometry"> & { geometry: GeoState }>
  selfObject?: Partial<Omit<SceneObjectValue, "kind" | "geometry"> & { geometry: GeoState }>
  isViewport?: boolean
  mousePosition?: Partial<RuntimeContext["globals"]["mousePosition"]>
  mouseRay?: Partial<RuntimeContext["globals"]["mouseRay"]>
  viewport?: Partial<RuntimeContext["globals"]["viewport"]>
}

interface ContextOverrides {
  treeRegistry?: Map<string, BlenderNodeTree>
  groupInputValues?: Map<string, RuntimeValue>
  selections?: SelectionDebugInfo[]
  treeStack?: string[]
}

function buildTreeRegistry(tree: BlenderNodeTree, extraTrees: BlenderNodeTree[] = []) {
  const registry = new Map<string, BlenderNodeTree>()
  registry.set(tree.name, tree)
  extraTrees.forEach((entry) => registry.set(entry.name, entry))
  return registry
}

function createContext(
  tree: BlenderNodeTree,
  options?: ExecutionOptions,
  overrides: ContextOverrides = {},
): RuntimeContext {
  const geometryInput = options?.geometryInput ?? createEmptyGeoState("Group Input")
  const selfObject = createSceneObjectValue("Self Object", {
    geometry: options?.selfObject?.geometry ?? geometryInput,
    location: options?.selfObject?.location,
    rotation: options?.selfObject?.rotation,
    scale: options?.selfObject?.scale,
    matrix: options?.selfObject?.matrix,
  })
  const activeCamera = createSceneObjectValue("Active Camera", {
    geometry: options?.activeCamera?.geometry ?? createEmptyGeoState("Active Camera Geometry"),
    location: options?.activeCamera?.location ?? ([8, 7, 10] as Vec3),
    rotation: options?.activeCamera?.rotation ?? ([-0.45, 0.62, 0] as Vec3),
    scale: options?.activeCamera?.scale ?? ([1, 1, 1] as Vec3),
    matrix: options?.activeCamera?.matrix,
    isCamera: true,
  })

  const ctx: RuntimeContext = {
    tree,
    treeRegistry: overrides.treeRegistry ?? buildTreeRegistry(tree, options?.nodeTrees),
    nodesByName: new Map(tree.nodes.map((node) => [node.name, node])),
    cache: new Map(),
    groupInputValues: overrides.groupInputValues,
    treeStack: overrides.treeStack ?? [tree.name],
    globals: {
      geometryInput,
      timeSeconds: options?.timeSeconds ?? 0,
      frame: options?.frame ?? (options?.timeSeconds ?? 0) * 24,
      collectionGeometries: options?.collectionGeometries ?? [],
      collections: {},
      objects: {},
      images: {},
      activeCamera,
      selfObject,
      isViewport: options?.isViewport ?? true,
      mousePosition: {
        x: options?.mousePosition?.x ?? 0,
        y: options?.mousePosition?.y ?? 0,
        regionWidth: options?.mousePosition?.regionWidth ?? 1,
        regionHeight: options?.mousePosition?.regionHeight ?? 1,
      },
      mouseRay: {
        origin: options?.mouseRay?.origin ?? ([8, 7, 10] as Vec3),
        direction: options?.mouseRay?.direction ?? ([-0.52, -0.4, -0.75] as Vec3),
      },
      viewport: {
        projection:
          options?.viewport?.projection ??
          new Matrix4().makePerspective(-1, 1, 1, -1, 0.1, 100).elements.slice(),
        view: options?.viewport?.view ?? new Matrix4().elements.slice(),
        isOrthographic: options?.viewport?.isOrthographic ?? false,
      },
    },
    selections: overrides.selections ?? [],
    evaluateOutput: (nodeName: string, socketId: string) => evaluateOutput(ctx, nodeName, socketId),
  }
  return ctx
}

function createChildContext(
  parentCtx: RuntimeContext,
  tree: BlenderNodeTree,
  groupInputValues: Map<string, RuntimeValue>,
) {
  return createContext(
    tree,
    {
      geometryInput: parentCtx.globals.geometryInput,
      timeSeconds: parentCtx.globals.timeSeconds,
      frame: parentCtx.globals.frame,
      nodeTrees: Array.from(parentCtx.treeRegistry.values()),
      collectionGeometries: parentCtx.globals.collectionGeometries,
      activeCamera: parentCtx.globals.activeCamera,
      selfObject: parentCtx.globals.selfObject,
      isViewport: parentCtx.globals.isViewport,
      mousePosition: parentCtx.globals.mousePosition,
      mouseRay: parentCtx.globals.mouseRay,
      viewport: parentCtx.globals.viewport,
    },
    {
      treeRegistry: parentCtx.treeRegistry,
      groupInputValues,
      selections: parentCtx.selections,
      treeStack: [...parentCtx.treeStack, tree.name],
    },
  )
}

function executeSetPosition(ctx: RuntimeContext, node: BlenderNode) {
  const source = readGeometry(ctx, node, "Geometry")
  const geometry = cloneGeoState(source)
  const targetDomain: DomainName = geometry.domains.point.count > 0 ? "point" : "instance"
  const count = geometry.domains[targetDomain].count

  const selectionField = readBoolField(ctx, node, "Selection")
  const positionInput = readInput(node, "Position")
  const positionValue = readLinkedValue(ctx, positionInput)
  const positionFieldValue =
    positionValue && isFieldValue(positionValue)
      ? readVec3Field(ctx, node, "Position")
      : positionField
  const offsetField = readVec3Field(ctx, node, "Offset")
  const selection = evaluateFieldArray(selectionField, count, source, targetDomain)
  const selectionDebug = buildSelectionMask(selection.map(Boolean))
  ctx.selections.push({
    nodeName: node.name,
    domain: targetDomain,
    totalCount: count,
    selectedCount: selectionDebug.selectedCount,
    mask: selectionDebug.mask,
  })

  if (targetDomain === "point") {
    const attribute = ensureAttribute(geometry, "point", "position", "vec3")
    const sampleContext = { state: source, domain: "point" as const }

    for (let index = 0; index < count; index += 1) {
      if (!selection[index]) {
        continue
      }
      const position = positionFieldValue.evaluate(index, sampleContext)
      const offset = offsetField.evaluate(index, sampleContext)
      writeAttributeValue(attribute, index, [
        position[0] + offset[0],
        position[1] + offset[1],
        position[2] + offset[2],
      ])
    }
  }

  if (targetDomain === "instance") {
    const transformAttribute = ensureAttribute(geometry, "instance", "transform", "mat4")
    const translationField = positionFieldValue
    const scaleField = vec3Field([1, 1, 1])
    const sampleContext = { state: source, domain: "instance" as const }

    for (let index = 0; index < count; index += 1) {
      if (!selection[index]) {
        continue
      }
      const position = translationField.evaluate(index, sampleContext)
      const offset = offsetField.evaluate(index, sampleContext)
      const matrix = composeTransformMatrix(
        [position[0] + offset[0], position[1] + offset[1], position[2] + offset[2]],
        [0, 0, 0],
        scaleField.evaluate(index, sampleContext),
      )
      transformAttribute.data.set(matrix.elements, index * 16)
    }
  }

  return geometry
}

function executePoints(ctx: RuntimeContext, node: BlenderNode) {
  const count = Math.max(
    0,
    Math.round(readFloatField(ctx, node, "Count").evaluate(0, emptyFieldContext())),
  )
  const positions = new Float32Array(count * 3)
  const radii = new Float32Array(count)
  const positionValue = readVec3Field(ctx, node, "Position")
  const radiusValue = readFloatField(ctx, node, "Radius")
  const geometry = createPointsGeometry(node.name, count, positions, radii)
  const sampleContext = { state: geometry, domain: "point" as const }

  for (let index = 0; index < count; index += 1) {
    const position = positionValue.evaluate(index, sampleContext)
    const radius = radiusValue.evaluate(index, sampleContext)
    positions[index * 3] = position[0]
    positions[index * 3 + 1] = position[1]
    positions[index * 3 + 2] = position[2]
    radii[index] = radius
  }

  ensureAttribute(geometry, "point", "position", "vec3").data.set(positions)
  ensureAttribute(geometry, "point", "radius", "float").data.set(radii)

  return geometry
}

function meshToPointPosition(
  mesh: GeoState,
  mode: "VERTICES" | "EDGES" | "FACES" | "CORNERS",
  index: number,
) {
  const positionAttribute = mesh.domains.point.attributes.position
  if (!positionAttribute) {
    return [0, 0, 0] as Vec3
  }

  if (mode === "EDGES" && mesh.topology?.edgePointIndices) {
    const pointA = Number(mesh.topology.edgePointIndices[index * 2] ?? 0)
    const pointB = Number(mesh.topology.edgePointIndices[index * 2 + 1] ?? pointA)
    const a = readAttributeValue(positionAttribute, pointA) as Vec3
    const b = readAttributeValue(positionAttribute, pointB) as Vec3
    return [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5, (a[2] + b[2]) * 0.5] as Vec3
  }

  if (mode === "FACES" && mesh.topology?.indices) {
    const base = index * 3
    const pointA = Number(mesh.topology.indices[base] ?? 0)
    const pointB = Number(mesh.topology.indices[base + 1] ?? pointA)
    const pointC = Number(mesh.topology.indices[base + 2] ?? pointA)
    const a = readAttributeValue(positionAttribute, pointA) as Vec3
    const b = readAttributeValue(positionAttribute, pointB) as Vec3
    const c = readAttributeValue(positionAttribute, pointC) as Vec3
    return [(a[0] + b[0] + c[0]) / 3, (a[1] + b[1] + c[1]) / 3, (a[2] + b[2] + c[2]) / 3] as Vec3
  }

  if (mode === "CORNERS" && mesh.topology?.cornerPointIndices) {
    const pointIndex = Number(mesh.topology.cornerPointIndices[index] ?? 0)
    return readAttributeValue(positionAttribute, pointIndex) as Vec3
  }

  return readAttributeValue(positionAttribute, index) as Vec3
}

function executeMeshToPointsNode(ctx: RuntimeContext, node: BlenderNode) {
  const mesh = readGeometry(ctx, node, "Mesh")
  const mode = (node.mode ?? "VERTICES") as "VERTICES" | "EDGES" | "FACES" | "CORNERS"
  const domain: DomainName =
    mode === "EDGES" ? "edge" : mode === "FACES" ? "face" : mode === "CORNERS" ? "corner" : "point"
  const count = mesh.domains[domain].count
  const selectionField = readBoolField(ctx, node, "Selection")
  const radiusField = readFloatField(ctx, node, "Radius")
  const positionSocket = readInput(node, "Position")
  const linkedPosition = readLinkedValue(ctx, positionSocket)
  const positionField =
    linkedPosition && isFieldValue(linkedPosition)
      ? readVec3Field(ctx, node, "Position")
      : createField("Mesh to Points Position", "vec3", (index) =>
          meshToPointPosition(mesh, mode, index),
        )

  const selection = evaluateFieldArray(selectionField, count, mesh, domain)
  const sampleContext = { state: mesh, domain }
  const selectedIndices: number[] = []
  pushSelectionDebug(ctx, node, domain, selection)

  selection.forEach((isSelected, index) => {
    if (isSelected) {
      selectedIndices.push(index)
    }
  })

  const positions = new Float32Array(selectedIndices.length * 3)
  const radii = new Float32Array(selectedIndices.length)
  selectedIndices.forEach((sourceIndex, pointIndex) => {
    const position = positionField.evaluate(sourceIndex, sampleContext)
    positions[pointIndex * 3] = position[0]
    positions[pointIndex * 3 + 1] = position[1]
    positions[pointIndex * 3 + 2] = position[2]
    radii[pointIndex] = Math.max(0, radiusField.evaluate(sourceIndex, sampleContext))
  })

  const points = createPointsGeometry(node.name, selectedIndices.length, positions, radii)
  const targetPositionAttribute = ensureAttribute(points, "point", "position", "vec3")
  targetPositionAttribute.data.set(positions)
  const targetRadiusAttribute = ensureAttribute(points, "point", "radius", "float")
  targetRadiusAttribute.data.set(radii)

  for (const [name, attribute] of Object.entries(mesh.domains[domain].attributes)) {
    if (name === "position" || name === "radius") {
      continue
    }
    const targetAttribute = ensureAttribute(points, "point", name, attribute.kind)
    selectedIndices.forEach((sourceIndex, pointIndex) => {
      writeAttributeValue(targetAttribute, pointIndex, readAttributeValue(attribute, sourceIndex))
    })
  }

  return points
}

function executeGeometryToInstanceNode(ctx: RuntimeContext, node: BlenderNode) {
  const geometries = readLinkedGeometries(ctx, node, "Geometry")
  if (geometries.length === 0) {
    const geometry = readGeometry(ctx, node, "Geometry")
    if (geometry.kind !== "empty") {
      geometries.push(geometry)
    }
  }

  if (geometries.length === 0) {
    return createEmptyGeoState(node.name)
  }

  const transforms = new Float32Array(geometries.length * 16)
  const referenceIndices = new Uint32Array(geometries.length)
  const identity = new Matrix4().elements

  geometries.forEach((_, index) => {
    transforms.set(identity, index * 16)
    referenceIndices[index] = index
  })

  return createInstanceGeometry(
    node.name,
    transforms,
    referenceIndices,
    geometries.map((geometry, index) => ({
      key: `${node.name}:reference:${index}`,
      geometry,
    })),
  )
}

function executeInstancesToPointsNode(ctx: RuntimeContext, node: BlenderNode) {
  const instances = readGeometry(ctx, node, "Instances")
  if (instances.kind !== "instances") {
    return createEmptyGeoState(node.name)
  }

  const count = instances.domains.instance.count
  const selectionField = readBoolField(ctx, node, "Selection")
  const radiusField = readFloatField(ctx, node, "Radius")
  const transformAttribute = instances.domains.instance.attributes.transform
  const sampleContext = { state: instances, domain: "instance" as const }
  const positionInput = readInput(node, "Position")
  const positionValue = readLinkedValue(ctx, positionInput)
  const positionField =
    positionValue && isFieldValue(positionValue)
      ? readVec3Field(ctx, node, "Position")
      : createField("Instance Position", "vec3", (index) => {
          if (!transformAttribute) {
            return [0, 0, 0] as Vec3
          }
          const matrix = new Matrix4().fromArray(
            transformAttribute.data as Float32Array,
            index * 16,
          )
          const position = new Vector3().setFromMatrixPosition(matrix)
          return [position.x, position.y, position.z] as Vec3
        })

  const selected: number[] = []
  const selection = evaluateFieldArray(selectionField, count, instances, "instance")
  pushSelectionDebug(ctx, node, "instance", selection)

  selection.forEach((isSelected, index) => {
    if (isSelected) {
      selected.push(index)
    }
  })

  const positions = new Float32Array(selected.length * 3)
  const radii = new Float32Array(selected.length)
  selected.forEach((sourceIndex, pointIndex) => {
    const position = positionField.evaluate(sourceIndex, sampleContext)
    positions[pointIndex * 3] = position[0]
    positions[pointIndex * 3 + 1] = position[1]
    positions[pointIndex * 3 + 2] = position[2]
    radii[pointIndex] = radiusField.evaluate(sourceIndex, sampleContext)
  })

  return createPointsGeometry(node.name, selected.length, positions, radii)
}

function executeInstanceOnPoints(ctx: RuntimeContext, node: BlenderNode) {
  const points = readGeometry(ctx, node, "Points")
  const instance = readGeometry(ctx, node, "Instance")
  const count = points.domains.point.count
  const selectionField = readBoolField(ctx, node, "Selection")
  const rotationField = readVec3Field(ctx, node, "Rotation")
  const scaleField = readVec3Field(ctx, node, "Scale")
  const transforms: number[] = []
  const referenceIndices: number[] = []
  const positionAttribute = points.domains.point.attributes.position
  const sampleContext = { state: points, domain: "point" as const }

  if (!positionAttribute || count === 0) {
    return createEmptyGeoState(node.name)
  }

  const selections = evaluateFieldArray(selectionField, count, points, "point")
  const selectionDebug = buildSelectionMask(selections.map(Boolean))
  ctx.selections.push({
    nodeName: node.name,
    domain: "point",
    totalCount: count,
    selectedCount: selectionDebug.selectedCount,
    mask: selectionDebug.mask,
  })

  for (let index = 0; index < count; index += 1) {
    if (!selections[index]) {
      continue
    }

    const position = readAttributeValue(positionAttribute, index) as Vec3
    const rotation = rotationField.evaluate(index, sampleContext)
    const scale = scaleField.evaluate(index, sampleContext)
    const matrix = composeTransformMatrix(position, rotation, scale)
    transforms.push(...matrix.elements)
    referenceIndices.push(0)
  }

  return createInstanceGeometry(
    node.name,
    new Float32Array(transforms),
    new Uint32Array(referenceIndices),
    [{ key: `${node.name}:reference:0`, geometry: instance }],
  )
}

function executeSetPointRadiusNode(ctx: RuntimeContext, node: BlenderNode) {
  const source = cloneGeoState(readGeometry(ctx, node, "Points"))
  const count = source.domains.point.count
  const selectionField = readBoolField(ctx, node, "Selection")
  const radiusField = readFloatField(ctx, node, "Radius")
  const selection = evaluateFieldArray(selectionField, count, source, "point")
  const sampleContext = { state: source, domain: "point" as const }
  const radiusAttribute = ensureAttribute(source, "point", "radius", "float")

  pushSelectionDebug(ctx, node, "point", selection)

  for (let index = 0; index < count; index += 1) {
    if (!selection[index]) {
      continue
    }
    radiusAttribute.data[index] = radiusField.evaluate(index, sampleContext)
  }

  return source
}

function executeSetIdNode(ctx: RuntimeContext, node: BlenderNode) {
  const source = cloneGeoState(readGeometry(ctx, node, "Geometry"))
  const domain: DomainName = source.kind === "instances" ? "instance" : "point"
  const count = source.domains[domain].count
  const selectionField = readBoolField(ctx, node, "Selection")
  const idValue = readFloatField(ctx, node, "ID")
  const selection = evaluateFieldArray(selectionField, count, source, domain)
  const sampleContext = { state: source, domain }
  const idAttribute = ensureAttribute(source, domain, "id", "int")

  pushSelectionDebug(ctx, node, domain, selection)

  for (let index = 0; index < count; index += 1) {
    if (!selection[index]) {
      continue
    }
    idAttribute.data[index] = Math.round(idValue.evaluate(index, sampleContext))
  }

  return source
}

function executeTransform(ctx: RuntimeContext, node: BlenderNode) {
  const source = cloneGeoState(readGeometry(ctx, node, "Geometry"))
  const translation = readVec3Field(ctx, node, "Translation").evaluate(0, emptyFieldContext())
  const rotation = readVec3Field(ctx, node, "Rotation").evaluate(0, emptyFieldContext())
  const scale = readVec3Field(ctx, node, "Scale").evaluate(0, emptyFieldContext())
  const matrix = composeTransformMatrix(translation, rotation, scale)

  if (source.kind === "instances") {
    const transformAttribute = ensureAttribute(source, "instance", "transform", "mat4")
    for (let index = 0; index < source.domains.instance.count; index += 1) {
      const current = new Matrix4().fromArray(transformAttribute.data as Float32Array, index * 16)
      current.multiply(matrix)
      transformAttribute.data.set(current.elements, index * 16)
    }
    return source
  }

  // GPU fast path: positions were pre-transformed by prepareTreeExecution via TypeGPU kernels.
  const signature = matrix.elements.map((value) => value.toFixed(6)).join(",")
  const preparedPositions = takePreparedPositions(node, signature)
  if (preparedPositions) {
    const positionAttribute = ensureAttribute(source, "point", "position", "vec3")
    positionAttribute.data.set(preparedPositions)
    // Drop stale normals so downstream consumers recompute them for the new orientation.
    delete source.domains.point.attributes.normal
    return source
  }

  if (source.kind === "curve" || source.kind === "points") {
    const positionAttribute = ensureAttribute(source, "point", "position", "vec3")
    for (let index = 0; index < source.domains.point.count; index += 1) {
      const point = readAttributeValue(positionAttribute, index) as Vec3
      const transformed = new Vector3(point[0], point[1], point[2]).applyMatrix4(matrix)
      writeAttributeValue(positionAttribute, index, [transformed.x, transformed.y, transformed.z])
    }
    return source
  }

  const geometry = toThreeGeometry(source).clone()
  geometry.applyMatrix4(matrix)
  return fromThreeGeometry(node.name, geometry)
}

function executeTranslateInstancesNode(ctx: RuntimeContext, node: BlenderNode) {
  const source = cloneGeoState(readGeometry(ctx, node, "Instances"))
  if (source.kind !== "instances") {
    return source
  }

  const count = source.domains.instance.count
  const selectionField = readBoolField(ctx, node, "Selection")
  const translationField = readVec3Field(ctx, node, "Translation")
  const localSpaceField = readBoolField(ctx, node, "Local Space")
  const selection = evaluateFieldArray(selectionField, count, source, "instance")
  const sampleContext = { state: source, domain: "instance" as const }
  const transformAttribute = ensureAttribute(source, "instance", "transform", "mat4")

  pushSelectionDebug(ctx, node, "instance", selection)

  for (let index = 0; index < count; index += 1) {
    if (!selection[index]) {
      continue
    }

    const current = new Matrix4().fromArray(transformAttribute.data as Float32Array, index * 16)
    const translation = translationField.evaluate(index, sampleContext)

    if (localSpaceField.evaluate(index, sampleContext)) {
      current.multiply(new Matrix4().makeTranslation(...translation))
    } else {
      const location = new Vector3().setFromMatrixPosition(current)
      location.add(new Vector3(...translation))
      current.setPosition(location)
    }

    transformAttribute.data.set(current.elements, index * 16)
  }

  return source
}

function executeRotateInstancesNode(ctx: RuntimeContext, node: BlenderNode) {
  const source = cloneGeoState(readGeometry(ctx, node, "Instances"))
  if (source.kind !== "instances") {
    return source
  }

  const count = source.domains.instance.count
  const selectionField = readBoolField(ctx, node, "Selection")
  const rotationField = readVec3Field(ctx, node, "Rotation")
  const pivotField = readVec3Field(ctx, node, "Pivot Point")
  const localSpaceField = readBoolField(ctx, node, "Local Space")
  const selection = evaluateFieldArray(selectionField, count, source, "instance")
  const sampleContext = { state: source, domain: "instance" as const }
  const transformAttribute = ensureAttribute(source, "instance", "transform", "mat4")

  pushSelectionDebug(ctx, node, "instance", selection)

  for (let index = 0; index < count; index += 1) {
    if (!selection[index]) {
      continue
    }

    const current = new Matrix4().fromArray(transformAttribute.data as Float32Array, index * 16)
    const rotationEuler = rotationField.evaluate(index, sampleContext)
    const pivot = new Vector3(...pivotField.evaluate(index, sampleContext))
    const localSpace = localSpaceField.evaluate(index, sampleContext)
    const xAxis = new Vector3().setFromMatrixColumn(current, 0).normalize()
    const yAxis = new Vector3().setFromMatrixColumn(current, 1).normalize()
    const zAxis = new Vector3().setFromMatrixColumn(current, 2).normalize()
    const rotationMatrix = localSpace
      ? new Matrix4()
          .makeRotationAxis(zAxis, rotationEuler[2])
          .multiply(new Matrix4().makeRotationAxis(yAxis, rotationEuler[1]))
          .multiply(new Matrix4().makeRotationAxis(xAxis, rotationEuler[0]))
      : new Matrix4().makeRotationFromEuler(
          new Euler(rotationEuler[0], rotationEuler[1], rotationEuler[2], "XYZ"),
        )
    const usedPivot = localSpace ? pivot.clone().applyMatrix4(current) : pivot
    const transform = new Matrix4()
      .makeTranslation(usedPivot.x, usedPivot.y, usedPivot.z)
      .multiply(rotationMatrix)
      .multiply(new Matrix4().makeTranslation(-usedPivot.x, -usedPivot.y, -usedPivot.z))

    current.premultiply(transform)
    transformAttribute.data.set(current.elements, index * 16)
  }

  return source
}

function executeScaleInstancesNode(ctx: RuntimeContext, node: BlenderNode) {
  const source = cloneGeoState(readGeometry(ctx, node, "Instances"))
  if (source.kind !== "instances") {
    return source
  }

  const count = source.domains.instance.count
  const selectionField = readBoolField(ctx, node, "Selection")
  const scaleField = readVec3Field(ctx, node, "Scale")
  const centerField = readVec3Field(ctx, node, "Center")
  const localSpaceField = readBoolField(ctx, node, "Local Space")
  const selection = evaluateFieldArray(selectionField, count, source, "instance")
  const sampleContext = { state: source, domain: "instance" as const }
  const transformAttribute = ensureAttribute(source, "instance", "transform", "mat4")

  pushSelectionDebug(ctx, node, "instance", selection)

  for (let index = 0; index < count; index += 1) {
    if (!selection[index]) {
      continue
    }

    const current = new Matrix4().fromArray(transformAttribute.data as Float32Array, index * 16)
    const scale = scaleField.evaluate(index, sampleContext)
    const center = centerField.evaluate(index, sampleContext)
    const scaleTransform = new Matrix4()
      .makeTranslation(center[0], center[1], center[2])
      .multiply(new Matrix4().makeScale(scale[0], scale[1], scale[2]))
      .multiply(new Matrix4().makeTranslation(-center[0], -center[1], -center[2]))

    if (localSpaceField.evaluate(index, sampleContext)) {
      current.multiply(scaleTransform)
    } else {
      current.premultiply(scaleTransform)
    }

    transformAttribute.data.set(current.elements, index * 16)
  }

  return source
}

function createLinePrimitiveGeometry(node: BlenderNode, count: number, start: Vec3, delta: Vec3) {
  const positions = new Float32Array(count * 3)
  const edges = new Uint32Array(Math.max(0, count - 1) * 2)

  for (let index = 0; index < count; index += 1) {
    positions[index * 3] = start[0] + delta[0] * index
    positions[index * 3 + 1] = start[1] + delta[1] * index
    positions[index * 3 + 2] = start[2] + delta[2] * index
    if (index < count - 1) {
      edges[index * 2] = index
      edges[index * 2 + 1] = index + 1
    }
  }

  return createMeshGeometry(node.name, positions, new Uint32Array(0), edges)
}

function createCirclePrimitiveGeometry(
  node: BlenderNode,
  vertexCount: number,
  radius: number,
  fillType: string,
) {
  const outerEdgeCount = vertexCount
  const outerEdges = new Uint32Array(outerEdgeCount * 2)
  for (let index = 0; index < vertexCount; index += 1) {
    outerEdges[index * 2] = index
    outerEdges[index * 2 + 1] = (index + 1) % vertexCount
  }

  if (fillType === "NONE") {
    const positions = new Float32Array(vertexCount * 3)
    for (let index = 0; index < vertexCount; index += 1) {
      const angle = (index / vertexCount) * Math.PI * 2
      positions[index * 3] = Math.cos(angle) * radius
      positions[index * 3 + 1] = Math.sin(angle) * radius
      positions[index * 3 + 2] = 0
    }
    return createMeshGeometry(node.name, positions, new Uint32Array(0), outerEdges)
  }

  const positions = new Float32Array((vertexCount + 1) * 3)
  for (let index = 0; index < vertexCount; index += 1) {
    const angle = (index / vertexCount) * Math.PI * 2
    positions[index * 3] = Math.cos(angle) * radius
    positions[index * 3 + 1] = Math.sin(angle) * radius
    positions[index * 3 + 2] = 0
  }

  const centerIndex = vertexCount
  const faceIndices = new Uint32Array(vertexCount * 3)
  for (let index = 0; index < vertexCount; index += 1) {
    const offset = index * 3
    faceIndices[offset] = index
    faceIndices[offset + 1] = (index + 1) % vertexCount
    faceIndices[offset + 2] = centerIndex
  }

  const edges =
    fillType === "NGON"
      ? outerEdges
      : Uint32Array.from([
          ...outerEdges,
          ...Uint32Array.from({ length: vertexCount * 2 }, (_, index) =>
            index % 2 === 0 ? centerIndex : Math.floor(index / 2),
          ),
        ])

  return createMeshGeometry(node.name, positions, faceIndices, edges)
}

function executeTriangulateNode(ctx: RuntimeContext, node: BlenderNode) {
  const geometry = readGeometry(ctx, node, "Mesh")
  if (geometry.kind !== "mesh") {
    return geometry
  }
  if (geometry.domains.face.count === 0) {
    return cloneGeoState(geometry)
  }
  return fromThreeGeometry(node.name, toThreeGeometry(geometry))
}

function executeCaptureAttribute(ctx: RuntimeContext, node: BlenderNode, socketId: string) {
  const geometry = readGeometry(ctx, node, "Geometry")
  if (socketId === "Geometry") {
    let result = geometry
    const domain = node.domain ?? "point"
    for (let inputIndex = 1; inputIndex < node.inputs.length; inputIndex += 1) {
      const input = node.inputs[inputIndex]
      const linked = readLinkedValue(ctx, input)
      if (!linked || !isFieldValue(linked)) {
        continue
      }
      result = captureFieldOnGeometry(result, domain, input.name, linked)
    }
    return result
  }

  return namedAttributeField(
    socketId,
    fallbackFieldForSocket(readOutput(node, socketId)),
  ) as RuntimeValue
}

function executePrimitive(ctx: RuntimeContext, node: BlenderNode) {
  switch (node.type) {
    case "MESH_PRIMITIVE_CIRCLE": {
      const vertices = Math.max(
        3,
        Math.round(readFloatField(ctx, node, "Vertices").evaluate(0, emptyFieldContext())),
      )
      const radius = Math.max(
        0,
        readFloatField(ctx, node, "Radius").evaluate(0, emptyFieldContext()),
      )
      return createCirclePrimitiveGeometry(node, vertices, radius, node.fill_type ?? "NONE")
    }
    case "MESH_PRIMITIVE_CUBE": {
      const size = readVec3Field(ctx, node, "Size").evaluate(0, emptyFieldContext())
      return createCubeGeometry(node.name, size)
    }
    case "MESH_PRIMITIVE_GRID": {
      const sizeX = readFloatField(ctx, node, "Size X").evaluate(0, emptyFieldContext())
      const sizeY = readFloatField(ctx, node, "Size Y").evaluate(0, emptyFieldContext())
      const verticesX = Math.max(
        2,
        Math.round(readFloatField(ctx, node, "Vertices X").evaluate(0, emptyFieldContext())),
      )
      const verticesY = Math.max(
        2,
        Math.round(readFloatField(ctx, node, "Vertices Y").evaluate(0, emptyFieldContext())),
      )
      // Blender's grid lies in the XY plane with +Z normal; three's PlaneGeometry
      // already matches that convention, so no rotation is applied.
      return fromThreeGeometry(
        node.name,
        new PlaneGeometry(sizeX, sizeY, verticesX - 1, verticesY - 1),
      )
    }
    case "MESH_PRIMITIVE_UV_SPHERE": {
      const segments = Math.max(
        3,
        Math.round(readFloatField(ctx, node, "Segments").evaluate(0, emptyFieldContext())),
      )
      const rings = Math.max(
        2,
        Math.round(readFloatField(ctx, node, "Rings").evaluate(0, emptyFieldContext())),
      )
      const radius = readFloatField(ctx, node, "Radius").evaluate(0, emptyFieldContext())
      return fromThreeGeometry(node.name, new SphereGeometry(radius, segments, rings))
    }
    case "MESH_PRIMITIVE_CYLINDER": {
      const vertices = Math.max(
        3,
        Math.round(readFloatField(ctx, node, "Vertices").evaluate(0, emptyFieldContext())),
      )
      const sideSegments = Math.max(
        1,
        Math.round(readFloatField(ctx, node, "Side Segments").evaluate(0, emptyFieldContext())),
      )
      const fillSegments = Math.max(
        1,
        Math.round(readFloatField(ctx, node, "Fill Segments").evaluate(0, emptyFieldContext())),
      )
      const radius = readFloatField(ctx, node, "Radius").evaluate(0, emptyFieldContext())
      const depth = readFloatField(ctx, node, "Depth").evaluate(0, emptyFieldContext())
      return fromThreeGeometry(
        node.name,
        new CylinderGeometry(radius, radius, depth, vertices, sideSegments + fillSegments - 1),
      )
    }
    case "MESH_PRIMITIVE_CONE": {
      const vertices = Math.max(
        3,
        Math.round(readFloatField(ctx, node, "Vertices").evaluate(0, emptyFieldContext())),
      )
      const sideSegments = Math.max(
        1,
        Math.round(readFloatField(ctx, node, "Side Segments").evaluate(0, emptyFieldContext())),
      )
      const fillSegments = Math.max(
        1,
        Math.round(readFloatField(ctx, node, "Fill Segments").evaluate(0, emptyFieldContext())),
      )
      const radiusTop = readInput(node, "Top Radius")
        ? readFloatField(ctx, node, "Top Radius").evaluate(0, emptyFieldContext())
        : 0
      const radiusBottom = readFloatField(ctx, node, "Bottom Radius").evaluate(
        0,
        emptyFieldContext(),
      )
      const depth = readFloatField(ctx, node, "Depth").evaluate(0, emptyFieldContext())
      return fromThreeGeometry(
        node.name,
        radiusTop <= 1e-6
          ? new ConeGeometry(radiusBottom, depth, vertices, sideSegments + fillSegments - 1)
          : new CylinderGeometry(
              radiusTop,
              radiusBottom,
              depth,
              vertices,
              sideSegments + fillSegments - 1,
            ),
      )
    }
    case "MESH_PRIMITIVE_ICO_SPHERE": {
      const radius = readFloatField(ctx, node, "Radius").evaluate(0, emptyFieldContext())
      const subdivisions = Math.max(
        0,
        Math.round(readFloatField(ctx, node, "Subdivisions").evaluate(0, emptyFieldContext())),
      )
      return fromThreeGeometry(node.name, new IcosahedronGeometry(radius, subdivisions))
    }
    case "MESH_PRIMITIVE_LINE": {
      const mode = node.mode ?? "OFFSET"
      const countMode = node.count_mode ?? "TOTAL"
      const start = readVec3Field(ctx, node, "Start Location").evaluate(0, emptyFieldContext())
      const offsetOrEnd = readVec3Field(ctx, node, "Offset").evaluate(0, emptyFieldContext())

      if (mode === "END_POINTS") {
        const deltaToEnd = [
          offsetOrEnd[0] - start[0],
          offsetOrEnd[1] - start[1],
          offsetOrEnd[2] - start[2],
        ] as Vec3

        if (countMode === "RESOLUTION") {
          const resolution = Math.max(
            0.0001,
            readFloatField(ctx, node, "Resolution").evaluate(0, emptyFieldContext()),
          )
          const distance = Math.hypot(deltaToEnd[0], deltaToEnd[1], deltaToEnd[2])
          const count = Math.max(1, Math.floor(distance / resolution) + 1)
          const direction =
            distance > 1e-8
              ? ([
                  (deltaToEnd[0] / distance) * resolution,
                  (deltaToEnd[1] / distance) * resolution,
                  (deltaToEnd[2] / distance) * resolution,
                ] as Vec3)
              : ([0, 0, 0] as Vec3)
          return createLinePrimitiveGeometry(node, count, start, direction)
        }

        const count = Math.max(
          1,
          Math.round(readFloatField(ctx, node, "Count").evaluate(0, emptyFieldContext())),
        )
        const delta =
          count <= 1
            ? ([0, 0, 0] as Vec3)
            : ([
                deltaToEnd[0] / (count - 1),
                deltaToEnd[1] / (count - 1),
                deltaToEnd[2] / (count - 1),
              ] as Vec3)
        return createLinePrimitiveGeometry(node, count, start, delta)
      }

      const count = Math.max(
        1,
        Math.round(readFloatField(ctx, node, "Count").evaluate(0, emptyFieldContext())),
      )
      return createLinePrimitiveGeometry(node, count, start, offsetOrEnd)
    }
    default:
      return createEmptyGeoState(node.name)
  }
}

function executeSetMaterialNode(ctx: RuntimeContext, node: BlenderNode) {
  const geometry = readGeometry(ctx, node, "Geometry")
  const materialName = readStringValue(
    ctx,
    node,
    "Material",
    node.label || node.default_label || "Material",
  )
  return setMaterialName(geometry, materialName)
}

function executeStoreNamedAttribute(ctx: RuntimeContext, node: BlenderNode) {
  const geometry = readGeometry(ctx, node, "Geometry")
  const domain = resolveDomain(geometry, node)
  const count = geometry.domains[domain].count
  const selectionField = readBoolField(ctx, node, "Selection")
  const valueSocket = readInput(node, "Value") ?? node.inputs.at(-1)
  const valueField = valueSocket ? readValueField(ctx, node, valueSocket.identifier) : floatField(0)
  const selection = evaluateFieldArray(selectionField, count, geometry, domain)
  pushSelectionDebug(ctx, node, domain, selection)
  const values = evaluateFieldArray(
    valueField as Field<boolean | number | Vec3>,
    count,
    geometry,
    domain,
  )
  const attributeName = readStringValue(
    ctx,
    node,
    "Name",
    node.label || node.default_label || "attribute",
  )
  if (!attributeName) {
    return geometry
  }
  return storeNamedAttribute(
    geometry,
    domain,
    attributeName,
    fieldAttributeKind(valueField as Field<boolean | number | Vec3>, node),
    values,
    selection,
  )
}

function executeSeparateNode(ctx: RuntimeContext, node: BlenderNode, socketId: string) {
  const geometry = readGeometry(ctx, node, "Geometry")
  const domain = resolveDomain(geometry, node)
  const selectionField = readBoolField(ctx, node, "Selection")
  const selection = evaluateFieldArray(
    selectionField,
    geometry.domains[domain].count,
    geometry,
    domain,
  )
  pushSelectionDebug(ctx, node, domain, selection)
  const result = separateGeometry(geometry, domain, selection)
  return socketId === "Inverted" ? result.inverted : result.selection
}

function executeDeleteNode(ctx: RuntimeContext, node: BlenderNode) {
  const geometry = readGeometry(ctx, node, "Geometry")
  const domain = resolveDomain(geometry, node)
  const selectionField = readBoolField(ctx, node, "Selection")
  const selection = evaluateFieldArray(
    selectionField,
    geometry.domains[domain].count,
    geometry,
    domain,
  )
  pushSelectionDebug(ctx, node, domain, selection)
  return deleteGeometry(geometry, domain, selection)
}

function executeDistributePoints(ctx: RuntimeContext, node: BlenderNode, socketId: string) {
  if (socketId === "Normal") {
    return namedAttributeField("normal", normalField)
  }
  if (socketId === "Rotation") {
    return namedAttributeField("rotation", vec3Field([0, 0, 0]))
  }

  const mesh = readGeometry(ctx, node, "Mesh")
  const faceCount = mesh.domains.face.count
  const selectionField = readBoolField(ctx, node, "Selection")
  const densityField =
    node.mode === "POISSON"
      ? scalarMathField("MULTIPLY", [
          readFloatField(ctx, node, "Density Max"),
          readFloatField(ctx, node, "Density Factor"),
          floatField(0),
        ])
      : readFloatField(ctx, node, "Density")
  const selection = evaluateFieldArray(selectionField, faceCount, mesh, "face")
  const densities = evaluateFieldArray(densityField, faceCount, mesh, "face")
  const seed = Math.round(readFloatField(ctx, node, "Seed").evaluate(0, emptyFieldContext()))
  pushSelectionDebug(ctx, node, "face", selection)
  return distributePointsOnFaces(mesh, densities, selection, seed)
}

function executeExtrudeNode(ctx: RuntimeContext, node: BlenderNode, socketId: string) {
  if (socketId === "Top") {
    return namedAttributeField("__extrude_top", boolField(false))
  }
  if (socketId === "Side") {
    return namedAttributeField("__extrude_side", boolField(false))
  }

  const mesh = readGeometry(ctx, node, "Mesh")
  const selectionField = readBoolField(ctx, node, "Selection")
  const offsetField = readVec3Field(ctx, node, "Offset")
  const scaleField = readFloatField(ctx, node, "Offset Scale")
  const faceCount = mesh.domains.face.count
  const selection = evaluateFieldArray(selectionField, faceCount, mesh, "face")
  const offsets = evaluateFieldArray(offsetField, faceCount, mesh, "face")
  const scales = evaluateFieldArray(scaleField, faceCount, mesh, "face")
  pushSelectionDebug(ctx, node, "face", selection)
  return extrudeMesh(mesh, selection, offsets, scales)
}

function executeCurvePrimitive(ctx: RuntimeContext, node: BlenderNode, socketId: string) {
  if (node.type === "CURVE_PRIMITIVE_LINE") {
    const start = readVec3Field(ctx, node, "Start").evaluate(0, emptyFieldContext())
    if (socketId !== "Curve") {
      return vec3Field(start)
    }
    if ((node.mode ?? "POINTS") === "DIRECTION") {
      const direction = readVec3Field(ctx, node, "Direction").evaluate(0, emptyFieldContext())
      const length = readFloatField(ctx, node, "Length").evaluate(0, emptyFieldContext())
      return createLineCurveGeometry(node.name, start, [
        start[0] + direction[0] * length,
        start[1] + direction[1] * length,
        start[2] + direction[2] * length,
      ])
    }
    const end = readVec3Field(ctx, node, "End").evaluate(0, emptyFieldContext())
    return createLineCurveGeometry(node.name, start, end)
  }

  if (node.type === "CURVE_PRIMITIVE_QUADRILATERAL") {
    const width = readFloatField(ctx, node, "Width").evaluate(0, emptyFieldContext())
    const height = readFloatField(ctx, node, "Height").evaluate(0, emptyFieldContext())
    const points: Vec3[] = [
      [-width / 2, -height / 2, 0],
      [width / 2, -height / 2, 0],
      [width / 2, height / 2, 0],
      [-width / 2, height / 2, 0],
    ]
    if (socketId === "Center") {
      return vec3Field([0, 0, 0])
    }
    return createCurveGeometry(node.name, [{ points, cyclic: true }])
  }

  const resolution = Math.max(
    3,
    Math.round(readFloatField(ctx, node, "Resolution").evaluate(0, emptyFieldContext())),
  )
  const radius = readFloatField(ctx, node, "Radius").evaluate(0, emptyFieldContext())
  const pointMode =
    (node.mode ?? "RADIUS") === "POINTS"
      ? {
          point1: readVec3Field(ctx, node, "Point 1").evaluate(0, emptyFieldContext()),
          point2: readVec3Field(ctx, node, "Point 2").evaluate(0, emptyFieldContext()),
          point3: readVec3Field(ctx, node, "Point 3").evaluate(0, emptyFieldContext()),
        }
      : null
  if (socketId === "Center" && pointMode) {
    const center: Vec3 = [
      (pointMode.point1[0] + pointMode.point2[0] + pointMode.point3[0]) / 3,
      (pointMode.point1[1] + pointMode.point2[1] + pointMode.point3[1]) / 3,
      (pointMode.point1[2] + pointMode.point2[2] + pointMode.point3[2]) / 3,
    ]
    return vec3Field(center)
  }
  return createCircleCurveGeometry(node.name, resolution, radius, pointMode)
}

function executeCurveToMeshNode(ctx: RuntimeContext, node: BlenderNode) {
  const curve = readGeometry(ctx, node, "Curve")
  const profile = readLinkedValue(ctx, readInput(node, "Profile Curve"))
  const scaleField = readFloatField(ctx, node, "Scale")
  const scaleCount = Math.max(1, curve.domains.point.count)
  const scaleValues = evaluateFieldArray(scaleField, scaleCount, curve, "point")
  return curveToMesh(
    curve,
    profile && isGeometryValue(profile) ? profile : null,
    scaleValues,
    Boolean(readInput(node, "Fill Caps")?.value ?? node.fill_caps),
  )
}

function executeMeshToCurveNode(ctx: RuntimeContext, node: BlenderNode) {
  const mesh = readGeometry(ctx, node, "Mesh")
  const domain: DomainName = (node.mode ?? "EDGES") === "FACES" ? "face" : "edge"
  const selectionField = readBoolField(ctx, node, "Selection")
  const selection = evaluateFieldArray(selectionField, mesh.domains[domain].count, mesh, domain)
  pushSelectionDebug(ctx, node, domain, selection)
  return meshToCurve(mesh, node.mode ?? "EDGES", selection)
}

function executeResampleCurveNode(ctx: RuntimeContext, node: BlenderNode) {
  const curve = readGeometry(ctx, node, "Curve")
  const mode = node.mode ?? "COUNT"
  const count = Math.max(
    2,
    Math.round(readFloatField(ctx, node, "Count").evaluate(0, emptyFieldContext())),
  )
  const length = readFloatField(ctx, node, "Length").evaluate(0, emptyFieldContext())
  return resampleCurve(curve, mode, count, length, node.keep_last_segment ?? true)
}

function executeTrimCurveNode(ctx: RuntimeContext, node: BlenderNode) {
  const curve = readGeometry(ctx, node, "Curve")
  const mode = node.mode ?? "FACTOR"
  const startSocket = mode === "LENGTH" ? "Start_001" : "Start"
  const endSocket = mode === "LENGTH" ? "End_001" : "End"
  const start = readFloatField(ctx, node, startSocket).evaluate(0, emptyFieldContext())
  const end = readFloatField(ctx, node, endSocket).evaluate(0, emptyFieldContext())
  return trimCurve(curve, start, end, mode)
}

function executeSetCurveRadiusNode(ctx: RuntimeContext, node: BlenderNode) {
  const curve = readGeometry(ctx, node, "Curve")
  const selectionField = readBoolField(ctx, node, "Selection")
  const radiusField = readFloatField(ctx, node, "Radius")
  const count = curve.domains.point.count
  const selection = evaluateFieldArray(selectionField, count, curve, "point")
  const radii = evaluateFieldArray(radiusField, count, curve, "point")
  pushSelectionDebug(ctx, node, "point", selection)
  return setCurveRadius(curve, radii, selection)
}

function executeSetCurveTiltNode(ctx: RuntimeContext, node: BlenderNode) {
  const curve = readGeometry(ctx, node, "Curve")
  const selectionField = readBoolField(ctx, node, "Selection")
  const tiltField = readFloatField(ctx, node, "Tilt")
  const count = curve.domains.point.count
  const selection = evaluateFieldArray(selectionField, count, curve, "point")
  const values = evaluateFieldArray(tiltField, count, curve, "point")
  pushSelectionDebug(ctx, node, "point", selection)
  return setCurveTilt(curve, values, selection)
}

function executeSetSplineResolutionNode(ctx: RuntimeContext, node: BlenderNode) {
  const curve = readInput(node, "Geometry")
    ? readGeometry(ctx, node, "Geometry")
    : readGeometry(ctx, node, "Curve")
  const selectionField = readBoolField(ctx, node, "Selection")
  const resolutionField = readFloatField(ctx, node, "Resolution")
  const selection = evaluateSplineFieldArray(selectionField, curve).map(Boolean)
  const values = evaluateSplineFieldArray(resolutionField, curve).map((value) => Number(value))
  pushSelectionDebug(
    ctx,
    node,
    "point",
    selection.flatMap((selected, splineIndex) => {
      const spline = curve.curves?.[splineIndex]
      return new Array(spline?.count ?? 0).fill(selected)
    }),
  )
  return setSplineResolution(curve, values, selection)
}

function executeReverseCurveNode(ctx: RuntimeContext, node: BlenderNode) {
  const curve = readGeometry(ctx, node, "Curve")
  const selectionField = readBoolField(ctx, node, "Selection")
  const selection = evaluateSplineFieldArray(selectionField, curve).map(Boolean)
  pushSelectionDebug(
    ctx,
    node,
    "point",
    selection.flatMap((selected, splineIndex) => {
      const spline = curve.curves?.[splineIndex]
      return new Array(spline?.count ?? 0).fill(selected)
    }),
  )
  return reverseCurve(curve, selection)
}

function executeSubdivisionNode(ctx: RuntimeContext, node: BlenderNode) {
  const mesh = readGeometry(ctx, node, "Mesh")
  const level = readFloatField(ctx, node, "Level").evaluate(0, emptyFieldContext())
  return subdivideMesh(mesh, level)
}

function executeBooleanNode(ctx: RuntimeContext, node: BlenderNode) {
  const inputs = node.inputs.filter((input) => input.type === "GEOMETRY")
  const geometries = inputs.flatMap((input) => readLinkedGeometries(ctx, node, input.identifier))
  return meshBoolean(node.name, geometries, node.operation ?? node.mode ?? "UNION")
}

function executeTransferAttributeNode(ctx: RuntimeContext, node: BlenderNode) {
  const source =
    readLinkedValue(ctx, readInput(node, "Source")) ??
    readLinkedValue(ctx, readInput(node, "Source Geometry"))
  const geometry =
    readLinkedValue(ctx, readInput(node, "Geometry")) ??
    readLinkedValue(ctx, readInput(node, "Target"))
  if (!source || !geometry || !isGeometryValue(source) || !isGeometryValue(geometry)) {
    return createEmptyGeoState(`${node.name} Empty`)
  }
  const name = readStringValue(ctx, node, "Name", "attribute")
  return transferNamedAttribute(source, geometry, name, attributeKindFromDataType(node.data_type))
}

function executePointsToCurvesNode(ctx: RuntimeContext, node: BlenderNode) {
  const points = readGeometry(ctx, node, "Points")
  if (points.kind !== "points") {
    return createEmptyGeoState(node.name)
  }

  const count = points.domains.point.count
  const groupIds = evaluateFieldArray(
    readFloatField(ctx, node, "Curve Group ID"),
    count,
    points,
    "point",
  ).map((value) => Math.round(value))
  const weights = evaluateFieldArray(
    readFloatField(ctx, node, "Weight"),
    count,
    points,
    "point",
  ).map(Number)
  return pointsToCurves(points, groupIds, weights)
}

function executePointsToVerticesNode(ctx: RuntimeContext, node: BlenderNode) {
  const points = readGeometry(ctx, node, "Points")
  if (points.kind !== "points") {
    return createEmptyGeoState(node.name)
  }

  const selection = evaluateFieldArray(
    readBoolField(ctx, node, "Selection"),
    points.domains.point.count,
    points,
    "point",
  )
  pushSelectionDebug(ctx, node, "point", selection)
  return pointsToVertices(points, selection)
}

function executeRemoveAttributeNode(ctx: RuntimeContext, node: BlenderNode) {
  const geometry = readGeometry(ctx, node, "Geometry")
  const patternMode = String(readInput(node, "Pattern Mode")?.value ?? "EXACT")
  const name = readStringValue(ctx, node, "Name")
  return removeNamedAttribute(geometry, patternMode, name)
}

function executeRenameAttributeNode(ctx: RuntimeContext, node: BlenderNode) {
  const geometry = readGeometry(ctx, node, "Geometry")
  const mode = String(readInput(node, "Mode")?.value ?? "SINGLE")
  const oldName = readStringValue(ctx, node, "Old")
  const newName = readStringValue(ctx, node, "New")
  const overwrite = readBoolField(ctx, node, "Overwrite").evaluate(0, emptyFieldContext())
  return renameNamedAttribute(geometry, mode, oldName, newName, overwrite)
}

function executeSetShadeSmoothNode(ctx: RuntimeContext, node: BlenderNode) {
  const geometry = readInput(node, "Geometry")
    ? readGeometry(ctx, node, "Geometry")
    : readGeometry(ctx, node, "Mesh")
  const domain = normalizeDomainName(node.domain, "face")
  const selection = evaluateFieldArray(
    readBoolField(ctx, node, "Selection"),
    geometry.domains[domain].count,
    geometry,
    domain,
  )
  const shadeSmooth = evaluateFieldArray(
    readBoolField(ctx, node, "Shade Smooth"),
    geometry.domains[domain].count,
    geometry,
    domain,
  )
  pushSelectionDebug(ctx, node, domain, selection)
  return setShadeSmooth(geometry, domain, selection, shadeSmooth)
}

function executeSetSplineCyclicNode(ctx: RuntimeContext, node: BlenderNode) {
  const geometry = readInput(node, "Geometry")
    ? readGeometry(ctx, node, "Geometry")
    : readGeometry(ctx, node, "Curve")
  const selection = evaluateSplineFieldArray(readBoolField(ctx, node, "Selection"), geometry).map(
    Boolean,
  )
  const cyclicValues = evaluateSplineFieldArray(readBoolField(ctx, node, "Cyclic"), geometry).map(
    Boolean,
  )
  return setSplineCyclic(geometry, selection, cyclicValues)
}

function executeSampleIndexNode(ctx: RuntimeContext, node: BlenderNode, socketId: string) {
  const geometry = readGeometry(ctx, node, "Geometry")
  const domain = resolveDomain(geometry, node)
  const count = geometry.domains[domain].count
  const indexField = readFloatField(ctx, node, "Index")
  const valueField = readInput(node, "Value")
    ? readValueField(ctx, node, "Value")
    : (fallbackFieldForSocket(readOutput(node, socketId)) as Field<boolean | number | Vec3>)
  const useClamp = Boolean(node.clamp)
  const defaultValue = fallbackFieldForSocket(readOutput(node, socketId)) as Field<
    boolean | number | Vec3
  >

  return createField(`Sample Index ${socketId}`, valueField.valueKind, (index, context) => {
    if (count === 0) {
      return defaultValue.evaluate(index, context)
    }
    let targetIndex = Math.round(indexField.evaluate(index, context))
    if (useClamp) {
      targetIndex = clamp(targetIndex, 0, count - 1)
    }
    if (targetIndex < 0 || targetIndex >= count) {
      return defaultValue.evaluate(index, context)
    }
    return valueField.evaluate(targetIndex, { state: geometry, domain })
  }) as RuntimeValue
}

function executeBoundingBoxNode(ctx: RuntimeContext, node: BlenderNode, socketId: string) {
  const geometry = readGeometry(ctx, node, "Geometry")
  const bounds = computeBounds(geometry)
  if (socketId === "Min") {
    return vec3Field(bounds.min)
  }
  if (socketId === "Max") {
    return vec3Field(bounds.max)
  }
  return boundingBoxGeometry(node.name, geometry).geometry
}

function executeGeometryProximityNode(ctx: RuntimeContext, node: BlenderNode, socketId: string) {
  const target = readInput(node, "Target")
    ? readGeometry(ctx, node, "Target")
    : readGeometry(ctx, node, "Geometry")
  const samplePosition = readInput(node, "Sample Position")
    ? readVec3Field(ctx, node, "Sample Position")
    : readVec3Field(ctx, node, "Source Position")
  const targetGeometry = toThreeGeometry(realizeInstances(target))
  const targetPositions = targetGeometry.getAttribute("position")
  const targetElement = node.target_element ?? "FACES"
  const targetBvh =
    targetElement !== "POINTS" && targetGeometry.index ? new MeshBVH(targetGeometry) : null

  const query = (position: Vec3) => {
    if (!targetPositions) {
      return { position: [0, 0, 0] as Vec3, distance: 0, valid: false }
    }

    if (targetElement === "POINTS" || !targetGeometry.index) {
      let bestDistance = Infinity
      let bestPoint: Vec3 = [0, 0, 0]
      for (let targetIndex = 0; targetIndex < targetPositions.count; targetIndex += 1) {
        const point = [
          targetPositions.getX(targetIndex),
          targetPositions.getY(targetIndex),
          targetPositions.getZ(targetIndex),
        ] as Vec3
        const distance = Math.hypot(
          position[0] - point[0],
          position[1] - point[1],
          position[2] - point[2],
        )
        if (distance < bestDistance) {
          bestDistance = distance
          bestPoint = point
        }
      }
      return {
        position: bestPoint,
        distance: bestDistance === Infinity ? 0 : bestDistance,
        valid: bestDistance !== Infinity,
      }
    }

    if (!targetBvh) {
      return { position: [0, 0, 0] as Vec3, distance: 0, valid: false }
    }

    const nearest = targetBvh.closestPointToPoint(
      new Vector3(position[0], position[1], position[2]),
    )
    if (!nearest) {
      return { position: [0, 0, 0] as Vec3, distance: 0, valid: false }
    }
    return {
      position: [nearest.point.x, nearest.point.y, nearest.point.z] as Vec3,
      distance: nearest.distance,
      valid: true,
    }
  }

  if (socketId === "Position") {
    return createField("Geometry Proximity Position", "vec3", (index, context) => {
      const position = samplePosition.evaluate(index, context)
      return query(position).position
    })
  }
  if (socketId === "Distance") {
    return createField("Geometry Proximity Distance", "float", (index, context) => {
      const position = samplePosition.evaluate(index, context)
      return query(position).distance
    })
  }
  return createField("Geometry Proximity Valid", "bool", (index, context) => {
    const position = samplePosition.evaluate(index, context)
    return query(position).valid
  })
}

function executeRaycastNode(ctx: RuntimeContext, node: BlenderNode, socketId: string) {
  const target = readInput(node, "Target Geometry")
    ? readGeometry(ctx, node, "Target Geometry")
    : readGeometry(ctx, node, "Geometry")
  const originField = readInput(node, "Source Position")
    ? readVec3Field(ctx, node, "Source Position")
    : readVec3Field(ctx, node, "Ray Origin")
  const directionField = readInput(node, "Ray Direction")
    ? readVec3Field(ctx, node, "Ray Direction")
    : readVec3Field(ctx, node, "Direction")
  const geometry = toThreeGeometry(realizeInstances(target))
  const bvh = geometry.getAttribute("position") ? new MeshBVH(geometry) : null

  const query = (origin: Vec3, direction: Vec3) => {
    if (!bvh) {
      return { position: [0, 0, 0] as Vec3, distance: 0, valid: false }
    }
    const hit = bvh.raycastFirst(
      new Ray(
        new Vector3(origin[0], origin[1], origin[2]),
        new Vector3(direction[0], direction[1], direction[2]).normalize(),
      ),
    )
    if (!hit) {
      return { position: [0, 0, 0] as Vec3, distance: 0, valid: false }
    }
    return {
      position: [hit.point.x, hit.point.y, hit.point.z] as Vec3,
      distance: hit.distance,
      valid: true,
    }
  }

  if (socketId === "Position" || socketId === "Hit Position") {
    return createField("Raycast Position", "vec3", (index, context) => {
      return query(originField.evaluate(index, context), directionField.evaluate(index, context))
        .position
    })
  }
  if (socketId === "Distance") {
    return createField("Raycast Distance", "float", (index, context) => {
      return query(originField.evaluate(index, context), directionField.evaluate(index, context))
        .distance
    })
  }
  return createField("Raycast Valid", "bool", (index, context) => {
    return query(originField.evaluate(index, context), directionField.evaluate(index, context))
      .valid
  })
}

function executeObjectInfoNode(ctx: RuntimeContext, node: BlenderNode, socketId: string) {
  const object = readSceneObject(ctx, node, "Object", ctx.globals.selfObject)
  if (socketId === "Geometry") {
    const asInstance = Boolean(readInput(node, "As Instance")?.value)
    if (!asInstance) {
      return object.geometry
    }
    return createInstanceGeometry(
      `${node.name} Instance`,
      new Float32Array(object.matrix),
      new Uint32Array([0]),
      [{ key: `${node.name}:reference:0`, geometry: object.geometry }],
    )
  }
  if (socketId === "Location") {
    return vec3Field(object.location)
  }
  if (socketId === "Rotation") {
    return vec3Field(object.rotation)
  }
  if (socketId === "Scale") {
    return vec3Field(object.scale)
  }
  return createMatrixValue(`${object.label} Transform`, object.matrix)
}

function executeIndexSwitchNode(
  ctx: RuntimeContext,
  node: BlenderNode,
  socketId: string,
): RuntimeValue {
  const indexValue = Math.max(
    0,
    Math.round(readFloatField(ctx, node, "Index").evaluate(0, emptyFieldContext())),
  )
  const candidateInputs = node.inputs.filter(
    (input) =>
      input.identifier !== "Index" && input.identifier !== "__extend__" && input.type !== "CUSTOM",
  )
  const outputSocket = readOutput(node, socketId) ?? node.outputs[0]
  const inputSocket = candidateInputs[indexValue]
  if (!outputSocket || !inputSocket) {
    return fallbackFieldForSocket(outputSocket)
  }

  if (outputSocket.type === "GEOMETRY") {
    const linked = readLinkedValue(ctx, inputSocket)
    return linked && isGeometryValue(linked) ? linked : createEmptyGeoState(`${node.name} Empty`)
  }
  if (outputSocket.type === "OBJECT") {
    const linked = readLinkedValue(ctx, inputSocket)
    return linked && isSceneObjectValue(linked)
      ? linked
      : createSceneObjectValue(`${node.name} Object`)
  }
  if (socketValueKind(outputSocket) === "vec3") {
    const inputs = candidateInputs.map((socket) => readVec3Field(ctx, node, socket.identifier))
    return createField("Index Switch Vector", "vec3", (fieldIndex, context) => {
      const selectedIndex = Math.max(
        0,
        Math.min(
          inputs.length - 1,
          Math.round(readFloatField(ctx, node, "Index").evaluate(fieldIndex, context)),
        ),
      )
      return inputs[selectedIndex]?.evaluate(fieldIndex, context) ?? [0, 0, 0]
    })
  }
  if (outputSocket.type === "BOOLEAN") {
    const inputs = candidateInputs.map((socket) => readBoolField(ctx, node, socket.identifier))
    return createField("Index Switch Boolean", "bool", (fieldIndex, context) => {
      const selectedIndex = Math.max(
        0,
        Math.min(
          inputs.length - 1,
          Math.round(readFloatField(ctx, node, "Index").evaluate(fieldIndex, context)),
        ),
      )
      return inputs[selectedIndex]?.evaluate(fieldIndex, context) ?? false
    })
  }

  const inputs = candidateInputs.map((socket) => readFloatField(ctx, node, socket.identifier))
  return createField("Index Switch Float", "float", (fieldIndex, context) => {
    const selectedIndex = Math.max(
      0,
      Math.min(
        inputs.length - 1,
        Math.round(readFloatField(ctx, node, "Index").evaluate(fieldIndex, context)),
      ),
    )
    return inputs[selectedIndex]?.evaluate(fieldIndex, context) ?? 0
  })
}

function executeMeshToSdfGridNode(ctx: RuntimeContext, node: BlenderNode) {
  const mesh = readGeometry(ctx, node, "Mesh")
  const voxelSize = readFloatField(ctx, node, "Voxel Size").evaluate(0, emptyFieldContext())
  const bandWidth = readFloatField(ctx, node, "Band Width").evaluate(0, emptyFieldContext())
  return (
    meshToSdfGrid(node.name, mesh, voxelSize, bandWidth) ??
    createEmptyGeoState(`${node.name} Empty`)
  )
}

function executeSdfGridBooleanNode(ctx: RuntimeContext, node: BlenderNode) {
  const grids = node.inputs
    .filter((input) => input.identifier !== "__extend__")
    .map((input) => readLinkedValue(ctx, input))
    .filter((value): value is SdfGridValue => value !== null && isSdfGridValue(value))
  return (
    booleanSdfGrid(node.name, grids, node.operation ?? node.mode ?? "UNION") ??
    createEmptyGeoState(`${node.name} Empty`)
  )
}

function executeSdfGridFilletNode(ctx: RuntimeContext, node: BlenderNode) {
  const grid = readSdfGrid(ctx, node, "Grid")
  if (!grid) {
    return createEmptyGeoState(`${node.name} Empty`)
  }
  const iterations = readFloatField(ctx, node, "Iterations").evaluate(0, emptyFieldContext())
  return filletSdfGrid(node.name, grid, iterations)
}

function executeGridToMeshNode(ctx: RuntimeContext, node: BlenderNode) {
  const grid = readSdfGrid(ctx, node, "Grid") ?? readSdfGrid(ctx, node, "SDF Grid")
  if (!grid) {
    return createEmptyGeoState(`${node.name} Empty`)
  }
  const threshold = readFloatField(ctx, node, "Threshold").evaluate(0, emptyFieldContext())
  const adaptivity = readFloatField(ctx, node, "Adaptivity").evaluate(0, emptyFieldContext())
  return gridToMesh(node.name, grid, threshold, adaptivity)
}

function executeGroupNode(ctx: RuntimeContext, node: BlenderNode, socketId: string): RuntimeValue {
  const candidateTreeNames = [
    node.node_tree,
    ctx.treeRegistry.has(node.name) ? node.name : null,
    ctx.treeRegistry.has(node.label) ? node.label : null,
  ].filter((value): value is string => Boolean(value))

  const groupTree = candidateTreeNames
    .map((name) => ctx.treeRegistry.get(name))
    .find((value): value is BlenderNodeTree => Boolean(value))

  const outputSocket = readOutput(node, socketId) ?? node.outputs[0]
  if (!groupTree || ctx.treeStack.includes(groupTree.name)) {
    return fallbackRuntimeValueForSocket(outputSocket, node.name)
  }

  const groupOutputNode =
    groupTree.nodes.find((candidate) => candidate.type === "GROUP_OUTPUT") ?? groupTree.nodes.at(-1)
  if (!groupOutputNode || !outputSocket) {
    return fallbackRuntimeValueForSocket(outputSocket, node.name)
  }

  const groupInputValues = new Map<string, RuntimeValue>()
  const groupInputNode = groupTree.nodes.find((candidate) => candidate.type === "GROUP_INPUT")
  if (groupInputNode) {
    interfaceSockets(groupInputNode.outputs).forEach((nestedSocket, index) => {
      const parentSocket = matchInterfaceSocket(node.inputs, nestedSocket, index)
      setGroupInputValue(
        groupInputValues,
        nestedSocket,
        index,
        readRuntimeSocketValue(ctx, node, parentSocket),
      )
    })
  }

  const childCtx = createChildContext(ctx, groupTree, groupInputValues)
  const nestedOutputSocket = matchInterfaceSocket(
    groupOutputNode.inputs,
    outputSocket,
    socketIndexInInterface(node.outputs, outputSocket),
  )
  const linked = readLinkedValue(childCtx, nestedOutputSocket)
  if (linked) {
    return linked
  }

  return fallbackRuntimeValueForSocket(nestedOutputSocket ?? outputSocket, node.name)
}

function evaluateNode(ctx: RuntimeContext, node: BlenderNode, socketId: string): RuntimeValue {
  const executor = getNodeExecutor(node.type)
  if (executor) {
    return executor(ctx, node, socketId)
  }

  switch (node.type) {
    case "GROUP":
      return executeGroupNode(ctx, node, socketId)
    case "REROUTE": {
      const inputSocket = node.inputs[0]
      const outputSocket = node.outputs[0]
      const linked = readLinkedValue(ctx, inputSocket)
      if (linked) {
        return linked
      }
      if (outputSocket?.type === "GEOMETRY") {
        return createEmptyGeoState(`${node.name} Empty`)
      }
      if (outputSocket?.type === "OBJECT") {
        return createSceneObjectValue(`${node.name} Object`)
      }
      return fallbackFieldForSocket(outputSocket)
    }
    case "GROUP_OUTPUT":
    case "VIEWER": {
      const inputSocket = readInput(node, socketId) ?? readInput(node, "Geometry") ?? node.inputs[0]
      const linked = readLinkedValue(ctx, inputSocket)
      if (linked) {
        return linked
      }
      return fallbackRuntimeValueForSocket(inputSocket, node.name)
    }
    case "SET_MATERIAL":
      return executeSetMaterialNode(ctx, node)
    case "GROUP_INPUT": {
      const override = readGroupInputValue(ctx, node, socketId)
      if (override) {
        return override
      }
      const outputSocket = readOutput(node, socketId) ?? node.outputs[0]
      if (outputSocket?.type === "GEOMETRY") {
        return ctx.globals.geometryInput
      }
      if (outputSocket?.type === "OBJECT") {
        return ctx.globals.selfObject
      }
      return fallbackRuntimeValueForSocket(outputSocket, node.name)
    }
    case "VALUE":
      return floatField(Number(node.outputs[0]?.value ?? 0), node.label || node.name)
    case "BOOLEAN":
      return boolField(Boolean(node.outputs[0]?.value), node.label || node.name)
    case "INPUT_VECTOR":
      return vec3Field(coerceVector(node.outputs[0]?.value), node.label || node.name)
    case "INDEX":
    case "INPUT_INDEX":
      return indexField
    case "POSITION":
    case "INPUT_POSITION":
      return positionField
    case "NORMAL":
    case "INPUT_NORMAL":
      return normalField
    case "INPUT_RADIUS":
      return namedAttributeField("radius", floatField(0.05))
    case "ID":
    case "INPUT_ID":
      return idField
    case "MESH_FACE_IS_PLANAR":
    case "IS_FACE_PLANAR":
      return facePlanarField(
        readInput(node, "Threshold") ? readFloatField(ctx, node, "Threshold") : floatField(0.01),
      )
    case "INPUT_EDGE_SMOOTH":
    case "IS_EDGE_SMOOTH":
      return edgeSmoothField
    case "INPUT_FACE_SMOOTH":
    case "INPUT_SHADE_SMOOTH":
    case "IS_FACE_SMOOTH":
      return faceSmoothField
    case "IS_EDGE_BOUNDARY":
    case "INPUT_EDGE_BOUNDARY":
      return edgeBoundaryField
    case "MESH_FACE_GROUP_BOUNDARIES":
      return faceGroupBoundariesField(
        readInput(node, "Face Group ID")
          ? readFloatField(ctx, node, "Face Group ID")
          : readFloatField(ctx, node, "Face Set"),
      )
    case "OFFSET_CORNER_IN_FACE":
      return offsetCornerInFaceField(
        readInput(node, "Corner Index") ? readFloatField(ctx, node, "Corner Index") : indexField,
        readFloatField(ctx, node, "Offset"),
      )
    case "CURVE_TANGENT":
      return tangentField
    case "CURVE_TILT":
    case "INPUT_CURVE_TILT":
      return curveTiltField
    case "SPLINE_PARAMETER":
      return splineParameterField
    case "SPLINE_RESOLUTION":
    case "INPUT_SPLINE_RESOLUTION":
      return splineResolutionField
    case "INPUT_SPLINE_CYCLIC":
    case "IS_SPLINE_CYCLIC":
      return splineCyclicField
    case "INPUT_CURVE_HANDLES":
    case "HANDLE_POSITIONS":
      return curveHandleField(
        socketId === "Left" ? "left" : "right",
        readBoolField(ctx, node, "Relative"),
      )
    case "NAMED_ATTRIBUTE":
    case "INPUT_NAMED_ATTRIBUTE": {
      const attributeName = readStringValue(ctx, node, "Name", node.label || "attribute")
      if (socketId === "Exists") {
        return namedAttributeExistsField(attributeName)
      }
      return namedAttributeField(
        attributeName,
        fallbackFieldForSocket(readOutput(node, socketId) ?? readOutput(node, "Attribute")),
      )
    }
    case "MATH": {
      const a = readFloatField(ctx, node, "Value")
      const b = readFloatField(ctx, node, "Value_001")
      const c = readFloatField(ctx, node, "Value_002")
      return scalarMathField(node.operation ?? "ADD", [a, b, c], node.use_clamp ?? false)
    }
    case "VECT_MATH": {
      const a = readVec3Field(ctx, node, "Vector")
      const b = readVec3Field(ctx, node, "Vector_001")
      const scale = readFloatField(ctx, node, "Scale")
      const outputType = socketId === "Value" ? "float" : "vec3"
      return vectorMathField(node.operation ?? "ADD", a, b, scale, outputType)
    }
    case "RANDOM_VALUE": {
      const outputSocket = readOutput(node, socketId) ?? node.outputs[0]
      if (socketValueKind(outputSocket) === "vec3" || node.data_type === "FLOAT_VECTOR") {
        return randomVectorField(
          readVec3Field(ctx, node, "Min"),
          readVec3Field(ctx, node, "Max"),
          readFloatField(ctx, node, "Seed"),
          idField,
        )
      }
      return randomFloatField(
        readFloatField(ctx, node, "Min"),
        readFloatField(ctx, node, "Max"),
        readFloatField(ctx, node, "Seed"),
        idField,
      )
    }
    case "COMPARE":
      return compareField(
        node.operation ?? "EQUAL",
        readInput(node, "A") ? readFloatField(ctx, node, "A") : readFloatField(ctx, node, "Value"),
        readInput(node, "B")
          ? readFloatField(ctx, node, "B")
          : readFloatField(ctx, node, "Value_001"),
        readInput(node, "Epsilon") ? readFloatField(ctx, node, "Epsilon") : floatField(0.001),
      )
    case "BOOLEAN_MATH":
      return booleanMathField(
        node.operation ?? "AND",
        readBoolField(ctx, node, "Boolean"),
        readBoolField(ctx, node, "Boolean_001"),
      )
    case "MIX": {
      const factor = readInput(node, "Factor")
        ? readFloatField(ctx, node, "Factor")
        : readFloatField(ctx, node, "Fac")
      const outputSocket = readOutput(node, socketId) ?? node.outputs[0]
      if (socketValueKind(outputSocket) === "vec3") {
        return mixVec3Field(
          factor,
          readInput(node, "A") ? readVec3Field(ctx, node, "A") : readVec3Field(ctx, node, "Vector"),
          readInput(node, "B")
            ? readVec3Field(ctx, node, "B")
            : readVec3Field(ctx, node, "Vector_001"),
        )
      }
      return mixFloatField(
        factor,
        readInput(node, "A") ? readFloatField(ctx, node, "A") : readFloatField(ctx, node, "Value"),
        readInput(node, "B")
          ? readFloatField(ctx, node, "B")
          : readFloatField(ctx, node, "Value_001"),
      )
    }
    case "FLOAT_CURVE": {
      const value = readInput(node, "Value")
        ? readFloatField(ctx, node, "Value")
        : readFloatField(ctx, node, "Factor")
      return createField("Float Curve", "float", (index, context) => {
        const t = clamp(value.evaluate(index, context), 0, 1)
        return t * t * (3 - 2 * t)
      })
    }
    case "COLOR_RAMP": {
      const factor = readInput(node, "Fac")
        ? readFloatField(ctx, node, "Fac")
        : readFloatField(ctx, node, "Factor")
      return createField("Color Ramp", "vec3", (index, context) => {
        const t = clamp(factor.evaluate(index, context), 0, 1)
        return [0.12 + t * 0.76, 0.28 + t * 0.42, 0.92 - t * 0.55] as Vec3
      })
    }
    case "SWITCH": {
      const condition = readBoolField(ctx, node, "Switch")
      const outputSocket = readOutput(node, socketId) ?? node.outputs[0]
      if (socketValueKind(outputSocket) === "vec3") {
        return switchVec3Field(
          condition,
          readVec3Field(ctx, node, "False"),
          readVec3Field(ctx, node, "True"),
        )
      }
      return switchFloatField(
        condition,
        readFloatField(ctx, node, "False"),
        readFloatField(ctx, node, "True"),
      )
    }
    case "COMBXYZ":
      return combineXYZField(
        readFloatField(ctx, node, "X"),
        readFloatField(ctx, node, "Y"),
        readFloatField(ctx, node, "Z"),
      )
    case "SEPXYZ": {
      const vector = readVec3Field(ctx, node, "Vector")
      if (socketId === "X") {
        return componentField(vector, 0)
      }
      if (socketId === "Y") {
        return componentField(vector, 1)
      }
      return componentField(vector, 2)
    }
    case "MAP_RANGE":
      return mapRangeField(
        readFloatField(ctx, node, "Value"),
        readFloatField(ctx, node, "From Min"),
        readFloatField(ctx, node, "From Max"),
        readFloatField(ctx, node, "To Min"),
        readFloatField(ctx, node, "To Max"),
        Boolean(readInput(node, "Clamp")?.value ?? node.use_clamp),
      )
    case "ROTATE_VECTOR":
      return rotateVectorField(
        readInput(node, "Vector") ? readVec3Field(ctx, node, "Vector") : positionField,
        readVec3Field(ctx, node, "Rotation"),
      )
    case "INVERT_ROTATION":
      return invertRotationField(readVec3Field(ctx, node, "Rotation"))
    case "ROTATE_ROTATION":
      return rotateRotationField(
        readVec3Field(ctx, node, "Rotation"),
        readInput(node, "Rotate By")
          ? readVec3Field(ctx, node, "Rotate By")
          : readVec3Field(ctx, node, "Rotation_001"),
        node.custom1 === 1 ? "LOCAL" : "GLOBAL",
      )
    case "ALIGN_ROTATION_TO_VECTOR":
      return alignRotationToVectorField(
        readVec3Field(ctx, node, "Vector"),
        readInput(node, "Rotation") ? readVec3Field(ctx, node, "Rotation") : vec3Field([0, 0, 0]),
        readInput(node, "Factor") ? readFloatField(ctx, node, "Factor") : floatField(1),
        node.custom1 === 0 ? "X" : node.custom1 === 1 ? "Y" : "Z",
      )
    case "SCENE_TIME":
    case "INPUT_SCENE_TIME":
      return socketId === "Frame"
        ? floatField(ctx.globals.frame, "Frame")
        : floatField(ctx.globals.timeSeconds, "Seconds")
    case "INPUT_ACTIVE_CAMERA":
    case "ACTIVE_CAMERA":
      return ctx.globals.activeCamera
    case "SELF_OBJECT":
    case "INPUT_SELF_OBJECT":
      return ctx.globals.selfObject
    case "IS_VIEWPORT":
    case "INPUT_IS_VIEWPORT":
      return boolField(ctx.globals.isViewport, "Is Viewport")
    case "TOOL_MOUSE_POSITION":
    case "MOUSE_POSITION":
      switch (socketId) {
        case "Mouse X":
          return floatField(ctx.globals.mousePosition.x)
        case "Mouse Y":
          return floatField(ctx.globals.mousePosition.y)
        case "Region Width":
          return floatField(ctx.globals.mousePosition.regionWidth)
        default:
          return floatField(ctx.globals.mousePosition.regionHeight)
      }
    case "MOUSE_RAYCAST":
      if (socketId === "Direction") {
        return vec3Field(ctx.globals.mouseRay.direction)
      }
      return vec3Field(ctx.globals.mouseRay.origin)
    case "VIEWPORT_TRANSFORM":
    case "VIEWPORT_TRANFORM":
      if (socketId === "Projection") {
        return createMatrixValue("Viewport Projection", ctx.globals.viewport.projection)
      }
      if (socketId === "View") {
        return createMatrixValue("Viewport View", ctx.globals.viewport.view)
      }
      return boolField(ctx.globals.viewport.isOrthographic, "Is Orthographic")
    case "INDEX_SWITCH":
      return executeIndexSwitchNode(ctx, node, socketId)
    case "INDEX_OF_NEAREST": {
      const position = readVec3Field(ctx, node, "Position")
      const groupId = readFloatField(ctx, node, "Group ID")
      return socketId === "Has Neighbor"
        ? hasNeighborField(position, groupId)
        : indexOfNearestField(position, groupId)
    }
    case "SAMPLE_INDEX":
      return executeSampleIndexNode(ctx, node, socketId)
    case "OBJECT_INFO":
      return executeObjectInfoNode(ctx, node, socketId)
    case "COLLECTION_INFO":
      if (socketId === "Geometry") {
        return joinGeometries(node.name, ctx.globals.collectionGeometries)
      }
      return floatField(ctx.globals.collectionGeometries.length)
    case "POINTS":
      return executePoints(ctx, node)
    case "POINTS_TO_CURVES":
      return executePointsToCurvesNode(ctx, node)
    case "POINTS_TO_VERTICES":
      return executePointsToVerticesNode(ctx, node)
    case "MESH_TO_POINTS":
      return executeMeshToPointsNode(ctx, node)
    case "GEOMETRY_TO_INSTANCE":
      return executeGeometryToInstanceNode(ctx, node)
    case "INSTANCES_TO_POINTS":
      return executeInstancesToPointsNode(ctx, node)
    case "SET_POSITION":
      return executeSetPosition(ctx, node)
    case "SET_POINT_RADIUS":
      return executeSetPointRadiusNode(ctx, node)
    case "SET_ID":
      return executeSetIdNode(ctx, node)
    case "CAPTURE_ATTRIBUTE":
      return executeCaptureAttribute(ctx, node, socketId)
    case "STORE_NAMED_ATTRIBUTE":
      return executeStoreNamedAttribute(ctx, node)
    case "REMOVE_ATTRIBUTE":
      return executeRemoveAttributeNode(ctx, node)
    case "RENAME_ATTRIBUTE":
      return executeRenameAttributeNode(ctx, node)
    case "MESH_PRIMITIVE_CUBE":
    case "MESH_PRIMITIVE_CIRCLE":
    case "MESH_PRIMITIVE_CYLINDER":
    case "MESH_PRIMITIVE_CONE":
    case "MESH_PRIMITIVE_GRID":
    case "MESH_PRIMITIVE_ICO_SPHERE":
    case "MESH_PRIMITIVE_LINE":
    case "MESH_PRIMITIVE_UV_SPHERE":
      return executePrimitive(ctx, node)
    case "DISTRIBUTE_POINTS_ON_FACES":
      return executeDistributePoints(ctx, node, socketId)
    case "INSTANCE_ON_POINTS":
      return executeInstanceOnPoints(ctx, node)
    case "REALIZE_INSTANCES":
      return realizeInstances(readGeometry(ctx, node, "Geometry"))
    case "TRANSLATE_INSTANCES":
      return executeTranslateInstancesNode(ctx, node)
    case "ROTATE_INSTANCES":
      return executeRotateInstancesNode(ctx, node)
    case "SCALE_INSTANCES":
      return executeScaleInstancesNode(ctx, node)
    case "TRANSFORM":
    case "TRANSFORM_GEOMETRY":
      return executeTransform(ctx, node)
    case "JOIN_GEOMETRY":
      return joinGeometries(node.name, readLinkedGeometries(ctx, node, "Geometry"))
    case "SEPARATE_GEOMETRY":
      return executeSeparateNode(ctx, node, socketId)
    case "DELETE_GEOMETRY":
      return executeDeleteNode(ctx, node)
    case "EXTRUDE_MESH":
      return executeExtrudeNode(ctx, node, socketId)
    case "MESH_BOOLEAN":
      return executeBooleanNode(ctx, node)
    case "SUBDIVISION_SURFACE":
      return executeSubdivisionNode(ctx, node)
    case "SET_SHADE_SMOOTH":
      return executeSetShadeSmoothNode(ctx, node)
    case "SET_SPLINE_CYCLIC":
      return executeSetSplineCyclicNode(ctx, node)
    case "TRIANGULATE":
      return executeTriangulateNode(ctx, node)
    case "BOUNDING_BOX":
      return executeBoundingBoxNode(ctx, node, socketId)
    case "RAYCAST":
      return executeRaycastNode(ctx, node, socketId)
    case "GEOMETRY_PROXIMITY":
      return executeGeometryProximityNode(ctx, node, socketId)
    case "TRANSFER_ATTRIBUTE":
      return executeTransferAttributeNode(ctx, node)
    case "CURVE_PRIMITIVE_LINE":
    case "CURVE_PRIMITIVE_CIRCLE":
    case "CURVE_PRIMITIVE_QUADRILATERAL":
      return executeCurvePrimitive(ctx, node, socketId)
    case "CURVE_TO_MESH":
      return executeCurveToMeshNode(ctx, node)
    case "MESH_TO_CURVE":
      return executeMeshToCurveNode(ctx, node)
    case "RESAMPLE_CURVE":
      return executeResampleCurveNode(ctx, node)
    case "TRIM_CURVE":
      return executeTrimCurveNode(ctx, node)
    case "SET_CURVE_RADIUS":
      return executeSetCurveRadiusNode(ctx, node)
    case "SET_CURVE_TILT":
      return executeSetCurveTiltNode(ctx, node)
    case "SET_SPLINE_RESOLUTION":
      return executeSetSplineResolutionNode(ctx, node)
    case "REVERSE_CURVE":
      return executeReverseCurveNode(ctx, node)
    case "FILL_CURVE":
      return fillCurve(readGeometry(ctx, node, "Curve"))
    case "MESH_TO_SDF_GRID":
      return executeMeshToSdfGridNode(ctx, node)
    case "SDF_GRID_BOOLEAN":
      return executeSdfGridBooleanNode(ctx, node)
    case "SDF_GRID_FILLET":
      return executeSdfGridFilletNode(ctx, node)
    case "GRID_TO_MESH":
      return executeGridToMeshNode(ctx, node)
    default:
      return createEmptyGeoState(`${node.name} Unsupported`)
  }
}

export function evaluateOutput(
  ctx: RuntimeContext,
  nodeName: string,
  socketId: string,
): RuntimeValue {
  const cacheKey = outputKey(nodeName, socketId)
  const cached = ctx.cache.get(cacheKey)
  if (cached) {
    return cached
  }

  const node = ctx.nodesByName.get(nodeName)
  if (!node) {
    return createEmptyGeoState(`${nodeName} Missing`)
  }

  const value = evaluateNode(ctx, node, socketId)
  ctx.cache.set(cacheKey, value)
  return value
}

function walkDependencies(
  ctx: RuntimeContext,
  nodeName: string,
  visited: Set<string>,
  order: BlenderNode[],
) {
  if (visited.has(nodeName)) {
    return
  }
  visited.add(nodeName)

  const node = ctx.nodesByName.get(nodeName)
  if (!node) {
    return
  }

  node.inputs.forEach((input) => {
    input.links.forEach((link) => walkDependencies(ctx, link.node, visited, order))
  })

  order.push(node)
}

/**
 * Convenience wrapper: runs the WebGPU prepare pass and the synchronous evaluation
 * against ONE shared context, so upstream subtrees are never evaluated twice.
 */
export async function executeNodeTreeWithGpu(
  tree: BlenderNodeTree,
  options?: ExecutionOptions,
): Promise<ExecutionResult> {
  const ctx = createContext(tree, options)
  await prepareInContext(ctx)
  return evaluateWithContext(ctx, tree)
}

export function executeNodeTree(
  tree: BlenderNodeTree,
  options?: ExecutionOptions,
): ExecutionResult {
  return evaluateWithContext(createContext(tree, options), tree)
}

function evaluateWithContext(ctx: RuntimeContext, tree: BlenderNodeTree): ExecutionResult {
  const outputNode = tree.nodes.find((node) => node.type === "GROUP_OUTPUT") ?? tree.nodes.at(-1)

  if (!outputNode) {
    return {
      geometry: createEmptyGeoState("Empty Graph"),
      executionOrder: [],
      unsupportedNodes: [],
      selections: [],
    }
  }

  const executionOrder: BlenderNode[] = []
  walkDependencies(ctx, outputNode.name, new Set(), executionOrder)
  const geometry = readGeometry(ctx, outputNode, "Geometry")

  const supported = new Set([
    ...registeredNodeTypes(),
    "ACTIVE_CAMERA",
    "ALIGN_ROTATION_TO_VECTOR",
    "BOOLEAN",
    "BOOLEAN_MATH",
    "BOUNDING_BOX",
    "CAPTURE_ATTRIBUTE",
    "COLLECTION_INFO",
    "COMBXYZ",
    "COMPARE",
    "CURVE_TILT",
    "GRID_TO_MESH",
    "CURVE_PRIMITIVE_CIRCLE",
    "CURVE_PRIMITIVE_LINE",
    "CURVE_PRIMITIVE_QUADRILATERAL",
    "CURVE_TANGENT",
    "CURVE_TO_MESH",
    "DELETE_GEOMETRY",
    "DISTRIBUTE_POINTS_ON_FACES",
    "EXTRUDE_MESH",
    "FILL_CURVE",
    "FLOAT_CURVE",
    "GEOMETRY_PROXIMITY",
    "GEOMETRY_TO_INSTANCE",
    "GROUP",
    "GROUP_INPUT",
    "GROUP_OUTPUT",
    "HANDLE_POSITIONS",
    "ID",
    "INDEX",
    "INDEX_OF_NEAREST",
    "INDEX_SWITCH",
    "INPUT_ACTIVE_CAMERA",
    "INPUT_CURVE_HANDLES",
    "INPUT_CURVE_TILT",
    "INPUT_EDGE_SMOOTH",
    "INPUT_FACE_SMOOTH",
    "INPUT_VECTOR",
    "INPUT_ID",
    "INPUT_INDEX",
    "INPUT_NAMED_ATTRIBUTE",
    "INPUT_NORMAL",
    "INPUT_POSITION",
    "INPUT_RADIUS",
    "INPUT_SCENE_TIME",
    "INPUT_SHADE_SMOOTH",
    "INPUT_SELF_OBJECT",
    "INPUT_SPLINE_CYCLIC",
    "INPUT_SPLINE_RESOLUTION",
    "INVERT_ROTATION",
    "INSTANCES_TO_POINTS",
    "INSTANCE_ON_POINTS",
    "IS_EDGE_BOUNDARY",
    "IS_EDGE_SMOOTH",
    "IS_FACE_PLANAR",
    "IS_FACE_SMOOTH",
    "IS_SPLINE_CYCLIC",
    "INPUT_IS_VIEWPORT",
    "IS_VIEWPORT",
    "JOIN_GEOMETRY",
    "MAP_RANGE",
    "MATH",
    "MESH_BOOLEAN",
    "MESH_FACE_GROUP_BOUNDARIES",
    "MESH_PRIMITIVE_CIRCLE",
    "MESH_PRIMITIVE_CONE",
    "MESH_PRIMITIVE_CUBE",
    "MESH_PRIMITIVE_CYLINDER",
    "MESH_PRIMITIVE_GRID",
    "MESH_PRIMITIVE_ICO_SPHERE",
    "MESH_PRIMITIVE_LINE",
    "MESH_PRIMITIVE_UV_SPHERE",
    "MESH_TO_POINTS",
    "MESH_TO_SDF_GRID",
    "MESH_TO_CURVE",
    "MIX",
    "MOUSE_POSITION",
    "MOUSE_RAYCAST",
    "NAMED_ATTRIBUTE",
    "NORMAL",
    "OBJECT_INFO",
    "OFFSET_CORNER_IN_FACE",
    "POINTS",
    "POINTS_TO_CURVES",
    "POINTS_TO_VERTICES",
    "POSITION",
    "RANDOM_VALUE",
    "RAYCAST",
    "REVERSE_CURVE",
    "REALIZE_INSTANCES",
    "REMOVE_ATTRIBUTE",
    "RENAME_ATTRIBUTE",
    "RESAMPLE_CURVE",
    "REROUTE",
    "ROTATE_ROTATION",
    "ROTATE_INSTANCES",
    "ROTATE_VECTOR",
    "SCALE_INSTANCES",
    "SDF_GRID_BOOLEAN",
    "SDF_GRID_FILLET",
    "SCENE_TIME",
    "SEPARATE_GEOMETRY",
    "SET_CURVE_RADIUS",
    "SET_CURVE_TILT",
    "SET_ID",
    "SET_MATERIAL",
    "SET_POINT_RADIUS",
    "SET_POSITION",
    "SET_SHADE_SMOOTH",
    "SET_SPLINE_RESOLUTION",
    "SET_SPLINE_CYCLIC",
    "SELF_OBJECT",
    "SAMPLE_INDEX",
    "SPLINE_RESOLUTION",
    "SPLINE_PARAMETER",
    "STORE_NAMED_ATTRIBUTE",
    "SUBDIVISION_SURFACE",
    "SWITCH",
    "TOOL_MOUSE_POSITION",
    "TRANSLATE_INSTANCES",
    "TRANSFER_ATTRIBUTE",
    "TRANSFORM",
    "TRANSFORM_GEOMETRY",
    "TRIANGULATE",
    "TRIM_CURVE",
    "VALUE",
    "VECT_MATH",
    "VIEWPORT_TRANSFORM",
    "VIEWPORT_TRANFORM",
    "VIEWER",
  ])

  return {
    geometry,
    executionOrder,
    unsupportedNodes: tree.nodes.filter((node) => !supported.has(node.type)),
    selections: ctx.selections,
  }
}


import { bindLegacyEvaluator } from "./context"
bindLegacyEvaluator((ctx, nodeName, socketId) => {
  const node = ctx.nodesByName.get(nodeName)
  if (!node) {
    return createEmptyGeoState(`${nodeName} Missing`)
  }
  return evaluateNode(ctx as RuntimeContext, node, socketId)
})

/**
 * Async pre-pass executed before synchronous tree evaluation. Heavy WebGPU work
 * (TypeGPU compute kernels) runs here and stashes results for the executors,
 * which fall back to CPU paths whenever no preparation exists.
 *
 * Skipped entirely for small meshes: kernel dispatch + readback overhead exceeds
 * the CPU cost below this size.
 */
const GPU_PREPARE_MIN_POINTS = 100_000

function prepareInContext(ctx: RuntimeContext): Promise<void> {
  const candidates = ctx.tree.nodes.filter(
    (node) => node.type === "TRANSFORM" || node.type === "TRANSFORM_GEOMETRY",
  )
  if (candidates.length === 0) {
    return Promise.resolve()
  }

  return Promise.all(
    candidates.map(async (node) => {
      try {
        await prepareTransformOnGpu(ctx, node)
      } catch {
        // Silent fallback: synchronous evaluation will use the CPU path.
      }
    }),
  ).then(() => undefined)
}

async function prepareTransformOnGpu(
  ctx: RuntimeContext,
  node: BlenderNode,
): Promise<void> {
  const geometry = readGeometry(ctx, node, "Geometry")
  const realized = realizeInstances(geometry)
  const positionAttribute = realized.domains.point.attributes.position
  if (!positionAttribute || realized.domains.point.count < GPU_PREPARE_MIN_POINTS) {
    return
  }

  const translation = readVec3Field(ctx, node, "Translation").evaluate(0, emptyFieldContext())
  const rotation = readVec3Field(ctx, node, "Rotation").evaluate(0, emptyFieldContext())
  const scale = readVec3Field(ctx, node, "Scale").evaluate(0, emptyFieldContext())
  const matrix = composeTransformMatrix(translation, rotation, scale)
  const signature = matrix.elements.map((value) => value.toFixed(6)).join(",")

  const source = new Float32Array(realized.domains.point.count * 3)
  source.set(positionAttribute.data as Float32Array)
  const transformed = await transformPositionsOnGpu(source, matrix.elements)
  if (transformed) {
    storePreparedPositions(node, signature, transformed)
  }
}

