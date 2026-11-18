import type { BlenderNode, BlenderNodeTree, BlenderSocket } from "./types"

/**
 * Real Blender exports use `bpy.types.Node.type` identifiers. Several runtime
 * handlers were registered under different names; this table maps the Blender
 * identifier (left) to the runtime handler (right). Identifiers Blender reports
 * as the bl_idname (nodes without a legacy enum) are mapped too.
 */
export const BLENDER_TYPE_ALIASES: Record<string, string> = {
  // Attribute / field inputs
  INPUT_ATTRIBUTE: "INPUT_NAMED_ATTRIBUTE",
  MESH_EDGE_ANGLE: "INPUT_MESH_EDGE_ANGLE",
  MESH_EDGE_NEIGHBORS: "INPUT_MESH_EDGE_NEIGHBORS",
  MESH_EDGE_VERTICES: "INPUT_MESH_EDGE_VERTICES",
  MESH_FACE_AREA: "INPUT_MESH_FACE_AREA",
  MESH_FACE_NEIGHBORS: "INPUT_MESH_FACE_NEIGHBORS",
  MESH_ISLAND: "INPUT_MESH_ISLAND",
  MESH_VERTEX_NEIGHBORS: "INPUT_MESH_VERTEX_NEIGHBORS",
  SHORTEST_EDGE_PATHS: "INPUT_SHORTEST_EDGE_PATHS",
  SPLINE_LENGTH: "INPUT_SPLINE_LENGTH",
  INPUT_TANGENT: "CURVE_TANGENT",
  MESH_FACE_SET_BOUNDARIES: "MESH_FACE_GROUP_BOUNDARIES",
  GeometryNodeInputInstanceBounds: "INPUT_INSTANCE_BOUNDS",
  GeometryNodeInputVoxelIndex: "INPUT_VOXEL_INDEX",

  // Mesh topology
  CORNERS_OF_EDGE: "MESH_TOPOLOGY_CORNERS_OF_EDGE",
  CORNERS_OF_FACE: "MESH_TOPOLOGY_CORNERS_OF_FACE",
  CORNERS_OF_VERTEX: "MESH_TOPOLOGY_CORNERS_OF_VERTEX",
  EDGES_OF_CORNER: "MESH_TOPOLOGY_EDGES_OF_CORNER",
  EDGES_OF_VERTEX: "MESH_TOPOLOGY_EDGES_OF_VERTEX",
  FACE_OF_CORNER: "MESH_TOPOLOGY_FACE_OF_CORNER",
  VERTEX_OF_CORNER: "MESH_TOPOLOGY_VERTEX_OF_CORNER",

  // Field utilities
  FIELD_AT_INDEX: "EVALUATE_AT_INDEX",
  FIELD_ON_DOMAIN: "EVALUATE_ON_DOMAIN",
  GeometryNodeFieldAverage: "FIELD_AVERAGE",
  GeometryNodeFieldMinAndMax: "FIELD_MIN_AND_MAX",
  GeometryNodeFieldVariance: "FIELD_VARIANCE",
  GeometryNodeFieldToGrid: "FIELD_TO_GRID",
  GeometryNodeFieldToList: "FIELD_TO_LIST",
  GeometryNodeListGetItem: "LIST_GET_ITEM",
  GeometryNodeListLength: "LIST_LENGTH",

  // Curves
  FILLET_CURVE: "CURVE_FILLET",
  SUBDIVIDE_CURVE: "CURVE_SUBDIVIDE",
  SAMPLE_CURVE: "CURVE_SAMPLE",
  CURVE_SET_HANDLES: "CURVE_SET_HANDLE_TYPE",

  // Mesh operations
  SUBDIVIDE_MESH: "MESH_SUBDIVIDE",
  SPLIT_EDGES: "EDGE_SPLIT",
  "Split to Instances": "SPLIT_TO_INSTANCES",
  GeometryNodeSplitToInstances: "SPLIT_TO_INSTANCES",
  PROXIMITY: "GEOMETRY_PROXIMITY",
  REPLACE_MATERIAL: "MATERIAL_REPLACE",
  GeometryNodeSetMeshNormal: "SET_MESH_NORMAL",
  GeometryNodeUVTangent: "UV_TANGENT",
  GeometryNodeCubeGridTopology: "CUBE_GRID_TOPOLOGY",

  // Scene / IO
  GeometryNodeBoneInfo: "BONE_INFO",
  GeometryNodeCameraInfo: "CAMERA_INFO",
  GeometryNodeImportCSV: "IMPORT_CSV",
  GeometryNodeImportText: "IMPORT_TEXT",
  GeometryNodeImportVDB: "IMPORT_VDB",
  TOOL_SELECTION_SET: "TOOL_SET_SELECTION",

  // Grids / volumes
  GeometryNodeGridAdvect: "GRID_ADVECT",
  GeometryNodeGridClip: "GRID_CLIP",
  GeometryNodeGridCurl: "GRID_CURL",
  GeometryNodeGridDivergence: "GRID_DIVERGENCE",
  GeometryNodeGridGradient: "GRID_GRADIENT",
  GeometryNodeGridInfo: "GRID_INFO",
  GeometryNodeGridLaplacian: "GRID_LAPLACIAN",
  GeometryNodeGridMean: "GRID_MEAN",
  GeometryNodeGridMedian: "GRID_MEDIAN",
  GeometryNodeGridPrune: "GRID_PRUNE",
  GeometryNodeGridToPoints: "GRID_TO_POINTS",
  GeometryNodeGridVoxelize: "GRID_VOXYLIZE",
  GeometryNodeSDFGridFillet: "SDF_GRID_FILLET",
  GeometryNodeSDFGridLaplacian: "SDF_GRID_LAPLACIAN",
  GeometryNodeSDFGridMean: "SDF_GRID_MEAN",
  GeometryNodeSDFGridMeanCurvature: "SDF_GRID_MEAN_CURVATURE",
  GeometryNodeSDFGridMedian: "SDF_GRID_MEDIAN",
  GeometryNodeSDFGridOffset: "SDF_GRID_OFFSET",

  // Bundles / closures
  GeometryNodeGetGeometryBundle: "GET_GEOMETRY_BUNDLE",
  GeometryNodeSetGeometryBundle: "SET_GEOMETRY_BUNDLE",
  NodeCombineBundle: "COMBINE_BUNDLE",
  NodeSeparateBundle: "SEPARATE_BUNDLE",
  NodeJoinBundle: "JOIN_BUNDLE",
  NodeGetBundleItem: "GET_BUNDLE_ITEM",
  NodeStoreBundleItem: "STORE_BUNDLE_ITEM",
  NodeEvaluateClosure: "EVALUATE_CLOSURE",
  NodeClosureOutput: "CLOSURE",
  NodeEnableOutput: "ENABLE_OUTPUT",

  // Grease pencil
  GeometryNodeSetGreasePencilColor: "SET_GREASE_PENCIL_COLOR",
  GeometryNodeSetGreasePencilDepth: "SET_GREASE_PENCIL_DEPTH_MODE",
  GeometryNodeSetGreasePencilSoftness: "SET_GREASE_PENCIL_SOFTNESS",

  // Shader-family nodes shared with Geometry Nodes
  CURVE_FLOAT: "FLOAT_CURVE",
  VALTORGB: "COLOR_RAMP",
  // Vector Rotate shares semantics with the runtime implementation in functionNodes.ts.
}

const MENU_PROPERTY_KEYS: Record<string, string> = {
  Mode: "mode",
  Domain: "domain",
  "Data Type": "data_type",
  "Fill Type": "fill_type",
  "Distribute Method": "distribute_method",
}

function menuValueToEnum(value: string) {
  return value
    .trim()
    .replace(/[^A-Za-z0-9]+/g, "_")
    .replace(/^_+|_+$/g, "")
    .toUpperCase()
}

const normalizedCache = new WeakMap<BlenderNodeTree, BlenderNodeTree>()

/**
 * Returns a runtime-ready copy of an exported tree. Idempotent and cached per
 * input object, so it is safe to call on every evaluation.
 */
export function normalizeTree(tree: BlenderNodeTree): BlenderNodeTree {
  const cached = normalizedCache.get(tree)
  if (cached) {
    return cached
  }
  if ((tree as { __normalized?: boolean }).__normalized) {
    return tree
  }

  const nodes = tree.nodes
    .filter((node) => node.type !== "FRAME")
    .map((node) => normalizeNode(node))

  const normalized = { ...tree, nodes, __normalized: true } as BlenderNodeTree
  normalizedCache.set(tree, normalized)
  return normalized
}

function normalizeNode(source: BlenderNode): BlenderNode {
  const node: BlenderNode = { ...source }
  node.type = BLENDER_TYPE_ALIASES[node.type] ?? node.type

  // Blender >= 4.x moved several node enums into MENU input sockets whose value
  // is the display name ("Count"). Lift them into the legacy properties the
  // runtime reads ("COUNT") when the property itself is absent.
  for (const socket of node.inputs) {
    if (socket.type !== "MENU" || typeof socket.value !== "string" || socket.links.length > 0) {
      continue
    }
    const key = MENU_PROPERTY_KEYS[socket.name] ?? socket.name.toLowerCase().replace(/\s+/g, "_")
    const record = node as unknown as Record<string, unknown>
    if (record[key] === undefined) {
      record[key] = menuValueToEnum(socket.value)
    }
  }

  if (node.type === "DISTRIBUTE_POINTS_ON_FACES" && node.distribute_method && !node.mode) {
    node.mode = node.distribute_method
  }

  if (node.mute) {
    return muteNode(node)
  }
  return node
}

/** Muted nodes pass the first input of a matching type straight through. */
function muteNode(node: BlenderNode): BlenderNode {
  const output = node.outputs[0]
  const passthrough: BlenderSocket | undefined =
    node.inputs.find((input) => input.type === output?.type && input.enabled !== false) ??
    node.inputs.find((input) => input.type === output?.type)
  return {
    ...node,
    type: "REROUTE",
    inputs: passthrough ? [passthrough] : [],
    outputs: node.outputs,
    // All original inputs, for Blender's per-output internal links (see REROUTE in ioNodes.ts).
    muted_inputs: node.inputs,
  }
}
