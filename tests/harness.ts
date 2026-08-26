import { executeNodeTree, type ExecutionOptions } from "../src/engine/graph"
import type {
  AttributeBuffer,
  BlenderLinkRef,
  BlenderNode,
  BlenderNodeTree,
  DomainName,
  GeoState,
} from "../src/engine/types"

export interface SocketSpec {
  value?: boolean | number | string | number[]
  links?: Array<[string, string]>
  type?: string
}

export interface NodeSpec {
  type: string
  name?: string
  label?: string
  inputs?: Record<string, SocketSpec>
  outputs?: Array<[string] | [string, string]>
  operation?: string
  mode?: string
  domain?: DomainName
  data_type?: string
  node_tree?: string
  clamp?: boolean
  fill_type?: string
}

const GEOMETRY_SOCKET_NAMES = new Set([
  "Geometry",
  "Mesh",
  "Curve",
  "Instances",
  "Points",
  "Instance",
  "Target",
  "Target Geometry",
  "Source",
  "Source Geometry",
  "Profile Curve",
  "Volume",
  "Grid",
  "SDF Grid",
  "Surface",
  "Grease Pencil",
  "Guide Curves",
  "Curves",
])

const VECTOR_SOCKET_NAMES = new Set([
  "Vector",
  "Position",
  "Location",
  "Translation",
  "Offset",
  "Scale",
  "Rotation",
  "Min",
  "Max",
  "Center",
  "Middle",
  "Start",
  "End",
  "Direction",
  "Normal",
  "Size",
  "Pivot Point",
  "Sample Position",
  "Source Position",
  "Ray Origin",
  "Ray Direction",
  "Custom Normal",
  "Velocity",
  "Sample UV",
])

const BOOLEAN_SOCKET_NAMES = new Set([
  "Selection",
  "Switch",
  "Cyclic",
  "Local Space",
  "Clamp",
  "Enable",
  "Show",
  "Fill Caps",
  "All Edges",
  "Limit Radius",
  "Reverse",
  "Overwrite",
  "Recursive",
  "Use Radius",
  "Invert Arc",
  "Connect Center",
  "Remove",
])


export function inferTypeFor(name: string): string {
  if (GEOMETRY_SOCKET_NAMES.has(name)) {
    return "GEOMETRY"
  }
  if (BOOLEAN_SOCKET_NAMES.has(name)) {
    return "BOOLEAN"
  }
  return "VALUE"
}

/** Vector-ness is decided per name at build time via VECTOR_SOCKET_NAMES. */
export function isVectorSocket(name: string): boolean {
  return VECTOR_SOCKET_NAMES.has(name)
}

const DEFAULT_OUTPUT_NAMES: Record<string, Array<[string] | [string, string]>> = {
  MESH_PRIMITIVE_CUBE: [["Mesh"]],
  MESH_PRIMITIVE_GRID: [["Mesh"]],
  MESH_PRIMITIVE_CIRCLE: [["Mesh"]],
  MESH_PRIMITIVE_LINE: [["Mesh"]],
  MESH_PRIMITIVE_UV_SPHERE: [["Mesh"]],
  MESH_PRIMITIVE_CYLINDER: [["Mesh"]],
  MESH_PRIMITIVE_CONE: [["Mesh"]],
  MESH_PRIMITIVE_ICO_SPHERE: [["Mesh"]],
  CURVE_PRIMITIVE_LINE: [["Curve"]],
  CURVE_PRIMITIVE_CIRCLE: [["Curve"]],
  CURVE_PRIMITIVE_ARC: [["Curve"], ["Center"], ["Normal"]],
  CURVE_PRIMITIVE_BEZIER_SEGMENT: [["Curve"]],
  CURVE_PRIMITIVE_QUADRATIC_BEZIER: [["Curve"]],
  CURVE_PRIMITIVE_SPIRAL: [["Curve"]],
  CURVE_PRIMITIVE_STAR: [["Curve"], ["Outer Points"]],
  CURVE_PRIMITIVE_QUADRILATERAL: [["Curve"], ["Center"]],
  CURVE_TO_MESH: [["Mesh"]],
  MESH_TO_CURVE: [["Curve"]],
  RESAMPLE_CURVE: [["Curve"]],
  TRIM_CURVE: [["Curve"]],
  REVERSE_CURVE: [["Curve"]],
  FILL_CURVE: [["Curve"]],
  CURVE_SPLINE_TYPE: [["Curve"]],
  CURVE_SUBDIVIDE: [["Curve"]],
  CURVE_FILLET: [["Curve"]],
  CURVE_TO_POINTS: [["Points"]],
  POINTS: [["Points"]],
  INSTANCE_ON_POINTS: [["Instances"]],
  GEOMETRY_TO_INSTANCE: [["Instances"]],
  SPLIT_TO_INSTANCES: [["Instances"], ["Group ID"]],
  DUPLICATE_ELEMENTS: [["Geometry"], ["Duplicate Index"]],
  SEPARATE_GEOMETRY: [["Selection"], ["Inverted"]],
  SEPARATE_COMPONENTS: [["Instances"]],
  CONVEX_HULL: [["Geometry"]],
  REALIZE_INSTANCES: [["Geometry"]],
  VOLUME_CUBE: [["Volume"]],
  GRID_TO_POINTS: [["Points"]],
  IMPORT_OBJ: [["Geometry"]],
  IMPORT_PLY: [["Geometry"]],
  IMPORT_STL: [["Geometry"]],
  IMPORT_CSV: [["Geometry"]],
  INDEX_SWITCH: [["Output"]],
  MAP_RANGE: [["Result"]],
}

const DEFAULT_FIRST_SOCKET: Record<string, string> = {
  MESH_PRIMITIVE_CUBE: "Size",
  MESH_PRIMITIVE_UV_SPHERE: "Radius",
  MESH_PRIMITIVE_ICO_SPHERE: "Radius",
  MESH_PRIMITIVE_CYLINDER: "Radius",
  MESH_PRIMITIVE_CONE: "Radius",
}

/** Blender-like defaults for commonly-read unlinked sockets. */
const DEFAULT_SOCKET_VALUES: Record<string, boolean | number | number[]> = {
  Size: [1, 1, 1],
  Radius: 1,
  Depth: 2,
  Vertices: 32,
  Segments: 32,
  Rings: 16,
  "Start Location": [0, 0, 0],
}

export function buildNode(spec: NodeSpec): BlenderNode {
  const declaredInputs = spec.inputs ?? {}
  const inputEntries = Object.entries(declaredInputs)
  // Legacy readers fall back to sockets[0]; ensure a first socket exists with a sane default.
  if (inputEntries.length === 0) {
    const fallbackName = DEFAULT_FIRST_SOCKET[spec.type] ?? "Size"
    const defaultValue = DEFAULT_SOCKET_VALUES[fallbackName]
    if (defaultValue !== undefined) {
      inputEntries.push([
        fallbackName,
        { value: defaultValue },
      ])
    }
  }
  const inputs = inputEntries.map(([name, socket]) => ({
    name,
    identifier: name,
    type: socket.type ?? (VECTOR_SOCKET_NAMES.has(name) ? "VECTOR" : inferTypeFor(name)),
    links: (socket.links ?? []).map(([node, socket]): BlenderLinkRef => ({ node, socket })),
    value: socket.value ?? null,
    is_multi_input: false,
    display_shape: "AUTO",
  }))
  const outputSpecs = spec.outputs ?? DEFAULT_OUTPUT_NAMES[spec.type] ?? [["Geometry"]]
  const outputs = outputSpecs.map((output) => {
    const [name, outputType] = output
    return {
      name,
      identifier: name,
      type: outputType ?? (VECTOR_SOCKET_NAMES.has(name) ? "VECTOR" : inferTypeFor(name)),
      links: [],
      value: null,
      is_multi_input: false,
      display_shape: "AUTO",
    }
  })

  return {
    name: spec.name ?? spec.type,
    label: spec.label ?? spec.name ?? spec.type,
    default_label: spec.type,
    type: spec.type,
    inputs,
    outputs,
    operation: spec.operation,
    mode: spec.mode,
    domain: spec.domain,
    data_type: spec.data_type,
    node_tree: spec.node_tree,
    clamp: spec.clamp,
    fill_type: spec.fill_type,
  }
}

/** Mark a socket as geometry-typed (helper for readability in specs). */
export function geometry(): SocketSpec {
  return { type: "GEOMETRY" }
}

export function tree(name: string, specs: NodeSpec[]): BlenderNodeTree {
  return {
    name,
    nodes: specs.map(buildNode),
  }
}

export function run(
  rawNodes: NodeSpec[],
  options?: Omit<ExecutionOptions, "nodeTrees"> & { nodeTrees?: BlenderNodeTree[] },
) {
  const nodes = rawNodes.map(buildNode)

  // Auto-link the last producer into GROUP_OUTPUT's Geometry socket when the
  // spec author left it unlinked (keeps test trees terse).
  const outputNode = nodes.find((node) => node.type === "GROUP_OUTPUT")
  const producers = nodes.filter((node) => node.type !== "GROUP_OUTPUT" && node.outputs.length > 0)
  if (outputNode && producers.length > 0) {
    const geometryInput =
      outputNode.inputs.find((input) => input.type === "GEOMETRY") ?? outputNode.inputs[0]
    if (geometryInput && geometryInput.links.length === 0) {
      const producer = producers.at(-1)
      const outputSocket =
        producer?.outputs.find((output) => output.type === "GEOMETRY") ?? producer?.outputs[0]
      if (producer && outputSocket) {
        geometryInput.links.push({ node: producer.name, socket: outputSocket.identifier })
      }
    }
    // Multi-input JOIN_GEOMETRY style links are expressed explicitly in specs.
  }

  const activeTree: BlenderNodeTree = { name: "Test Tree", nodes }
  return executeNodeTree(activeTree, options)
}

/** Deterministic summary used for both smoke assertions and Blender golden files. */
export interface GeometrySummary {
  kind: string
  domains: Record<DomainName, number>
  splineCount: number
  instanceCount: number
  attributeNames: string[]
  bounds: { min: [number, number, number]; max: [number, number, number] }
  positionChecksum: number
}

const CHECKSUM_DECIMALS = 3

export function summarize(state: GeoState): GeometrySummary {
  const positions = state.domains.point.attributes.position as AttributeBuffer | undefined
  const pointCount = state.domains.point.count

  let minX = Infinity
  let minY = Infinity
  let minZ = Infinity
  let maxX = -Infinity
  let maxY = -Infinity
  let maxZ = -Infinity
  let checksum = 0

  if (positions && pointCount > 0) {
    for (let index = 0; index < pointCount; index += 1) {
      const x = Number(positions.data[index * 3] ?? 0)
      const y = Number(positions.data[index * 3 + 1] ?? 0)
      const z = Number(positions.data[index * 3 + 2] ?? 0)
      minX = Math.min(minX, x)
      minY = Math.min(minY, y)
      minZ = Math.min(minZ, z)
      maxX = Math.max(maxX, x)
      maxY = Math.max(maxY, y)
      maxZ = Math.max(maxZ, z)
      checksum += x + y + z
    }
  } else {
    minX = minY = minZ = maxX = maxY = maxZ = 0
  }

  return {
    kind: state.kind,
    domains: {
      point: pointCount,
      edge: state.domains.edge.count,
      face: state.domains.face.count,
      corner: state.domains.corner.count,
      instance: state.domains.instance.count,
    },
    splineCount: state.curves?.length ?? 0,
    instanceCount: state.references.length,
    attributeNames: Object.keys(state.domains.point.attributes).sort(),
    bounds: {
      min: [round(minX), round(minY), round(minZ)],
      max: [round(maxX), round(maxY), round(maxZ)],
    },
    positionChecksum: round(checksum),
  }
}

export function round(value: number): number {
  if (!Number.isFinite(value)) {
    return 0
  }
  const factor = 10 ** CHECKSUM_DECIMALS
  return Math.round(value * factor) / factor
}
