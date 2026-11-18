import { buildMesh } from "./mesh"
import { SCENE_TREE_NAME } from "./scene"
import type { BlenderNodeTree, GeoState } from "./types"

interface ExportedMesh {
  positions: number[]
  faceSizes: number[]
  cornerVerts: number[]
  edges: number[]
}

/** One entry of a tree's exported `interface` (see tools/blender/gn_serialize.py). */
export interface InterfaceItem {
  name: string
  identifier: string
  in_out: "INPUT" | "OUTPUT"
  socket_type: string
  default_value?: unknown
  default_input?: string
  hide_value?: boolean
  min_value?: number
  max_value?: number
  subtype?: string
  description?: string
}

type TreeWithInterface = BlenderNodeTree & { interface?: InterfaceItem[] }

/**
 * The geometry the exported modifier received in Blender (the object's mesh after the
 * modifiers above it), written by the Blender add-on into the "__scene__" entry.
 * Returns null for documents without it (older exports, or non-mesh objects).
 */
export function documentGeometryInput(trees: BlenderNodeTree[]): GeoState | null {
  const sceneEntry = trees.find((tree) => tree.name === SCENE_TREE_NAME) as
    | (BlenderNodeTree & { scene?: { input_mesh?: ExportedMesh; self_object?: string | null } })
    | undefined
  const mesh = sceneEntry?.scene?.input_mesh
  if (!mesh || !Array.isArray(mesh.positions)) {
    return null
  }
  return buildMesh(sceneEntry?.scene?.self_object ?? "Group Input", {
    positions: mesh.positions,
    faceSizes: mesh.faceSizes ?? [],
    cornerVerts: mesh.cornerVerts ?? [],
    edges: mesh.edges ?? [],
  })
}

export type ParameterValue = number | boolean | string | number[]

export type ParameterKind =
  | "float"
  | "int"
  | "bool"
  | "vector"
  | "color"
  | "rotation"
  | "string"
  | "menu"
  | "reference"

/** A Group Input of the evaluated tree that can be adjusted, like the modifier panel in Blender. */
export interface TreeParameter {
  identifier: string
  name: string
  kind: ParameterKind
  value: ParameterValue
  min?: number
  max?: number
  subtype?: string
  description?: string
  /** Menu entries (from the Menu Switch nodes the input drives). */
  options?: string[]
}

function parameterKind(socketType: string): ParameterKind | null {
  if (socketType.startsWith("NodeSocketFloat")) return "float"
  if (socketType.startsWith("NodeSocketInt")) return "int"
  if (socketType.startsWith("NodeSocketBool")) return "bool"
  if (socketType.startsWith("NodeSocketVector")) return "vector"
  if (socketType.startsWith("NodeSocketColor")) return "color"
  if (socketType.startsWith("NodeSocketRotation")) return "rotation"
  if (socketType.startsWith("NodeSocketString")) return "string"
  if (socketType.startsWith("NodeSocketMenu")) return "menu"
  if (/^NodeSocket(Object|Collection|Material|Image|Texture)/.test(socketType)) return "reference"
  return null // Geometry, Matrix, Bundle, Closure, ...
}

function menuOptions(tree: BlenderNodeTree, identifier: string): string[] {
  const options: string[] = []
  for (const node of tree.nodes) {
    if (node.type !== "MENU_SWITCH") continue
    const menuInput = node.inputs.find((socket) => socket.type === "MENU")
    const fromInput = menuInput?.links.some(
      (link) => tree.nodes.find((n) => n.name === link.node)?.type === "GROUP_INPUT" && link.socket === identifier,
    )
    if (!fromInput) continue
    for (const item of (node.enum_items as Array<{ name?: string }> | undefined) ?? []) {
      if (item.name && !options.includes(item.name)) options.push(item.name)
    }
  }
  return options
}

function coerceValue(kind: ParameterKind, raw: unknown, options?: string[]): ParameterValue {
  switch (kind) {
    case "float":
      return Number(raw ?? 0)
    case "int":
      return Math.trunc(Number(raw ?? 0))
    case "bool":
      return Boolean(raw)
    case "vector":
    case "rotation": {
      const list = Array.isArray(raw) ? raw.map(Number) : []
      return [list[0] ?? 0, list[1] ?? 0, list[2] ?? 0]
    }
    case "color": {
      const list = Array.isArray(raw) ? raw.map(Number) : []
      return [list[0] ?? 0, list[1] ?? 0, list[2] ?? 0, list[3] ?? 1]
    }
    case "menu":
      return typeof raw === "string" && raw !== "" ? raw : (options?.[0] ?? "")
    default:
      return typeof raw === "string" ? raw : ""
  }
}

/** The adjustable inputs of a root tree, in interface order. */
export function treeParameters(tree: BlenderNodeTree): TreeParameter[] {
  const items = (tree as TreeWithInterface).interface ?? []
  const parameters: TreeParameter[] = []
  for (const item of items) {
    if (item.in_out !== "INPUT" || item.hide_value) continue
    // Implicit field inputs (Position, Index, ...) aren't values the modifier panel shows.
    if (item.default_input && item.default_input !== "VALUE") continue
    const kind = parameterKind(item.socket_type)
    if (!kind) continue
    const options = kind === "menu" ? menuOptions(tree, item.identifier) : undefined
    parameters.push({
      identifier: item.identifier,
      name: item.name,
      kind,
      value: coerceValue(kind, item.default_value, options),
      min: typeof item.min_value === "number" ? item.min_value : undefined,
      max: typeof item.max_value === "number" ? item.max_value : undefined,
      subtype: item.subtype && item.subtype !== "NONE" ? item.subtype : undefined,
      description: item.description || undefined,
      options,
    })
  }
  return parameters
}

/** A copy of `tree` whose Group Input defaults are replaced by `values` (keyed by identifier). */
export function withParameterValues(
  tree: BlenderNodeTree,
  values: Record<string, ParameterValue>,
): BlenderNodeTree {
  const items = (tree as TreeWithInterface).interface
  if (!items || Object.keys(values).length === 0) {
    return tree
  }
  return {
    ...tree,
    interface: items.map((item) =>
      item.in_out === "INPUT" && item.identifier in values
        ? { ...item, default_value: values[item.identifier] }
        : item,
    ),
  } as BlenderNodeTree
}
