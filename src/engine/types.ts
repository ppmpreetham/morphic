import type { VolumeGrid } from "./volume/grid"

export type DomainName = "point" | "edge" | "face" | "corner" | "instance"

export const DOMAIN_ORDER: DomainName[] = ["point", "edge", "face", "corner", "instance"]

export type SocketType =
  | "BOOLEAN"
  | "CUSTOM"
  | "GEOMETRY"
  | "INT"
  | "MATRIX"
  | "MATERIAL"
  | "MENU"
  | "OBJECT"
  | "RGBA"
  | "ROTATION"
  | "STRING"
  | "VALUE"
  | "VECTOR"

export type Vec2 = [number, number]
export type Vec3 = [number, number, number]
export type Vec4 = [number, number, number, number]

export type AttributeKind = "float" | "int" | "bool" | "vec2" | "vec3" | "vec4" | "mat4"

export type NumericArray = Float32Array | Int32Array | Uint32Array

export interface BlenderLinkRef {
  node: string
  socket: string
}

export interface BlenderSocket {
  name: string
  identifier: string
  type: SocketType
  links: BlenderLinkRef[]
  value?: boolean | number | string | Vec3 | Vec4 | null
  is_multi_input?: boolean
  display_shape?: string
  /** False when Blender hides the socket for the node's current settings. */
  enabled?: boolean
}

export interface BlenderNode {
  name: string
  label: string
  default_label: string
  type: string
  inputs: BlenderSocket[]
  outputs: BlenderSocket[]
  operation?: string
  use_clamp?: boolean
  mode?: string
  domain?: DomainName
  data_type?: string
  target_element?: string
  interpolation_type?: string
  fill_type?: string
  input_type?: string
  distribute_method?: string
  count_mode?: string
  clamp?: boolean
  custom1?: number
  custom2?: number
  keep_last_segment?: boolean
  fill_caps?: boolean
  node_tree?: string
  bl_idname?: string
  mute?: boolean
  paired_output?: string
  /** Other RNA properties exported generically by tools/blender/gn_serialize.py. */
  [property: string]: unknown
}

export interface BlenderNodeTree {
  name: string
  bl_idname?: string
  nodes: BlenderNode[]
}

export interface AttributeBuffer {
  name: string
  kind: AttributeKind
  itemSize: number
  data: NumericArray
  /** Blender attribute type (e.g. "QUATERNION", "FLOAT_COLOR") when the kind alone is ambiguous. */
  dataType?: string
}

export interface DomainStore {
  count: number
  attributes: Record<string, AttributeBuffer>
}

export interface GeometryTopology {
  indices: Uint32Array
  faceOffsets: Uint32Array
  cornerPointIndices: Uint32Array
  /** Corner -> edge index (Blender's corner_edges). Absent on legacy triangle meshes. */
  cornerEdgeIndices?: Uint32Array
  edgePointIndices: Uint32Array
}

export type CurveType = "CATMULL_ROM" | "POLY" | "BEZIER" | "NURBS"

export interface CurveSpline {
  start: number
  count: number
  cyclic: boolean
  /** Blender curve type; absent means POLY. */
  type?: CurveType
  /** Evaluation resolution (Blender default 12). */
  resolution?: number
  /** 0 = minimum twist (default), 1 = Z up, 2 = free. */
  normalMode?: number
  /** NURBS order (default 4) and knots mode (0 normal, 1 endpoint, 2 bezier, 3 endpoint bezier). */
  nurbsOrder?: number
  knotsMode?: number
}

export interface GeoState {
  label: string
  kind: "mesh" | "points" | "instances" | "curve" | "empty" | "volume"
  domains: Record<DomainName, DomainStore>
  topology?: GeometryTopology
  curves?: CurveSpline[]
  references: InstanceReference[]
  grids?: Record<string, GridValue>
  /** Volume component grids (kind "volume"); OpenVDB-style sparse grids, see src/engine/volume/. */
  volume?: VolumeGrid[]
  metadata: {
    captured: string[]
    sourceNodes: string[]
    materialName?: string
    /** Mesh material slots (Blender mesh->mat); empty string is an empty slot. */
    materials?: string[]
    name?: string
    /** Instances shell holding one identity instance per joined component type. */
    componentShell?: boolean
  }
}

export interface InstanceReference {
  key: string
  geometry: GeoState
}

export interface SelectionDebugInfo {
  nodeName: string
  domain: DomainName
  totalCount: number
  selectedCount: number
  mask: Uint32Array
}

export interface SdfGridValue {
  kind: "sdf_grid"
  label: string
  bounds: {
    min: Vec3
    max: Vec3
  }
  voxelSize: number
  bandWidth: number
  resolution: number
  sample: (position: Vec3) => number
}

export interface GridValue {
  kind: "grid"
  label: string
  gridName?: string
  origin: Vec3
  voxelSize: number
  dims: [number, number, number]
  data: Float32Array
  background: number
  transform: number[]
  sampleAt(x: number, y: number, z: number): number
}

export function createGridValue(params: Omit<GridValue, "kind">): GridValue {
  return { kind: "grid", ...params }
}
