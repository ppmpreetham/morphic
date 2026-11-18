import { Euler, Matrix4, Quaternion, Vector3 } from "three"
import { composeTransformMatrix, createEmptyGeoState } from "./geo"
import type { Field, FieldContext } from "./fields"
import type { GeoState, GridValue, SdfGridValue, Vec3 } from "./types"
import type { VolumeGrid } from "./volume/grid"
export interface SceneObjectValue {
  kind: "scene_object"
  label: string
  geometry: GeoState
  location: Vec3
  rotation: Vec3
  scale: Vec3
  matrix: number[]
  isCamera?: boolean
}

export interface MatrixValue {
  kind: "matrix"
  label: string
  /** The single value (or the field evaluated for element 0 without geometry context). */
  elements: number[]
  /**
   * Matrix fields: per-element evaluation (column-major 16 numbers). Absent for single values.
   * Field-aware consumers should prefer this over `elements`.
   */
  evaluate?: (index: number, context: FieldContext) => number[]
}

/**
 * Blender string sockets. A string is carried as a float-kind field (numeric value 0, so
 * non-string consumers keep working) that also exposes `stringValue`. Strings produced from
 * fields (Value to String) evaluate per element.
 */
export interface StringField extends Field<number> {
  stringValue: (index: number, context: FieldContext) => string
}

export function createStringField(
  label: string,
  stringValue: (index: number, context: FieldContext) => string,
): StringField {
  return { kind: "field", valueKind: "float", label, evaluate: () => 0, stringValue }
}

export function isStringField(value: RuntimeValue | null | undefined): value is StringField {
  return Boolean(value && "kind" in value && value.kind === "field" && typeof (value as StringField).stringValue === "function")
}

export interface ListValue {
  kind: "list"
  label: string
  items: RuntimeValue[]
}

export interface BundleValue {
  kind: "bundle"
  label: string
  entries: Record<string, RuntimeValue>
}

export interface ClosureValue {
  kind: "closure"
  label: string
  treeName: string
  inputs: string[]
}

export type RuntimeValue =
  | Field<boolean | number | Vec3>
  | GeoState
  | SceneObjectValue
  | MatrixValue
  | ListValue
  | BundleValue
  | ClosureValue
  | SdfGridValue
  | GridValue
  | VolumeGrid

export function decomposeMatrix(elements: number[]) {
  const matrix = new Matrix4().fromArray(elements)
  const position = new Vector3()
  const quaternion = new Quaternion()
  const scale = new Vector3()
  matrix.decompose(position, quaternion, scale)
  const euler = new Euler().setFromQuaternion(quaternion, "ZYX") /* Blender EulerXYZ = Rz*Ry*Rx */
  return {
    location: [position.x, position.y, position.z] as Vec3,
    rotation: [euler.x, euler.y, euler.z] as Vec3,
    scale: [scale.x, scale.y, scale.z] as Vec3,
    matrix: matrix.elements.slice(),
  }
}

export function createSceneObjectValue(
  label: string,
  overrides: Partial<Omit<SceneObjectValue, "kind" | "label">> = {},
): SceneObjectValue {
  const derived =
    overrides.matrix && (!overrides.location || !overrides.rotation || !overrides.scale)
      ? decomposeMatrix(overrides.matrix)
      : null
  const location = overrides.location ?? derived?.location ?? ([0, 0, 0] as Vec3)
  const rotation = overrides.rotation ?? derived?.rotation ?? ([0, 0, 0] as Vec3)
  const scale = overrides.scale ?? derived?.scale ?? ([1, 1, 1] as Vec3)
  const matrix =
    overrides.matrix ?? composeTransformMatrix(location, rotation, scale).elements.slice()

  return {
    kind: "scene_object",
    label,
    geometry: overrides.geometry ?? createEmptyGeoState(`${label} Geometry`),
    location,
    rotation,
    scale,
    matrix,
    isCamera: overrides.isCamera,
  }
}

export function createMatrixValue(label: string, elements: number[]): MatrixValue {
  return {
    kind: "matrix",
    label,
    elements: elements.slice(),
  }
}

export function isGeometryValue(value: RuntimeValue): value is GeoState {
  return ["mesh", "points", "instances", "curve", "empty", "volume"].includes((value as GeoState).kind)
}

export function isFieldValue(value: RuntimeValue): value is Field<boolean | number | Vec3> {
  return "kind" in value && value.kind === "field"
}

export function isSceneObjectValue(value: RuntimeValue): value is SceneObjectValue {
  return "kind" in value && value.kind === "scene_object"
}

export function isMatrixValue(value: RuntimeValue): value is MatrixValue {
  return "kind" in value && value.kind === "matrix"
}

export function isListValue(value: RuntimeValue): value is ListValue {
  return "kind" in value && value.kind === "list"
}

export function isBundleValue(value: RuntimeValue): value is BundleValue {
  return "kind" in value && value.kind === "bundle"
}

export function isClosureValue(value: RuntimeValue): value is ClosureValue {
  return "kind" in value && value.kind === "closure"
}

export function isSdfGridValue(value: RuntimeValue): value is SdfGridValue {
  return "kind" in value && value.kind === "sdf_grid"
}

export function isGridValue(value: RuntimeValue): value is GridValue {
  return "kind" in value && value.kind === "grid"
}
