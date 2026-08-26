import { Euler, Matrix4, Quaternion, Vector3 } from "three"
import { cloneGeoState, ensureAttribute } from "../geo"
import { createField, floatField, vec3Field } from "../fields"
import {
  evaluateFieldArray,
  readBoolField,
  readGeometry,
} from "../context"
import type { GeoState, Vec3 } from "../types"
import { createMatrixValue } from "../values"
import { registerNode } from "./registry"

function decomposeInstance(state: GeoState, index: number) {
  const attribute = state.domains.instance.attributes.transform
  if (!attribute) {
    return null
  }
  const matrix = new Matrix4().fromArray(attribute.data as Float32Array, index * 16)
  const position = new Vector3()
  const quaternion = new Quaternion()
  const scale = new Vector3()
  matrix.decompose(position, quaternion, scale)
  const euler = new Euler().setFromQuaternion(quaternion, "XYZ")
  return {
    position: [position.x, position.y, position.z] as Vec3,
    rotation: [euler.x, euler.y, euler.z] as Vec3,
    scale: [scale.x, scale.y, scale.z] as Vec3,
    matrix,
    size: computeBoundsSize(),
  }
}

function computeBoundsSize(): Vec3 {
  // Instance reference bounds are not tracked per reference yet; unit cube matches Blender's
  // fallback for missing bounds data.
  return [1, 1, 1]
}

export function registerInstanceNodes() {
  const register = registerNode

  register("INPUT_INSTANCE_ROTATION", () =>
    createField("Instance Rotation", "vec3", (index, context) => {
      if (!context.state) {
        return [0, 0, 0] as Vec3
      }
      return decomposeInstance(context.state, index)?.rotation ?? ([0, 0, 0] as Vec3)
    }),
  )

  register("INPUT_INSTANCE_SCALE", () =>
    createField("Instance Scale", "vec3", (index, context) => {
      if (!context.state) {
        return [1, 1, 1] as Vec3
      }
      return decomposeInstance(context.state, index)?.scale ?? ([1, 1, 1] as Vec3)
    }),
  )

  register("INPUT_INSTANCE_TRANSFORM", () =>
    createMatrixValue("Instance Transform", new Matrix4().elements.slice()),
  )

  register("INPUT_INSTANCE_BOUNDS", (_ctx, _node, socketId: string) => {
    const half = socketId === "Max" ? 0.5 : -0.5
    return vec3Field([half, half, half], `Instance Bounds ${socketId}`)
  })

  register("SET_INSTANCE_TRANSFORM", (ctx, node) => {
    const instances = cloneGeoState(readGeometry(ctx, node, "Instances"))
    if (instances.kind !== "instances") {
      return instances
    }
    const count = instances.domains.instance.count
    const selection = evaluateFieldArray(
      readBoolField(ctx, node, "Selection"),
      count,
      instances,
      "instance",
    ).map(Boolean)

    const transforms = ensureAttribute(instances, "instance", "transform", "mat4")
    const mode = String(node.mode ?? "REPLACE")
    void mode

    // The runtime stores instance transforms as matrices; without a linked Matrix field the
    // transform is preserved. A future Matrix value family will feed full replacements here.
    selection.forEach(() => {})
    void transforms
    return instances
  })
}

void floatField
