/**
 * Socket readers with Blender's declared defaults. `readBoolField` & co. fall back to the
 * node's first socket when a socket is missing (hand-written / older trees); these return
 * the node declaration's default instead.
 */
import { boolField, floatField, vec3Field, type Field } from "../fields"
import { readBoolField, readFloatField, readVec3Field, type NodeContext } from "../context"
import type { BlenderNode, Vec3 } from "../types"

export function hasInput(node: BlenderNode, name: string) {
  return node.inputs.some((socket) => socket.identifier === name || socket.name === name)
}

export function boolIn(ctx: NodeContext, node: BlenderNode, name: string, fallback: boolean): Field<boolean> {
  return hasInput(node, name) ? readBoolField(ctx, node, name) : boolField(fallback)
}

export function floatIn(ctx: NodeContext, node: BlenderNode, name: string, fallback: number): Field<number> {
  return hasInput(node, name) ? readFloatField(ctx, node, name) : floatField(fallback)
}

export function vec3In(ctx: NodeContext, node: BlenderNode, name: string, fallback: Vec3): Field<Vec3> {
  return hasInput(node, name) ? readVec3Field(ctx, node, name) : vec3Field(fallback)
}
