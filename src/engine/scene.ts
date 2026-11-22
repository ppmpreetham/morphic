/**
 * Scene data for scene-input nodes (Object Info, Collection Info, Self Object, Active Camera,
 * Camera Info, Bone Info, Scene Time).
 *
 * The browser cannot see the .blend file. The exporter (tools/blender/gn_scene.py) ships a JSON
 * description of the scene as an extra pseudo node tree named "__scene__" with a `scene`
 * payload. Pass it through `ExecutionOptions.nodeTrees` like any other group:
 *
 *   executeNodeTree(tree, { nodeTrees: [...groups, sceneNodeTree(descriptor)] })
 *
 * When no scene tree is present the runtime falls back to ExecutionOptions (frame,
 * timeSeconds, selfObject, activeCamera) and to empty objects/collections.
 *
 * What the browser can't know without the descriptor: other objects' geometry/transforms,
 * collections, cameras, armatures, and the render resolution used by Camera Info's projection
 * matrix. Only mesh objects carry geometry (evaluated mesh); curves/point clouds/volumes/text
 * objects are exported as transforms only.
 */
import { Matrix4 } from "three"
import { createEmptyGeoState, createInstanceGeometry } from "./geo"
import { buildMesh } from "./mesh"
import type { NodeContext } from "./context"
import type { SceneImagePayload } from "./image"
import type { BlenderNodeTree, GeoState } from "./types"
import { createSceneObjectValue, type SceneObjectValue } from "./values"

export const SCENE_TREE_NAME = "__scene__"

export interface SceneMeshPayload {
  positions: number[]
  faceSizes: number[]
  cornerVerts: number[]
  edges?: number[]
}

export interface SceneCameraPayload {
  type: "PERSP" | "ORTHO" | "PANO"
  lens: number
  sensor_width: number
  sensor_height: number
  sensor_fit: "AUTO" | "HORIZONTAL" | "VERTICAL"
  shift_x: number
  shift_y: number
  clip_start: number
  clip_end: number
  ortho_scale: number
  focus_distance: number
}

export interface SceneBonePayload {
  /** Armature-space matrices, column-major. */
  rest: number[]
  pose: number[]
  /** Pose channel loc/rot/scale (matrix_basis), column-major. */
  basis?: number[]
  length: number
  parent: string | null
}

export interface SceneObjectPayload {
  name: string
  type: string
  /** World matrix, column-major (three.js Matrix4.elements order). */
  matrix: number[]
  mesh?: SceneMeshPayload
  camera?: SceneCameraPayload
  bones?: Record<string, SceneBonePayload>
}

export interface SceneCollectionPayload {
  name: string
  objects: string[]
  children: string[]
  instance_offset: [number, number, number]
}

export interface SceneDescriptor {
  frame: number
  frame_start: number
  frame_end: number
  fps: number
  camera: string | null
  self_object: string | null
  is_viewport: boolean
  resolution_x?: number
  resolution_y?: number
  pixel_aspect_x?: number
  pixel_aspect_y?: number
  objects: Record<string, SceneObjectPayload>
  collections: Record<string, SceneCollectionPayload>
  /** Images by name (Image Info / Image Texture); see src/engine/image.ts. */
  images?: Record<string, SceneImagePayload>
}

/** The named image of the scene descriptor, or null. */
export function sceneImage(ctx: NodeContext, name: string | null | undefined): SceneImagePayload | null {
  if (!name) return null
  return getScene(ctx)?.images?.[name] ?? null
}

/** Scene object value enriched with the descriptor payload (camera/bones). */
export interface RuntimeSceneObject extends SceneObjectValue {
  sceneName?: string
  objectType?: string
  camera?: SceneCameraPayload
  bones?: Record<string, SceneBonePayload>
}

/** Wraps a descriptor as a pseudo node tree for ExecutionOptions.nodeTrees. */
export function sceneNodeTree(scene: SceneDescriptor): BlenderNodeTree {
  return { name: SCENE_TREE_NAME, bl_idname: "Scene", nodes: [], scene } as BlenderNodeTree
}

export function getScene(ctx: NodeContext): SceneDescriptor | null {
  const tree = ctx.treeRegistry.get(SCENE_TREE_NAME) as (BlenderNodeTree & { scene?: SceneDescriptor }) | undefined
  return tree?.scene ?? null
}

const objectCache = new WeakMap<SceneDescriptor, Map<string, RuntimeSceneObject>>()
const collectionCache = new WeakMap<SceneDescriptor, Map<string, GeoState>>()

/** Mesh geometry of a scene object in object space (Blender's evaluated geometry). */
function objectGeometry(payload: SceneObjectPayload): GeoState {
  if (!payload.mesh || payload.mesh.positions.length === 0) {
    return createEmptyGeoState(`${payload.name} Geometry`)
  }
  const geometry = buildMesh(payload.name, payload.mesh)
  geometry.metadata.name = payload.name
  return geometry
}

export function sceneObject(scene: SceneDescriptor, name: string | null | undefined): RuntimeSceneObject | null {
  if (!name) return null
  const payload = scene.objects[name]
  if (!payload) return null
  let cache = objectCache.get(scene)
  if (!cache) {
    cache = new Map()
    objectCache.set(scene, cache)
  }
  const cached = cache.get(name)
  if (cached) return cached
  const value: RuntimeSceneObject = {
    ...createSceneObjectValue(name, { matrix: payload.matrix.slice(), geometry: objectGeometry(payload) }),
    sceneName: name,
    objectType: payload.type,
    camera: payload.camera,
    bones: payload.bones,
    isCamera: payload.type === "CAMERA",
  }
  cache.set(name, value)
  return value
}

/** Resolves an object reference by name, using the scene descriptor or the runtime globals. */
export function resolveObject(ctx: NodeContext, name: string | null | undefined): RuntimeSceneObject | null {
  if (!name) return null
  const scene = getScene(ctx)
  if (scene) {
    const found = sceneObject(scene, name)
    if (found) return found
  }
  const fromGlobals = ctx.globals.objects[name]
  return fromGlobals ? (fromGlobals as RuntimeSceneObject) : null
}

export function selfObjectValue(ctx: NodeContext): RuntimeSceneObject {
  const scene = getScene(ctx)
  if (scene?.self_object) {
    const found = sceneObject(scene, scene.self_object)
    if (found) return found
  }
  return ctx.globals.selfObject as RuntimeSceneObject
}

export function activeCameraValue(ctx: NodeContext): RuntimeSceneObject | null {
  const scene = getScene(ctx)
  if (scene) {
    return sceneObject(scene, scene.camera)
  }
  return ctx.globals.activeCamera as RuntimeSceneObject
}

export function isSameObject(a: RuntimeSceneObject, b: RuntimeSceneObject) {
  if (a === b) return true
  return Boolean(a.sceneName && a.sceneName === b.sceneName)
}

export function sceneFrame(ctx: NodeContext) {
  const scene = getScene(ctx)
  return {
    frame: scene ? scene.frame : ctx.globals.frame,
    fps: scene ? scene.fps : 24,
    seconds: scene ? scene.frame / scene.fps : ctx.globals.timeSeconds,
    frameStart: scene ? scene.frame_start : 1,
    frameEnd: scene ? scene.frame_end : 250,
  }
}

const IDENTITY = new Matrix4().elements.slice()

/**
 * Geometry of a collection instance reference: one instance per object (world transform minus
 * the collection's instance offset) and one per child collection (recursively).
 */
export function collectionGeometry(scene: SceneDescriptor, name: string): GeoState | null {
  const payload = scene.collections[name]
  if (!payload) return null
  let cache = collectionCache.get(scene)
  if (!cache) {
    cache = new Map()
    collectionCache.set(scene, cache)
  }
  const cached = cache.get(name)
  if (cached) return cached
  const offset = new Matrix4().makeTranslation(
    -payload.instance_offset[0],
    -payload.instance_offset[1],
    -payload.instance_offset[2],
  )
  const transforms: number[] = []
  const references: GeoState[] = []
  for (const childName of payload.children) {
    const child = collectionGeometry(scene, childName)
    if (!child) continue
    references.push(child)
    transforms.push(...offset.elements)
  }
  for (const objectName of payload.objects) {
    const object = sceneObject(scene, objectName)
    if (!object) continue
    references.push(object.geometry)
    transforms.push(...new Matrix4().multiplyMatrices(offset, new Matrix4().fromArray(object.matrix)).elements)
  }
  const geometry =
    references.length === 0
      ? createEmptyGeoState(`${name} Collection`)
      : createInstanceGeometry(
          `${name} Collection`,
          Float32Array.from(transforms),
          Uint32Array.from(references.map((_, index) => index)),
          references.map((reference, index) => ({ key: `${name}:${index}`, geometry: reference })),
        )
  geometry.metadata.name = name
  cache.set(name, geometry)
  return geometry
}

export function identityMatrix() {
  return IDENTITY.slice()
}

/** Blender's camera projection (BKE_camera_params_compute_viewplane + compute_matrix). */
export function cameraProjection(scene: SceneDescriptor | null, camera: SceneCameraPayload): number[] {
  const winx = scene?.resolution_x ?? 1920
  const winy = scene?.resolution_y ?? 1080
  const aspx = scene?.pixel_aspect_x ?? 1
  const aspy = scene?.pixel_aspect_y ?? 1
  const isOrtho = camera.type === "ORTHO"
  const lens = Math.max(camera.lens, 1e-9)
  const orthoScale = Math.max(camera.ortho_scale, 1e-9)
  const clipStart = camera.clip_start
  const clipEnd = Math.max(camera.clip_end, clipStart + 1e-3)
  const ycor = aspy / aspx
  let pixsize: number
  if (isOrtho) {
    pixsize = orthoScale
  } else {
    const sensorSize = camera.sensor_fit === "VERTICAL" ? camera.sensor_height : camera.sensor_width
    pixsize = (sensorSize * clipStart) / lens
  }
  let fit = camera.sensor_fit
  if (fit === "AUTO") {
    fit = aspx * winx >= aspy * winy ? "HORIZONTAL" : "VERTICAL"
  }
  const viewfac = fit === "HORIZONTAL" ? winx : ycor * winy
  pixsize /= viewfac
  const dx = camera.shift_x * viewfac
  const dy = camera.shift_y * viewfac
  const xmin = (-0.5 * winx + dx) * pixsize
  const xmax = (0.5 * winx + dx) * pixsize
  const ymin = (-0.5 * ycor * winy + dy) * pixsize
  const ymax = (0.5 * ycor * winy + dy) * pixsize
  const m = new Array<number>(16).fill(0)
  const set = (col: number, row: number, value: number) => {
    m[col * 4 + row] = value
  }
  if (isOrtho) {
    set(0, 0, 2 / (xmax - xmin))
    set(3, 0, -(xmax + xmin) / (xmax - xmin))
    set(1, 1, 2 / (ymax - ymin))
    set(3, 1, -(ymax + ymin) / (ymax - ymin))
    set(2, 2, -2 / (clipEnd - clipStart))
    set(3, 2, -(clipEnd + clipStart) / (clipEnd - clipStart))
    set(3, 3, 1)
  } else {
    set(0, 0, (clipStart * 2) / (xmax - xmin))
    set(1, 1, (clipStart * 2) / (ymax - ymin))
    set(2, 0, (xmax + xmin) / (xmax - xmin))
    set(2, 1, (ymax + ymin) / (ymax - ymin))
    set(2, 2, -(clipEnd + clipStart) / (clipEnd - clipStart))
    set(2, 3, -1)
    set(3, 2, (-2 * clipStart * clipEnd) / (clipEnd - clipStart))
  }
  return m
}
