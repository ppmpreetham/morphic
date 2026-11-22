import { createEmptyGeoState, createPointsGeometry, ensureAttribute } from "../geo"
import { createField, floatField, namedAttributeField, type Field } from "../fields"
import {
  emptyFieldContext,
  evaluateFieldArray,
  readBoolField,
  readFloatField,
  readGeometry,
  readInput,
  readOutput,
  readStringValue,
  readVec3Field,
  type NodeContext,
} from "../context"
import { buildMesh, componentShell, cornerTriangles, geometryComponents } from "../mesh"
import type { BlenderNode, GeoState, Vec3 } from "../types"
import { createMatrixValue, type RuntimeValue } from "../values"
import {
  affineToColumnMajor,
  applyAffine,
  boxSample,
  pointSample,
  quadraticSample,
  channelsForType,
  copyGrid,
  createVolumeGrid,
  emptyGrid,
  invertAffine,
  isVolumeGrid,
  postScale,
  postTranslate,
  scaleAffine,
  voxelSizeOf,
  voxelSizeValid,
  type VolumeGrid,
  type VolumeGridType,
} from "../volume/grid"
import { particlesToLevelSet, scaleActiveValues, sdfToFogVolume } from "../volume/levelSetUtil"
import { meshToVolume } from "../volume/meshToVolume"
import { LEAF_SIZE, LeafNode, VdbTree } from "../volume/tree"
import { createVolumeGeometry, volumeGridsOf } from "../volume/volumeGeometry"
import { volumeToMesh } from "../volume/volumeToMesh"
import {
  csgDifference,
  csgIntersection,
  csgUnion,
  levelSetFilter,
  levelSetOffset,
  resampleGrid,
} from "../volume/levelSetOps"
import { distributeGridDensityRandom, distributeGridDensityGrid, gridToPoints } from "../volume/distribute"
import { gridOperator } from "../volume/gridOperators"
import { advectGrid, type AdvectLimiter, type AdvectScheme } from "../volume/advect"

const ADVECT_SCHEMES: Record<string, AdvectScheme> = {
  SEMI: "SEMI", SEMI_LAGRANGIAN: "SEMI", MID: "MID", MIDPOINT: "MID", RK3: "RK3", RUNGE_KUTTA_3: "RK3",
  RK4: "RK4", RUNGE_KUTTA_4: "RK4", MAC: "MAC", MACCORMACK: "MAC", BFECC: "BFECC",
}
const ADVECT_LIMITERS: Record<string, AdvectLimiter> = { NONE: "NONE", CLAMP: "CLAMP", REVERT: "REVERT" }
import { registerNode } from "./registry"

const f = Math.fround
const FLOAT_GRID_TYPES: Record<string, VolumeGridType> = {
  FLOAT: "FLOAT",
  INT: "INT",
  BOOLEAN: "BOOLEAN",
  FLOAT_VECTOR: "VECTOR",
  VECTOR: "VECTOR",
  VECTOR_FLOAT: "VECTOR",
  MASK: "MASK",
}

function gridTypeOf(dataType: unknown): VolumeGridType {
  return FLOAT_GRID_TYPES[String(dataType ?? "FLOAT")] ?? "FLOAT"
}

function scalar(ctx: NodeContext, node: BlenderNode, socket: string) {
  return readFloatField(ctx, node, socket).evaluate(0, emptyFieldContext()) as number
}

function vector(ctx: NodeContext, node: BlenderNode, socket: string) {
  return readVec3Field(ctx, node, socket).evaluate(0, emptyFieldContext()) as Vec3
}

/** Reads a grid socket (null = empty / unlinked grid). */
export function readGrid(ctx: NodeContext, node: BlenderNode, socketId: string): VolumeGrid | null {
  const socket = readInput(node, socketId)
  const link = socket?.links[0]
  if (!link) return null
  const value = ctx.evaluateOutput(link.node, link.socket)
  return isVolumeGrid(value) ? value : null
}

function readGrids(ctx: NodeContext, node: BlenderNode, socketId: string): VolumeGrid[] {
  const socket = node.inputs.find((input) => input.identifier === socketId && input.enabled !== false) ?? readInput(node, socketId)
  const out: VolumeGrid[] = []
  for (const link of socket?.links ?? []) {
    const value = ctx.evaluateOutput(link.node, link.socket)
    if (isVolumeGrid(value)) out.push(value)
  }
  return out
}

function emptyGridOutput(node: BlenderNode, socketId: string): RuntimeValue {
  const socket = readOutput(node, socketId)
  if (socket?.type === "GEOMETRY") return createEmptyGeoState(`${node.name} Empty`)
  const type: VolumeGridType = socket?.type === "VECTOR" ? "VECTOR" : socket?.type === "INT" ? "INT" : socket?.type === "BOOLEAN" ? "BOOLEAN" : "FLOAT"
  return emptyGrid(type)
}

/** Mesh component of a geometry (also inside a component shell). */
function meshOf(state: GeoState): GeoState | null {
  for (const component of geometryComponents(state)) if (component.kind === "mesh") return component
  return null
}

function replaceComponent(state: GeoState, kind: GeoState["kind"], replacement: GeoState | null): GeoState {
  const others = geometryComponents(state).filter((component) => component.kind !== kind)
  const parts = replacement ? [...others, replacement] : others
  if (parts.length === 0) return createEmptyGeoState(state.label)
  if (parts.length === 1) return parts[0]
  return componentShell(state.label, parts)
}

function positionsOf(state: GeoState): Float32Array {
  const attribute = state.domains.point.attributes.position
  const out = new Float32Array(state.domains.point.count * 3)
  if (attribute) out.set(attribute.data.subarray(0, out.length))
  return out
}

function meshTriangles(mesh: GeoState) {
  const { tris } = cornerTriangles(mesh)
  const cornerVerts = mesh.topology?.cornerPointIndices ?? new Uint32Array(0)
  const out = new Uint32Array(tris.length)
  for (let i = 0; i < tris.length; i += 1) out[i] = cornerVerts[tris[i]]
  return out
}

function meshBounds(positions: Float32Array) {
  const min = [Infinity, Infinity, Infinity]
  const max = [-Infinity, -Infinity, -Infinity]
  for (let i = 0; i < positions.length; i += 3) {
    for (let a = 0; a < 3; a += 1) {
      min[a] = Math.min(min[a], positions[i + a])
      max[a] = Math.max(max[a], positions[i + a])
    }
  }
  return { min, max }
}

/** geometry::mesh_to_density_grid_impl. */
function meshToDensityTree(mesh: GeoState, voxelSize: number, interiorBandWidth: number, density: number): VolumeGrid | null {
  const voxel = f(voxelSize)
  if (!voxelSizeValid([voxel, voxel, voxel])) return null
  const positions = positionsOf(mesh)
  const scale = f(1 / voxel)
  const points = new Float32Array(positions.length)
  for (let i = 0; i < positions.length; i += 1) points[i] = f(positions[i] * scale)
  const interior = Math.max(1, f(f(interiorBandWidth) / voxel))
  const sdf = meshToVolume({ points, triangles: meshTriangles(mesh) }, voxel, 1, interior)
  const tree = sdfToFogVolume(sdf)
  if (f(density) !== 1) scaleActiveValues(tree, density)
  return createVolumeGrid({ name: "", type: "FLOAT", gridClass: "FOG_VOLUME", tree, transform: scaleAffine(voxel) })
}

/** geometry::mesh_to_sdf_grid. */
function meshToSdfGrid(mesh: GeoState, voxelSize: number, halfBandWidth: number): VolumeGrid | null {
  const voxel = f(voxelSize)
  if (!voxelSizeValid([voxel, voxel, voxel]) || halfBandWidth <= 0) return null
  const positions = positionsOf(mesh)
  const inv = 1 / voxel
  const points = new Float32Array(positions.length)
  for (let i = 0; i < positions.length; i += 1) points[i] = f(positions[i] * inv)
  const tree = meshToVolume({ points, triangles: meshTriangles(mesh) }, voxel, halfBandWidth, halfBandWidth)
  return createVolumeGrid({ type: "FLOAT", gridClass: "LEVEL_SET", tree, transform: scaleAffine(voxel) })
}

/** Point positions and evaluated radii of the mesh, point cloud and curve components. */
function gatherPoints(ctx: NodeContext, node: BlenderNode, state: GeoState, radiusSocket: string) {
  const positions: number[] = []
  const radii: number[] = []
  const field = readFloatField(ctx, node, radiusSocket)
  for (const kind of ["mesh", "points", "curve"] as const) {
    const component = geometryComponents(state).find((c) => c.kind === kind)
    if (!component) continue
    const count = component.domains.point.count
    const pos = positionsOf(component)
    for (let i = 0; i < pos.length; i += 1) positions.push(pos[i])
    const values = evaluateFieldArray(field, count, component, "point") as number[]
    for (const v of values) radii.push(f(Number(v)))
  }
  return { positions, radii }
}

/** geometry::points_to_sdf_grid_impl. */
function pointsToSdfTree(positions: number[], radii: number[], voxelSize: number): VolumeGrid | null {
  const voxel = f(voxelSize)
  if (!voxelSizeValid([voxel, voxel, voxel])) return null
  const inv = f(1 / voxel)
  const p = new Float64Array(positions.length)
  for (let i = 0; i < positions.length; i += 1) p[i] = f(positions[i] * inv)
  const r = new Float64Array(radii.length)
  for (let i = 0; i < radii.length; i += 1) r[i] = f(radii[i] * inv)
  const tree = particlesToLevelSet(p, r)
  return createVolumeGrid({ type: "FLOAT", gridClass: "LEVEL_SET", tree, transform: scaleAffine(voxel) })
}

function meshFromVolumeData(label: string, parts: Array<{ points: Float32Array; quads: Uint32Array; triangles: Uint32Array }>) {
  const positions: number[] = []
  const faceSizes: number[] = []
  const cornerVerts: number[] = []
  let vertOffset = 0
  for (const part of parts) {
    for (let i = 0; i < part.points.length; i += 1) positions.push(part.points[i])
    for (let i = 0; i < part.triangles.length; i += 3) {
      faceSizes.push(3)
      for (let j = 0; j < 3; j += 1) cornerVerts.push(vertOffset + part.triangles[i + 2 - j])
    }
    for (let i = 0; i < part.quads.length; i += 4) {
      faceSizes.push(4)
      for (let j = 0; j < 4; j += 1) cornerVerts.push(vertOffset + part.quads[i + 3 - j])
    }
    vertOffset += part.points.length / 3
  }
  if (positions.length === 0) return null
  return buildMesh(label, { positions, faceSizes, cornerVerts })
}

function resolutionMode(node: BlenderNode, fallback: string) {
  const raw = String((node as Record<string, unknown>).resolution_mode ?? fallback).toUpperCase()
  if (raw.includes("SIZE")) return "SIZE"
  if (raw.includes("AMOUNT")) return "AMOUNT"
  return "GRID"
}

/** bke::volume_to_mesh_data for one grid with a resolution setting. */
function gridToMeshData(grid: VolumeGrid, mode: string, setting: number, threshold: number, adaptivity: number) {
  if (grid.type === "VECTOR") return null
  let source = grid
  if (mode !== "GRID") {
    const vs = voxelSizeOf(grid.transform)
    const current = f(Math.max(f(vs[0]), f(vs[1]), f(vs[2])))
    let desired: number | null = null
    if (mode === "SIZE") {
      desired = setting
    } else {
      const bbox = grid.tree.evalActiveVoxelBoundingBox()
      if (bbox) {
        const corners = [applyAffine(grid.transform, bbox.min[0], bbox.min[1], bbox.min[2]), applyAffine(grid.transform, bbox.max[0], bbox.max[1], bbox.max[2])]
        const extents = [0, 1, 2].map((a) => Math.abs(corners[1][a] - corners[0][a]))
        const maxExtent = f(Math.max(...extents))
        if (maxExtent !== 0) desired = f(maxExtent / setting)
      }
    }
    if (desired === null) return null
    const factor = f(current / desired)
    source = resampleGrid(grid, factor)
  }
  return volumeToMesh(source, threshold, adaptivity)
}

function storeGrid(volumeGeometry: GeoState, name: string, grid: VolumeGrid): GeoState {
  const existing = volumeGridsOf(volumeGeometry)
  const index = existing.findIndex((g) => g.name === name)
  const grids = existing.slice()
  if (index >= 0) grids.splice(index, 1)
  grids.push(copyGrid(grid, { name, tree: grid.tree }))
  return replaceComponent(volumeGeometry, "volume", createVolumeGeometry(volumeGeometry.label, grids))
}

/** Blender's Volume Cube: evaluates the density field on a dense lattice (copyFromDense). */
function volumeCube(ctx: NodeContext, node: BlenderNode): GeoState {
  const min = vector(ctx, node, "Min").map(f) as Vec3
  const max = vector(ctx, node, "Max").map(f) as Vec3
  const res = [Math.trunc(scalar(ctx, node, "Resolution X")), Math.trunc(scalar(ctx, node, "Resolution Y")), Math.trunc(scalar(ctx, node, "Resolution Z"))]
  if (res[0] < 2 || res[1] < 2 || res[2] < 2) return createEmptyGeoState(node.name)
  if (min[0] === max[0] || min[1] === max[1] || min[2] === max[2]) return createEmptyGeoState(node.name)
  const scaleFac: Vec3 = [(max[0] - min[0]) / (res[0] - 1), (max[1] - min[1]) / (res[1] - 1), (max[2] - min[2]) / (res[2] - 1)]
  if (!voxelSizeValid(scaleFac.map(f) as Vec3)) return createEmptyGeoState(node.name)
  const count = res[0] * res[1] * res[2]
  const positions = new Float32Array(count * 3)
  const map = (x: number, inMax: number, outMin: number, outMax: number) => f(f(f(x * f(outMax - outMin)) / inMax) + outMin)
  let index = 0
  for (let x = 0; x < res[0]; x += 1) {
    const px = map(x, res[0] - 1, min[0], max[0])
    for (let y = 0; y < res[1]; y += 1) {
      const py = map(y, res[1] - 1, min[1], max[1])
      for (let z = 0; z < res[2]; z += 1) {
        positions[index * 3] = px
        positions[index * 3 + 1] = py
        positions[index * 3 + 2] = map(z, res[2] - 1, min[2], max[2])
        index += 1
      }
    }
  }
  const points = createPointsGeometry("Volume Cube Lattice", count, positions, new Float32Array(count))
  const field = readFloatField(ctx, node, "Density")
  const densities = evaluateFieldArray(field, count, points, "point") as number[]
  const background = f(scalar(ctx, node, "Background"))
  const tree = new VdbTree(background)
  const valueAt = (x: number, y: number, z: number) => f(Number(densities[x * res[1] * res[2] + y * res[2] + z]))
  for (let bx = 0; bx < res[0]; bx = (bx & ~7) + 8) {
    for (let by = 0; by < res[1]; by = (by & ~7) + 8) {
      for (let bz = 0; bz < res[2]; bz = (bz & ~7) + 8) {
        const leaf = new LeafNode([bx & ~7, by & ~7, bz & ~7], 1, [background], false)
        const ex = Math.min(res[0] - 1, (bx & ~7) + 7)
        const ey = Math.min(res[1] - 1, (by & ~7) + 7)
        const ez = Math.min(res[2] - 1, (bz & ~7) + 7)
        for (let x = bx; x <= ex; x += 1) {
          for (let y = by; y <= ey; y += 1) {
            for (let z = bz; z <= ez; z += 1) {
              const v = valueAt(x, y, z)
              const offset = LeafNode.offset(x, y, z)
              if (v === background) {
                leaf.values[offset] = background
                leaf.mask[offset] = 0
              } else {
                leaf.values[offset] = v
                leaf.mask[offset] = 1
              }
            }
          }
        }
        let constant = true
        for (let i = 1; i < LEAF_SIZE && constant; i += 1) {
          if (leaf.mask[i] !== leaf.mask[0] || leaf.values[i] !== leaf.values[0]) constant = false
        }
        if (!constant) tree.addLeaf(leaf)
        else if (leaf.mask[0]) tree.addTile(1, leaf.origin[0], leaf.origin[1], leaf.origin[2], leaf.values[0], true)
      }
    }
  }
  const transform = postTranslate(postScale(scaleAffine(1), scaleFac), [min[0], min[1], min[2]])
  const grid = createVolumeGrid({ name: "density", type: "FLOAT", gridClass: "FOG_VOLUME", tree, transform })
  return createVolumeGeometry(node.name, [grid])
}

export function registerGridNodes() {
  const register = registerNode

  register("VOLUME_CUBE", (ctx, node) => volumeCube(ctx, node))

  register("MESH_TO_VOLUME", (ctx, node) => {
    const input = readGeometry(ctx, node, "Mesh")
    const mesh = meshOf(input)
    if (!mesh) return input
    const density = f(scalar(ctx, node, "Density"))
    const interior = f(scalar(ctx, node, "Interior Band Width"))
    let voxelSize: number
    if (resolutionMode(node, "AMOUNT") === "SIZE") {
      voxelSize = f(scalar(ctx, node, "Voxel Size"))
      if (voxelSize <= 0) return replaceComponent(input, "mesh", null)
    } else {
      const amount = f(scalar(ctx, node, "Voxel Amount"))
      if (amount <= 0) return replaceComponent(input, "mesh", null)
      const positions = positionsOf(mesh)
      const bounds = meshBounds(positions)
      const diagonal = f(Math.hypot(f(bounds.max[0] - bounds.min[0]), f(bounds.max[1] - bounds.min[1]), f(bounds.max[2] - bounds.min[2])))
      voxelSize = f(diagonal / Math.max(1, amount))
    }
    if (mesh.domains.point.count === 0 || mesh.domains.face.count === 0) return createEmptyGeoState(node.name)
    const grid = meshToDensityTree(mesh, voxelSize, interior, density)
    if (!grid) return createEmptyGeoState(node.name)
    grid.name = "density"
    return createVolumeGeometry(node.name, [grid])
  })

  register("MESH_TO_DENSITY_GRID", (ctx, node) => {
    const mesh = meshOf(readGeometry(ctx, node, "Mesh"))
    if (!mesh || mesh.domains.face.count === 0) return emptyGrid("FLOAT")
    const grid = meshToDensityTree(mesh, scalar(ctx, node, "Voxel Size"), scalar(ctx, node, "Gradient Width"), scalar(ctx, node, "Density"))
    return grid ?? emptyGrid("FLOAT")
  })

  register("MESH_TO_SDF_GRID", (ctx, node) => {
    const mesh = meshOf(readGeometry(ctx, node, "Mesh"))
    if (!mesh || mesh.domains.face.count === 0) return emptyGrid("FLOAT")
    const band = Math.max(1, Math.trunc(scalar(ctx, node, "Band Width")))
    return meshToSdfGrid(mesh, scalar(ctx, node, "Voxel Size"), band) ?? emptyGrid("FLOAT")
  })

  register("POINTS_TO_SDF_GRID", (ctx, node) => {
    const { positions, radii } = gatherPoints(ctx, node, readGeometry(ctx, node, "Points"), "Radius")
    if (radii.length === 0) return emptyGrid("FLOAT")
    return pointsToSdfTree(positions, radii, scalar(ctx, node, "Voxel Size")) ?? emptyGrid("FLOAT")
  })

  register("POINTS_TO_VOLUME", (ctx, node) => {
    const input = readGeometry(ctx, node, "Points")
    const { positions, radii } = gatherPoints(ctx, node, input, "Radius")
    if (radii.length === 0) return input
    let voxelSize = 0
    if (resolutionMode(node, "AMOUNT") === "SIZE") {
      voxelSize = f(scalar(ctx, node, "Voxel Size"))
    } else {
      const amount = f(scalar(ctx, node, "Voxel Amount"))
      const maxRadius = Math.max(...radii)
      if (amount > 1) {
        const bounds = meshBounds(Float32Array.from(positions))
        const diagonal = f(Math.hypot(f(bounds.max[0] - bounds.min[0]), f(bounds.max[1] - bounds.min[1]), f(bounds.max[2] - bounds.min[2])))
        voxelSize = f(f(diagonal + f(2 * maxRadius)) / amount)
      }
    }
    if (!voxelSizeValid([voxelSize, voxelSize, voxelSize])) return input
    const sdf = pointsToSdfTree(positions, radii, voxelSize)!
    const tree = sdfToFogVolume(sdf.tree)
    scaleActiveValues(tree, scalar(ctx, node, "Density"))
    const grid = createVolumeGrid({ name: "density", type: "FLOAT", gridClass: "FOG_VOLUME", tree, transform: sdf.transform })
    return createVolumeGeometry(node.name, [grid])
  })

  register("VOLUME_TO_MESH", (ctx, node) => {
    const input = readGeometry(ctx, node, "Volume")
    const grids = volumeGridsOf(input)
    const mode = resolutionMode(node, "GRID")
    const setting = mode === "SIZE" ? Math.max(0, scalar(ctx, node, "Voxel Size")) : Math.max(0, scalar(ctx, node, "Voxel Amount"))
    let mesh: GeoState | null = null
    if (grids.length > 0 && !(mode !== "GRID" && setting <= 0)) {
      const threshold = scalar(ctx, node, "Threshold")
      const adaptivity = scalar(ctx, node, "Adaptivity")
      const parts = grids
        .map((grid) => gridToMeshData(grid, mode, f(setting), threshold, adaptivity))
        .filter((part): part is NonNullable<typeof part> => part !== null)
      mesh = meshFromVolumeData(node.name, parts)
    }
    const meshComponent = mesh
    return meshComponent ?? createEmptyGeoState(node.name)
  })

  register("GRID_TO_MESH", (ctx, node) => {
    const grid = readGrid(ctx, node, "Grid")
    if (!grid) return createEmptyGeoState(node.name)
    const data = volumeToMesh(grid, scalar(ctx, node, "Threshold"), scalar(ctx, node, "Adaptivity"))
    return meshFromVolumeData(node.name, [data]) ?? createEmptyGeoState(node.name)
  })

  register("STORE_NAMED_GRID", (ctx, node) => {
    const geometry = readGeometry(ctx, node, "Volume")
    const name = readStringValue(ctx, node, "Name")
    const grid = readGrid(ctx, node, "Grid")
    const base = volumeGridsOf(geometry).length > 0 || geometry.kind === "volume" ? geometry : replaceComponent(geometry, "volume", createVolumeGeometry(node.name, []))
    if (!grid) return base
    return storeGrid(base, name, grid)
  })

  register("GET_NAMED_GRID", (ctx, node, socketId) => {
    const geometry = readGeometry(ctx, node, "Volume")
    const name = readStringValue(ctx, node, "Name")
    const remove = readBoolField(ctx, node, "Remove").evaluate(0, emptyFieldContext()) as boolean
    const grids = volumeGridsOf(geometry)
    const index = grids.findIndex((g) => g.name === name)
    const wanted = gridTypeOf(node.data_type)
    if (socketId === "Volume") {
      if (index < 0 || !remove) return geometry
      const rest = grids.slice()
      rest.splice(index, 1)
      return replaceComponent(geometry, "volume", createVolumeGeometry(geometry.label, rest))
    }
    if (index < 0) return emptyGrid(wanted)
    return convertGridType(grids[index], wanted)
  })

  register("GRID_INFO", (ctx, node, socketId) => {
    const grid = readGrid(ctx, node, "Grid")
    if (socketId === "Transform") {
      return createMatrixValue(`${node.name} Transform`, grid ? affineToColumnMajor(grid.transform) : affineToColumnMajor(scaleAffine(1)))
    }
    const type = gridTypeOf(node.data_type)
    if (!grid) return type === "VECTOR" ? createField("bg", "vec3", () => [0, 0, 0] as Vec3) : floatField(0)
    const bg = grid.tree.background
    if (type === "VECTOR") return createField("Background", "vec3", () => [bg[0], bg[1] ?? 0, bg[2] ?? 0] as Vec3)
    return floatField(bg[0])
  })

  register("SDF_GRID_BOOLEAN", (ctx, node) => {
    const operation = String(node.operation ?? "DIFFERENCE").toUpperCase()
    if (operation === "DIFFERENCE") {
      const base = readGrid(ctx, node, "Grid 1")
      if (!base) return emptyGrid("FLOAT")
      let result = copyGrid(base)
      for (const other of readGrids(ctx, node, "Grid 2")) result = csgDifference(result, other)
      return result
    }
    const grids = readGrids(ctx, node, "Grid")
    if (grids.length === 0) return emptyGrid("FLOAT")
    let result = copyGrid(grids[0])
    for (const other of grids.slice(1)) result = operation === "UNION" ? csgUnion(result, other) : csgIntersection(result, other)
    return result
  })

  register("SDF_GRID_OFFSET", (ctx, node) => {
    const grid = readGrid(ctx, node, "Grid")
    if (!grid) return emptyGrid("FLOAT")
    return levelSetOffset(grid, scalar(ctx, node, "Distance"))
  })

  const sdfFilter = (kind: "fillet" | "mean" | "median" | "laplacian" | "meanCurvature") => (ctx: NodeContext, node: BlenderNode) => {
    const grid = readGrid(ctx, node, "Grid")
    if (!grid) return emptyGrid("FLOAT")
    const iterations = Math.trunc(scalar(ctx, node, "Iterations"))
    const width = readInput(node, "Width") ? Math.trunc(scalar(ctx, node, "Width")) : 1
    return levelSetFilter(grid, kind, iterations, width)
  }
  register("SDF_GRID_FILLET", sdfFilter("fillet"))
  register("SDF_GRID_MEAN", sdfFilter("mean"))
  register("SDF_GRID_MEDIAN", sdfFilter("median"))
  register("SDF_GRID_LAPLACIAN", sdfFilter("laplacian"))
  register("SDF_GRID_MEAN_CURVATURE", sdfFilter("meanCurvature"))

  register("DISTRIBUTE_POINTS_IN_VOLUME", (ctx, node) => {
    const input = readGeometry(ctx, node, "Volume")
    const grids = volumeGridsOf(input).filter((grid) => grid.type === "FLOAT")
    const mode = String(node.mode ?? "DENSITY_RANDOM").toUpperCase()
    const positions: number[] = []
    for (const grid of grids) {
      if (mode.includes("GRID")) {
        positions.push(...distributeGridDensityGrid(grid, vector(ctx, node, "Spacing"), scalar(ctx, node, "Threshold")))
      } else {
        positions.push(...distributeGridDensityRandom(grid, scalar(ctx, node, "Density"), Math.trunc(scalar(ctx, node, "Seed"))))
      }
    }
    return createPointsGeometry(node.name, positions.length / 3, Float32Array.from(positions), new Float32Array(positions.length / 3).fill(0.05))
  })

  register("DISTRIBUTE_POINTS_IN_GRID", (ctx, node) => {
    const grid = readGrid(ctx, node, "Grid")
    if (!grid) return createEmptyGeoState(node.name)
    const mode = String(node.mode ?? "DENSITY_RANDOM").toUpperCase()
    const positions = mode.includes("GRID")
      ? distributeGridDensityGrid(grid, vector(ctx, node, "Spacing"), scalar(ctx, node, "Threshold"))
      : distributeGridDensityRandom(grid, scalar(ctx, node, "Density"), Math.trunc(scalar(ctx, node, "Seed")))
    return createPointsGeometry(node.name, positions.length / 3, Float32Array.from(positions), new Float32Array(positions.length / 3).fill(0.05))
  })

  register("GRID_TO_POINTS", (ctx, node, socketId) => {
    const grid = readGrid(ctx, node, "Grid")
    const key = (name: string) => `__anon:${ctx.treeStack.join("/")}/${node.name}:${name}`
    if (socketId !== "Points") {
      const kinds: Record<string, "float" | "vec3" | "bool"> = { X: "float", Y: "float", Z: "float", "Is Tile": "bool", Extent: "float" }
      const kind = kinds[socketId] ?? (gridTypeOf(node.data_type) === "VECTOR" ? "vec3" : gridTypeOf(node.data_type) === "BOOLEAN" ? "bool" : "float")
      const fallback = kind === "vec3" ? createField("0", "vec3", () => [0, 0, 0] as Vec3) : kind === "bool" ? createField("false", "bool", () => false) : floatField(0)
      return namedAttributeField(key(socketId), fallback) as RuntimeValue
    }
    if (!grid) return createEmptyGeoState(node.name)
    const data = gridToPoints(grid)
    const count = data.positions.length / 3
    const state = createPointsGeometry(node.name, count, Float32Array.from(data.positions), new Float32Array(count))
    delete state.domains.point.attributes.radius
    const channels = grid.tree.channels
    ensureAttribute(state, "point", key("Value"), channels === 3 ? "vec3" : grid.type === "INT" ? "int" : grid.type === "BOOLEAN" ? "bool" : "float").data.set(data.values)
    ensureAttribute(state, "point", key("X"), "int").data.set(data.x)
    ensureAttribute(state, "point", key("Y"), "int").data.set(data.y)
    ensureAttribute(state, "point", key("Z"), "int").data.set(data.z)
    ensureAttribute(state, "point", key("Is Tile"), "bool").data.set(data.isTile)
    ensureAttribute(state, "point", key("Extent"), "int").data.set(data.extent)
    return state
  })

  register("SAMPLE_GRID", (ctx, node) => {
    const grid = readGrid(ctx, node, "Grid")
    const position = readVec3Field(ctx, node, "Position")
    const type = gridTypeOf(node.data_type)
    if (!grid) return type === "VECTOR" ? createField("Sample Grid", "vec3", () => [0, 0, 0] as Vec3) : floatField(0)
    const inverse = invertAffine(grid.transform)
    const mode = String(node.interpolation ?? "TRILINEAR").toUpperCase()
    const sampler = grid.type === "BOOLEAN" || mode.startsWith("NEAREST") ? pointSample : mode.includes("QUADRATIC") ? quadraticSample : boxSample
    const indexOf = (index: number, context: Parameters<Field<Vec3>["evaluate"]>[1]) => {
      const p = (position.evaluate(index, context) as Vec3).map(f)
      return applyAffine(inverse, p[0], p[1], p[2])
    }
    if (grid.tree.channels === 3) {
      return createField("Sample Grid", "vec3", (index, context) => {
        const ijk = indexOf(index, context)
        return [0, 1, 2].map((c) => sampler(grid.tree, ijk[0], ijk[1], ijk[2], c)) as Vec3
      }) as RuntimeValue
    }
    return createField("Sample Grid", "float", (index, context) => {
      const ijk = indexOf(index, context)
      const v = sampler(grid.tree, ijk[0], ijk[1], ijk[2])
      return grid.type === "INT" ? Math.trunc(v) : v
    }) as RuntimeValue
  })

  register("SAMPLE_GRID_INDEX", (ctx, node) => {
    const grid = readGrid(ctx, node, "Grid")
    const x = readFloatField(ctx, node, "X")
    const y = readFloatField(ctx, node, "Y")
    const z = readFloatField(ctx, node, "Z")
    if (!grid) return floatField(0)
    return createField("Sample Grid Index", "float", (index, context) =>
      grid.tree.getValue(Math.trunc(x.evaluate(index, context)), Math.trunc(y.evaluate(index, context)), Math.trunc(z.evaluate(index, context))),
    ) as RuntimeValue
  })

  register(["GRID_MEAN", "GRID_MEDIAN", "GRID_LAPLACIAN", "GRID_GRADIENT", "GRID_CURL", "GRID_DIVERGENCE", "GRID_CLIP", "GRID_PRUNE", "GRID_VOXYLIZE", "GeometryNodeGridDilateAndErode", "GeometryNodeSetGridBackground", "GeometryNodeSetGridTransform"], (ctx, node, socketId) => {
    const grid = readGrid(ctx, node, "Grid")
    if (!grid) return emptyGridOutput(node, socketId)
    return gridOperator(ctx, node, socketId, grid)
  })

  register("GRID_ADVECT", (ctx, node, socketId) => {
    const grid = readGrid(ctx, node, "Grid")
    if (!grid) return emptyGridOutput(node, socketId)
    const velocity = readGrid(ctx, node, "Velocity")
    if (!velocity || velocity.type !== "VECTOR") return grid
    if (grid.type !== "FLOAT" && grid.type !== "INT" && grid.type !== "VECTOR") return emptyGridOutput(node, socketId)
    const size = voxelSizeOf(grid.transform)
    // GridBase::hasUniformVoxels (isApproxEqual with the default double tolerance).
    if (Math.abs(size[0] - size[1]) > 1e-8 * Math.max(1, Math.abs(size[0])) || Math.abs(size[0] - size[2]) > 1e-8 * Math.max(1, Math.abs(size[0]))) return grid
    const record = node as unknown as Record<string, unknown>
    return advectGrid(grid, velocity, {
      timeStep: scalar(ctx, node, "Time Step"),
      scheme: ADVECT_SCHEMES[String(record.integration_scheme ?? "RUNGE_KUTTA_3")] ?? "RK3",
      limiter: ADVECT_LIMITERS[String(record.limiter ?? "CLAMP")] ?? "CLAMP",
    })
  })

  register("INPUT_VOXEL_INDEX", (_ctx, _node, socketId) => {
    const name = VOXEL_ATTRIBUTES[socketId]
    if (!name) return floatField(0)
    return namedAttributeField(name, socketId === "Is Tile" ? createField("false", "bool", () => false) : floatField(0)) as RuntimeValue
  })

  register("FIELD_TO_GRID", (ctx, node, socketId) => fieldToGrid(ctx, node, socketId))

  // node_geo_cube_grid_topology.cc: a boolean grid, denseFill'ed (always leaf voxels, no tiles)
  // over [Min, Min + Resolution - 1], scaled so the voxels span Bounds Min..Bounds Max.
  register("CUBE_GRID_TOPOLOGY", (ctx, node) => {
    const gridMin = ["Min X", "Min Y", "Min Z"].map((s) => Math.trunc(scalar(ctx, node, s)))
    const res = ["Resolution X", "Resolution Y", "Resolution Z"].map((s) => Math.trunc(scalar(ctx, node, s)))
    const boundsMin = vector(ctx, node, "Bounds Min").map(f) as Vec3
    const boundsMax = vector(ctx, node, "Bounds Max").map(f) as Vec3
    if (res.some((r) => r <= 0)) return emptyGrid("BOOLEAN")
    if (boundsMin.some((v, k) => v >= boundsMax[k])) return emptyGrid("BOOLEAN")
    const scaleFac = [0, 1, 2].map((k) => f(boundsMax[k] - boundsMin[k]) / res[k]) as Vec3
    if (!voxelSizeValid(scaleFac.map(f) as Vec3)) return emptyGrid("BOOLEAN")
    const tree = new VdbTree(0)
    const max = [0, 1, 2].map((k) => gridMin[k] + res[k] - 1)
    for (let bx = gridMin[0] & ~7; bx <= max[0]; bx += 8) {
      for (let by = gridMin[1] & ~7; by <= max[1]; by += 8) {
        for (let bz = gridMin[2] & ~7; bz <= max[2]; bz += 8) {
          const leaf = new LeafNode([bx, by, bz], 1, [0], false)
          for (let x = Math.max(bx, gridMin[0]); x <= Math.min(bx + 7, max[0]); x += 1) {
            for (let y = Math.max(by, gridMin[1]); y <= Math.min(by + 7, max[1]); y += 1) {
              for (let z = Math.max(bz, gridMin[2]); z <= Math.min(bz + 7, max[2]); z += 1) {
                const offset = LeafNode.offset(x, y, z)
                leaf.values[offset] = 1
                leaf.mask[offset] = 1
              }
            }
          }
          tree.addLeaf(leaf)
        }
      }
    }
    const translation = [0, 1, 2].map((k) => boundsMin[k] - scaleFac[k] * gridMin[k]) as [number, number, number]
    const transform = postTranslate(postScale(scaleAffine(1), scaleFac), translation)
    return createVolumeGrid({ name: "", type: "BOOLEAN", gridClass: "UNKNOWN", tree, transform }) as RuntimeValue
  })

}

/** Hidden voxel-context attributes read by the Voxel Index node (VoxelFieldContext / TilesFieldContext). */
const VOXEL_ATTRIBUTES: Record<string, string> = {
  X: "__voxel:x",
  Y: "__voxel:y",
  Z: "__voxel:z",
  "Is Tile": "__voxel:is_tile",
  "Extent X": "__voxel:extent_x",
  "Extent Y": "__voxel:extent_y",
  "Extent Z": "__voxel:extent_z",
}

interface VoxelSample {
  x: number
  y: number
  z: number
  dim: number
  tile: boolean
  position: [number, number, number]
}

/** Field evaluation state for voxels / tiles, as Blender's VoxelFieldContext and TilesFieldContext. */
function voxelContextState(samples: VoxelSample[]): GeoState {
  const count = samples.length
  const positions = new Float32Array(count * 3)
  samples.forEach((s, i) => positions.set(s.position.map(f), i * 3))
  const state = createPointsGeometry("Voxels", count, positions, new Float32Array(count))
  delete state.domains.point.attributes.radius
  const attr = (name: string, kind: "int" | "bool", get: (s: VoxelSample) => number) => {
    const data = ensureAttribute(state, "point", name, kind).data
    samples.forEach((s, i) => (data[i] = get(s)))
  }
  attr(VOXEL_ATTRIBUTES.X, "int", (s) => s.x)
  attr(VOXEL_ATTRIBUTES.Y, "int", (s) => s.y)
  attr(VOXEL_ATTRIBUTES.Z, "int", (s) => s.z)
  attr(VOXEL_ATTRIBUTES["Is Tile"], "bool", (s) => (s.tile ? 1 : 0))
  for (const key of ["Extent X", "Extent Y", "Extent Z"]) attr(VOXEL_ATTRIBUTES[key], "int", (s) => s.dim)
  return state
}

const SOCKET_GRID_TYPES: Record<string, VolumeGridType> = { VALUE: "FLOAT", INT: "INT", BOOLEAN: "BOOLEAN", VECTOR: "VECTOR", RGBA: "VECTOR" }

/** Blender's Field to Grid: evaluates each field on the active voxels / tiles of the topology grid. */
function fieldToGrid(ctx: NodeContext, node: BlenderNode, socketId: string): RuntimeValue {
  const outputSocket = readOutput(node, socketId)
  const type = SOCKET_GRID_TYPES[String(outputSocket?.type)] ?? "FLOAT"
  const topology = readGrid(ctx, node, "Topology")
  if (!topology) return emptyGrid(type)
  const fieldSocket = socketId.replace(/^Grid_/, "Field_")
  const transform = topology.transform
  const samples: VoxelSample[] = []
  topology.tree.forEachActive((x, y, z, dim) => {
    const half = (dim - 1) / 2
    samples.push({ x, y, z, dim, tile: dim > 1, position: applyAffine(transform, x + half, y + half, z + half) })
  })
  const background: VoxelSample = { x: -2147483648, y: -2147483648, z: -2147483648, dim: 0, tile: true, position: applyAffine(transform, -0.5, -0.5, -0.5) }
  const evaluate = (list: VoxelSample[]): number[][] => {
    const state = voxelContextState(list)
    if (type === "VECTOR") {
      const field = readVec3Field(ctx, node, fieldSocket)
      return (evaluateFieldArray(field, list.length, state, "point") as Vec3[]).map((v) => v.map(f))
    }
    if (type === "BOOLEAN") {
      const field = readBoolField(ctx, node, fieldSocket)
      return (evaluateFieldArray(field, list.length, state, "point") as boolean[]).map((v) => [v ? 1 : 0])
    }
    const field = readFloatField(ctx, node, fieldSocket)
    return (evaluateFieldArray(field, list.length, state, "point") as number[]).map((v) => [type === "INT" ? Math.trunc(v) | 0 : f(v)])
  }
  const values = evaluate(samples)
  const channels = channelsForType(type)
  const tree = new VdbTree(new Array<number>(channels).fill(0), channels)
  samples.forEach((s, i) => {
    if (s.dim === 1) tree.setVectorOn(s.x, s.y, s.z, values[i])
    else tree.addTile(s.dim === 8 ? 1 : s.dim === 128 ? 2 : 3, s.x, s.y, s.z, values[i], true)
  })
  const bg = evaluate([background])[0]
  // set_grid_background: setBackground(value, updateChildNodes) replaces inactive old-background values.
  const zero = tree.background.slice()
  const isOld = (arr: ArrayLike<number>, o: number) => zero.every((v, k) => arr[o + k] === v)
  for (const leaf of tree.leaves()) {
    for (let i = 0; i < LEAF_SIZE; i += 1) {
      if (leaf.mask[i] || !isOld(leaf.values, i * channels)) continue
      for (let k = 0; k < channels; k += 1) leaf.values[i * channels + k] = bg[k]
    }
  }
  for (const n4 of tree.node4s()) for (let i = 0; i < n4.size; i += 1) {
    if (n4.children[i] || n4.active[i] || !isOld(n4.values, i * channels)) continue
    for (let k = 0; k < channels; k += 1) n4.values[i * channels + k] = bg[k]
  }
  for (const n5 of tree.node5s()) for (let i = 0; i < n5.size; i += 1) {
    if (n5.children[i] || n5.active[i] || !isOld(n5.values, i * channels)) continue
    for (let k = 0; k < channels; k += 1) n5.values[i * channels + k] = bg[k]
  }
  tree.background = bg.slice()
  return createVolumeGrid({ type, gridClass: "UNKNOWN", tree, transform: transform.slice() })
}

/** Implicit grid type conversion (float <-> int <-> bool, scalar -> vector broadcast). */
function convertGridType(grid: VolumeGrid, type: VolumeGridType): VolumeGrid {
  if (grid.type === type) return grid
  if (channelsForType(type) !== grid.tree.channels) return emptyGrid(type)
  const tree = grid.tree.clone()
  const convert = (v: number) => (type === "INT" ? Math.trunc(v) : type === "BOOLEAN" ? (v !== 0 ? 1 : 0) : v)
  for (const leaf of tree.leaves()) for (let i = 0; i < leaf.values.length; i += 1) leaf.values[i] = convert(leaf.values[i])
  tree.background = tree.background.map(convert)
  return copyGrid(grid, { type, tree })
}

export type { Field }
