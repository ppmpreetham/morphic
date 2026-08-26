import { BufferGeometry, Float32BufferAttribute, MeshBasicMaterial, Vector3 } from "three"
import { MarchingCubes } from "three/examples/jsm/objects/MarchingCubes.js"
import { mergeGeometries } from "three/examples/jsm/utils/BufferGeometryUtils.js"
import {
  cloneGeoState,
  composeTransformMatrix,
  createEmptyGeoState,
  createPointsGeometry,
  ensureAttribute,
  fromThreeGeometry,
  realizeInstances,
  toThreeGeometry,
  createCubeGeometry,
} from "../geo"
import { createField, floatField, vec3Field, type Field } from "../fields"
import {
  emptyFieldContext,
  fallbackRuntimeValueForSocket,
  readFloatField,
  readGeometry,
  readInput,
  readLinkedValue,
  readOutput,
  readStringValue,
  readVec3Field,
  type NodeContext,
} from "../context"
import { clamp } from "../math"

import { computeBounds, meshToSdfGrid } from "../operators"
import { createGridValue, type BlenderNode, type GeoState, type GridValue, type SdfGridValue, type Vec3 } from "../types"
import { isGridValue, isSdfGridValue } from "../values"
import type { RuntimeValue } from "../values"
import { registerNode } from "./registry"

type AnyField = Field<boolean | number | Vec3>

const MAX_DIM = 48

function sdfToDense(label: string, grid: SdfGridValue): GridValue {
  const boundsMin: Vec3 = grid.bounds.min
  const boundsMax: Vec3 = grid.bounds.max
  const size: Vec3 = [
    Math.max(grid.voxelSize, boundsMax[0] - boundsMin[0]),
    Math.max(grid.voxelSize, boundsMax[1] - boundsMin[1]),
    Math.max(grid.voxelSize, boundsMax[2] - boundsMin[2]),
  ]
  const dims: [number, number, number] = [
    Math.max(2, Math.min(MAX_DIM, Math.ceil(size[0] / grid.voxelSize) + 1)),
    Math.max(2, Math.min(MAX_DIM, Math.ceil(size[1] / grid.voxelSize) + 1)),
    Math.max(2, Math.min(MAX_DIM, Math.ceil(size[2] / grid.voxelSize) + 1)),
  ]
  const data = new Float32Array(dims[0] * dims[1] * dims[2])
  const voxelSize: Vec3 = [size[0] / (dims[0] - 1), size[1] / (dims[1] - 1), size[2] / (dims[2] - 1)]

  for (let z = 0; z < dims[2]; z += 1) {
    for (let y = 0; y < dims[1]; y += 1) {
      for (let x = 0; x < dims[0]; x += 1) {
        data[x + y * dims[0] + z * dims[0] * dims[1]] = grid.sample([
          boundsMin[0] + voxelSize[0] * x,
          boundsMin[1] + voxelSize[1] * y,
          boundsMin[2] + voxelSize[2] * z,
        ])
      }
    }
  }

  return createGridValue({
    label,
    origin: boundsMin,
    voxelSize: Math.max(...voxelSize),
    dims,
    data,
    background: 1e6,
    transform: composeTransformMatrix(boundsMin, [0, 0, 0], [1, 1, 1]).elements.slice(),
    sampleAt: (x, y, z) => {
      const gx = clamp(Math.round(x), 0, dims[0] - 1)
      const gy = clamp(Math.round(y), 0, dims[1] - 1)
      const gz = clamp(Math.round(z), 0, dims[2] - 1)
      return data[gx + gy * dims[0] + gz * dims[0] * dims[1]]
    },
  })
}

function asDenseGrid(value: SdfGridValue | GridValue, label: string): GridValue {
  return isGridValue(value) ? value : sdfToDense(label, value)
}

function mapGrid(grid: GridValue, fn: (value: number) => number): GridValue {
  const data = new Float32Array(grid.data.length)
  for (let index = 0; index < data.length; index += 1) {
    data[index] = fn(grid.data[index])
  }
  return createGridValue({
    label: `${grid.label} Mapped`,
    gridName: grid.gridName,
    origin: grid.origin,
    voxelSize: grid.voxelSize,
    dims: grid.dims,
    data,
    background: grid.background,
    transform: grid.transform.slice(),
    sampleAt: (x, y, z) => {
      const gx = clamp(Math.round(x), 0, grid.dims[0] - 1)
      const gy = clamp(Math.round(y), 0, grid.dims[1] - 1)
      const gz = clamp(Math.round(z), 0, grid.dims[2] - 1)
      return data[gx + gy * grid.dims[0] + gz * grid.dims[0] * grid.dims[1]]
    },
  })
}

function stencilGrid(
  grid: GridValue,
  kernel: (neighbors: number[], center: number) => number,
): GridValue {
  const [dx, dy, dz] = grid.dims
  const data = new Float32Array(grid.data.length)
  const neighbors: number[] = new Array(6)

  const at = (x: number, y: number, z: number) => {
    if (x < 0 || y < 0 || z < 0 || x >= dx || y >= dy || z >= dz) {
      return grid.background
    }
    return grid.data[x + y * dx + z * dx * dy]
  }

  for (let z = 0; z < dz; z += 1) {
    for (let y = 0; y < dy; y += 1) {
      for (let x = 0; x < dx; x += 1) {
        const center = at(x, y, z)
        neighbors[0] = at(x + 1, y, z)
        neighbors[1] = at(x - 1, y, z)
        neighbors[2] = at(x, y + 1, z)
        neighbors[3] = at(x, y - 1, z)
        neighbors[4] = at(x, y, z + 1)
        neighbors[5] = at(x, y, z - 1)
        data[x + y * dx + z * dx * dy] = kernel(neighbors, center)
      }
    }
  }

  return createGridValue({
    label: `${grid.label} Stencil`,
    gridName: grid.gridName,
    origin: grid.origin,
    voxelSize: grid.voxelSize,
    dims: grid.dims,
    data,
    background: grid.background,
    transform: grid.transform.slice(),
    sampleAt: (x, y, z) => {
      const gx = clamp(Math.round(x), 0, dx - 1)
      const gy = clamp(Math.round(y), 0, dy - 1)
      const gz = clamp(Math.round(z), 0, dz - 1)
      return data[gx + gy * dx + gz * dx * dy]
    },
  })
}

function denseToMesh(label: string, grid: GridValue, threshold: number) {
  const resolution = Math.max(8, Math.min(MAX_DIM, Math.max(...grid.dims)))
  const marching = new MarchingCubes(resolution, new MeshBasicMaterial(), false, false, resolution ** 3)
  marching.isolation = 0
  marching.reset()

  for (let z = 0; z < resolution; z += 1) {
    for (let y = 0; y < resolution; y += 1) {
      for (let x = 0; x < resolution; x += 1) {
        const value = grid.sampleAt(
          (x / (resolution - 1)) * (grid.dims[0] - 1),
          (y / (resolution - 1)) * (grid.dims[1] - 1),
          (z / (resolution - 1)) * (grid.dims[2] - 1),
        )
        marching.setCell(x, y, z, threshold - value)
      }
    }
  }

  marching.update()
  const positionAttribute = marching.geometry.getAttribute("position")
  const vertexCount = marching.geometry.drawRange.count
  if (!positionAttribute || vertexCount <= 0) {
    return createEmptyGeoState(label)
  }

  const geometry = new BufferGeometry()
  geometry.setAttribute(
    "position",
    new Float32BufferAttribute((positionAttribute.array as Float32Array).slice(0, vertexCount * 3), 3),
  )
  geometry.setIndex(Array.from({ length: vertexCount }, (_, index) => index))

  const min = new Vector3(...grid.origin)
  const max = new Vector3(
    grid.origin[0] + grid.voxelSize * (grid.dims[0] - 1),
    grid.origin[1] + grid.voxelSize * (grid.dims[1] - 1),
    grid.origin[2] + grid.voxelSize * (grid.dims[2] - 1),
  )
  const center = min.clone().add(max).multiplyScalar(0.5)
  const scale = max.clone().sub(min).multiplyScalar(0.5)
  geometry.applyMatrix4(composeTransformMatrix([center.x, center.y, center.z], [0, 0, 0], [scale.x || 1e-4, scale.y || 1e-4, scale.z || 1e-4]))
  geometry.computeVertexNormals()
  return fromThreeGeometry(label, geometry)
}

function gridFromCarrier(ctx: NodeContext, node: BlenderNode, socketIdentifier: string) {
  const linked = readLinkedValue(ctx, readInput(node, socketIdentifier))
  if (linked && (isSdfGridValue(linked) || isGridValue(linked))) {
    return asDenseGrid(linked, node.name)
  }
  const geometry = readGeometry(ctx, node, "Geometry")
  const name = readStringValue(ctx, node, "Name")
  const stored = geometry.grids?.[name]
  if (stored) {
    return stored
  }
  const anyStored = Object.values(geometry.grids ?? {})[0]
  if (anyStored) {
    return anyStored
  }
  return null
}

export function registerGridNodes() {
  const register = registerNode

  register("MESH_TO_VOLUME", (ctx, node) => {
    const mesh = readGeometry(ctx, node, "Mesh")
    const voxelSize = Math.max(0.01, readFloatField(ctx, node, "Voxel Size").evaluate(0, emptyFieldContext()))
    const sdf = meshToSdfGrid(node.name, mesh, voxelSize, 2)
    if (!sdf) {
      const carrier = createEmptyGeoState(`${node.name} Carrier`)
      return carrier
    }
    const dense = asDenseGrid(sdf, node.name)
    const carrier = createEmptyGeoState(`${node.name} Volume`)
    carrier.grids = { volume: dense }
    void ctx
    return carrier
  })

  register("MESH_TO_DENSITY_GRID", (ctx, node) => {
    const geometry = readGeometry(ctx, node, "Geometry")
    const density = readInput(node, "Density")
      ? readFloatField(ctx, node, "Density").evaluate(0, emptyFieldContext())
      : 1
    const voxelAmount = readFloatField(ctx, node, "Voxel Amount").evaluate(0, emptyFieldContext())
    const bounds = computeGeometryBounds(realizeInstances(geometry))
    const voxelSize = Math.max(0.02, Math.max(bounds.size[0], bounds.size[1], bounds.size[2]) / Math.max(2, voxelAmount))
    const dims: [number, number, number] = [
      clampDim(Math.ceil(bounds.size[0] / voxelSize) + 2),
      clampDim(Math.ceil(bounds.size[1] / voxelSize) + 2),
      clampDim(Math.ceil(bounds.size[2] / voxelSize) + 2),
    ]
    const data = new Float32Array(dims[0] * dims[1] * dims[2])
    const positions = geometry.domains.point.attributes.position

    for (let index = 0; index < geometry.domains.point.count; index += 1) {
      const point: Vec3 = [
        Number(positions?.data[index * 3] ?? 0),
        Number(positions?.data[index * 3 + 1] ?? 0),
        Number(positions?.data[index * 3 + 2] ?? 0),
      ]
      splat(data, dims, bounds.min, voxelSize, point, density)
    }

    const grid = createGridValue({
      label: node.name,
      gridName: node.name,
      origin: bounds.min,
      voxelSize,
      dims,
      data,
      background: 0,
      transform: composeTransformMatrix(bounds.min, [0, 0, 0], [1, 1, 1]).elements.slice(),
      sampleAt: (x, y, z) =>
        data[
          clamp(Math.round(x), 0, dims[0] - 1) +
            clamp(Math.round(y), 0, dims[1] - 1) * dims[0] +
            clamp(Math.round(z), 0, dims[2] - 1) * dims[0] * dims[1]
        ],
    })
    const carrier = createEmptyGeoState(`${node.name} Density`)
    carrier.grids = { density: grid }
    void ctx
    return carrier
  })

  register(["POINTS_TO_SDF_GRID", "POINTS_TO_VOLUME"], (ctx, node) => {
    const points = readGeometry(ctx, node, "Points")
    const radiusScale = readFloatField(ctx, node, "Radius Scale").evaluate(0, emptyFieldContext())
    const voxelSize = Math.max(0.01, readFloatField(ctx, node, "Voxel Size").evaluate(0, emptyFieldContext()))
    const positions = points.domains.point.attributes.position
    const radii = points.domains.point.attributes.radius
    const bounds = computeGeometryBounds(points)

    const dims: [number, number, number] = [
      clampDim(Math.ceil(bounds.size[0] / voxelSize) + 3),
      clampDim(Math.ceil(bounds.size[1] / voxelSize) + 3),
      clampDim(Math.ceil(bounds.size[2] / voxelSize) + 3),
    ]
    const data = new Float32Array(dims[0] * dims[1] * dims[2]).fill(1e6)
    const origin: Vec3 = [
      bounds.min[0] - voxelSize,
      bounds.min[1] - voxelSize,
      bounds.min[2] - voxelSize,
    ]

    for (let index = 0; index < points.domains.point.count; index += 1) {
      const position: Vec3 = [
        Number(positions?.data[index * 3] ?? 0),
        Number(positions?.data[index * 3 + 1] ?? 0),
        Number(positions?.data[index * 3 + 2] ?? 0),
      ]
      const radius = Math.max(voxelSize, Number(radii?.data[index] ?? 0.05) * radiusScale)
      stampSphere(data, dims, origin, voxelSize, position, radius)
    }

    const grid = createGridValue({
      label: node.name,
      gridName: node.name,
      origin,
      voxelSize,
      dims,
      data,
      background: 1e6,
      transform: composeTransformMatrix(origin, [0, 0, 0], [1, 1, 1]).elements.slice(),
      sampleAt: (x, y, z) =>
        data[
          clamp(Math.round(x), 0, dims[0] - 1) +
            clamp(Math.round(y), 0, dims[1] - 1) * dims[0] +
            clamp(Math.round(z), 0, dims[2] - 1) * dims[0] * dims[1]
        ],
    })
    const carrier = createEmptyGeoState(`${node.name} Grid`)
    carrier.grids = { grid }
    void ctx
    return carrier
  })

  const unaryGridExecutor = (
    apply: (grid: GridValue) => GridValue,
  ) => {
    return (ctx: NodeContext, node: BlenderNode): RuntimeValue => {
      const grid = gridFromCarrier(ctx, node, "Grid")
      if (!grid) {
        return fallbackRuntimeValueForSocket(readOutput(node, "Grid"), node.name)
      }
      const result = apply(grid)
      const carrier = createEmptyGeoState(`${node.name} Grid`)
      carrier.grids = { grid: result }
      return carrier
    }
  }

  register("GRID_MEAN", unaryGridExecutor((grid) => stencilGrid(grid, (n, c) => average7(n, c))))
  register("SDF_GRID_MEAN", unaryGridExecutor((grid) => stencilGrid(grid, (n, c) => average7(n, c))))
  register("GRID_LAPLACIAN", unaryGridExecutor((grid) =>
    stencilGrid(grid, (n, c) => average7(n, c) - c),
  ))
  register("SDF_GRID_LAPLACIAN", unaryGridExecutor((grid) =>
    stencilGrid(grid, (n, c) => average7(n, c) - c),
  ))

  const medianExecutor = unaryGridExecutor((grid) =>
    stencilGrid(grid, (n, c) => median([...n, c])),
  )
  register("GRID_MEDIAN", medianExecutor)
  register("SDF_GRID_MEDIAN", medianExecutor)

  register("SDF_GRID_OFFSET", (ctx, node) => {
    const grid = gridFromCarrier(ctx, node, "Grid")
    if (!grid) {
      return createEmptyGeoState(`${node.name} Empty`)
    }
    const distance = readFloatField(ctx, node, "Distance").evaluate(0, emptyFieldContext())
    const result = mapGrid(grid, (value) => value - distance)
    const carrier = createEmptyGeoState(`${node.name} Offset`)
    carrier.grids = { grid: result }
    return carrier
  })

  register("SDF_GRID_MEAN_CURVATURE", (ctx, node) => {
    const grid = gridFromCarrier(ctx, node, "Grid")
    if (!grid) {
      return createEmptyGeoState(`${node.name} Empty`)
    }
    const laplacian = stencilGrid(grid, (n, c) => average7(n, c) - c)
    const curvature = mapGrid(laplacian, (value) => clamp(value * grid.voxelSize * 10, -10, 10))
    const carrier = createEmptyGeoState(`${node.name} Curvature`)
    carrier.grids = { grid: curvature }
    return carrier
  })

  register("GRID_INFO", (ctx, node, socketId) => {
    const grid = gridFromCarrier(ctx, node, "Grid")
    if (!grid) {
      return fallbackRuntimeValueForSocket(readOutput(node, socketId), node.name)
    }
    switch (socketId) {
      case "Transform":
        return {
          kind: "matrix" as const,
          label: `${grid.label} Transform`,
          elements: grid.transform.slice(),
        }
      case "Background Value":
        return floatField(grid.background)
      default: {
        let min = Infinity
        let max = -Infinity
        for (const value of grid.data) {
          min = Math.min(min, value)
          max = Math.max(max, value)
        }
        if (socketId === "Min") {
          return floatField(Number.isFinite(min) ? min : 0)
        }
        if (socketId === "Max") {
          return floatField(Number.isFinite(max) ? max : 0)
        }
        return vec3Field([
          grid.voxelSize * (grid.dims[0] - 1),
          grid.voxelSize * (grid.dims[1] - 1),
          grid.voxelSize * (grid.dims[2] - 1),
        ])
      }
    }
  })

  register("SAMPLE_GRID", (ctx, node, socketId) => {
    const grid = gridFromCarrier(ctx, node, "Grid")
    if (!grid) {
      return fallbackRuntimeValueForSocket(readOutput(node, "Value"), node.name)
    }
    const positionField = readVec3Field(ctx, node, "Position")

    const sampleTrilinear = (position: Vec3): number => {
      const fx = (position[0] - grid.origin[0]) / grid.voxelSize
      const fy = (position[1] - grid.origin[1]) / grid.voxelSize
      const fz = (position[2] - grid.origin[2]) / grid.voxelSize
      const [dx, dy] = grid.dims
      const x0 = Math.floor(fx)
      const y0 = Math.floor(fy)
      const z0 = Math.floor(fz)
      const tx = fx - x0
      const ty = fy - y0
      const tz = fz - z0

      const at = (x: number, y: number, z: number) => {
        const gx = clamp(x, 0, grid.dims[0] - 1)
        const gy = clamp(y, 0, grid.dims[1] - 1)
        const gz = clamp(z, 0, grid.dims[2] - 1)
        return grid.data[gx + gy * dx + gz * dx * dy]
      }

      const c00 = at(x0, y0, z0) * (1 - tx) + at(x0 + 1, y0, z0) * tx
      const c10 = at(x0, y0 + 1, z0) * (1 - tx) + at(x0 + 1, y0 + 1, z0) * tx
      const c01 = at(x0, y0, z0 + 1) * (1 - tx) + at(x0 + 1, y0, z0 + 1) * tx
      const c11 = at(x0, y0 + 1, z0 + 1) * (1 - tx) + at(x0 + 1, y0 + 1, z0 + 1) * tx
      const c0 = c00 * (1 - ty) + c10 * ty
      const c1 = c01 * (1 - ty) + c11 * ty
      return c0 * (1 - tz) + c1 * tz
    }

    if (socketId === "Vector" || node.data_type === "FLOAT_VECTOR") {
      // Scalar grids expose a vector output as the gradient direction.
      return createGradientField(grid, positionField)
    }
    return createField("Sample Grid", "float", (index, context) =>
      sampleTrilinear(positionField.evaluate(index, context)),
    ) as RuntimeValue
  })

  register("SAMPLE_GRID_INDEX", (ctx, node) => {
    const grid = gridFromCarrier(ctx, node, "Grid")
    if (!grid) {
      return fallbackRuntimeValueForSocket(readOutput(node, "Value"), node.name)
    }
    const indexX = readFloatField(ctx, node, "X")
    const indexY = readFloatField(ctx, node, "Y")
    const indexZ = readFloatField(ctx, node, "Z")

    return createField("Sample Grid Index", "float", (index, context) => {
      const x = clamp(Math.round(Number(indexX.evaluate(index, context))), 0, grid.dims[0] - 1)
      const y = clamp(Math.round(Number(indexY.evaluate(index, context))), 0, grid.dims[1] - 1)
      const z = clamp(Math.round(Number(indexZ.evaluate(index, context))), 0, grid.dims[2] - 1)
      return Number(
        grid.data[x + y * grid.dims[0] + z * grid.dims[0] * grid.dims[1]] ?? grid.background,
      )
    }) as RuntimeValue
  })

  register("GRID_TO_POINTS", (ctx, node) => {
    const grid = gridFromCarrier(ctx, node, "Grid")
    if (!grid) {
      return createEmptyGeoState(`${node.name} Empty`)
    }
    const threshold = readInput(node, "Threshold")
      ? readFloatField(ctx, node, "Threshold").evaluate(0, emptyFieldContext())
      : grid.background > 100 ? 0 : grid.background

    const activePositions: number[] = []
    const activeValues: number[] = []
    for (let z = 0; z < grid.dims[2]; z += 1) {
      for (let y = 0; y < grid.dims[1]; y += 1) {
        for (let x = 0; x < grid.dims[0]; x += 1) {
          const value = grid.data[x + y * grid.dims[0] + z * grid.dims[0] * grid.dims[1]]
          if (value <= threshold) {
            continue
          }
          activePositions.push(
            grid.origin[0] + x * grid.voxelSize,
            grid.origin[1] + y * grid.voxelSize,
            grid.origin[2] + z * grid.voxelSize,
          )
          activeValues.push(value)
        }
      }
    }

    const count = activeValues.length
    const result = createPointsGeometry(node.name, count, new Float32Array(activePositions), new Float32Array(count))
    ensureAttribute(result, "point", "grid_value", "float").data.set(new Float32Array(activeValues))
    return result
  })

  register("GRID_VOXYLIZE", (ctx, node) => {
    const geometry = readGeometry(ctx, node, "Geometry")
    const voxelAmount = Math.max(2, readFloatField(ctx, node, "Amount").evaluate(0, emptyFieldContext()))
    const realized = realizeInstances(geometry)
    const bounds = computeGeometryBounds(realized)
    const voxelSize = Math.max(bounds.size[0], bounds.size[1], bounds.size[2]) / voxelAmount
    const dims: [number, number, number] = [
      clampDim(Math.ceil(bounds.size[0] / voxelSize)),
      clampDim(Math.ceil(bounds.size[1] / voxelSize)),
      clampDim(Math.ceil(bounds.size[2] / voxelSize)),
    ]
    const data = new Float32Array(dims[0] * dims[1] * dims[2])

    const positions = realized.domains.point.attributes.position
    for (let index = 0; index < realized.domains.point.count; index += 1) {
      const point: Vec3 = [
        Number(positions?.data[index * 3] ?? 0),
        Number(positions?.data[index * 3 + 1] ?? 0),
        Number(positions?.data[index * 3 + 2] ?? 0),
      ]
      const gx = clamp(Math.floor((point[0] - bounds.min[0]) / voxelSize), 0, dims[0] - 1)
      const gy = clamp(Math.floor((point[1] - bounds.min[1]) / voxelSize), 0, dims[1] - 1)
      const gz = clamp(Math.floor((point[2] - bounds.min[2]) / voxelSize), 0, dims[2] - 1)
      data[gx + gy * dims[0] + gz * dims[0] * dims[1]] = 1
    }

    const grid = createGridValue({
      label: node.name,
      gridName: node.name,
      origin: bounds.min,
      voxelSize,
      dims,
      data,
      background: 0,
      transform: composeTransformMatrix(bounds.min, [0, 0, 0], [1, 1, 1]).elements.slice(),
      sampleAt: (x, y, z) =>
        data[
          clamp(Math.round(x), 0, dims[0] - 1) +
            clamp(Math.round(y), 0, dims[1] - 1) * dims[0] +
            clamp(Math.round(z), 0, dims[2] - 1) * dims[0] * dims[1]
        ],
    })
    const carrier = createEmptyGeoState(`${node.name} Voxels`)
    carrier.grids = { voxels: grid }
    void ctx
    return carrier
  })

  register(["GRID_ADVECT", "GRID_CLIP", "GRID_CURL", "GRID_DIVERGENCE", "GRID_GRADIENT", "GRID_PRUNE"], (ctx, node) => {
    const grid = gridFromCarrier(ctx, node, "Grid")
    let result: GridValue | null = null

    if (grid) {
      switch (node.type) {
        case "GRID_ADVECT": {
          const velocity = readVec3Field(ctx, node, "Velocity").evaluate(0, emptyFieldContext())
          const dt = readFloatField(ctx, node, "Time Step").evaluate(0, emptyFieldContext())
          const shift: Vec3 = [velocity[0] * dt, velocity[1] * dt, velocity[2] * dt]
          result = advectGrid(grid, shift)
          break
        }
        case "GRID_CLIP": {
          const min = readVec3Field(ctx, node, "Min").evaluate(0, emptyFieldContext())
          const max = readVec3Field(ctx, node, "Max").evaluate(0, emptyFieldContext())
          result = clipGrid(grid, min, max)
          break
        }
        case "GRID_PRUNE": {
          result = mapGrid(grid, (value) => (Math.abs(value - grid.background) < 1e-6 ? grid.background : value))
          break
        }
        case "GRID_CURL":
        case "GRID_DIVERGENCE":
        case "GRID_GRADIENT": {
          // Vector-grid derivatives collapse to scalar magnitude in the runtime's scalar grids.
          result = stencilGrid(grid, (n, c) => {
            const gradientX = n[0] - n[1]
            const gradientY = n[2] - n[3]
            const gradientZ = n[4] - n[5]
            void c
            return Math.hypot(gradientX, gradientY, gradientZ) * 0.5
          })
          break
        }
      }
    }

    if (!result) {
      return createEmptyGeoState(`${node.name} Empty`)
    }
    const carrier = createEmptyGeoState(`${node.name} ${node.type.replace("GRID_", "")}`)
    carrier.grids = { grid: result }
    return carrier
  })

  register("GET_NAMED_GRID", (ctx, node, socketId) => {
    if (socketId !== "Grid") {
      return fallbackRuntimeValueForSocket(readOutput(node, socketId), node.name)
    }
    const name = readStringValue(ctx, node, "Name")
    const carrier = readGeometry(ctx, node, "Geometry")
    const grid = carrier.grids?.[name]
    if (!grid) {
      return fallbackRuntimeValueForSocket(readOutput(node, "Grid"), node.name)
    }
    return grid
  })

  register("STORE_NAMED_GRID", (ctx, node) => {
    const geometry = cloneGeoState(readGeometry(ctx, node, "Geometry"))
    const name = readStringValue(ctx, node, "Name")
    const gridSocket = readLinkedValue(ctx, readInput(node, "Grid"))
    if (gridSocket && (isSdfGridValue(gridSocket) || isGridValue(gridSocket))) {
      const dense = asDenseGrid(gridSocket, name)
      dense.gridName = name
      geometry.grids = { ...geometry.grids, [name]: dense }
    }
    return geometry
  })

  register("FIELD_TO_GRID_BAKE", () => {
    // Alias handled in attributeNodes (FIELD_TO_GRID); placeholder for direct references.
    return createEmptyGeoState("Field To Grid")
  })

  register("VOLUME_CUBE", (ctx, node) => {
    const density = readFloatField(ctx, node, "Density").evaluate(0, emptyFieldContext())
    const background = readFloatField(ctx, node, "Background").evaluate(0, emptyFieldContext())
    const min = readVec3Field(ctx, node, "Min").evaluate(0, emptyFieldContext())
    const max = readVec3Field(ctx, node, "Max").evaluate(0, emptyFieldContext())
    const resX = Math.max(2, Math.round(readFloatField(ctx, node, "Resolution X").evaluate(0, emptyFieldContext())))
    const resY = Math.max(2, Math.round(readFloatField(ctx, node, "Resolution Y").evaluate(0, emptyFieldContext())))
    const resZ = Math.max(2, Math.round(readFloatField(ctx, node, "Resolution Z").evaluate(0, emptyFieldContext())))

    const dims: [number, number, number] = [clampDim(resX), clampDim(resY), clampDim(resZ)]
    const data = new Float32Array(dims[0] * dims[1] * dims[2]).fill(background)
    const voxelSize: Vec3 = [
      (max[0] - min[0]) / Math.max(1, dims[0] - 1),
      (max[1] - min[1]) / Math.max(1, dims[1] - 1),
      (max[2] - min[2]) / Math.max(1, dims[2] - 1),
    ]

    const inset = Math.max(1, Math.floor(Math.min(dims[0], dims[1], dims[2]) * 0.25))
    for (let z = inset; z < dims[2] - inset; z += 1) {
      for (let y = inset; y < dims[1] - inset; y += 1) {
        for (let x = inset; x < dims[0] - inset; x += 1) {
          data[x + y * dims[0] + z * dims[0] * dims[1]] = density
        }
      }
    }

    const grid = createGridValue({
      label: node.name,
      gridName: node.name,
      origin: min,
      voxelSize: Math.max(...voxelSize),
      dims,
      data,
      background,
      transform: composeTransformMatrix(min, [0, 0, 0], [1, 1, 1]).elements.slice(),
      sampleAt: (x, y, z) =>
        data[
          clamp(Math.round(x), 0, dims[0] - 1) +
            clamp(Math.round(y), 0, dims[1] - 1) * dims[0] +
            clamp(Math.round(z), 0, dims[2] - 1) * dims[0] * dims[1]
        ],
    })
    const carrier = createEmptyGeoState(`${node.name} Volume`)
    carrier.grids = { volume: grid }
    void ctx
    return carrier
  })

  const volumeToMeshExecutor = (ctx: NodeContext, node: BlenderNode) => {
    const grid =
      gridFromCarrier(ctx, node, "Volume") ??
      gridFromCarrier(ctx, node, "Grid") ??
      (() => {
        const carrier = readGeometry(ctx, node, "Volume")
        return Object.values(carrier.grids ?? {})[0] ?? null
      })()
    if (!grid) {
      return createEmptyGeoState(`${node.name} Empty`)
    }
    const threshold = readFloatField(ctx, node, "Threshold").evaluate(0, emptyFieldContext())
    return denseToMesh(node.name, grid, threshold)
  }

  register("VOLUME_TO_MESH", volumeToMeshExecutor)
  register("DISTRIBUTE_POINTS_IN_GRID", (ctx, node) => {
    const grid = gridFromCarrier(ctx, node, "Grid")
    if (!grid) {
      return createEmptyGeoState(`${node.name} Empty`)
    }
    const density = Math.max(0, readFloatField(ctx, node, "Density").evaluate(0, emptyFieldContext()))
    const seed = Math.round(readFloatField(ctx, node, "Seed").evaluate(0, emptyFieldContext()))
    const total = grid.data.length
    const targetCount = Math.min(200_000, Math.round(total * density))

    const positions: number[] = []
    let state = seed >>> 0 || 1
    const nextRandom = () => {
      state += 0x6d2b79f5
      let value = Math.imul(state ^ (state >>> 15), state | 1)
      value ^= value + Math.imul(value ^ (value >>> 7), value | 61)
      return ((value ^ (value >>> 14)) >>> 0) / 4294967296
    }

    for (let attempt = 0; attempt < targetCount * 8 && positions.length / 3 < targetCount; attempt += 1) {
      const cellIndex = Math.floor(nextRandom() * total)
      const value = grid.data[cellIndex] ?? 0
      if (value <= grid.background) {
        continue
      }
      const x = cellIndex % grid.dims[0]
      const y = Math.floor(cellIndex / grid.dims[0]) % grid.dims[1]
      const z = Math.floor(cellIndex / (grid.dims[0] * grid.dims[1]))
      positions.push(
        grid.origin[0] + (x + nextRandom()) * grid.voxelSize,
        grid.origin[1] + (y + nextRandom()) * grid.voxelSize,
        grid.origin[2] + (z + nextRandom()) * grid.voxelSize,
      )
    }

    const count = positions.length / 3
    return createPointsGeometry(node.name, count, new Float32Array(positions), new Float32Array(count))
  })

  register("DISTRIBUTE_POINTS_IN_VOLUME", (ctx, node) => {
    const volume = readGeometry(ctx, node, "Volume")
    const mesh = realizeInstances(volume)
    const density = Math.max(0, readFloatField(ctx, node, "Density").evaluate(0, emptyFieldContext()))
    const seed = Math.round(readFloatField(ctx, node, "Seed").evaluate(0, emptyFieldContext()))
    const bounds = computeBounds(mesh)
    const boundsSize = bounds.size
    const volumeAmount = Math.max(
      1e-6,
      boundsSize[0] * boundsSize[1] * boundsSize[2],
    )
    const targetCount = Math.min(100_000, Math.round(volumeAmount * density))
    const { toThreeGeometry } = geoModule

    const threeGeometry = toThreeGeometry(mesh)
    const insideMesh =
      mesh.kind === "mesh" && threeGeometry.index ? buildInsideTester(threeGeometry) : null

    let state = seed >>> 0 || 7
    const nextRandom = () => {
      state += 0x6d2b79f5
      let value = Math.imul(state ^ (state >>> 15), state | 1)
      value ^= value + Math.imul(value ^ (value >>> 7), value | 61)
      return ((value ^ (value >>> 14)) >>> 0) / 4294967296
    }

    const positions: number[] = []
    for (let attempt = 0; attempt < targetCount * 12 && positions.length / 3 < targetCount; attempt += 1) {
      const point: Vec3 = [
        bounds.min[0] + nextRandom() * boundsSize[0],
        bounds.min[1] + nextRandom() * boundsSize[1],
        bounds.min[2] + nextRandom() * boundsSize[2],
      ]
      if (insideMesh && !insideMesh(point)) {
        continue
      }
      positions.push(point[0], point[1], point[2])
    }

    const count = positions.length / 3
    return createPointsGeometry(node.name, count, new Float32Array(positions), new Float32Array(count))
  })

  register("INPUT_VOXEL_INDEX", () => floatField(0))

  register("GRID_TO_MESH_DENSE", volumeToMeshExecutor)

  register("CUBE_GRID_TOPOLOGY", (ctx, node, socketId) => {
    const countX = Math.max(1, Math.round(readFloatField(ctx, node, "Cells X").evaluate(0, emptyFieldContext()) || 1))
    const countY = Math.max(1, Math.round(readFloatField(ctx, node, "Cells Y").evaluate(0, emptyFieldContext()) || 1))
    const countZ = Math.max(1, Math.round(readFloatField(ctx, node, "Cells Z").evaluate(0, emptyFieldContext()) || 1))

    if (socketId === "Cell Count") {
      return floatField(countX * countY * countZ)
    }

    void ctx
    const unit = createCubeGeometryLocal(`${node.name} Cell`)
    const geometries: BufferGeometry[] = []
    for (let z = 0; z < countZ; z += 1) {
      for (let y = 0; y < countY; y += 1) {
        for (let x = 0; x < countX; x += 1) {
          const cell = toThree(unit)
          cell.translate(x, y, z)
          geometries.push(cell)
        }
      }
    }
    const merged = mergeGeometries(geometries, false) ?? geometries[0]
    return fromThreeGeometry(`${node.name} Lattice`, merged)
  })
}

function createCubeGeometryLocal(label: string) {
  return createCubeGeometry(label, [1, 1, 1])
}

const geoModule = {
  get toThreeGeometry() {
    return toThreeGeometry
  },
}

function buildInsideTester(geometry: BufferGeometry): ((point: Vec3) => boolean) | null {
  // Ray-parity inside test along a fixed direction; adequate for closed meshes.
  const positions = geometry.getAttribute("position")
  const index = geometry.index
  if (!positions || !index) {
    return null
  }

  const direction = [0.5773502691896258, 0.5773502691896258, 0.5773502691896258]
  const triangles: number[] = Array.from(index.array as ArrayLike<number>)

  return (point: Vec3) => {
    let crossings = 0
    for (let offset = 0; offset < triangles.length; offset += 3) {
      const a = triangles[offset] ?? 0
      const b = triangles[offset + 1] ?? 0
      const c = triangles[offset + 2] ?? 0
      if (rayIntersectsTriangle(point, direction, positions, a, b, c)) {
        crossings += 1
      }
    }
    return crossings % 2 === 1
  }
}

function rayIntersectsTriangle(
  origin: Vec3,
  direction: number[],
  positions: { getX: (i: number) => number; getY: (i: number) => number; getZ: (i: number) => number },
  ia: number,
  ib: number,
  ic: number,
): boolean {
  const ax = positions.getX(ia)
  const ay = positions.getY(ia)
  const az = positions.getZ(ia)
  const bx = positions.getX(ib)
  const by = positions.getY(ib)
  const bz = positions.getZ(ib)
  const cx = positions.getX(ic)
  const cy = positions.getY(ic)
  const cz = positions.getZ(ic)

  const e1 = [bx - ax, by - ay, bz - az]
  const e2 = [cx - ax, cy - ay, cz - az]
  const p = [
    direction[1] * e2[2] - direction[2] * e2[1],
    direction[2] * e2[0] - direction[0] * e2[2],
    direction[0] * e2[1] - direction[1] * e2[0],
  ]
  const determinant = e1[0] * p[0] + e1[1] * p[1] + e1[2] * p[2]
  if (Math.abs(determinant) < 1e-12) {
    return false
  }
  const invDeterminant = 1 / determinant
  const t = [
    origin[0] - ax,
    origin[1] - ay,
    origin[2] - az,
  ]
  const u = (t[0] * p[0] + t[1] * p[1] + t[2] * p[2]) * invDeterminant
  if (u < 0 || u > 1) {
    return false
  }
  const q = [
    t[1] * e1[2] - t[2] * e1[1],
    t[2] * e1[0] - t[0] * e1[2],
    t[0] * e1[1] - t[1] * e1[0],
  ]
  const v = (direction[0] * q[0] + direction[1] * q[1] + direction[2] * q[2]) * invDeterminant
  if (v < 0 || u + v > 1) {
    return false
  }
  const distance = (e2[0] * q[0] + e2[1] * q[1] + e2[2] * q[2]) * invDeterminant
  return distance > 1e-8
}

const toThree = toThreeGeometry

function computeGeometryBounds(state: GeoState) {
  return computeBounds(state)
}

const clampDim = (value: number) => Math.max(2, Math.min(MAX_DIM, Math.max(2, Math.round(value))))

function average7(neighbors: number[], center: number) {
  return (center + neighbors.reduce((sum, value) => sum + value, 0)) / 7
}

function median(values: number[]) {
  if (values.length === 0) {
    return 0
  }
  const sorted = [...values].sort((a, b) => a - b)
  const middle = Math.floor(sorted.length / 2)
  return sorted.length % 2 === 1
    ? sorted[middle]
    : ((sorted[middle - 1] ?? 0) + (sorted[middle] ?? 0)) / 2
}

function splat(
  data: Float32Array,
  dims: [number, number, number],
  origin: Vec3,
  voxelSize: number,
  position: Vec3,
  amount: number,
) {
  const radius = Math.ceil(voxelSize * 2)
  const cx = clamp(Math.round((position[0] - origin[0]) / voxelSize), 0, dims[0] - 1)
  const cy = clamp(Math.round((position[1] - origin[1]) / voxelSize), 0, dims[1] - 1)
  const cz = clamp(Math.round((position[2] - origin[2]) / voxelSize), 0, dims[2] - 1)
  for (let z = Math.max(0, cz - radius); z <= Math.min(dims[2] - 1, cz + radius); z += 1) {
    for (let y = Math.max(0, cy - radius); y <= Math.min(dims[1] - 1, cy + radius); y += 1) {
      for (let x = Math.max(0, cx - radius); x <= Math.min(dims[0] - 1, cx + radius); x += 1) {
        const distance = Math.hypot(cx - x, cy - y, cz - z)
        const falloff = Math.max(0, 1 - distance / (radius + 1))
        data[x + y * dims[0] + z * dims[0] * dims[1]] += amount * falloff * falloff
      }
    }
  }
}

function stampSphere(
  data: Float32Array,
  dims: [number, number, number],
  origin: Vec3,
  voxelSize: number,
  center: Vec3,
  radius: number,
) {
  const steps = Math.ceil(radius / voxelSize) + 1
  const cx = Math.round((center[0] - origin[0]) / voxelSize)
  const cy = Math.round((center[1] - origin[1]) / voxelSize)
  const cz = Math.round((center[2] - origin[2]) / voxelSize)
  for (let z = -steps; z <= steps; z += 1) {
    for (let y = -steps; y <= steps; y += 1) {
      for (let x = -steps; x <= steps; x += 1) {
        const distance = Math.hypot(x, y, z) * voxelSize
        const value = distance - radius
        const gx = cx + x
        const gy = cy + y
        const gz = cz + z
        if (gx < 0 || gy < 0 || gz < 0 || gx >= dims[0] || gy >= dims[1] || gz >= dims[2]) {
          continue
        }
        const index = gx + gy * dims[0] + gz * dims[0] * dims[1]
        data[index] = Math.min(data[index], value)
      }
    }
  }
}

function advectGrid(grid: GridValue, shift: Vec3): GridValue {
  const [dx, dy, dz] = grid.dims
  const data = new Float32Array(grid.data.length)
  const shiftCells: Vec3 = [
    shift[0] / grid.voxelSize,
    shift[1] / grid.voxelSize,
    shift[2] / grid.voxelSize,
  ]

  for (let z = 0; z < dz; z += 1) {
    for (let y = 0; y < dy; y += 1) {
      for (let x = 0; x < dx; x += 1) {
        const sx = clamp(Math.round(x - shiftCells[0]), 0, dx - 1)
        const sy = clamp(Math.round(y - shiftCells[1]), 0, dy - 1)
        const sz = clamp(Math.round(z - shiftCells[2]), 0, dz - 1)
        data[x + y * dx + z * dx * dy] = grid.data[sx + sy * dx + sz * dx * dy]
      }
    }
  }

  return createGridValue({
    label: `${grid.label} Advected`,
    gridName: grid.gridName,
    origin: grid.origin,
    voxelSize: grid.voxelSize,
    dims: grid.dims,
    data,
    background: grid.background,
    transform: grid.transform.slice(),
    sampleAt: (x, y, z) =>
      data[
        clamp(Math.round(x), 0, dx - 1) +
          clamp(Math.round(y), 0, dy - 1) * dx +
          clamp(Math.round(z), 0, dz - 1) * dx * dy
      ],
  })
}

function clipGrid(grid: GridValue, min: Vec3, max: Vec3): GridValue {  const result = mapGrid(grid, (value) => value)
  const minX = clamp(Math.round((min[0] - grid.origin[0]) / grid.voxelSize), 0, grid.dims[0] - 1)
  const minY = clamp(Math.round((min[1] - grid.origin[1]) / grid.voxelSize), 0, grid.dims[1] - 1)
  const minZ = clamp(Math.round((min[2] - grid.origin[2]) / grid.voxelSize), 0, grid.dims[2] - 1)
  const maxX = clamp(Math.round((max[0] - grid.origin[0]) / grid.voxelSize), 0, grid.dims[0] - 1)
  const maxY = clamp(Math.round((max[1] - grid.origin[1]) / grid.voxelSize), 0, grid.dims[1] - 1)
  const maxZ = clamp(Math.round((max[2] - grid.origin[2]) / grid.voxelSize), 0, grid.dims[2] - 1)
  const [dx, dy] = grid.dims

  for (let z = 0; z < grid.dims[2]; z += 1) {
    for (let y = 0; y < grid.dims[1]; y += 1) {
      for (let x = 0; x < grid.dims[0]; x += 1) {
        const inside =
          x >= minX && x <= maxX && y >= minY && y <= maxY && z >= minZ && z <= maxZ
        if (!inside) {
          result.data[x + y * dx + z * dx * dy] = grid.background
        }
      }
    }
  }
  return result
}

function createGradientField(grid: GridValue, positionField: AnyField): RuntimeValue {
  return createField("Sample Grid Gradient", "vec3", (index, context) => {
    const position = positionField.evaluate(index, context) as Vec3
    const sample = (dx: number, dy: number, dz: number) => {
      const x = (position[0] - grid.origin[0]) / grid.voxelSize + dx
      const y = (position[1] - grid.origin[1]) / grid.voxelSize + dy
      const z = (position[2] - grid.origin[2]) / grid.voxelSize + dz
      const gx = clamp(Math.round(x), 0, grid.dims[0] - 1)
      const gy = clamp(Math.round(y), 0, grid.dims[1] - 1)
      const gz = clamp(Math.round(z), 0, grid.dims[2] - 1)
      return Number(grid.data[gx + gy * grid.dims[0] + gz * grid.dims[0] * grid.dims[1]] ?? 0)
    }
    return [
      (sample(1, 0, 0) - sample(-1, 0, 0)) * 0.5,
      (sample(0, 1, 0) - sample(0, -1, 0)) * 0.5,
      (sample(0, 0, 1) - sample(0, 0, -1)) * 0.5,
    ] as Vec3
  })
}