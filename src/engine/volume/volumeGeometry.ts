import { createEmptyGeoState } from "../geo"
import type { GeoState } from "../types"
import { affineDeterminant, affineFromColumnMajor, copyGrid, determinantValid, multiplyAffine, type VolumeGrid } from "./grid"
import { VdbTree } from "./tree"

/** Geometry holding only a volume component. */
export function createVolumeGeometry(label: string, grids: VolumeGrid[]): GeoState {
  const state = createEmptyGeoState(label)
  state.kind = "volume"
  state.volume = grids
  return state
}

/** Volume grids of a geometry (including volume components inside a component shell). */
export function volumeGridsOf(state: GeoState): VolumeGrid[] {
  if (state.kind === "volume") return state.volume ?? []
  if (state.metadata.componentShell) {
    return state.references.flatMap((reference) => (reference.geometry.kind === "volume" ? reference.geometry.volume ?? [] : []))
  }
  return []
}

/** Blender's transform_volume for one grid; `m` is a column-major 4x4. */
export function transformVolumeGrid(grid: VolumeGrid, m: ArrayLike<number>): VolumeGrid {
  let matrix = multiplyAffine(affineFromColumnMajor(m), grid.transform)
  let tree = grid.tree
  const determinant = affineDeterminant(matrix)
  if (!determinantValid(determinant)) {
    tree = new VdbTree(grid.tree.background, grid.tree.channels)
    if (determinant === 0) {
      matrix = [1, 0, 0, matrix[3], 0, 1, 0, matrix[7], 0, 0, 1, matrix[11], 0, 0, 0, 1]
    } else {
      const normalized = matrix.slice()
      for (let c = 0; c < 3; c += 1) {
        const length = Math.hypot(matrix[c], matrix[4 + c], matrix[8 + c]) || 1
        normalized[c] /= length
        normalized[4 + c] /= length
        normalized[8 + c] /= length
      }
      matrix = normalized
    }
  }
  return copyGrid(grid, { tree, transform: matrix })
}
