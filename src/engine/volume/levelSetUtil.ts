import { LEAF_SIZE, LeafNode, Node4, VdbTree } from "./tree"

const f = Math.fround
const FLT_MAX = 3.4028234663852886e38

/** openvdb::tools::sdfToFogVolume (default cutoff), returning the new tree. */
export function sdfToFogVolume(tree: VdbTree): VdbTree {
  const node4s = tree.node4s()
  const background = tree.background
  const leaves: LeafNode[] = []
  // Steal leaves: replace them with inactive background tiles.
  for (const n4 of node4s) {
    for (let i = 0; i < n4.size; i += 1) {
      const leaf = n4.children[i]
      if (!leaf) continue
      leaves.push(leaf)
      n4.children[i] = undefined
      n4.values[i] = background[0]
      n4.active[i] = 0
    }
  }
  let minSdf = FLT_MAX
  for (const n4 of node4s) {
    for (let i = 0; i < n4.size; i += 1) if (!n4.children[i]) minSdf = Math.min(minSdf, n4.values[i])
  }
  if (minSdf > 0) {
    for (const leaf of leaves) for (let i = 0; i < LEAF_SIZE; i += 1) minSdf = Math.min(minSdf, leaf.values[i])
  }
  let cutoff = -FLT_MAX
  cutoff = minSdf > cutoff ? minSdf : cutoff
  const weight = f(1 / cutoff)

  const result = new VdbTree(0)
  for (const leaf of leaves) {
    leaf.mask.fill(0)
    let any = false
    for (let i = 0; i < LEAF_SIZE; i += 1) {
      const v = leaf.values[i]
      const value = v > 0 ? 0 : f(v * weight)
      leaf.values[i] = value
      if (value > 0) {
        leaf.mask[i] = 1
        any = true
      }
    }
    if (any) result.addLeaf(leaf)
  }
  for (const n4 of result.node4s()) {
    for (let i = 0; i < n4.size; i += 1) {
      if (n4.children[i]) continue
      const c = n4.offsetToGlobal(i)
      if (tree.getValue(c[0], c[1], c[2]) < 0) {
        n4.values[i] = 1
        n4.active[i] = 1
      }
    }
  }
  for (const n5 of result.node5s()) {
    for (let i = 0; i < n5.size; i += 1) {
      if (n5.children[i]) continue
      const c = n5.offsetToGlobal(i)
      if (tree.getValue(c[0], c[1], c[2]) < 0) {
        n5.values[i] = 1
        n5.active[i] = 1
      }
    }
  }
  for (const entry of tree.rootEntries()) {
    if (!entry.child && entry.value[0] < 0) result.addTile(3, entry.origin[0], entry.origin[1], entry.origin[2], 1, true)
  }
  return result
}

/** Multiplies every active value (voxels and tiles) by a float factor. */
export function scaleActiveValues(tree: VdbTree, factor: number) {
  const fac = f(factor)
  modifyActiveValues(tree, (v) => f(v * fac))
}

/** Applies fn to every active value (scalar trees). */
export function modifyActiveValues(tree: VdbTree, fn: (v: number) => number) {
  for (const entry of tree.root.values()) {
    if (!entry.child) {
      if (entry.active) entry.value[0] = fn(entry.value[0])
      continue
    }
    const n5 = entry.child
    for (let i = 0; i < n5.size; i += 1) {
      const n4 = n5.children[i]
      if (!n4) {
        if (n5.active[i]) n5.values[i] = fn(n5.values[i])
        continue
      }
      modifyNode4(n4, fn)
    }
  }
}

function modifyNode4(n4: Node4, fn: (v: number) => number) {
  for (let j = 0; j < n4.size; j += 1) {
    const leaf = n4.children[j]
    if (!leaf) {
      if (n4.active[j]) n4.values[j] = fn(n4.values[j])
      continue
    }
    for (let k = 0; k < LEAF_SIZE; k += 1) if (leaf.mask[k]) leaf.values[k] = fn(leaf.values[k])
  }
}

/**
 * openvdb::tools::ParticlesToLevelSet::rasterizeSpheres into a grid with background 1 and
 * unit voxels (as Blender's points_to_sdf_grid_impl uses it). Positions and radii are in
 * voxel units. Rmin = 0, Rmax = FLT_MAX.
 */
export function particlesToLevelSet(positions: ArrayLike<number>, radii: ArrayLike<number>): VdbTree {
  const tree = new VdbTree(1)
  const background = 1
  const w = 1 // half width = background / dx
  const inside = -background
  for (let n = 0; n < radii.length; n += 1) {
    const R = radii[n]
    if (R < 0) continue
    const P = [positions[n * 3], positions[n * 3 + 1], positions[n * 3 + 2]]
    const max = R + w
    const max2 = max * max
    const min2 = Math.max(0, R - w) ** 2
    const lo = [Math.floor(P[0] - max), Math.floor(P[1] - max), Math.floor(P[2] - max)]
    const hi = [Math.ceil(P[0] + max), Math.ceil(P[1] + max), Math.ceil(P[2] + max)]
    for (let x = lo[0]; x <= hi[0]; x += 1) {
      const x2 = (x - P[0]) ** 2
      for (let y = lo[1]; y <= hi[1]; y += 1) {
        const x2y2 = x2 + (y - P[1]) ** 2
        for (let z = lo[2]; z <= hi[2]; z += 1) {
          const d2 = x2y2 + (z - P[2]) ** 2
          if (d2 >= max2) continue
          const active = tree.isValueOn(x, y, z)
          const v = tree.getValue(x, y, z)
          if (!active && v < 0) continue
          if (d2 <= min2) {
            tree.setValueOff(x, y, z, inside)
            continue
          }
          const d = f(Math.sqrt(d2) - R)
          if (d < v) tree.setValueOn(x, y, z, d)
        }
      }
    }
  }
  return tree
}
