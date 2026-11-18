/**
 * Emulation of OpenVDB's default tree configuration (Tree4<T, 5, 4, 3>):
 * root (hash map of 4096^3 nodes) -> InternalNode<5> (32^3 children of 128^3)
 * -> InternalNode<4> (16^3 children of 8^3) -> LeafNode<3> (8^3 voxels).
 *
 * Several OpenVDB algorithms depend on the exact node layout (leaf existence, tiles,
 * pruning, signed flood fill), so the structure is mirrored instead of using a flat
 * sparse map. Values are stored as float32 (channels: 1 for scalar grids, 3 for vectors).
 */

export const LEAF_DIM = 8
export const LEAF_SIZE = 512

export type Coord = [number, number, number]

export class LeafNode {
  readonly origin: Coord
  readonly values: Float32Array
  readonly mask: Uint8Array
  readonly channels: number

  constructor(origin: Coord, channels: number, fill: ArrayLike<number>, active: boolean) {
    this.origin = origin
    this.channels = channels
    this.values = new Float32Array(LEAF_SIZE * channels)
    this.mask = new Uint8Array(LEAF_SIZE)
    if (channels === 1) {
      this.values.fill(fill[0] ?? 0)
    } else {
      for (let i = 0; i < LEAF_SIZE; i += 1) {
        for (let c = 0; c < channels; c += 1) this.values[i * channels + c] = fill[c] ?? 0
      }
    }
    if (active) this.mask.fill(1)
  }

  static offset(x: number, y: number, z: number) {
    return ((x & 7) << 6) | ((y & 7) << 3) | (z & 7)
  }

  static localCoord(offset: number): Coord {
    return [offset >> 6, (offset >> 3) & 7, offset & 7]
  }

  globalCoord(offset: number): Coord {
    return [this.origin[0] + (offset >> 6), this.origin[1] + ((offset >> 3) & 7), this.origin[2] + (offset & 7)]
  }

  onCount() {
    let count = 0
    for (let i = 0; i < LEAF_SIZE; i += 1) count += this.mask[i]
    return count
  }

  isInactive() {
    for (let i = 0; i < LEAF_SIZE; i += 1) if (this.mask[i]) return false
    return true
  }

  clone(): LeafNode {
    const copy = new LeafNode([this.origin[0], this.origin[1], this.origin[2]], this.channels, [0], false)
    copy.values.set(this.values)
    copy.mask.set(this.mask)
    return copy
  }

  firstValue() {
    return this.values[0]
  }

  lastValue() {
    return this.values[(LEAF_SIZE - 1) * this.channels]
  }
}

class InternalNode<Child> {
  readonly origin: Coord
  readonly log2: number
  readonly childTotal: number
  readonly size: number
  readonly channels: number
  readonly children: Array<Child | undefined>
  readonly values: Float32Array
  readonly active: Uint8Array

  constructor(origin: Coord, log2: number, childTotal: number, channels: number, fill: ArrayLike<number>, active: boolean) {
    this.origin = origin
    this.log2 = log2
    this.childTotal = childTotal
    this.size = 1 << (3 * log2)
    this.channels = channels
    this.children = new Array<Child | undefined>(this.size)
    this.values = new Float32Array(this.size * channels)
    this.active = new Uint8Array(this.size)
    if (channels === 1) {
      this.values.fill(fill[0] ?? 0)
    } else {
      for (let i = 0; i < this.size; i += 1) {
        for (let c = 0; c < channels; c += 1) this.values[i * channels + c] = fill[c] ?? 0
      }
    }
    if (active) this.active.fill(1)
  }

  offset(x: number, y: number, z: number) {
    const mask = (1 << (this.log2 + this.childTotal)) - 1
    const shift = this.childTotal
    return (
      (((x & mask) >> shift) << (2 * this.log2)) |
      (((y & mask) >> shift) << this.log2) |
      ((z & mask) >> shift)
    )
  }

  offsetToGlobal(offset: number): Coord {
    const dim = 1 << this.log2
    const x = offset >> (2 * this.log2)
    const y = (offset >> this.log2) & (dim - 1)
    const z = offset & (dim - 1)
    return [
      this.origin[0] + (x << this.childTotal),
      this.origin[1] + (y << this.childTotal),
      this.origin[2] + (z << this.childTotal),
    ]
  }
}

export class Node4 extends InternalNode<LeafNode> {
  constructor(origin: Coord, channels: number, fill: ArrayLike<number>, active: boolean) {
    super(origin, 4, 3, channels, fill, active)
  }
}

export class Node5 extends InternalNode<Node4> {
  constructor(origin: Coord, channels: number, fill: ArrayLike<number>, active: boolean) {
    super(origin, 5, 7, channels, fill, active)
  }
}

interface RootEntry {
  origin: Coord
  child?: Node5
  value: number[]
  active: boolean
}

const ROOT_MASK = ~4095

function rootKey(x: number, y: number, z: number) {
  return ((x >> 12) + 2048) * 16777216 + ((y >> 12) + 2048) * 4096 + ((z >> 12) + 2048)
}

function compareCoord(a: Coord, b: Coord) {
  return a[0] - b[0] || a[1] - b[1] || a[2] - b[2]
}

export interface ProbeResult {
  value: number
  active: boolean
}

export class VdbTree {
  readonly channels: number
  background: number[]
  root = new Map<number, RootEntry>()
  private cacheKey = -1
  private cacheEntry: RootEntry | undefined = undefined

  constructor(background: number[] | number, channels = 1) {
    this.channels = channels
    this.background = typeof background === "number" ? [background] : background.slice()
    while (this.background.length < channels) this.background.push(0)
  }

  get bg() {
    return this.background[0]
  }

  // ------------------------------------------------------------------ access

  private node5At(x: number, y: number, z: number): RootEntry | undefined {
    const key = rootKey(x, y, z)
    if (key === this.cacheKey) return this.cacheEntry
    const entry = this.root.get(key)
    this.cacheKey = key
    this.cacheEntry = entry
    return entry
  }

  /** Drops the root lookup cache (call after editing the root map). */
  invalidate() {
    this.cacheKey = -1
    this.cacheEntry = undefined
  }

  probeLeaf(x: number, y: number, z: number): LeafNode | undefined {
    const entry = this.node5At(x, y, z)
    const n5 = entry?.child
    if (!n5) return undefined
    const n4 = n5.children[n5.offset(x, y, z)]
    if (!n4) return undefined
    return n4.children[n4.offset(x, y, z)]
  }

  /** Scalar value (channel 0). */
  getValue(x: number, y: number, z: number): number {
    const entry = this.node5At(x, y, z)
    if (!entry) return this.background[0]
    const n5 = entry.child
    if (!n5) return entry.value[0]
    const o5 = n5.offset(x, y, z)
    const n4 = n5.children[o5]
    if (!n4) return n5.values[o5 * this.channels]
    const o4 = n4.offset(x, y, z)
    const leaf = n4.children[o4]
    if (!leaf) return n4.values[o4 * this.channels]
    return leaf.values[LeafNode.offset(x, y, z) * this.channels]
  }

  getVector(x: number, y: number, z: number, out: number[] = []): number[] {
    const c = this.channels
    const entry = this.node5At(x, y, z)
    let source: ArrayLike<number> = this.background
    let base = 0
    if (entry) {
      const n5 = entry.child
      if (!n5) {
        source = entry.value
      } else {
        const o5 = n5.offset(x, y, z)
        const n4 = n5.children[o5]
        if (!n4) {
          source = n5.values
          base = o5 * c
        } else {
          const o4 = n4.offset(x, y, z)
          const leaf = n4.children[o4]
          if (!leaf) {
            source = n4.values
            base = o4 * c
          } else {
            source = leaf.values
            base = LeafNode.offset(x, y, z) * c
          }
        }
      }
    }
    for (let i = 0; i < c; i += 1) out[i] = source[base + i]
    out.length = c
    return out
  }

  isValueOn(x: number, y: number, z: number): boolean {
    const entry = this.node5At(x, y, z)
    if (!entry) return false
    const n5 = entry.child
    if (!n5) return entry.active
    const o5 = n5.offset(x, y, z)
    const n4 = n5.children[o5]
    if (!n4) return n5.active[o5] === 1
    const o4 = n4.offset(x, y, z)
    const leaf = n4.children[o4]
    if (!leaf) return n4.active[o4] === 1
    return leaf.mask[LeafNode.offset(x, y, z)] === 1
  }

  /** OpenVDB probeValue: value plus active state. */
  probeValue(x: number, y: number, z: number, out: ProbeResult): boolean {
    out.value = this.getValue(x, y, z)
    out.active = this.isValueOn(x, y, z)
    return out.active
  }

  /** Depth of the node holding the value: -1 background, 0 root tile, 1 node5 tile, 2 node4 tile, 3 voxel. */
  getValueDepth(x: number, y: number, z: number): number {
    const entry = this.node5At(x, y, z)
    if (!entry) return -1
    const n5 = entry.child
    if (!n5) return 0
    const n4 = n5.children[n5.offset(x, y, z)]
    if (!n4) return 1
    const leaf = n4.children[n4.offset(x, y, z)]
    if (!leaf) return 2
    return 3
  }

  // ------------------------------------------------------------------ mutation

  touchLeaf(x: number, y: number, z: number): LeafNode {
    const key = rootKey(x, y, z)
    let entry = this.root.get(key)
    if (!entry) {
      entry = { origin: [x & ROOT_MASK, y & ROOT_MASK, z & ROOT_MASK], value: this.background.slice(), active: false }
      this.invalidate()
      this.root.set(key, entry)
    }
    if (!entry.child) {
      entry.child = new Node5(entry.origin, this.channels, entry.value, entry.active)
    }
    const n5 = entry.child
    const o5 = n5.offset(x, y, z)
    let n4 = n5.children[o5]
    if (!n4) {
      n4 = new Node4(n5.offsetToGlobal(o5), this.channels, this.tileValue(n5.values, o5), n5.active[o5] === 1)
      n5.children[o5] = n4
    }
    const o4 = n4.offset(x, y, z)
    let leaf = n4.children[o4]
    if (!leaf) {
      leaf = new LeafNode(n4.offsetToGlobal(o4), this.channels, this.tileValue(n4.values, o4), n4.active[o4] === 1)
      n4.children[o4] = leaf
    }
    return leaf
  }

  private tileValue(values: Float32Array, offset: number) {
    const c = this.channels
    const out: number[] = []
    for (let i = 0; i < c; i += 1) out.push(values[offset * c + i])
    return out
  }

  /** Inserts (replacing) a leaf node. */
  addLeaf(leaf: LeafNode) {
    const [x, y, z] = leaf.origin
    this.touchLeaf(x, y, z)
    const n5 = this.root.get(rootKey(x, y, z))!.child!
    const n4 = n5.children[n5.offset(x, y, z)]!
    n4.children[n4.offset(x, y, z)] = leaf
  }

  setValueOn(x: number, y: number, z: number, value: number) {
    const leaf = this.touchLeaf(x, y, z)
    const offset = LeafNode.offset(x, y, z)
    leaf.values[offset * this.channels] = value
    leaf.mask[offset] = 1
  }

  setVectorOn(x: number, y: number, z: number, value: ArrayLike<number>) {
    const leaf = this.touchLeaf(x, y, z)
    const offset = LeafNode.offset(x, y, z)
    for (let c = 0; c < this.channels; c += 1) leaf.values[offset * this.channels + c] = value[c] ?? 0
    leaf.mask[offset] = 1
  }

  setValueOnly(x: number, y: number, z: number, value: number) {
    const leaf = this.touchLeaf(x, y, z)
    leaf.values[LeafNode.offset(x, y, z) * this.channels] = value
  }

  setValueOff(x: number, y: number, z: number, value?: number) {
    const leaf = this.touchLeaf(x, y, z)
    const offset = LeafNode.offset(x, y, z)
    if (value !== undefined) leaf.values[offset * this.channels] = value
    leaf.mask[offset] = 0
  }

  setActiveState(x: number, y: number, z: number, on = true) {
    const leaf = this.touchLeaf(x, y, z)
    leaf.mask[LeafNode.offset(x, y, z)] = on ? 1 : 0
  }

  /** Adds a tile: level 1 = leaf-sized (8^3) tile, 2 = 128^3 tile, 3 = root 4096^3 tile. */
  addTile(level: number, x: number, y: number, z: number, value: number[] | number, active: boolean) {
    const v = typeof value === "number" ? [value] : value
    const key = rootKey(x, y, z)
    if (level >= 3) {
      this.invalidate()
      this.root.set(key, { origin: [x & ROOT_MASK, y & ROOT_MASK, z & ROOT_MASK], value: v.slice(), active })
      return
    }
    let entry = this.root.get(key)
    if (!entry) {
      entry = { origin: [x & ROOT_MASK, y & ROOT_MASK, z & ROOT_MASK], value: this.background.slice(), active: false }
      this.invalidate()
      this.root.set(key, entry)
    }
    if (!entry.child) entry.child = new Node5(entry.origin, this.channels, entry.value, entry.active)
    const n5 = entry.child
    const o5 = n5.offset(x, y, z)
    if (level === 2) {
      n5.children[o5] = undefined
      for (let c = 0; c < this.channels; c += 1) n5.values[o5 * this.channels + c] = v[c] ?? 0
      n5.active[o5] = active ? 1 : 0
      return
    }
    let n4 = n5.children[o5]
    if (!n4) {
      n4 = new Node4(n5.offsetToGlobal(o5), this.channels, this.tileValue(n5.values, o5), n5.active[o5] === 1)
      n5.children[o5] = n4
    }
    const o4 = n4.offset(x, y, z)
    n4.children[o4] = undefined
    for (let c = 0; c < this.channels; c += 1) n4.values[o4 * this.channels + c] = v[c] ?? 0
    n4.active[o4] = active ? 1 : 0
  }

  clear() {
    this.invalidate()
    this.root.clear()
  }

  // ------------------------------------------------------------------ iteration

  /** Root entries in OpenVDB's std::map order (sorted coordinates). */
  rootEntries(): RootEntry[] {
    return Array.from(this.root.values()).sort((a, b) => compareCoord(a.origin, b.origin))
  }

  node5s(): Node5[] {
    const out: Node5[] = []
    for (const entry of this.rootEntries()) if (entry.child) out.push(entry.child)
    return out
  }

  node4s(): Node4[] {
    const out: Node4[] = []
    for (const n5 of this.node5s()) {
      for (let i = 0; i < n5.size; i += 1) {
        const child = n5.children[i]
        if (child) out.push(child)
      }
    }
    return out
  }

  leaves(): LeafNode[] {
    const out: LeafNode[] = []
    for (const n4 of this.node4s()) {
      for (let i = 0; i < n4.size; i += 1) {
        const child = n4.children[i]
        if (child) out.push(child)
      }
    }
    return out
  }

  leafCount() {
    return this.leaves().length
  }

  /**
   * Visits every active value: voxels (dim 1) and tiles (dim 8, 128 or 4096).
   * The callback receives the tile/voxel min corner and its edge length.
   */
  forEachActive(callback: (x: number, y: number, z: number, dim: number, values: Float32Array | number[], index: number) => void) {
    for (const entry of this.rootEntries()) {
      if (!entry.child) {
        if (entry.active) callback(entry.origin[0], entry.origin[1], entry.origin[2], 4096, entry.value, 0)
        continue
      }
      const n5 = entry.child
      for (let o5 = 0; o5 < n5.size; o5 += 1) {
        const n4 = n5.children[o5]
        if (!n4) {
          if (n5.active[o5]) {
            const c = n5.offsetToGlobal(o5)
            callback(c[0], c[1], c[2], 128, n5.values, o5 * this.channels)
          }
          continue
        }
        for (let o4 = 0; o4 < n4.size; o4 += 1) {
          const leaf = n4.children[o4]
          if (!leaf) {
            if (n4.active[o4]) {
              const c = n4.offsetToGlobal(o4)
              callback(c[0], c[1], c[2], 8, n4.values, o4 * this.channels)
            }
            continue
          }
          for (let i = 0; i < LEAF_SIZE; i += 1) {
            if (!leaf.mask[i]) continue
            callback(leaf.origin[0] + (i >> 6), leaf.origin[1] + ((i >> 3) & 7), leaf.origin[2] + (i & 7), 1, leaf.values, i * this.channels)
          }
        }
      }
    }
  }

  /** Visits active voxels one by one (tiles are expanded). */
  forEachActiveVoxel(callback: (x: number, y: number, z: number, values: Float32Array | number[], index: number) => void) {
    this.forEachActive((x, y, z, dim, values, index) => {
      if (dim === 1) {
        callback(x, y, z, values, index)
        return
      }
      for (let i = 0; i < dim; i += 1) {
        for (let j = 0; j < dim; j += 1) {
          for (let k = 0; k < dim; k += 1) callback(x + i, y + j, z + k, values, index)
        }
      }
    })
  }

  activeVoxelCount() {
    let count = 0
    this.forEachActive((_x, _y, _z, dim) => {
      count += dim * dim * dim
    })
    return count
  }

  activeTileCount() {
    let count = 0
    this.forEachActive((_x, _y, _z, dim) => {
      if (dim > 1) count += 1
    })
    return count
  }

  /** Inclusive index-space bounding box of active values, or null when empty. */
  evalActiveVoxelBoundingBox(): { min: Coord; max: Coord } | null {
    const min: Coord = [Infinity, Infinity, Infinity]
    const max: Coord = [-Infinity, -Infinity, -Infinity]
    let any = false
    this.forEachActive((x, y, z, dim) => {
      any = true
      if (x < min[0]) min[0] = x
      if (y < min[1]) min[1] = y
      if (z < min[2]) min[2] = z
      if (x + dim - 1 > max[0]) max[0] = x + dim - 1
      if (y + dim - 1 > max[1]) max[1] = y + dim - 1
      if (z + dim - 1 > max[2]) max[2] = z + dim - 1
    })
    return any ? { min, max } : null
  }

  /** Bounding box of all leaf nodes (inclusive voxel coords). */
  evalLeafBoundingBox(): { min: Coord; max: Coord } | null {
    const leaves = this.leaves()
    if (leaves.length === 0) return null
    const min: Coord = [Infinity, Infinity, Infinity]
    const max: Coord = [-Infinity, -Infinity, -Infinity]
    for (const leaf of leaves) {
      for (let a = 0; a < 3; a += 1) {
        min[a] = Math.min(min[a], leaf.origin[a])
        max[a] = Math.max(max[a], leaf.origin[a] + 7)
      }
    }
    return { min, max }
  }

  empty() {
    for (const entry of this.root.values()) {
      if (entry.child || entry.active || entry.value[0] !== this.background[0]) return false
    }
    return true
  }

  clone(): VdbTree {
    const copy = new VdbTree(this.background, this.channels)
    for (const [key, entry] of this.root) {
      const next: RootEntry = { origin: entry.origin, value: entry.value.slice(), active: entry.active }
      if (entry.child) {
        const n5 = entry.child
        const c5 = new Node5(n5.origin, this.channels, [0], false)
        c5.values.set(n5.values)
        c5.active.set(n5.active)
        for (let i = 0; i < n5.size; i += 1) {
          const n4 = n5.children[i]
          if (!n4) continue
          const c4 = new Node4(n4.origin, this.channels, [0], false)
          c4.values.set(n4.values)
          c4.active.set(n4.active)
          for (let j = 0; j < n4.size; j += 1) {
            const leaf = n4.children[j]
            if (leaf) c4.children[j] = leaf.clone()
          }
          c5.children[i] = c4
        }
        next.child = c5
      }
      copy.root.set(key, next)
    }
    return copy
  }

  /** New empty tree with the same topology (active states) and given background; values = background. */
  topologyCopy(background: number[] | number, channels = this.channels): VdbTree {
    const copy = new VdbTree(background, channels)
    this.forEachActive((x, y, z, dim) => {
      if (dim === 1) {
        copy.setVectorOn(x, y, z, copy.background)
      } else {
        copy.addTile(dim === 8 ? 1 : dim === 128 ? 2 : 3, x, y, z, copy.background, true)
      }
    })
    return copy
  }

  /** Expands active tiles into active leaf voxels (OpenVDB voxelizeActiveTiles). */
  voxelizeActiveTiles() {
    const tiles: Array<[number, number, number, number, number[]]> = []
    this.forEachActive((x, y, z, dim, values, index) => {
      if (dim > 1) {
        const v: number[] = []
        for (let c = 0; c < this.channels; c += 1) v.push(values[index + c])
        tiles.push([x, y, z, dim, v])
      }
    })
    for (const [x, y, z, dim, v] of tiles) {
      for (let i = 0; i < dim; i += LEAF_DIM) {
        for (let j = 0; j < dim; j += LEAF_DIM) {
          for (let k = 0; k < dim; k += LEAF_DIM) {
            const leaf = this.touchLeaf(x + i, y + j, z + k)
            for (let n = 0; n < LEAF_SIZE; n += 1) {
              for (let c = 0; c < this.channels; c += 1) leaf.values[n * this.channels + c] = v[c]
              leaf.mask[n] = 1
            }
          }
        }
      }
    }
  }

  // ------------------------------------------------------------------ pruning

  /** OpenVDB tools::prune (tolerance prune; constant leaves/nodes become tiles with the median value). */
  prune(tolerance = 0) {
    const c = this.channels
    for (const entry of this.rootEntries()) {
      const n5 = entry.child
      if (!n5) continue
      for (let o5 = 0; o5 < n5.size; o5 += 1) {
        const n4 = n5.children[o5]
        if (!n4) continue
        for (let o4 = 0; o4 < n4.size; o4 += 1) {
          const leaf = n4.children[o4]
          if (!leaf) continue
          const constant = leafIsConstant(leaf, tolerance)
          if (constant) {
            n4.children[o4] = undefined
            const median = leafMedian(leaf)
            for (let k = 0; k < c; k += 1) n4.values[o4 * c + k] = median[k]
            n4.active[o4] = constant.active ? 1 : 0
          }
        }
        const constant4 = internalIsConstant(n4, tolerance)
        if (constant4) {
          n5.children[o5] = undefined
          const median = internalMedian(n4)
          for (let k = 0; k < c; k += 1) n5.values[o5 * c + k] = median[k]
          n5.active[o5] = constant4.active ? 1 : 0
        }
      }
      const constant5 = internalIsConstant(n5, tolerance)
      if (constant5) {
        entry.child = undefined
        entry.value = internalMedian(n5)
        entry.active = constant5.active
      }
    }
    this.eraseBackgroundTiles()
  }

  /** OpenVDB tools::pruneInactive / pruneInactiveWithValue. */
  pruneInactive(value: number[] = this.background) {
    this.pruneWith(() => value)
  }

  /** OpenVDB tools::pruneLevelSet. */
  pruneLevelSet(outside = Math.abs(this.background[0]), inside = -outside) {
    this.pruneWith((first) => (first < 0 ? [inside] : [outside]))
  }

  private pruneWith(tileValue: (firstValue: number) => number[]) {
    const c = this.channels
    for (const entry of this.rootEntries()) {
      const n5 = entry.child
      if (!n5) continue
      for (let o5 = 0; o5 < n5.size; o5 += 1) {
        const n4 = n5.children[o5]
        if (!n4) continue
        for (let o4 = 0; o4 < n4.size; o4 += 1) {
          const leaf = n4.children[o4]
          if (!leaf || !leaf.isInactive()) continue
          const v = tileValue(leaf.firstValue())
          n4.children[o4] = undefined
          for (let k = 0; k < c; k += 1) n4.values[o4 * c + k] = v[k] ?? 0
          n4.active[o4] = 0
        }
        if (internalIsInactive(n4)) {
          const v = tileValue(firstValueOf4(n4))
          n5.children[o5] = undefined
          for (let k = 0; k < c; k += 1) n5.values[o5 * c + k] = v[k] ?? 0
          n5.active[o5] = 0
        }
      }
      if (internalIsInactive(n5)) {
        const v = tileValue(firstValueOf5(n5))
        entry.child = undefined
        entry.value = v.slice()
        entry.active = false
      }
    }
    this.eraseBackgroundTiles()
  }

  eraseBackgroundTiles() {
    for (const [key, entry] of this.root) {
      if (entry.child || entry.active) continue
      let same = true
      for (let c = 0; c < this.channels; c += 1) if (entry.value[c] !== this.background[c]) same = false
      if (same) {
        this.invalidate()
        this.root.delete(key)
      }
    }
  }

  // ------------------------------------------------------------------ level set helpers

  /** OpenVDB tools::signedFloodFillWithValues (scalar trees). */
  signedFloodFillWithValues(outsideValue: number, insideValue: number) {
    const outside = Math.fround(Math.abs(outsideValue))
    const inside = Math.fround(-Math.abs(insideValue))
    // Bottom-up: leaves, node4, node5, root.
    for (const leaf of this.leaves()) floodFillLeaf(leaf, outside, inside)
    for (const n4 of this.node4s()) floodFillInternal(n4, outside, inside, (child) => (child as LeafNode).firstValue(), (child) => (child as LeafNode).lastValue())
    for (const n5 of this.node5s()) floodFillInternal(n5, outside, inside, (child) => firstValueOf4(child as Node4), (child) => lastValueOf4(child as Node4))
    const keys = this.rootEntries().filter((entry) => entry.child)
    for (let i = 0; i + 1 < keys.length; i += 1) {
      const a = keys[i]
      const b = keys[i + 1]
      const d = [b.origin[0] - a.origin[0], b.origin[1] - a.origin[1], b.origin[2] - a.origin[2]]
      if (d[0] !== 0 || d[1] !== 0 || d[2] === 4096) continue
      const fillA = lastValueOf5(a.child!)
      const fillB = firstValueOf5(b.child!)
      if (!(fillA < 0) || !(fillB < 0)) continue
      for (let z = a.origin[2] + 4096; z !== b.origin[2]; z += 4096) {
        this.addTile(3, a.origin[0], a.origin[1], z, inside, false)
      }
    }
    this.background = [outside]
  }
}

function leafIsConstant(leaf: LeafNode, tolerance: number): { active: boolean } | null {
  const c = leaf.channels
  const state = leaf.mask[0]
  for (let i = 1; i < LEAF_SIZE; i += 1) if (leaf.mask[i] !== state) return null
  // OpenVDB isConstant: (max - min) <= tolerance per component.
  for (let k = 0; k < c; k += 1) {
    let min = Infinity
    let max = -Infinity
    for (let i = 0; i < LEAF_SIZE; i += 1) {
      const v = leaf.values[i * c + k]
      if (v < min) min = v
      if (v > max) max = v
    }
    if (max - min > tolerance) return null
  }
  return { active: state === 1 }
}

function leafMedian(leaf: LeafNode): number[] {
  const c = leaf.channels
  const out: number[] = []
  for (let k = 0; k < c; k += 1) {
    const values: number[] = []
    for (let i = 0; i < LEAF_SIZE; i += 1) values.push(leaf.values[i * c + k])
    values.sort((a, b) => a - b)
    out.push(values[(LEAF_SIZE - 1) >> 1])
  }
  return out
}

function internalIsConstant(node: InternalNode<unknown>, tolerance: number): { active: boolean } | null {
  for (let i = 0; i < node.size; i += 1) if (node.children[i]) return null
  const state = node.active[0]
  for (let i = 1; i < node.size; i += 1) if (node.active[i] !== state) return null
  const c = node.channels
  for (let k = 0; k < c; k += 1) {
    let min = Infinity
    let max = -Infinity
    for (let i = 0; i < node.size; i += 1) {
      const v = node.values[i * c + k]
      if (v < min) min = v
      if (v > max) max = v
    }
    if (max - min > tolerance) return null
  }
  return { active: state === 1 }
}

function internalMedian(node: InternalNode<unknown>): number[] {
  const c = node.channels
  const out: number[] = []
  for (let k = 0; k < c; k += 1) {
    const values: number[] = []
    for (let i = 0; i < node.size; i += 1) values.push(node.values[i * c + k])
    values.sort((a, b) => a - b)
    out.push(values[(node.size - 1) >> 1])
  }
  return out
}

function internalIsInactive(node: InternalNode<unknown>) {
  for (let i = 0; i < node.size; i += 1) {
    if (node.children[i] || node.active[i]) return false
  }
  return true
}

export function firstValueOf4(node: Node4): number {
  const child = node.children[0]
  return child ? child.firstValue() : node.values[0]
}

export function lastValueOf4(node: Node4): number {
  const last = node.size - 1
  const child = node.children[last]
  return child ? child.lastValue() : node.values[last * node.channels]
}

export function firstValueOf5(node: Node5): number {
  const child = node.children[0]
  return child ? firstValueOf4(child) : node.values[0]
}

export function lastValueOf5(node: Node5): number {
  const last = node.size - 1
  const child = node.children[last]
  return child ? lastValueOf4(child) : node.values[last * node.channels]
}

function floodFillLeaf(leaf: LeafNode, outside: number, inside: number) {
  const buffer = leaf.values
  let first = -1
  for (let i = 0; i < LEAF_SIZE; i += 1) {
    if (leaf.mask[i]) {
      first = i
      break
    }
  }
  if (first >= 0) {
    let xInside = buffer[first] < 0
    let yInside: boolean
    let zInside: boolean
    for (let x = 0; x < 8; x += 1) {
      const x00 = x << 6
      if (leaf.mask[x00]) xInside = buffer[x00] < 0
      yInside = xInside
      for (let y = 0; y < 8; y += 1) {
        const xy0 = x00 + (y << 3)
        if (leaf.mask[xy0]) yInside = buffer[xy0] < 0
        zInside = yInside
        for (let z = 0; z < 8; z += 1) {
          const xyz = xy0 + z
          if (leaf.mask[xyz]) {
            zInside = buffer[xyz] < 0
          } else {
            buffer[xyz] = zInside ? inside : outside
          }
        }
      }
    }
  } else {
    buffer.fill(buffer[0] < 0 ? inside : outside)
  }
}

function floodFillInternal(
  node: InternalNode<unknown>,
  outside: number,
  inside: number,
  firstOf: (child: unknown) => number,
  lastOf: (child: unknown) => number,
) {
  const dim = 1 << node.log2
  let first = -1
  for (let i = 0; i < node.size; i += 1) {
    if (node.children[i]) {
      first = i
      break
    }
  }
  if (first >= 0) {
    let xInside = firstOf(node.children[first]) < 0
    let yInside: boolean
    let zInside: boolean
    for (let x = 0; x < dim; x += 1) {
      const x00 = x << (2 * node.log2)
      if (node.children[x00]) xInside = lastOf(node.children[x00]) < 0
      yInside = xInside
      for (let y = 0; y < dim; y += 1) {
        const xy0 = x00 + (y << node.log2)
        if (node.children[xy0]) yInside = lastOf(node.children[xy0]) < 0
        zInside = yInside
        for (let z = 0; z < dim; z += 1) {
          const xyz = xy0 + z
          if (node.children[xyz]) {
            zInside = lastOf(node.children[xyz]) < 0
          } else {
            node.values[xyz * node.channels] = zInside ? inside : outside
          }
        }
      }
    }
  } else {
    const v = node.values[0] < 0 ? inside : outside
    for (let i = 0; i < node.size; i += 1) node.values[i * node.channels] = v
  }
}
