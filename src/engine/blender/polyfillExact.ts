/**
 * Exact TypeScript port of Blender's 2D polygon triangulation helpers.
 *
 * Sources (Blender, GPL-2.0-or-later):
 * - blenlib/intern/polyfill_2d.cc           -> polyfillCalc (BLI_polyfill_calc)
 *     Default build options are ported: USE_CLIP_EVEN, USE_CONVEX_SKIP, USE_CLIP_SWEEP,
 *     USE_KDTREE, USE_KDTREE_INDEX_CACHE, USE_PRECOMPUTED_ISECT.
 * - blenlib/intern/polyfill_2d_beautify.cc  -> polyfillBeautify (BLI_polyfill_beautify),
 *     beautifyQuadRotateCalcEx (BLI_polyfill_beautify_quad_rotate_calc_ex),
 *     edgeCalcRotateBeautyArea (BLI_polyfill_edge_calc_rotate_beauty__area)
 * - blenlib/intern/BLI_heap.cc              -> internal min-heap (same sift/tie behaviour)
 * - blenlib/intern/math_geom.cc             -> isQuadFlipV3, axisDominantV3ToM3(Negate), cross_poly_v2
 * - blenlib/intern/math_vector.cc           -> ortho_basis_v3v3_v3
 * - blenlib/intern/math_matrix_c.cc         -> projectToM3 (mul_v2_m3v3)
 *
 * All arithmetic is done with float32 semantics (Math.fround after every operation),
 * mirroring Blender's `float` code so that sign/tie decisions match. (FMA contraction is
 * assumed to be off, as with a baseline x86-64 build.)
 */

const f32 = Math.fround;
const UNSET = 0xffffffff; /* uint32_t(-1) / UINT_MAX */
const FLT_MAX = 3.4028234663852886e38;
const FLT_EPSILON = 1.1920928955078125e-7;
const ONE_THIRD = f32(1 / 3);

export type Vec2Like = ArrayLike<number>;
export type Vec3Like = ArrayLike<number>;
export type Tri = [number, number, number];

/* -------------------------------------------------------------------- */
/* Float32 helpers */

/** `float` coords packed as [x0, y0, x1, y1, ...]. */
function packCoords(coords: ArrayLike<ArrayLike<number>>): Float32Array {
  const n = coords.length;
  const out = new Float32Array(n * 2);
  for (let i = 0; i < n; i++) {
    out[i * 2] = coords[i][0];
    out[i * 2 + 1] = coords[i][1];
  }
  return out;
}

/** `cross_tri_v2` (math_geom_inline.cc). */
function crossTriV2(
  ax: number,
  ay: number,
  bx: number,
  by: number,
  cx: number,
  cy: number,
): number {
  return f32(f32(f32(ax - bx) * f32(by - cy)) + f32(f32(ay - by) * f32(cx - bx)));
}

/** `len_v2v2`. */
function lenV2V2(ax: number, ay: number, bx: number, by: number): number {
  const x = f32(ax - bx);
  const y = f32(ay - by);
  return f32(Math.sqrt(f32(f32(x * x) + f32(y * y))));
}

/* -------------------------------------------------------------------- */
/* polyfill_2d.cc */

const CONCAVE = -1;
const TANGENTIAL = 0;
const CONVEX = 1;

const INDEX_CACHE_DIRTY = 1;
const KDNODE_FLAG_REMOVED = 1;

interface PolyIndex {
  next: PolyIndex;
  prev: PolyIndex;
  index: number;
  sign: number;
  flag: number;
  indexLastHit: number;
}

interface KDTreeNode2D {
  neg: number;
  pos: number;
  index: number;
  axis: number;
  flag: number;
  parent: number;
}

interface KDTree2D {
  nodes: KDTreeNode2D[];
  coords: Float32Array;
  root: number;
  nodeNum: number;
  nodesMap: Uint32Array;
}

interface PolyFill {
  indices: PolyIndex;
  coords: Float32Array;
  coordsNum: number;
  coordsNumConcave: number;
  tris: Tri[];
  kdtree: KDTree2D;
}

interface TriIsectPrecomputed {
  e0x: number;
  e0y: number;
  e1x: number;
  e1y: number;
  e2x: number;
  e2y: number;
  c0: number;
  c1: number;
  c2: number;
}

function signumEnum(a: number): number {
  if (a > 0) return CONVEX;
  if (a === 0) return TANGENTIAL;
  return CONCAVE;
}

/** `area_tri_signed_v2_alt_2x` */
function areaTriSignedV2Alt2x(co: Float32Array, i1: number, i2: number, i3: number): number {
  const v1x = co[i1 * 2];
  const v1y = co[i1 * 2 + 1];
  const d2x = f32(co[i2 * 2] - v1x);
  const d2y = f32(co[i2 * 2 + 1] - v1y);
  const d3x = f32(co[i3 * 2] - v1x);
  const d3y = f32(co[i3 * 2 + 1] - v1y);
  return f32(f32(d2x * d3y) - f32(d3x * d2y));
}

/** `span_tri_v2_sign` */
function spanTriV2Sign(co: Float32Array, i1: number, i2: number, i3: number): number {
  return signumEnum(areaTriSignedV2Alt2x(co, i3, i2, i1));
}

function triIsectPrecomputedInit(
  co: Float32Array,
  i0: number,
  i1: number,
  i2: number,
): TriIsectPrecomputed {
  const v0x = co[i0 * 2];
  const v0y = co[i0 * 2 + 1];
  const v1x = co[i1 * 2];
  const v1y = co[i1 * 2 + 1];
  const v2x = co[i2 * 2];
  const v2y = co[i2 * 2 + 1];
  const e0x = f32(v1x - v0x);
  const e0y = f32(v1y - v0y);
  const e1x = f32(v2x - v1x);
  const e1y = f32(v2y - v1y);
  const e2x = f32(v0x - v2x);
  const e2y = f32(v0y - v2y);
  return {
    e0x,
    e0y,
    e1x,
    e1y,
    e2x,
    e2y,
    c0: f32(f32(e0x * v0y) - f32(v0x * e0y)),
    c1: f32(f32(e1x * v1y) - f32(v1x * e1y)),
    c2: f32(f32(e2x * v2y) - f32(v2x * e2y)),
  };
}

function triIsectPrecomputedTest(t: TriIsectPrecomputed, x: number, y: number): boolean {
  return (
    f32(f32(f32(t.e1y * x) - f32(t.e1x * y)) + t.c1) >= 0 &&
    f32(f32(f32(t.e2y * x) - f32(t.e2x * y)) + t.c2) >= 0 &&
    f32(f32(f32(t.e0y * x) - f32(t.e0x * y)) + t.c0) >= 0
  );
}

function kdtree2dInit(tree: KDTree2D, coordsNum: number, indices: PolyIndex[]): void {
  for (let i = 0; i < coordsNum; i++) {
    if (indices[i].sign !== CONVEX) {
      tree.nodes.push({
        neg: UNSET,
        pos: UNSET,
        index: indices[i].index,
        axis: 0,
        flag: 0,
        parent: UNSET,
      });
    }
  }
}

/** `nodes` sub-array always starts at `ofs` (as in the C code). */
function kdtree2dBalanceRecursive(
  nodes: KDTreeNode2D[],
  nodeNum: number,
  axis: number,
  coords: Float32Array,
  ofs: number,
): number {
  if (nodeNum <= 0) return UNSET;
  if (nodeNum === 1) return ofs;

  let neg = 0;
  let pos = nodeNum - 1;
  const median = nodeNum >>> 1;

  const swapHead = (a: number, b: number) => {
    const na = nodes[ofs + a];
    const nb = nodes[ofs + b];
    const tNeg = na.neg;
    const tPos = na.pos;
    const tIdx = na.index;
    na.neg = nb.neg;
    na.pos = nb.pos;
    na.index = nb.index;
    nb.neg = tNeg;
    nb.pos = tPos;
    nb.index = tIdx;
  };
  const coAt = (k: number) => coords[nodes[ofs + k].index * 2 + axis];

  while (pos > neg) {
    const co = coAt(pos);
    let i = neg - 1;
    let j = pos;

    for (;;) {
      while (coAt(++i) < co) {
        /* pass */
      }
      while (coAt(--j) > co && j > neg) {
        /* pass */
      }
      if (i >= j) break;
      swapHead(i, j);
    }

    swapHead(i, pos);
    if (i >= median) pos = i - 1;
    if (i <= median) neg = i + 1;
  }

  const node = nodes[ofs + median];
  node.axis = axis;
  const axisNext = axis ? 0 : 1;
  node.neg = kdtree2dBalanceRecursive(nodes, median, axisNext, coords, ofs);
  node.pos = kdtree2dBalanceRecursive(
    nodes,
    nodeNum - (median + 1),
    axisNext,
    coords,
    median + 1 + ofs,
  );
  return median + ofs;
}

function kdtree2dInitMapping(tree: KDTree2D): void {
  const nodes = tree.nodes;
  for (let i = 0; i < tree.nodeNum; i++) {
    const node = nodes[i];
    if (node.neg !== UNSET) nodes[node.neg].parent = i;
    if (node.pos !== UNSET) nodes[node.pos].parent = i;
    tree.nodesMap[node.index] = i;
  }
  nodes[tree.root].parent = UNSET;
}

function kdtree2dNodeRemove(tree: KDTree2D, index: number): void {
  let nodeIndex = tree.nodesMap[index];
  if (nodeIndex === UNSET) return;

  tree.nodesMap[index] = UNSET;
  let node = tree.nodes[nodeIndex];
  tree.nodeNum -= 1;
  node.flag |= KDNODE_FLAG_REMOVED;

  while (node.parent !== UNSET) {
    let nodeChild: number;
    if (node.neg === UNSET) {
      nodeChild = node.pos;
    } else if (node.pos === UNSET) {
      nodeChild = node.neg;
    } else {
      break;
    }

    const nodeParent = tree.nodes[node.parent];
    if (nodeParent.neg === nodeIndex) {
      nodeParent.neg = nodeChild;
    } else {
      nodeParent.pos = nodeChild;
    }

    if (nodeChild !== UNSET) {
      tree.nodes[nodeChild].parent = node.parent;
    }

    if ((nodeParent.flag & KDNODE_FLAG_REMOVED) === 0) break;
    nodeIndex = node.parent;
    node = nodeParent;
  }
}

function kdtree2dIsectTriRecursive(
  tree: KDTree2D,
  i0: number,
  i1: number,
  i2: number,
  triIsect: TriIsectPrecomputed,
  center: [number, number],
  bmin: [number, number],
  bmax: [number, number],
  node: KDTreeNode2D,
): number {
  const coords = tree.coords;
  const cox = coords[node.index * 2];
  const coy = coords[node.index * 2 + 1];

  if ((node.flag & KDNODE_FLAG_REMOVED) === 0) {
    if (triIsectPrecomputedTest(triIsect, cox, coy)) {
      if (node.index !== i0 && node.index !== i1 && node.index !== i2) {
        return node.index;
      }
    }
  }

  const coAxis = node.axis ? coy : cox;
  const recurseNeg = (): number =>
    node.neg !== UNSET && coAxis >= bmin[node.axis]
      ? kdtree2dIsectTriRecursive(tree, i0, i1, i2, triIsect, center, bmin, bmax, tree.nodes[node.neg])
      : UNSET;
  const recursePos = (): number =>
    node.pos !== UNSET && coAxis <= bmax[node.axis]
      ? kdtree2dIsectTriRecursive(tree, i0, i1, i2, triIsect, center, bmin, bmax, tree.nodes[node.pos])
      : UNSET;

  let result: number;
  if (center[node.axis] > coAxis) {
    result = recursePos();
    if (result === UNSET) result = recurseNeg();
  } else {
    result = recurseNeg();
    if (result === UNSET) result = recursePos();
  }
  return result;
}

function kdtree2dIsectTriSingle(
  tree: KDTree2D,
  i0: number,
  i1: number,
  i2: number,
  testIndex: number,
): boolean {
  if (
    tree.nodesMap[testIndex] !== UNSET &&
    testIndex !== i0 &&
    testIndex !== i1 &&
    testIndex !== i2
  ) {
    const t = triIsectPrecomputedInit(tree.coords, i0, i1, i2);
    if (triIsectPrecomputedTest(t, tree.coords[testIndex * 2], tree.coords[testIndex * 2 + 1])) {
      return true;
    }
  }
  return false;
}

function kdtree2dIsectTri(tree: KDTree2D, i0: number, i1: number, i2: number): number {
  const c = tree.coords;
  const x0 = c[i0 * 2];
  const y0 = c[i0 * 2 + 1];
  const x1 = c[i1 * 2];
  const y1 = c[i1 * 2 + 1];
  const x2 = c[i2 * 2];
  const y2 = c[i2 * 2 + 1];
  const bmin: [number, number] = [Math.min(x0, x1, x2), Math.min(y0, y1, y2)];
  const bmax: [number, number] = [Math.max(x0, x1, x2), Math.max(y0, y1, y2)];
  const center: [number, number] = [
    f32(f32(f32(x0 + x1) + x2) * ONE_THIRD),
    f32(f32(f32(y0 + y1) + y2) * ONE_THIRD),
  ];
  const triIsect = triIsectPrecomputedInit(c, i0, i1, i2);
  return kdtree2dIsectTriRecursive(
    tree,
    i0,
    i1,
    i2,
    triIsect,
    center,
    bmin,
    bmax,
    tree.nodes[tree.root],
  );
}

function pfCoordRemove(pf: PolyFill, pi: PolyIndex): void {
  if (pf.kdtree.nodeNum) {
    kdtree2dNodeRemove(pf.kdtree, pi.index);
  }
  pi.next.prev = pi.prev;
  pi.prev.next = pi.next;
  if (pf.indices === pi) {
    pf.indices = pi.next;
  }
  pf.coordsNum -= 1;
}

function pfCoordSignCalc(pf: PolyFill, pi: PolyIndex): void {
  pi.sign = spanTriV2Sign(pf.coords, pi.prev.index, pi.index, pi.next.index);
}

function pfEarTipCheck(pf: PolyFill, piEarTip: PolyIndex, signAccept: number): boolean {
  /* fast-path for circles */
  if (pf.coordsNumConcave === 0) return true;

  if (piEarTip.sign !== signAccept) return false;

  const i0 = piEarTip.index;
  const i1 = piEarTip.next.index;
  const i2 = piEarTip.prev.index;

  const cachedHit = piEarTip.indexLastHit;
  if (cachedHit !== UNSET) {
    if ((piEarTip.flag & INDEX_CACHE_DIRTY) === 0) {
      if (pf.kdtree.nodesMap[cachedHit] !== UNSET) {
        return false;
      }
    } else if (kdtree2dIsectTriSingle(pf.kdtree, i0, i1, i2, cachedHit)) {
      piEarTip.flag &= ~INDEX_CACHE_DIRTY;
      return false;
    }
  }

  const hit = kdtree2dIsectTri(pf.kdtree, i0, i1, i2);
  if (hit !== UNSET) {
    piEarTip.indexLastHit = hit;
    piEarTip.flag &= ~INDEX_CACHE_DIRTY;
    return false;
  }
  return true;
}

function pfEarTipFind(pf: PolyFill, piEarInit: PolyIndex, reverse: boolean): PolyIndex {
  const coordsNum = pf.coordsNum;
  let piEar: PolyIndex;

  for (let signAccept = CONVEX; signAccept >= TANGENTIAL; signAccept--) {
    piEar = piEarInit;
    let i = coordsNum;
    while (i--) {
      if (pfEarTipCheck(pf, piEar, signAccept)) return piEar;
      piEar = reverse ? piEar.prev : piEar.next;
    }
  }

  /* Desperate mode. */
  piEar = piEarInit;
  let i = coordsNum;
  while (i--) {
    if (piEar.sign !== CONCAVE) return piEar;
    piEar = piEar.next;
  }
  return piEar;
}

function pfEarTipCut(pf: PolyFill, piEarTip: PolyIndex): void {
  pf.tris.push([piEarTip.prev.index, piEarTip.index, piEarTip.next.index]);
  pfCoordRemove(pf, piEarTip);
}

function pfTriangulate(pf: PolyFill): void {
  let piEarInit = pf.indices;
  let reverse = false;

  while (pf.coordsNum > 3) {
    const piEar = pfEarTipFind(pf, piEarInit, reverse);

    if (piEar.sign !== CONVEX) pf.coordsNumConcave -= 1;

    const piPrev = piEar.prev;
    const piNext = piEar.next;

    pfEarTipCut(pf, piEar);

    piPrev.flag |= INDEX_CACHE_DIRTY;
    piNext.flag |= INDEX_CACHE_DIRTY;

    const signOrigPrev = piPrev.sign;
    const signOrigNext = piNext.sign;

    if (signOrigPrev !== CONVEX) {
      pfCoordSignCalc(pf, piPrev);
      if (piPrev.sign === CONVEX) {
        pf.coordsNumConcave -= 1;
        kdtree2dNodeRemove(pf.kdtree, piPrev.index);
      }
    }
    if (signOrigNext !== CONVEX) {
      pfCoordSignCalc(pf, piNext);
      if (piNext.sign === CONVEX) {
        pf.coordsNumConcave -= 1;
        kdtree2dNodeRemove(pf.kdtree, piNext.index);
      }
    }

    piEarInit = reverse ? piPrev.prev : piNext.next;
    if (piEarInit.sign !== CONVEX) {
      /* take the extra step since this ear isn't a good candidate */
      piEarInit = reverse ? piEarInit.prev : piEarInit.next;
      reverse = !reverse;
    }
  }

  if (pf.coordsNum === 3) {
    let pi = pf.indices;
    const a = pi.index;
    pi = pi.next;
    const b = pi.index;
    pi = pi.next;
    pf.tris.push([a, b, pi.index]);
  }
}

/** `cross_poly_v2` (trapezium area rule, float accumulation). */
function crossPolyV2(co: Float32Array, nr: number): number {
  let prev = nr - 1;
  let cross = 0;
  for (let a = 0; a < nr; a++) {
    const curr = a;
    cross = f32(
      cross +
        f32(f32(co[prev * 2] - co[curr * 2]) * f32(co[curr * 2 + 1] + co[prev * 2 + 1])),
    );
    prev = curr;
  }
  return cross;
}

/**
 * `BLI_polyfill_calc`: ear-clipping triangulation of a single 2D polygon.
 * Returns `coords.length - 2` triangles (vertex indices), in Blender's exact order.
 * `coordsSign`: 1 / -1 for known winding, 0 to compute from the polygon area.
 */
export function polyfillCalc(
  coords: ArrayLike<[number, number]> | number[][],
  coordsSign: number,
): Tri[] {
  const co = packCoords(coords as ArrayLike<ArrayLike<number>>);
  const coordsNum = coords.length;
  const tris: Tri[] = [];
  if (coordsNum < 3) return tris;

  /* polyfill_prepare */
  let sign = coordsSign;
  if (sign === 0) {
    sign = crossPolyV2(co, coordsNum) <= 0 ? 1 : -1;
  }

  const indices: PolyIndex[] = new Array<PolyIndex>(coordsNum);
  for (let i = 0; i < coordsNum; i++) {
    indices[i] = {
      next: null as unknown as PolyIndex,
      prev: null as unknown as PolyIndex,
      index: sign === 1 ? i : coordsNum - 1 - i,
      sign: 0,
      flag: 0,
      indexLastHit: UNSET,
    };
  }
  for (let i = 0; i < coordsNum; i++) {
    indices[i].next = indices[(i + 1) % coordsNum];
    indices[i].prev = indices[(i + coordsNum - 1) % coordsNum];
  }

  const pf: PolyFill = {
    indices: indices[0],
    coords: co,
    coordsNum,
    coordsNumConcave: 0,
    tris,
    kdtree: {
      nodes: [],
      coords: co,
      root: UNSET,
      nodeNum: 0,
      nodesMap: new Uint32Array(coordsNum).fill(UNSET),
    },
  };

  for (let i = 0; i < coordsNum; i++) {
    const pi = indices[i];
    pfCoordSignCalc(pf, pi);
    if (pi.sign !== CONVEX) pf.coordsNumConcave += 1;
  }

  /* polyfill_calc */
  if (pf.coordsNumConcave) {
    const tree = pf.kdtree;
    tree.nodeNum = pf.coordsNumConcave;
    kdtree2dInit(tree, coordsNum, indices);
    tree.root = kdtree2dBalanceRecursive(tree.nodes, tree.nodeNum, 0, co, 0);
    kdtree2dInitMapping(tree);
  }

  pfTriangulate(pf);
  return tris;
}

/* -------------------------------------------------------------------- */
/* BLI_heap.cc (min-heap, identical sift behaviour for equal values) */

interface HeapNode {
  value: number;
  index: number;
  ptr: number;
}

class BliHeap {
  tree: HeapNode[] = [];

  private swap(i: number, j: number): void {
    const tree = this.tree;
    const pi = tree[i];
    const pj = tree[j];
    pi.index = j;
    tree[j] = pi;
    pj.index = i;
    tree[i] = pj;
  }

  private down(i: number): void {
    const tree = this.tree;
    const size = tree.length;
    for (;;) {
      const l = (i << 1) + 1;
      const r = (i << 1) + 2;
      let smallest = i;
      if (l < size && tree[l].value < tree[smallest].value) smallest = l;
      if (r < size && tree[r].value < tree[smallest].value) smallest = r;
      if (smallest === i) break;
      this.swap(i, smallest);
      i = smallest;
    }
  }

  private up(i: number): void {
    const tree = this.tree;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (tree[p].value < tree[i].value) break;
      this.swap(p, i);
      i = p;
    }
  }

  isEmpty(): boolean {
    return this.tree.length === 0;
  }

  insert(value: number, ptr: number): HeapNode {
    const node: HeapNode = { value: f32(value), index: this.tree.length, ptr };
    this.tree.push(node);
    this.up(node.index);
    return node;
  }

  popMin(): number {
    const tree = this.tree;
    const ptr = tree[0].ptr;
    const size = tree.length - 1;
    if (size) {
      this.swap(0, size);
      tree.pop();
      this.down(0);
    } else {
      tree.pop();
    }
    return ptr;
  }

  remove(node: HeapNode): void {
    let i = node.index;
    while (i > 0) {
      const p = (i - 1) >> 1;
      this.swap(p, i);
      i = p;
    }
    this.popMin();
  }

  valueUpdatePtr(node: HeapNode, value: number, ptr: number): void {
    value = f32(value);
    node.ptr = ptr;
    if (value < node.value) {
      node.value = value;
      this.up(node.index);
    } else if (value > node.value) {
      node.value = value;
      this.down(node.index);
    }
  }
}

/* -------------------------------------------------------------------- */
/* polyfill_2d_beautify.cc */

/**
 * `BLI_polyfill_beautify_quad_rotate_calc_ex`. Returns a negative number when rotating
 * the (2-4) diagonal to (1-3) improves the quad. `rArea` (optional) receives the area value.
 */
export function beautifyQuadRotateCalcEx(
  v1: Vec2Like,
  v2: Vec2Like,
  v3: Vec2Like,
  v4: Vec2Like,
  lockDegenerate: boolean,
  rArea?: { value: number },
): number {
  const x1 = f32(v1[0]);
  const y1 = f32(v1[1]);
  const x2 = f32(v2[0]);
  const y2 = f32(v2[1]);
  const x3 = f32(v3[0]);
  const y3 = f32(v3[1]);
  const x4 = f32(v4[0]);
  const y4 = f32(v4[1]);

  const epsZeroArea = f32(1e-12);
  const area234 = crossTriV2(x2, y2, x3, y3, x4, y4);
  const area241 = crossTriV2(x2, y2, x4, y4, x1, y1);
  const area123 = crossTriV2(x1, y1, x2, y2, x3, y3);
  const area134 = crossTriV2(x1, y1, x3, y3, x4, y4);

  if (rArea) {
    rArea.value = f32(
      f32(
        f32(f32(Math.abs(area234) + Math.abs(area241)) + Math.abs(area123)) +
          Math.abs(area134),
      ) / 8,
    );
  }

  if (area123 >= 0 !== area134 >= 0) return FLT_MAX;
  if (Math.abs(area123) <= epsZeroArea || Math.abs(area134) <= epsZeroArea) return FLT_MAX;

  if (area234 >= 0 !== area241 >= 0) {
    if (lockDegenerate) return FLT_MAX;
    return -FLT_MAX; /* always rotate */
  }
  if (Math.abs(area234) <= epsZeroArea || Math.abs(area241) <= epsZeroArea) {
    return -FLT_MAX; /* always rotate */
  }

  const len12 = lenV2V2(x1, y1, x2, y2);
  const len23 = lenV2V2(x2, y2, x3, y3);
  const len34 = lenV2V2(x3, y3, x4, y4);
  const len41 = lenV2V2(x4, y4, x1, y1);
  const len13 = lenV2V2(x1, y1, x3, y3);
  const len24 = lenV2V2(x2, y2, x4, y4);

  /* edge (2-4), current state */
  let areaA = Math.abs(area234);
  let areaB = Math.abs(area241);
  let primA = f32(f32(len23 + len34) + len24);
  let primB = f32(f32(len41 + len12) + len24);
  const fac24 = f32(f32(areaA / primA) + f32(areaB / primB));

  /* edge (1-3), new state */
  areaA = Math.abs(area123);
  areaB = Math.abs(area134);
  primA = f32(f32(len12 + len23) + len13);
  primB = f32(f32(len34 + len41) + len13);
  const fac13 = f32(f32(areaA / primA) + f32(areaB / primB));

  return f32(fac24 - fac13);
}

/** `ortho_basis_v3v3_v3` (math_vector.cc), float32. */
function orthoBasisV3V3V3(n: number[]): [number[], number[]] {
  const f = f32(f32(n[0] * n[0]) + f32(n[1] * n[1]));
  if (f > FLT_EPSILON) {
    const d = f32(1 / f32(Math.sqrt(f)));
    const n1 = [f32(n[1] * d), f32(-n[0] * d), 0];
    const n2 = [
      f32(-n[2] * n1[1]),
      f32(n[2] * n1[0]),
      f32(f32(n[0] * n1[1]) - f32(n[1] * n1[0])),
    ];
    return [n1, n2];
  }
  return [
    [n[2] < 0 ? -1 : 1, 0, 0],
    [0, 1, 0],
  ];
}

function axisDominantV3ToM3Impl(n: number[]): number[][] {
  const [n1, n2] = orthoBasisV3V3V3(n);
  /* rows (n1, n2, n) then transpose_m3 -> m[col][row] with column j = basis vector j. */
  return [
    [n1[0], n2[0], n[0]],
    [n1[1], n2[1], n[1]],
    [n1[2], n2[2], n[2]],
  ];
}

/**
 * `axis_dominant_v3_to_m3` (math_geom.cc). Normal should be unit length.
 * Layout: Blender memory layout `float m[3][3]` (m[i][j], i = first C index); i.e. after
 * Blender's transpose, `m[i][j]` = component i of basis vector j (j=0: X axis, j=1: Y axis,
 * j=2: normal). Use with {@link projectToM3}.
 */
export function axisDominantV3ToM3(normal: Vec3Like): number[][] {
  return axisDominantV3ToM3Impl([f32(normal[0]), f32(normal[1]), f32(normal[2])]);
}

/**
 * `axis_dominant_v3_to_m3_negate` (math_geom.cc): same as {@link axisDominantV3ToM3} but
 * built from the negated normal (used by Blender's mesh face tessellation).
 * Same Blender memory layout: `m[i][j]` = component i of basis vector j.
 */
export function axisDominantV3ToM3Negate(normal: [number, number, number] | Vec3Like): number[][] {
  return axisDominantV3ToM3Impl([f32(-normal[0]), f32(-normal[1]), f32(-normal[2])]);
}

/** `mul_v2_m3v3`: r[k] = m[0][k]*v0 + m[1][k]*v1 + m[2][k]*v2 (float32). */
export function projectToM3(m: number[][], v: Vec3Like): [number, number] {
  const t0 = f32(v[0]);
  const t1 = f32(v[1]);
  const t2 = f32(v[2]);
  return [
    f32(f32(f32(m[0][0] * t0) + f32(m[1][0] * t1)) + f32(m[2][0] * t2)),
    f32(f32(f32(m[0][1] * t0) + f32(m[1][1] * t1)) + f32(m[2][1] * t2)),
  ];
}

/** `cross_tri_v3` */
function crossTriV3(v1: number[], v2: number[], v3: number[]): number[] {
  const n1x = f32(v1[0] - v2[0]);
  const n2x = f32(v2[0] - v3[0]);
  const n1y = f32(v1[1] - v2[1]);
  const n2y = f32(v2[1] - v3[1]);
  const n1z = f32(v1[2] - v2[2]);
  const n2z = f32(v2[2] - v3[2]);
  return [
    f32(f32(n1y * n2z) - f32(n1z * n2y)),
    f32(f32(n1z * n2x) - f32(n1x * n2z)),
    f32(f32(n1x * n2y) - f32(n1y * n2x)),
  ];
}

function signumIEx(a: number, eps: number): number {
  if (a > eps) return 1;
  if (a < -eps) return -1;
  return 0;
}

const toF3 = (v: Vec3Like): number[] => [f32(v[0]), f32(v[1]), f32(v[2])];

/**
 * `BLI_polyfill_edge_calc_rotate_beauty__area` (polyfill_2d_beautify.cc), 3D inputs.
 * Negative result means rotating edge (2-4) to (1-3) is an improvement; FLT_MAX means never.
 */
export function edgeCalcRotateBeautyArea(
  v1In: Vec3Like,
  v2In: Vec3Like,
  v3In: Vec3Like,
  v4In: Vec3Like,
  lockDegenerate: boolean,
): number {
  const v1 = toF3(v1In);
  const v2 = toF3(v2In);
  const v3 = toF3(v3In);
  const v4 = toF3(v4In);

  const eps = f32(1e-5);
  const noA = crossTriV3(v2, v3, v4);
  const noB = crossTriV3(v2, v4, v1);
  const no = [f32(noA[0] + noB[0]), f32(noA[1] + noB[1]), f32(noA[2] + noB[2])];

  /* normalize_v3 */
  let noScale = f32(f32(f32(no[0] * no[0]) + f32(no[1] * no[1])) + f32(no[2] * no[2]));
  if (noScale > f32(1.0e-35)) {
    noScale = f32(Math.sqrt(noScale));
    const inv = f32(1 / noScale);
    no[0] = f32(no[0] * inv);
    no[1] = f32(no[1] * inv);
    no[2] = f32(no[2] * inv);
  } else {
    noScale = 0;
  }
  if (noScale === 0) return FLT_MAX;

  const axisMat = axisDominantV3ToM3Impl(no);
  const p1 = projectToM3(axisMat, v1);
  const p2 = projectToM3(axisMat, v2);
  const p3 = projectToM3(axisMat, v3);
  const p4 = projectToM3(axisMat, v4);

  if (
    !(
      signumIEx(f32(crossTriV2(p2[0], p2[1], p3[0], p3[1], p4[0], p4[1]) / noScale), eps) +
      signumIEx(f32(crossTriV2(p2[0], p2[1], p4[0], p4[1], p1[0], p1[1]) / noScale), eps)
    )
  ) {
    return FLT_MAX;
  }

  return beautifyQuadRotateCalcEx(p1, p2, p3, p4, lockDegenerate);
}

/**
 * `is_quad_flip_v3` (math_geom.cc). Bit 0: (d12 x d23)·(d34 x d41) < 0;
 * bit 1: (d23 x d34)·(d41 x d12) < 0 (same as C).
 */
export function isQuadFlipV3(v1In: Vec3Like, v2In: Vec3Like, v3In: Vec3Like, v4In: Vec3Like): number {
  const v1 = toF3(v1In);
  const v2 = toF3(v2In);
  const v3 = toF3(v3In);
  const v4 = toF3(v4In);
  const sub = (a: number[], b: number[]) => [f32(a[0] - b[0]), f32(a[1] - b[1]), f32(a[2] - b[2])];
  const cross = (a: number[], b: number[]) => [
    f32(f32(a[1] * b[2]) - f32(a[2] * b[1])),
    f32(f32(a[2] * b[0]) - f32(a[0] * b[2])),
    f32(f32(a[0] * b[1]) - f32(a[1] * b[0])),
  ];
  const dot = (a: number[], b: number[]) =>
    f32(f32(f32(a[0] * b[0]) + f32(a[1] * b[1])) + f32(a[2] * b[2]));

  const d12 = sub(v1, v2);
  const d23 = sub(v2, v3);
  const d34 = sub(v3, v4);
  const d41 = sub(v4, v1);

  let ret = 0;
  if (dot(cross(d12, d23), cross(d34, d41)) < 0) ret |= 1;
  if (dot(cross(d23, d34), cross(d41, d12)) < 0) ret |= 2;
  return ret;
}

interface HalfEdge {
  v: number;
  eNext: number;
  eRadial: number;
  baseIndex: number;
}

function polyedgeRotateBeautyCalc(
  co: Float32Array,
  edges: HalfEdge[],
  eA: HalfEdge,
  rArea?: { value: number },
): number {
  const eB = edges[eA.eRadial];
  const eAOther = edges[edges[eA.eNext].eNext];
  const eBOther = edges[edges[eB.eNext].eNext];
  const p = (i: number): [number, number] => [co[i * 2], co[i * 2 + 1]];
  return beautifyQuadRotateCalcEx(p(eAOther.v), p(eA.v), p(eBOther.v), p(eB.v), false, rArea);
}

/**
 * `BLI_polyfill_beautify`: rotate internal edges of a polyfill triangulation in place
 * for better-shaped triangles. `tris` must be the output of {@link polyfillCalc}
 * for the same `coords` (length coords.length - 2); it is overwritten in place.
 */
export function polyfillBeautify(
  coords: ArrayLike<[number, number]> | number[][],
  tris: Tri[] | number[][],
): void {
  const co = packCoords(coords as ArrayLike<ArrayLike<number>>);
  const coordsNum = coords.length;
  if (coordsNum < 4) return;
  const coordLast = coordsNum - 1;
  const trisLen = coordsNum - 2;
  const halfEdgesLen = 3 * trisLen;

  const halfEdges: HalfEdge[] = new Array<HalfEdge>(halfEdgesLen);
  const orderEdges: { v0: number; v1: number; eHalf: number }[] = [];

  for (let i = 0; i < trisLen; i++) {
    for (let jCurr = 0, jPrev = 2; jCurr < 3; jPrev = jCurr++) {
      const eIndexPrev = i * 3 + jPrev;
      const eIndexCurr = i * 3 + jCurr;
      halfEdges[eIndexPrev] = {
        v: tris[i][jPrev],
        eNext: eIndexCurr,
        eRadial: UNSET,
        baseIndex: UNSET,
      };
      let a = tris[i][jPrev];
      let b = tris[i][jCurr];
      if (a > b) {
        const t = a;
        a = b;
        b = t;
      }
      /* is_boundary_edge */
      if (!(a + 1 === b || (a === 0 && b === coordLast))) {
        orderEdges.push({ v0: a, v1: b, eHalf: eIndexPrev });
      }
    }
  }

  orderEdges.sort((x1, x2) => x1.v0 - x2.v0 || x1.v1 - x2.v1 || x1.eHalf - x2.eHalf);

  for (let i = 0, baseIndex = 0; i + 1 < orderEdges.length; baseIndex++) {
    const oeA = orderEdges[i++];
    const oeB = orderEdges[i++];
    halfEdges[oeA.eHalf].eRadial = oeB.eHalf;
    halfEdges[oeB.eHalf].eRadial = oeA.eHalf;
    halfEdges[oeA.eHalf].baseIndex = baseIndex;
    halfEdges[oeB.eHalf].baseIndex = baseIndex;
  }

  const eheap = new BliHeap();
  const eheapTable: (HeapNode | null)[] = new Array<HeapNode | null>(
    Math.max(0, trisLen - 1),
  ).fill(null);

  /* Build heap. */
  for (let i = 0; i < halfEdgesLen; i++) {
    const e = halfEdges[i];
    if (e.eRadial < i) {
      const cost = polyedgeRotateBeautyCalc(co, halfEdges, e);
      eheapTable[e.baseIndex] = cost < 0 ? eheap.insert(cost, i) : null;
    }
  }

  const updateSingle = (eIdx: number) => {
    const e = halfEdges[eIdx];
    const i = e.baseIndex;
    const area = { value: 0 };
    const cost = polyedgeRotateBeautyCalc(co, halfEdges, e, area);
    if (cost < f32(f32(-1e-6) * Math.max(area.value, 1))) {
      const node = eheapTable[i];
      if (node === null) {
        eheapTable[i] = eheap.insert(cost, eIdx);
      } else {
        eheap.valueUpdatePtr(node, cost, eIdx);
      }
    } else {
      const node = eheapTable[i];
      if (node) {
        eheap.remove(node);
        eheapTable[i] = null;
      }
    }
  };

  while (!eheap.isEmpty()) {
    const eIdx = eheap.popMin();
    const e = halfEdges[eIdx];
    eheapTable[e.baseIndex] = null;

    /* polyedge_rotate */
    const ed: number[] = new Array<number>(6);
    ed[0] = eIdx;
    ed[1] = halfEdges[ed[0]].eNext;
    ed[2] = halfEdges[ed[1]].eNext;
    ed[3] = e.eRadial;
    ed[4] = halfEdges[ed[3]].eNext;
    ed[5] = halfEdges[ed[4]].eNext;
    halfEdges[ed[0]].eNext = ed[2];
    halfEdges[ed[1]].eNext = ed[3];
    halfEdges[ed[2]].eNext = ed[4];
    halfEdges[ed[3]].eNext = ed[5];
    halfEdges[ed[4]].eNext = ed[0];
    halfEdges[ed[5]].eNext = ed[1];
    halfEdges[ed[0]].v = halfEdges[ed[5]].v;
    halfEdges[ed[3]].v = halfEdges[ed[2]].v;

    /* polyedge_beauty_cost_update */
    const eArr: number[] = new Array<number>(4);
    eArr[0] = e.eNext;
    eArr[1] = halfEdges[eArr[0]].eNext;
    const eR = halfEdges[e.eRadial];
    eArr[2] = eR.eNext;
    eArr[3] = halfEdges[eArr[2]].eNext;
    for (let k = 0; k < 4; k++) {
      if (halfEdges[eArr[k]].baseIndex !== UNSET) updateSingle(eArr[k]);
    }
  }

  /* Get triangles from half edge. */
  let triIndex = 0;
  for (let i = 0; i < halfEdgesLen; i++) {
    let e = halfEdges[i];
    if (e.v !== UNSET) {
      const tri = tris[triIndex++];
      tri[0] = e.v;
      e.v = UNSET;
      e = halfEdges[e.eNext];
      tri[1] = e.v;
      e.v = UNSET;
      e = halfEdges[e.eNext];
      tri[2] = e.v;
      e.v = UNSET;
    }
  }
}
