/**
 * Port of Blender's sparse linear solver API (intern/eigen/intern/linear_solver.cc).
 *
 * Blender builds an Eigen SparseMatrix<double> from triplets, optionally forms the normal
 * equations (least squares: MtM x = Mt b), and factorizes with Eigen::SparseLU. The solution of
 * a non-singular system is unique, so this port solves the same double precision system with a
 * banded LU (partial pivoting) after a reverse Cuthill-McKee reordering. Results agree with
 * Eigen up to double round-off.
 */

interface Coeff {
  index: number
  value: number
}

interface Variable {
  value: number
  locked: boolean
  index: number
  a: Coeff[]
}

export class LinearSolver {
  private variables: Variable[]
  private state: "variables" | "matrix" | "solved" = "variables"
  private m = 0
  private n = 0
  private triplets: number[] = []
  private b: Float64Array = new Float64Array(0)
  private factor: BandLU | null = null
  private matrixCols: Array<Map<number, number>> | null = null

  private readonly numRows: number
  private readonly leastSquares: boolean

  constructor(numRows: number, numVariables: number, leastSquares: boolean) {
    this.numRows = numRows
    this.leastSquares = leastSquares
    this.variables = Array.from({ length: numVariables }, () => ({ value: 0, locked: false, index: 0, a: [] }))
  }

  variableSet(index: number, value: number) {
    this.variables[index].value = value
  }

  variableGet(index: number): number {
    return this.variables[index].value
  }

  variableLock(index: number) {
    this.variables[index].locked = true
  }

  private ensureMatrixConstruct() {
    if (this.state !== "variables") return
    let n = 0
    for (const v of this.variables) v.index = v.locked ? -1 : n++
    const m = this.numRows === 0 ? n : this.numRows
    this.m = m
    this.n = n
    this.triplets = []
    this.b = new Float64Array(m)
    this.state = "matrix"
  }

  matrixAdd(row: number, col: number, value: number) {
    if (this.state === "solved") return
    this.ensureMatrixConstruct()
    if (!this.leastSquares && this.variables[row].locked) return
    if (this.variables[col].locked) {
      if (!this.leastSquares) row = this.variables[row].index
      this.variables[col].a.push({ index: row, value })
      return
    }
    if (!this.leastSquares) row = this.variables[row].index
    this.triplets.push(row, this.variables[col].index, value)
  }

  rightHandSideAdd(index: number, value: number) {
    this.ensureMatrixConstruct()
    if (this.leastSquares) this.b[index] += value
    else if (!this.variables[index].locked) this.b[this.variables[index].index] += value
  }

  solve(): boolean {
    this.ensureMatrixConstruct()
    if (this.m === 0 || this.n === 0) return true
    const n = this.n
    if (this.state === "matrix") {
      /* Columns of M (summing duplicate triplets like setFromTriplets). */
      const cols: Array<Map<number, number>> = Array.from({ length: n }, () => new Map())
      const t = this.triplets
      for (let k = 0; k < t.length; k += 3) {
        const col = cols[t[k + 1]]
        col.set(t[k], (col.get(t[k]) ?? 0) + t[k + 2])
      }
      this.triplets = []
      this.matrixCols = cols
      let A: Array<Map<number, number>>
      if (this.leastSquares) {
        /* MtM, stored by rows (symmetric). */
        const rowsOfM: Array<Array<[number, number]>> = Array.from({ length: this.m }, () => [])
        cols.forEach((col, j) => {
          for (const [r, v] of col) rowsOfM[r].push([j, v])
        })
        A = Array.from({ length: n }, () => new Map())
        for (const row of rowsOfM) {
          for (const [i, vi] of row) {
            const Ai = A[i]
            for (const [j, vj] of row) Ai.set(j, (Ai.get(j) ?? 0) + vi * vj)
          }
        }
      } else {
        A = Array.from({ length: n }, () => new Map())
        cols.forEach((col, j) => {
          for (const [r, v] of col) A[r].set(j, (A[r].get(j) ?? 0) + v)
        })
      }
      this.factor = BandLU.factorize(A, n)
      this.state = "solved"
      if (!this.factor) return this.clearRhs(false)
    }
    if (!this.factor) return this.clearRhs(false)

    const b = this.b
    for (const v of this.variables) {
      if (!v.locked) continue
      for (const c of v.a) b[c.index] -= c.value * v.value
    }
    let rhs: Float64Array
    if (this.leastSquares) {
      rhs = new Float64Array(n)
      this.matrixCols!.forEach((col, j) => {
        let s = 0
        for (const [r, v] of col) s += v * b[r]
        rhs[j] = s
      })
    } else {
      rhs = Float64Array.from(b)
    }
    const x = this.factor.solve(rhs)
    for (const v of x) if (!Number.isFinite(v)) return this.clearRhs(false)
    for (const v of this.variables) if (!v.locked) v.value = x[v.index]
    return this.clearRhs(true)
  }

  private clearRhs(result: boolean) {
    this.b.fill(0)
    return result
  }
}

/** Banded LU with partial pivoting (LAPACK dgbtf2 layout) on an RCM-reordered matrix. */
class BandLU {
  private n: number
  private kl: number
  private ku: number
  private ab: Float64Array
  private ipiv: Int32Array
  private perm: Int32Array

  private constructor(n: number, kl: number, ku: number, ab: Float64Array, ipiv: Int32Array, perm: Int32Array) {
    this.n = n
    this.kl = kl
    this.ku = ku
    this.ab = ab
    this.ipiv = ipiv
    this.perm = perm
  }

  static factorize(rows: Array<Map<number, number>>, n: number): BandLU | null {
    const perm = rcmOrder(rows, n)
    const inv = new Int32Array(n)
    for (let i = 0; i < n; i++) inv[perm[i]] = i
    let kl = 0
    let ku = 0
    for (let r = 0; r < n; r++) {
      const pr = inv[r]
      for (const c of rows[r].keys()) {
        const d = pr - inv[c]
        if (d > kl) kl = d
        if (-d > ku) ku = -d
      }
    }
    const kv = kl + ku
    const ldab = 2 * kl + ku + 1
    const ab = new Float64Array(ldab * n)
    for (let r = 0; r < n; r++) {
      const pr = inv[r]
      for (const [c, v] of rows[r]) {
        const pc = inv[c]
        ab[kv + pr - pc + pc * ldab] += v
      }
    }
    const ipiv = new Int32Array(n)
    let ju = 0
    for (let j = 0; j < n; j++) {
      const km = Math.min(kl, n - 1 - j)
      let jp = 0
      let best = Math.abs(ab[kv + j * ldab])
      for (let i = 1; i <= km; i++) {
        const a = Math.abs(ab[kv + i + j * ldab])
        if (a > best) {
          best = a
          jp = i
        }
      }
      ipiv[j] = j + jp
      if (ab[kv + jp + j * ldab] === 0) return null
      ju = Math.max(ju, Math.min(j + ku + jp, n - 1))
      if (jp !== 0) {
        for (let c = j; c <= ju; c++) {
          const i1 = kv + j - c + c * ldab
          const i2 = kv + j + jp - c + c * ldab
          const t = ab[i1]
          ab[i1] = ab[i2]
          ab[i2] = t
        }
      }
      const piv = ab[kv + j * ldab]
      for (let i = 1; i <= km; i++) ab[kv + i + j * ldab] /= piv
      for (let c = j + 1; c <= ju; c++) {
        const ajc = ab[kv + j - c + c * ldab]
        if (ajc === 0) continue
        for (let i = 1; i <= km; i++) ab[kv + j + i - c + c * ldab] -= ab[kv + i + j * ldab] * ajc
      }
    }
    return new BandLU(n, kl, ku, ab, ipiv, perm)
  }

  solve(bIn: Float64Array): Float64Array {
    const { n, kl, ku, ab, ipiv, perm } = this
    const kv = kl + ku
    const ldab = 2 * kl + ku + 1
    const b = new Float64Array(n)
    for (let i = 0; i < n; i++) b[i] = bIn[perm[i]]
    for (let j = 0; j < n; j++) {
      const p = ipiv[j]
      if (p !== j) {
        const t = b[j]
        b[j] = b[p]
        b[p] = t
      }
      const km = Math.min(kl, n - 1 - j)
      const bj = b[j]
      if (bj !== 0) for (let i = 1; i <= km; i++) b[j + i] -= ab[kv + i + j * ldab] * bj
    }
    for (let j = n - 1; j >= 0; j--) {
      b[j] /= ab[kv + j * ldab]
      const bj = b[j]
      if (bj === 0) continue
      for (let i = Math.max(0, j - kv); i < j; i++) b[i] -= ab[kv + i - j + j * ldab] * bj
    }
    const x = new Float64Array(n)
    for (let i = 0; i < n; i++) x[perm[i]] = b[i]
    return x
  }
}

/** Reverse Cuthill-McKee ordering of the symmetrized pattern. perm[newIndex] = oldIndex. */
function rcmOrder(rows: Array<Map<number, number>>, n: number): Int32Array {
  const adj: Array<Set<number>> = Array.from({ length: n }, () => new Set())
  for (let r = 0; r < n; r++) {
    for (const c of rows[r].keys()) {
      if (c === r) continue
      adj[r].add(c)
      adj[c].add(r)
    }
  }
  const deg = adj.map((s) => s.size)
  const visited = new Uint8Array(n)
  const order: number[] = []
  const byDegree = Array.from({ length: n }, (_, i) => i).sort((a, b) => deg[a] - deg[b] || a - b)
  for (const start of byDegree) {
    if (visited[start]) continue
    /* Pseudo-peripheral start: BFS twice from the min degree node. */
    let root = start
    for (let pass = 0; pass < 2; pass++) {
      const seen = new Map<number, number>([[root, 0]])
      const queue = [root]
      let last = root
      for (let q = 0; q < queue.length; q++) {
        const u = queue[q]
        for (const w of adj[u]) {
          if (visited[w] || seen.has(w)) continue
          seen.set(w, seen.get(u)! + 1)
          queue.push(w)
          if (seen.get(w)! > seen.get(last)! || (seen.get(w) === seen.get(last) && deg[w] < deg[last])) last = w
        }
      }
      root = last
    }
    visited[root] = 1
    const queue = [root]
    for (let q = 0; q < queue.length; q++) {
      const u = queue[q]
      order.push(u)
      const nb = [...adj[u]].filter((w) => !visited[w]).sort((a, b) => deg[a] - deg[b] || a - b)
      for (const w of nb) {
        visited[w] = 1
        queue.push(w)
      }
    }
  }
  order.reverse()
  return Int32Array.from(order)
}
