/**
 * Exact rational numbers (GMP's `mpq_class`), as used by Blender's exact mesh boolean
 * (blenlib/intern/mesh_intersect.cc, delaunay_2d.cc). Values are kept canonical
 * (gcd(num, den) == 1, den > 0) so equality is structural.
 */

function gcd(a: bigint, b: bigint): bigint {
  if (a < 0n) a = -a
  if (b < 0n) b = -b
  while (b !== 0n) {
    const t = a % b
    a = b
    b = t
  }
  return a
}

export class Mpq {
  readonly num: bigint
  readonly den: bigint

  constructor(num: bigint, den: bigint = 1n, canonical = false) {
    if (canonical) {
      this.num = num
      this.den = den
      return
    }
    if (den < 0n) {
      num = -num
      den = -den
    }
    if (num === 0n) {
      this.num = 0n
      this.den = 1n
      return
    }
    const g = gcd(num, den)
    this.num = g === 1n ? num : num / g
    this.den = g === 1n ? den : den / g
  }

  static readonly ZERO = new Mpq(0n, 1n, true)
  static readonly ONE = new Mpq(1n, 1n, true)

  /** Exact value of a double (GMP mpq from a double). */
  static fromNumber(x: number): Mpq {
    if (x === 0 || !Number.isFinite(x)) return Mpq.ZERO
    if (Number.isInteger(x) && Math.abs(x) <= Number.MAX_SAFE_INTEGER) return new Mpq(BigInt(x), 1n, true)
    const buf = new DataView(new ArrayBuffer(8))
    buf.setFloat64(0, x)
    const hi = buf.getUint32(0)
    const lo = buf.getUint32(4)
    const sign = hi >>> 31 ? -1n : 1n
    const exp = (hi >>> 20) & 0x7ff
    let mant = (BigInt(hi & 0xfffff) << 32n) | BigInt(lo)
    let e: number
    if (exp === 0) {
      e = -1074
    } else {
      mant |= 1n << 52n
      e = exp - 1075
    }
    if (e >= 0) return new Mpq(sign * (mant << BigInt(e)), 1n, true)
    return new Mpq(sign * mant, 1n << BigInt(-e))
  }

  isZero() {
    return this.num === 0n
  }

  sign(): number {
    return this.num > 0n ? 1 : this.num < 0n ? -1 : 0
  }

  add(o: Mpq): Mpq {
    if (o.num === 0n) return this
    if (this.num === 0n) return o
    if (this.den === o.den) return new Mpq(this.num + o.num, this.den)
    return new Mpq(this.num * o.den + o.num * this.den, this.den * o.den)
  }

  sub(o: Mpq): Mpq {
    if (o.num === 0n) return this
    if (this.den === o.den) return new Mpq(this.num - o.num, this.den)
    return new Mpq(this.num * o.den - o.num * this.den, this.den * o.den)
  }

  mul(o: Mpq): Mpq {
    if (this.num === 0n || o.num === 0n) return Mpq.ZERO
    return new Mpq(this.num * o.num, this.den * o.den)
  }

  div(o: Mpq): Mpq {
    if (o.num === 0n) throw new Error("Mpq division by zero")
    return new Mpq(this.num * o.den, this.den * o.num)
  }

  neg(): Mpq {
    return new Mpq(-this.num, this.den, true)
  }

  abs(): Mpq {
    return this.num < 0n ? this.neg() : this
  }

  cmp(o: Mpq): number {
    if (this.den === o.den) return this.num < o.num ? -1 : this.num > o.num ? 1 : 0
    const l = this.num * o.den
    const r = o.num * this.den
    return l < r ? -1 : l > r ? 1 : 0
  }

  eq(o: Mpq) {
    return this.num === o.num && this.den === o.den
  }

  lt(o: Mpq) {
    return this.cmp(o) < 0
  }

  le(o: Mpq) {
    return this.cmp(o) <= 0
  }

  gt(o: Mpq) {
    return this.cmp(o) > 0
  }

  ge(o: Mpq) {
    return this.cmp(o) >= 0
  }

  /** mpq_get_d: nearest double, truncated toward zero like GMP. */
  toNumber(): number {
    if (this.den === 1n) return Number(this.num)
    // Scale so the quotient carries enough bits, then convert.
    const neg = this.num < 0n
    const n = neg ? -this.num : this.num
    const nb = n.toString(2).length
    const db = this.den.toString(2).length
    const shift = 64 - (nb - db)
    let q: bigint
    if (shift >= 0) q = (n << BigInt(shift)) / this.den
    else q = n / (this.den << BigInt(-shift))
    // q has ~64 significant bits; truncate to 53 to mimic mpq_get_d (truncation).
    const qb = q.toString(2).length
    if (qb > 53) {
      const drop = BigInt(qb - 53)
      q = (q >> drop) << drop
    }
    const value = Number(q) * Math.pow(2, -shift)
    return neg ? -value : value
  }

  key(): string {
    return this.den === 1n ? this.num.toString() : `${this.num}/${this.den}`
  }
}

export type Mpq2 = [Mpq, Mpq]
export type Mpq3 = [Mpq, Mpq, Mpq]

export function mpq3FromNumbers(x: number, y: number, z: number): Mpq3 {
  return [Mpq.fromNumber(x), Mpq.fromNumber(y), Mpq.fromNumber(z)]
}

export function sub3(a: Mpq3, b: Mpq3): Mpq3 {
  return [a[0].sub(b[0]), a[1].sub(b[1]), a[2].sub(b[2])]
}

export function add3(a: Mpq3, b: Mpq3): Mpq3 {
  return [a[0].add(b[0]), a[1].add(b[1]), a[2].add(b[2])]
}

export function scale3(a: Mpq3, s: Mpq): Mpq3 {
  return [a[0].mul(s), a[1].mul(s), a[2].mul(s)]
}

export function dot3(a: Mpq3, b: Mpq3): Mpq {
  return a[0].mul(b[0]).add(a[1].mul(b[1])).add(a[2].mul(b[2]))
}

export function cross3(a: Mpq3, b: Mpq3): Mpq3 {
  return [
    a[1].mul(b[2]).sub(a[2].mul(b[1])),
    a[2].mul(b[0]).sub(a[0].mul(b[2])),
    a[0].mul(b[1]).sub(a[1].mul(b[0])),
  ]
}

export function eq3(a: Mpq3, b: Mpq3) {
  return a[0].eq(b[0]) && a[1].eq(b[1]) && a[2].eq(b[2])
}

export function key3(a: Mpq3) {
  return `${a[0].key()},${a[1].key()},${a[2].key()}`
}

export function sub2(a: Mpq2, b: Mpq2): Mpq2 {
  return [a[0].sub(b[0]), a[1].sub(b[1])]
}

export function add2(a: Mpq2, b: Mpq2): Mpq2 {
  return [a[0].add(b[0]), a[1].add(b[1])]
}

export function dot2(a: Mpq2, b: Mpq2): Mpq {
  return a[0].mul(b[0]).add(a[1].mul(b[1]))
}

export function eq2(a: Mpq2, b: Mpq2) {
  return a[0].eq(b[0]) && a[1].eq(b[1])
}

/** `interpolate(a, b, t)` = a + t * (b - a). */
export function interp2(a: Mpq2, b: Mpq2, t: Mpq): Mpq2 {
  return [a[0].add(t.mul(b[0].sub(a[0]))), a[1].add(t.mul(b[1].sub(a[1])))]
}

export function interp3(a: Mpq3, b: Mpq3, t: Mpq): Mpq3 {
  return [a[0].add(t.mul(b[0].sub(a[0]))), a[1].add(t.mul(b[1].sub(a[1]))), a[2].add(t.mul(b[2].sub(a[2])))]
}

/** orient2d sign (math_boolean.cc): sign of (a - c) x (b - c). */
export function orient2dExact(a: Mpq2, b: Mpq2, c: Mpq2): number {
  const det = a[0].sub(c[0]).mul(b[1].sub(c[1])).sub(a[1].sub(c[1]).mul(b[0].sub(c[0])))
  return det.sign()
}

/** incircle sign (math_boolean.cc). */
export function incircleExact(a: Mpq2, b: Mpq2, c: Mpq2, d: Mpq2): number {
  const adx = a[0].sub(d[0])
  const bdx = b[0].sub(d[0])
  const cdx = c[0].sub(d[0])
  const ady = a[1].sub(d[1])
  const bdy = b[1].sub(d[1])
  const cdy = c[1].sub(d[1])
  const bdxcdy = bdx.mul(cdy)
  const cdxbdy = cdx.mul(bdy)
  const alift = adx.mul(adx).add(ady.mul(ady))
  const cdxady = cdx.mul(ady)
  const adxcdy = adx.mul(cdy)
  const blift = bdx.mul(bdx).add(bdy.mul(bdy))
  const adxbdy = adx.mul(bdy)
  const bdxady = bdx.mul(ady)
  const clift = cdx.mul(cdx).add(cdy.mul(cdy))
  const det = alift
    .mul(bdxcdy.sub(cdxbdy))
    .add(blift.mul(cdxady.sub(adxcdy)))
    .add(clift.mul(adxbdy.sub(bdxady)))
  return det.sign()
}

/** orient3d sign (math_boolean.cc): sign of det[a-d; b-d; c-d]. */
export function orient3dExact(a: Mpq3, b: Mpq3, c: Mpq3, d: Mpq3): number {
  const adx = a[0].sub(d[0])
  const bdx = b[0].sub(d[0])
  const cdx = c[0].sub(d[0])
  const ady = a[1].sub(d[1])
  const bdy = b[1].sub(d[1])
  const cdy = c[1].sub(d[1])
  const adz = a[2].sub(d[2])
  const bdz = b[2].sub(d[2])
  const cdz = c[2].sub(d[2])
  const det = adz
    .mul(bdx.mul(cdy).sub(cdx.mul(bdy)))
    .add(bdz.mul(cdx.mul(ady).sub(adx.mul(cdy))))
    .add(cdz.mul(adx.mul(bdy).sub(bdx.mul(ady))))
  return det.sign()
}
