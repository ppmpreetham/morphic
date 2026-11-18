/**
 * String helpers matching Blender's string function nodes (node_fn_*_string.cc). Blender strings
 * are UTF-8; positions and lengths are counted in code points (BLI_strlen_utf8).
 */

export function codePoints(text: string): string[] {
  return Array.from(text)
}

export function utf8Length(text: string) {
  return codePoints(text).length
}

/** Slice String: start/length in code points, negative values clamp to 0. */
export function sliceString(text: string, position: number, length: number) {
  const chars = codePoints(text)
  const start = Math.max(0, position)
  const end = Math.max(0, position + length)
  return chars.slice(start, Math.max(start, end)).join("")
}

/** Code point index of a UTF-16 offset. */
function codePointIndex(text: string, utf16Offset: number) {
  return codePoints(text.slice(0, utf16Offset)).length
}

export function findInString(text: string, search: string, fromEnd = false) {
  if (!text || !search) return { first: 0, count: 0 }
  const pos = fromEnd ? text.lastIndexOf(search) : text.indexOf(search)
  let count = 0
  let index = text.indexOf(search)
  while (index !== -1) {
    count += 1
    index = text.indexOf(search, index + search.length)
  }
  const first = pos === -1 ? 0 : codePointIndex(text, pos)
  return { first, count }
}

export function replaceString(text: string, find: string, replace: string) {
  if (!find) return text
  return text.split(find).join(replace)
}

export function matchString(text: string, operation: string, key: string) {
  switch (operation) {
    case "ENDS_WITH":
      return text.endsWith(key)
    case "CONTAINS":
      return text.includes(key)
    default:
      return text.startsWith(key)
  }
}

/** String to Value (FLOAT): fast_float::from_chars, no leading whitespace or '+'. */
export function parseFloatPrefix(text: string): { value: number; length: number } {
  const match = /^-?(?:(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?|inf(?:inity)?|nan)/i.exec(text)
  if (!match) return { value: 0, length: 0 }
  const token = match[0]
  const lower = token.toLowerCase()
  let value: number
  if (lower.includes("inf")) value = lower.startsWith("-") ? -Infinity : Infinity
  else if (lower.includes("nan")) value = NaN
  else value = Math.fround(Number(token))
  return { value, length: utf8Length(token) }
}

/** String to Value (INT): std::from_chars<int>, decimal, optional leading '-'. */
export function parseIntPrefix(text: string): { value: number; length: number } {
  const match = /^-?\d+/.exec(text)
  if (!match) return { value: 0, length: 0 }
  const parsed = Number(match[0])
  if (parsed > 2147483647 || parsed < -2147483648) return { value: 0, length: utf8Length(match[0]) }
  return { value: parsed, length: utf8Length(match[0]) }
}

/** BLI_hash_string over the UTF-8 bytes (`i = i * 37 + c` with sign-extended chars). */
export function hashString(text: string) {
  const bytes = new TextEncoder().encode(text)
  let i = 0
  for (const byte of bytes) {
    const c = byte >= 128 ? (byte - 256) >>> 0 : byte
    i = (Math.imul(i, 37) + c) >>> 0
  }
  return i
}


/* Number formatting ------------------------------------------------------------------------- */

/**
 * Fixed notation with exact decimal rounding where exact ties round half to even (printf / fmt
 * behavior; JS toFixed rounds ties up). `v` must be finite.
 */
export function toFixedExact(v: number, decimals: number): string {
  const d = Math.min(100, Math.max(0, Math.trunc(decimals)))
  const negative = v < 0 || Object.is(v, -0)
  const a = Math.abs(v)
  let text = a.toFixed(d)
  if (d + 1 <= 100) {
    const long = a.toFixed(Math.min(100, d + 30))
    const dot = long.indexOf(".")
    const rest = dot === -1 ? "" : long.slice(dot + 1 + d)
    if (rest.length > 0 && rest[0] === "5" && /^50*$/.test(rest) && long.length - dot - 1 < 100) {
      // Exact tie: keep the truncated value when its last digit is even.
      const truncated = d === 0 ? long.slice(0, dot) : long.slice(0, dot + 1 + d)
      const lastDigit = Number(truncated.replace(".", "").slice(-1))
      if (lastDigit % 2 === 0) text = truncated
    }
  }
  return (negative ? "-" : "") + text
}

/** Value to String (FLOAT): std::fixed with `decimals` digits on the float32 value. */
export function floatToFixed(value: number, decimals: number) {
  const v = Math.fround(value)
  if (!Number.isFinite(v)) return Number.isNaN(v) ? "nan" : v > 0 ? "inf" : "-inf"
  return toFixedExact(v, decimals)
}

/* fmt-style formatting (Format String node) ------------------------------------------------- */

export type FormatValue = { kind: "int"; value: number } | { kind: "float"; value: number } | { kind: "string"; value: string }

interface FmtSpec {
  fill: string
  align: string
  sign: string
  zero: boolean
  width: number
  precision: number | null
  type: string
}

/** Blender's allowed pattern per type (get_pattern_by_type_impl); groups 3 / 6 are dynamic refs. */
const BLENDER_PATTERNS: Record<FormatValue["kind"], RegExp> = {
  float: /^([^{}]?[<>^])?[+\- ]?0?([1-9]\d*|(\{.*\}))?(\.(\d+|(\{.*\})))?[aAeEfFgG]?$/,
  int: /^([^{}]?[<>^])?[+\- ]?0?([1-9]\d*|(\{.*\}))?[bBcdoxX]?$/,
  string: /^([^{}]?[<>^])?([1-9]\d*|(\{.*\}))?(\.(\d+|(\{.*\})))?[s?]?$/,
}

/** Parses a static fmt spec: [[fill]align][sign][0][width][.precision][type]. */
function parseFmtSpec(spec: string): FmtSpec | null {
  const chars = codePoints(spec)
  let i = 0
  let fill = " "
  let align = ""
  if (chars.length >= 2 && "<>^".includes(chars[1])) {
    fill = chars[0]
    align = chars[1]
    i = 2
  } else if (chars.length >= 1 && "<>^".includes(chars[0])) {
    align = chars[0]
    i = 1
  }
  let sign = "-"
  if ("+- ".includes(chars[i] ?? "x")) sign = chars[i++]
  let zero = false
  if (chars[i] === "0") {
    zero = true
    i += 1
  }
  let widthText = ""
  while (/\d/.test(chars[i] ?? "")) widthText += chars[i++]
  let precision: number | null = null
  if (chars[i] === ".") {
    i += 1
    let p = ""
    while (/\d/.test(chars[i] ?? "")) p += chars[i++]
    if (!p) return null
    precision = Number(p)
  }
  const type = chars.slice(i).join("")
  if (type.length > 1) return null
  return { fill, align, sign, zero, width: widthText ? Number(widthText) : 0, precision, type }
}

function expString(exponent: number, upper: boolean) {
  const sign = exponent < 0 ? "-" : "+"
  return `${upper ? "E" : "e"}${sign}${String(Math.abs(exponent)).padStart(2, "0")}`
}

/** Shortest round-trip digits (float32 when `single`). */
function shortestDigits(v: number, single: boolean): { digits: string; exponent: number } {
  for (let p = 1; p <= 17; p += 1) {
    const s = v.toExponential(p - 1)
    const back = Number(s)
    if (single ? Math.fround(back) === v : back === v) {
      const [mantissa, exp] = s.split("e")
      return { digits: mantissa.replace(".", ""), exponent: Number(exp) }
    }
  }
  const [mantissa, exp] = v.toExponential(16).split("e")
  return { digits: mantissa.replace(".", ""), exponent: Number(exp) }
}

/** fmt's default float output (shortest representation, general format). */
export function fmtShortest(value: number, single = true): string {
  const v = single ? Math.fround(value) : value
  if (!Number.isFinite(v)) return Number.isNaN(v) ? "nan" : v > 0 ? "inf" : "-inf"
  const sign = v < 0 || Object.is(v, -0) ? "-" : ""
  const a = Math.abs(v)
  if (a === 0) return `${sign}0`
  const { digits, exponent } = shortestDigits(a, single)
  // fmt: fixed notation for exponents in [-4, exp_upper); exp_upper = min(16, digits10 + 1).
  const expUpper = single ? 7 : 16
  if (exponent < -4 || exponent >= expUpper) {
    const mantissa = digits.length > 1 ? `${digits[0]}.${digits.slice(1)}` : digits
    return sign + mantissa + expString(exponent, false)
  }
  if (exponent < 0) return `${sign}0.${"0".repeat(-exponent - 1)}${digits}`
  if (digits.length <= exponent + 1) return sign + digits + "0".repeat(exponent + 1 - digits.length)
  return `${sign}${digits.slice(0, exponent + 1)}.${digits.slice(exponent + 1)}`
}

function stripZeros(text: string) {
  return text.includes(".") ? text.replace(/0+$/, "").replace(/\.$/, "") : text
}

function exponentForm(a: number, precision: number, upper: boolean) {
  const [mantissa, exp] = a.toExponential(precision).split("e")
  return { mantissa, exp: Number(exp), text: mantissa + expString(Number(exp), upper) }
}

function generalFormat(a: number, precisionIn: number, upper: boolean) {
  const precision = precisionIn === 0 ? 1 : precisionIn
  if (a === 0) return "0"
  const e = exponentForm(a, precision - 1, upper)
  if (e.exp < -4 || e.exp >= precision) return stripZeros(e.mantissa) + expString(e.exp, upper)
  return stripZeros(toFixedExact(a, Math.max(0, precision - 1 - e.exp)))
}

function formatFloatBody(a: number, spec: FmtSpec): string {
  const upper = spec.type !== "" && spec.type === spec.type.toUpperCase()
  if (!Number.isFinite(a)) {
    const text = Number.isNaN(a) ? "nan" : "inf"
    return upper ? text.toUpperCase() : text
  }
  switch (spec.type) {
    case "f":
    case "F":
      return toFixedExact(a, spec.precision ?? 6)
    case "e":
    case "E":
      return exponentForm(a, spec.precision ?? 6, upper).text
    case "a":
    case "A":
      return a.toString(16)
    case "g":
    case "G":
      return generalFormat(a, spec.precision ?? 6, upper)
    default:
      if (spec.precision !== null) return generalFormat(a, spec.precision, false)
      return fmtShortest(a).replace(/^-/, "")
  }
}

function formatIntBody(value: number, type: string) {
  const v = Math.abs(value)
  switch (type) {
    case "x": return v.toString(16)
    case "X": return v.toString(16).toUpperCase()
    case "b":
    case "B": return v.toString(2)
    case "o": return v.toString(8)
    case "c": return String.fromCodePoint(v)
    default: return String(v)
  }
}

function pad(body: string, prefix: string, spec: FmtSpec, defaultAlign: string) {
  const length = codePoints(prefix + body).length
  if (spec.width <= length) return prefix + body
  const padding = spec.width - length
  if (spec.zero && !spec.align) return prefix + "0".repeat(padding) + body
  const align = spec.align || defaultAlign
  if (align === "<") return prefix + body + spec.fill.repeat(padding)
  if (align === "^") {
    const left = Math.floor(padding / 2)
    return spec.fill.repeat(left) + prefix + body + spec.fill.repeat(padding - left)
  }
  return spec.fill.repeat(padding) + prefix + body
}

function fmtFormat(value: FormatValue, spec: FmtSpec): string {
  if (value.kind === "string") {
    let text = value.value
    if (spec.precision !== null) text = codePoints(text).slice(0, spec.precision).join("")
    return pad(text, "", spec, "<")
  }
  const raw = value.kind === "float" ? Math.fround(value.value) : value.value
  const negative = raw < 0 || Object.is(raw, -0)
  const signText = negative ? "-" : spec.sign === "+" ? "+" : spec.sign === " " ? " " : ""
  const body = value.kind === "int" ? formatIntBody(raw, spec.type) : formatFloatBody(Math.abs(raw), spec)
  return pad(body, signText, spec, ">")
}

/** Path-template ("#") syntax: BKE_path_template_format_int / _float. */
function formatHashSyntax(pattern: string, value: FormatValue): string | null {
  if (value.kind === "string") return null
  if (/^#+$/.test(pattern)) {
    const v = value.kind === "float" ? roundHalfAway(Math.fround(value.value)) : value.value
    const zeroSpec = parseFmtSpec(`0${pattern.length}`)
    return zeroSpec ? fmtFormat({ kind: "int", value: v }, zeroSpec) : null
  }
  const m = /^(#*)\.(#+)$/.exec(pattern)
  if (!m) return null
  const intDigits = m[1].length
  const fracDigits = m[2].length
  if (value.kind === "int") {
    const head = intDigits > 0 ? fmtFormat(value, parseFmtSpec(`0${intDigits}`)!) : String(value.value)
    return `${head}.${"0".repeat(fracDigits)}`
  }
  const v = Math.fround(value.value)
  const spec = parseFmtSpec(intDigits > 0 ? `0${intDigits + fracDigits + 1}.${fracDigits}f` : `.${fracDigits}f`)
  return spec ? fmtFormat({ kind: "float", value: v }, spec) : null
}

function roundHalfAway(x: number) {
  return x < 0 ? -Math.round(-x) : Math.round(x)
}

/**
 * Formats like the Format String node (node_fn_format_string.cc: Python compatible syntax via
 * fmt, "#" path-template syntax, Python-like defaults). Returns null on error (Blender then
 * outputs an empty string).
 */
export function formatString(format: string, inputs: Array<{ name: string; value: FormatValue }>): string | null {
  let out = ""
  let autoIndex = 0
  let explicitUsed = false
  const lookup = (identifier: string): FormatValue | null => {
    if (identifier === "") {
      if (explicitUsed || autoIndex >= inputs.length) return null
      return inputs[autoIndex++].value
    }
    explicitUsed = true
    if (/^\d/.test(identifier)) {
      if (!/^\d+$/.test(identifier)) return null
      return inputs[Number(identifier)]?.value ?? null
    }
    return inputs.find((input) => input.name === identifier)?.value ?? null
  }
  let i = 0
  while (i < format.length) {
    const c = format[i]
    if (c !== "{" && c !== "}") {
      out += c
      i += 1
      continue
    }
    if (format[i + 1] === c) {
      out += c
      i += 2
      continue
    }
    if (c === "}") return null
    let depth = 1
    let j = i + 1
    for (; j < format.length; j += 1) {
      if (format[j] === "{") depth += 1
      else if (format[j] === "}") {
        depth -= 1
        if (depth === 0) break
      }
    }
    if (depth !== 0) return null
    const inner = format.slice(i + 1, j)
    const colon = inner.indexOf(":")
    const identifier = colon === -1 ? inner : inner.slice(0, colon)
    const pattern = colon === -1 ? "" : inner.slice(colon + 1)
    const value = lookup(identifier)
    if (!value) return null
    let text: string | null
    if (pattern === "") {
      if (value.kind === "float") {
        text = fmtShortest(value.value)
        if (/^[-0-9]+$/.test(text)) text += ".0"
      } else text = String(value.value)
    } else if (pattern.includes("#")) {
      text = formatHashSyntax(pattern, value)
    } else {
      const m = BLENDER_PATTERNS[value.kind].exec(pattern)
      if (!m) return null
      let spec = pattern
      const widthOuter = m[3]
      const precisionOuter = value.kind === "int" ? undefined : m[6]
      for (const outer of [widthOuter, precisionOuter]) {
        if (!outer) continue
        const dynamic = lookup(outer.slice(1, -1))
        if (!dynamic || dynamic.kind !== "int") return null
        spec = spec.replace(outer, String(Math.max(0, dynamic.value)))
      }
      const parsed = parseFmtSpec(spec)
      if (!parsed) return null
      text = fmtFormat(value, parsed)
    }
    if (text === null) return null
    out += text
    i = j + 1
  }
  return out
}
