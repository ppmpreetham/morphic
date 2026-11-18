/**
 * Attribute reading/writing with Blender semantics: domain adaption (domainAdapt.ts),
 * implicit type conversion (attributeTypes.ts) and try_capture_fields_on_geometry rules.
 */
import { createField, type Field, type FieldContext, type FieldValueKind } from "./fields"
import { cloneGeoState, readAttributeValue } from "./geo"
import { componentShell, geometryComponents } from "./mesh"
import {
  bufferDataType,
  decodeValue,
  encodeValue,
  fieldKindOf,
  storageKind,
  tagBuffer,
  zeroOf,
  type AttrDataType,
  type FieldScalar,
} from "./attributeTypes"
import { adaptAttributeElement, adaptFieldArray, type FieldTag } from "./domainAdapt"
import { attributeItemSize } from "./geo"
import { DOMAIN_ORDER, type AttributeBuffer, type DomainName, type GeoState, type Vec3 } from "./types"

export type AnyField = Field<FieldScalar>

/** Domains that exist on a geometry of this kind. */
export function domainsOf(state: GeoState): DomainName[] {
  switch (state.kind) {
    case "mesh":
      return ["point", "edge", "face", "corner"]
    case "points":
    case "curve":
      return ["point"]
    case "instances":
      return ["instance"]
    default:
      return []
  }
}

export function findAttribute(state: GeoState, name: string): { domain: DomainName; attribute: AttributeBuffer } | null {
  for (const domain of DOMAIN_ORDER) {
    const attribute = state.domains[domain]?.attributes[name]
    if (attribute) return { domain, attribute }
  }
  return null
}

function rawTuple(attribute: AttributeBuffer, index: number): number[] {
  const size = attribute.itemSize
  const out: number[] = []
  for (let k = 0; k < size; k += 1) out.push(Number(attribute.data[index * size + k] ?? 0))
  return out
}

/** Raw stored tuple of the attribute adapted to `domain` (null if it cannot be adapted). */
export function readAdaptedTuple(
  state: GeoState,
  attribute: AttributeBuffer,
  from: DomainName,
  domain: DomainName,
  index: number,
): number[] | null {
  if (from === domain) {
    if (index < 0 || index >= state.domains[domain].count) return null
    return rawTuple(attribute, index)
  }
  const adapted = adaptAttributeElement(state, attribute, from, domain, index)
  if (adapted === null) return null
  if (typeof adapted === "boolean") return [adapted ? 1 : 0]
  if (typeof adapted === "number") return [adapted]
  return adapted
}

/** AttributeFieldInput: lookup(name, domain, type) — adapt the domain, then convert the type. */
export function readAttributeAs(
  state: GeoState | null,
  name: string,
  domain: DomainName,
  index: number,
  type: AttrDataType,
): FieldScalar | null {
  if (!state) return null
  const found = findAttribute(state, name)
  if (!found) return null
  const tuple = readAdaptedTuple(state, found.attribute, found.domain, domain, index)
  if (!tuple) return null
  return decodeValue(bufferDataType(found.attribute), tuple, type)
}

export function attributeExists(state: GeoState | null, name: string, domain: DomainName) {
  if (!state) return false
  const found = findAttribute(state, name)
  if (!found) return false
  if (found.domain === domain) return true
  return state.kind === "mesh" && found.domain !== "instance" && domain !== "instance"
}

/** Field reading a (named or anonymous) attribute converted to `type`; missing -> zero. */
export function attributeField(name: string, type: AttrDataType, label = name): AnyField {
  const kind = fieldKindOf(type)
  const zero = zeroOf(kind)
  return createField(label, kind, (index, context) => {
    const value = readAttributeAs(context.state, name, context.domain, index, type)
    return value ?? zero
  })
}

export function evaluateOn(field: AnyField, state: GeoState, domain: DomainName): FieldScalar[] {
  const count = state.domains[domain].count
  const context: FieldContext = { state, domain }
  const out: FieldScalar[] = new Array(count)
  for (let i = 0; i < count; i += 1) out[i] = field.evaluate(i, context)
  return out
}

/** Applies `fn` to each real component (component shells are rebuilt). */
export function mapComponents(state: GeoState, fn: (component: GeoState) => GeoState): GeoState {
  if (state.metadata.componentShell) {
    const parts = geometryComponents(state).map(fn)
    return componentShell(state.label, parts)
  }
  return fn(state)
}

const BUILTIN_TYPES: Record<string, { domain: DomainName; type: AttrDataType }> = {
  position: { domain: "point", type: "FLOAT_VECTOR" },
}

/**
 * try_capture_fields_on_geometry for one attribute on one component. `values` are engine
 * field values evaluated on `domain` (only selected entries are used). Returns the new
 * state, or null when the write is rejected (builtin with wrong domain/type).
 */
export function writeAttribute(
  source: GeoState,
  name: string,
  domain: DomainName,
  type: AttrDataType,
  values: ArrayLike<FieldScalar>,
  selection: ArrayLike<boolean> | null,
  sourceKind?: FieldValueKind,
): GeoState | null {
  const builtin = BUILTIN_TYPES[name]
  if (builtin && (builtin.domain !== domain || builtin.type !== type)) return null
  const state = cloneGeoState(source)
  const count = state.domains[domain].count
  const kind = storageKind(type)
  const size = attributeItemSize(kind)
  const existing = findAttribute(state, name)

  const encode = (i: number) => encodeValue(type, values[i], sourceKind)

  if (existing && existing.domain === domain && bufferDataType(existing.attribute) === type && existing.attribute.itemSize === size) {
    const attribute = existing.attribute
    for (let i = 0; i < count; i += 1) {
      if (selection && !selection[i]) continue
      const tuple = encode(i)
      for (let k = 0; k < size; k += 1) attribute.data[i * size + k] = tuple[k] ?? 0
    }
    return state
  }

  const data = kind === "int" ? new Int32Array(count * size) : kind === "bool" ? new Uint32Array(count * size) : new Float32Array(count * size)
  if (selection && existing) {
    // initialize_new_data: the old attribute looked up with the new domain and type.
    for (let i = 0; i < count; i += 1) {
      const tuple = readAdaptedTuple(state, existing.attribute, existing.domain, domain, i)
      if (!tuple) continue
      const converted = decodeValue(bufferDataType(existing.attribute), tuple, type)
      const encoded = encodeValue(type, converted as FieldScalar)
      for (let k = 0; k < size; k += 1) data[i * size + k] = encoded[k] ?? 0
    }
  } else if (selection && (type === "FLOAT_COLOR" || type === "BYTE_COLOR")) {
    for (let i = 0; i < count; i += 1) data[i * size + 3] = 0
  }
  for (let i = 0; i < count; i += 1) {
    if (selection && !selection[i]) continue
    const tuple = encode(i)
    for (let k = 0; k < size; k += 1) data[i * size + k] = tuple[k] ?? 0
  }
  if (existing) delete state.domains[existing.domain].attributes[name]
  const attribute: AttributeBuffer = { name, kind, itemSize: size, data }
  tagBuffer(attribute, type)
  state.domains[domain].attributes[name] = attribute
  return state
}

/** Field tag (mixing behaviour) of a field kind with an optional integer hint. */
export function fieldTag(kind: FieldValueKind, isInt = false): FieldTag {
  if (kind === "vec3") return "vec3"
  if (kind === "bool") return "bool"
  return isInt ? "int" : "float"
}

/**
 * A field whose values are computed on a native domain and interpolated to the
 * evaluation domain with Blender's rules (like a GeometryFieldInput + adapt_domain).
 */
export function nativeDomainField(
  label: string,
  kind: FieldValueKind,
  nativeDomain: DomainName | ((state: GeoState) => DomainName),
  compute: (state: GeoState, domain: DomainName) => ArrayLike<FieldScalar> | null,
  isInt = false,
): AnyField {
  const cache = new WeakMap<GeoState, Map<DomainName, FieldScalar[] | null>>()
  const zero = zeroOf(kind)
  return createField(label, kind, (index, context) => {
    const state = context.state
    if (!state) return zero
    let entries = cache.get(state)
    if (!entries) {
      entries = new Map()
      cache.set(state, entries)
    }
    let values = entries.get(context.domain)
    if (values === undefined) {
      const native = typeof nativeDomain === "function" ? nativeDomain(state) : nativeDomain
      const base = compute(state, native)
      values = base ? (native === context.domain ? Array.from(base) : adaptFieldArray(state, base, fieldTag(kind, isInt), native, context.domain)) : null
      entries.set(context.domain, values)
    }
    return values?.[index] ?? zero
  })
}

/** Reads a numeric vec3 attribute value directly (helper for positions). */
export function vec3At(attribute: AttributeBuffer | undefined, index: number): Vec3 {
  if (!attribute) return [0, 0, 0]
  const v = readAttributeValue(attribute, index)
  return Array.isArray(v) ? [Number(v[0] ?? 0), Number(v[1] ?? 0), Number(v[2] ?? 0)] : [0, 0, 0]
}
