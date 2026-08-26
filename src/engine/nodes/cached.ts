import type { FieldContext } from "../fields"
import type { GeoState } from "../types"

export function cachedStateValue<T>(
  cache: WeakMap<GeoState, Map<string, T>>,
  context: FieldContext,
  key: string,
  compute: (state: GeoState) => T,
): T | null {
  const state = context.state
  if (!state) {
    return null
  }
  let entries = cache.get(state)
  if (!entries) {
    entries = new Map()
    cache.set(state, entries)
  }
  const existing = entries.get(`${key}@${context.domain}`)
  if (existing !== undefined) {
    return existing
  }
  const value = compute(state)
  entries.set(`${key}@${context.domain}`, value)
  return value
}

export function cachedKeyed<T>(
  cache: WeakMap<object, Map<string, T>>,
  owner: object,
  key: string,
  compute: () => T,
): T {
  let entries = cache.get(owner)
  if (!entries) {
    entries = new Map()
    cache.set(owner, entries)
  }
  const existing = entries.get(key)
  if (existing !== undefined) {
    return existing
  }
  const value = compute()
  entries.set(key, value)
  return value
}
