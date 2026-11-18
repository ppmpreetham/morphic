import { readdirSync, readFileSync } from "node:fs"
import { join } from "node:path"
import { executeNodeTree } from "../src/engine/graph"
import type { BlenderNodeTree, GeoState, DomainName } from "../src/engine/types"
import { activeWorldBounds, voxelSizeOf } from "../src/engine/volume/grid"
import { volumeGridsOf } from "../src/engine/volume/volumeGeometry"

/**
 * Blender parity suite. Fixtures in tests/golden are produced by
 *   blender --background --factory-startup --python tools/blender/generate_parity_goldens.py -- --output tests/golden
 * Each fixture holds the exported trees plus Blender's evaluated geometry-set summary.
 */

interface Bounds {
  min: [number, number, number]
  max: [number, number, number]
}

interface MeshSummary {
  point: number
  edge: number
  face: number
  corner: number
  bounds: Bounds
  positionChecksum: number
}

interface PointsSummary {
  point: number
  bounds: Bounds
  positionChecksum: number
}

interface CurvesSummary {
  point: number
  splines: number
  cyclic: boolean[]
  bounds: Bounds
  positionChecksum: number
}

export interface VolumeGridSummary {
  name: string
  type: string
  class: string
  background: number | number[]
  activeVoxels: number
  sum: number
  absSum: number
  bounds: Bounds | null
  voxelSize: number[]
}

export interface ComponentSummary {
  mesh: MeshSummary | null
  pointcloud: PointsSummary | null
  curves: CurvesSummary | null
  instances: { count: number; references: number } | null
  /** Only present in goldens generated after volume support; absent means "not compared". */
  volume?: { grids: VolumeGridSummary[] } | null
}

const VDB_TYPE_NAMES: Record<string, string> = { FLOAT: "float", INT: "int32", BOOLEAN: "bool", VECTOR: "vec3s", MASK: "mask" }
const VDB_CLASS_NAMES: Record<string, string> = { LEVEL_SET: "level set", FOG_VOLUME: "fog volume", UNKNOWN: "unknown" }

/** Engine-side volume summary in the same shape as the Blender baker's _summarize_volume. */
export function summarizeVolume(state: GeoState): { grids: VolumeGridSummary[] } | null {
  const grids = volumeGridsOf(state)
  if (grids.length === 0) return null
  return {
    grids: grids.map((grid) => {
      let sum = 0
      let absSum = 0
      let active = 0
      const channels = grid.tree.channels
      grid.tree.forEachActive((_x, _y, _z, dim, values, index) => {
        const count = dim * dim * dim
        active += count
        for (let c = 0; c < channels; c += 1) {
          const value = Number(values[index + c])
          sum += value * count
          absSum += Math.abs(value) * count
        }
      })
      const bounds = activeWorldBounds(grid)
      const background = grid.tree.background
      return {
        name: grid.name,
        type: VDB_TYPE_NAMES[grid.type] ?? grid.type,
        class: VDB_CLASS_NAMES[grid.gridClass] ?? grid.gridClass,
        background: channels === 1 ? background[0] : background.slice(0, channels),
        activeVoxels: active,
        sum,
        absSum,
        bounds: bounds ? { min: bounds.min, max: bounds.max } : null,
        voxelSize: voxelSizeOf(grid.transform),
      }
    }),
  }
}

function compareVolumes(
  actual: { grids: VolumeGridSummary[] } | null | undefined,
  expected: { grids: VolumeGridSummary[] } | null | undefined,
  approx: number | undefined,
): string[] {
  if (expected === undefined) return []
  const problems: string[] = []
  // OpenVDB files list grids that share a tree after unique ones, so compare by name.
  const byName = (x: VolumeGridSummary, y: VolumeGridSummary) => (x.name < y.name ? -1 : x.name > y.name ? 1 : 0)
  const a = (actual?.grids ?? []).slice().sort(byName)
  const e = (expected?.grids ?? []).slice().sort(byName)
  if (a.length !== e.length) {
    problems.push(`volume grid count: got ${a.length} [${a.map((g) => g.name)}], want ${e.length} [${e.map((g) => g.name)}]`)
    return problems
  }
  for (let i = 0; i < e.length; i += 1) {
    const ag = a[i]
    const eg = e[i]
    const label = `volume grid ${i} "${eg.name}"`
    if (ag.name !== eg.name) problems.push(`${label} name: got "${ag.name}"`)
    if (ag.type !== eg.type) problems.push(`${label} type: got ${ag.type}, want ${eg.type}`)
    if (ag.class !== eg.class) problems.push(`${label} class: got ${ag.class}, want ${eg.class}`)
    const bgA = [ag.background].flat()
    const bgE = [eg.background].flat()
    if (bgA.length !== bgE.length || bgA.some((v, k) => Math.abs(v - bgE[k]) > 1e-5)) {
      problems.push(`${label} background: got ${JSON.stringify(ag.background)}, want ${JSON.stringify(eg.background)}`)
    }
    const countOk = approx === undefined
      ? ag.activeVoxels === eg.activeVoxels
      : Math.abs(ag.activeVoxels - eg.activeVoxels) <= Math.max(2, eg.activeVoxels * approx)
    if (!countOk) problems.push(`${label} active voxels: got ${ag.activeVoxels}, want ${eg.activeVoxels}`)
    const slack = approx === undefined ? Math.max(2e-3, eg.activeVoxels * 2e-4, Math.abs(eg.absSum) * 1e-4) : Math.abs(eg.absSum) * Math.max(approx, 1e-3) + 2e-3
    if (Math.abs(ag.sum - eg.sum) > slack || Math.abs(ag.absSum - eg.absSum) > slack) {
      problems.push(`${label} value sum: ${ag.sum.toFixed(4)} / abs ${ag.absSum.toFixed(4)}, want ${eg.sum.toFixed(4)} / ${eg.absSum.toFixed(4)}`)
    }
    if (!eg.bounds !== !ag.bounds) {
      problems.push(`${label} bounds: got ${ag.bounds ? "present" : "none"}, want ${eg.bounds ? "present" : "none"}`)
    } else if (eg.bounds && ag.bounds) {
      const boundSlack = approx === undefined ? 2e-3 : 0.6
      for (const axis of [0, 1, 2]) {
        if (Math.abs(ag.bounds.min[axis] - eg.bounds.min[axis]) > boundSlack || Math.abs(ag.bounds.max[axis] - eg.bounds.max[axis]) > boundSlack) {
          problems.push(`${label} bounds: got min ${fmt(ag.bounds.min)} max ${fmt(ag.bounds.max)}, want min ${fmt(eg.bounds.min)} max ${fmt(eg.bounds.max)}`)
          break
        }
      }
    }
    if (eg.voxelSize.some((v, k) => Math.abs(v - (ag.voxelSize[k] ?? 0)) > 1e-5)) {
      problems.push(`${label} voxel size: got ${fmt(ag.voxelSize)}, want ${fmt(eg.voxelSize)}`)
    }
  }
  return problems
}

interface GoldenCase {
  name: string
  blender_version: string
  tolerance: { approx_count?: number; check_attributes?: string[] }
  trees: BlenderNodeTree[]
  expected: ComponentSummary
}

const GOLDEN_DIR = join(__dirname, "golden")

export function loadGoldenCases(): Array<{ file: string; testCase: GoldenCase }> {
  try {
    return readdirSync(GOLDEN_DIR)
      .filter((file) => file.endsWith(".json"))
      .sort()
      .map((file) => ({
        file,
        testCase: JSON.parse(readFileSync(join(GOLDEN_DIR, file), "utf-8")) as GoldenCase,
      }))
  } catch {
    return []
  }
}

function positionStats(state: GeoState) {
  const positions = state.domains.point.attributes.position
  const count = state.domains.point.count
  const min: [number, number, number] = [Infinity, Infinity, Infinity]
  const max: [number, number, number] = [-Infinity, -Infinity, -Infinity]
  let checksum = 0
  for (let index = 0; index < count; index += 1) {
    for (let axis = 0; axis < 3; axis += 1) {
      const value = Number(positions?.data[index * 3 + axis] ?? 0)
      min[axis] = Math.min(min[axis], value)
      max[axis] = Math.max(max[axis], value)
      checksum += value
    }
  }
  if (count === 0) {
    return { bounds: { min: [0, 0, 0], max: [0, 0, 0] } as Bounds, checksum: 0 }
  }
  return { bounds: { min, max } as Bounds, checksum }
}

/** Summarize a runtime GeoState in the same per-component shape as the Blender baker. */
export function summarizeComponents(state: GeoState): ComponentSummary {
  const summary: ComponentSummary = { mesh: null, pointcloud: null, curves: null, instances: null }
  if (state.metadata.componentShell) {
    // Mixed geometry sets (Join of several component types) hold one component per reference.
    for (const reference of state.references) {
      const part = summarizeComponents(reference.geometry)
      for (const key of ["mesh", "pointcloud", "curves", "instances"] as const) {
        if (part[key]) (summary as unknown as Record<string, unknown>)[key] = part[key]
      }
    }
    return summary
  }
  const count = state.domains.point.count
  const { bounds, checksum } = positionStats(state)

  if (state.kind === "mesh" && count > 0) {
    summary.mesh = {
      point: count,
      edge: state.domains.edge.count,
      face: state.domains.face.count,
      corner: state.domains.corner.count,
      bounds,
      positionChecksum: checksum,
    }
  } else if (state.kind === "points" && count > 0) {
    summary.pointcloud = { point: count, bounds, positionChecksum: checksum }
  } else if (state.kind === "curve" && count > 0) {
    summary.curves = {
      point: count,
      splines: state.curves?.length ?? 0,
      cyclic: (state.curves ?? []).map((spline) => spline.cyclic),
      bounds,
      positionChecksum: checksum,
    }
  } else if (state.kind === "instances" && state.domains.instance.count > 0) {
    summary.instances = {
      count: state.domains.instance.count,
      references: state.references.length,
    }
  }
  return summary
}

/** Returns a list of human-readable mismatches; empty means parity. */
export function compareSummaries(
  actual: ComponentSummary,
  expected: ComponentSummary,
  tolerance: GoldenCase["tolerance"],
): string[] {
  const problems: string[] = []
  const approx = tolerance.approx_count

  const countMatches = (a: number, e: number) =>
    approx === undefined ? a === e : Math.abs(a - e) <= Math.max(2, e * approx)

  const compareBounds = (label: string, a: Bounds, e: Bounds) => {
    const slack = approx === undefined ? 2e-3 : 0.6
    for (const axis of [0, 1, 2]) {
      if (Math.abs(a.min[axis] - e.min[axis]) > slack || Math.abs(a.max[axis] - e.max[axis]) > slack) {
        problems.push(
          `${label} bounds: got min ${fmt(a.min)} max ${fmt(a.max)}, want min ${fmt(e.min)} max ${fmt(e.max)}`,
        )
        return
      }
    }
  }

  const compareChecksum = (label: string, a: number, e: number, points: number) => {
    if (approx !== undefined) {
      return
    }
    const slack = Math.max(2e-3, points * 2e-4, Math.abs(e) * 1e-4)
    if (Math.abs(a - e) > slack) {
      problems.push(`${label} position checksum: got ${a.toFixed(4)}, want ${e.toFixed(4)}`)
    }
  }

  for (const key of ["mesh", "pointcloud", "curves", "instances"] as const) {
    const a = actual[key]
    const e = expected[key]
    if (!a && !e) {
      continue
    }
    if (!a || !e) {
      problems.push(`${key}: got ${a ? "present" : "missing"}, want ${e ? "present" : "missing"}`)
      continue
    }
    if (key === "mesh") {
      const am = a as MeshSummary
      const em = e as MeshSummary
      for (const domain of ["point", "edge", "face", "corner"] as const) {
        if (!countMatches(am[domain], em[domain])) {
          problems.push(`mesh ${domain} count: got ${am[domain]}, want ${em[domain]}`)
        }
      }
      compareBounds("mesh", am.bounds, em.bounds)
      compareChecksum("mesh", am.positionChecksum, em.positionChecksum, em.point)
    } else if (key === "pointcloud") {
      const ap = a as PointsSummary
      const ep = e as PointsSummary
      if (!countMatches(ap.point, ep.point)) {
        problems.push(`points count: got ${ap.point}, want ${ep.point}`)
      }
      compareBounds("points", ap.bounds, ep.bounds)
      compareChecksum("points", ap.positionChecksum, ep.positionChecksum, ep.point)
    } else if (key === "curves") {
      const ac = a as CurvesSummary
      const ec = e as CurvesSummary
      if (ac.point !== ec.point) problems.push(`curve point count: got ${ac.point}, want ${ec.point}`)
      if (ac.splines !== ec.splines) problems.push(`spline count: got ${ac.splines}, want ${ec.splines}`)
      if (JSON.stringify(ac.cyclic) !== JSON.stringify(ec.cyclic)) {
        problems.push(`cyclic flags: got ${JSON.stringify(ac.cyclic)}, want ${JSON.stringify(ec.cyclic)}`)
      }
      compareBounds("curves", ac.bounds, ec.bounds)
      compareChecksum("curves", ac.positionChecksum, ec.positionChecksum, ec.point)
    } else {
      const ai = a as { count: number; references: number }
      const ei = e as { count: number; references: number }
      if (ai.count !== ei.count) problems.push(`instance count: got ${ai.count}, want ${ei.count}`)
      if (ai.references !== ei.references) {
        problems.push(`instance references: got ${ai.references}, want ${ei.references}`)
      }
    }
  }
  problems.push(...compareAttributes(actual, expected))
  problems.push(...compareVolumes(actual.volume, expected.volume, approx))
  return problems
}

export interface AttributeSummary {
  domain: string
  count: number
  sum: number
  absSum: number
}

const COMPONENT_KEYS = ["mesh", "pointcloud", "curves", "instances"] as const

function attributesOf(component: unknown): Record<string, AttributeSummary> | undefined {
  return (component as { attributes?: Record<string, AttributeSummary> } | null)?.attributes
}

/** Compares attributes listed by the golden (cases opt in with check_attributes). */
function compareAttributes(actual: ComponentSummary, expected: ComponentSummary): string[] {
  const problems: string[] = []
  for (const key of COMPONENT_KEYS) {
    const want = attributesOf(expected[key])
    if (!want) continue
    const got = attributesOf(actual[key]) ?? {}
    for (const [name, e] of Object.entries(want)) {
      const a = got[name]
      if (!a) {
        problems.push(`${key} attribute "${name}": missing (want ${e.domain} x${e.count})`)
        continue
      }
      if (a.domain !== e.domain || a.count !== e.count) {
        problems.push(`${key} attribute "${name}": got ${a.domain} x${a.count}, want ${e.domain} x${e.count}`)
        continue
      }
      const slack = Math.max(2e-3, e.count * 2e-4, Math.abs(e.absSum) * 1e-4)
      if (Math.abs(a.sum - e.sum) > slack || Math.abs(a.absSum - e.absSum) > slack) {
        problems.push(
          `${key} attribute "${name}": sum ${a.sum.toFixed(4)} / abs ${a.absSum.toFixed(4)}, ` +
            `want ${e.sum.toFixed(4)} / ${e.absSum.toFixed(4)}`,
        )
      }
    }
  }
  return problems
}

const ENGINE_DOMAIN: Record<string, DomainName> = {
  POINT: "point",
  EDGE: "edge",
  FACE: "face",
  CORNER: "corner",
  INSTANCE: "instance",
}

/** Adds engine-side summaries for the attributes the golden asks about. */
export function attachAttributeSummaries(state: GeoState, summary: ComponentSummary, expected: ComponentSummary) {
  if (state.metadata.componentShell) {
    for (const reference of state.references) {
      const part = summarizeComponents(reference.geometry)
      const key = COMPONENT_KEYS.find((candidate) => part[candidate])
      if (!key) continue
      const only: ComponentSummary = { mesh: null, pointcloud: null, curves: null, instances: null }
      ;(only as unknown as Record<string, unknown>)[key] = expected[key]
      attachAttributeSummaries(reference.geometry, summary, only)
    }
    return
  }
  for (const key of COMPONENT_KEYS) {
    const want = attributesOf(expected[key])
    const component = summary[key] as (Record<string, unknown> & { attributes?: Record<string, AttributeSummary> }) | null
    if (!want || !component) continue
    const attributes: Record<string, AttributeSummary> = {}
    for (const [name, e] of Object.entries(want)) {
      // Instances are reported by Blender as a point cloud; the engine keeps them on the instance domain.
      const preferred = key === "instances" ? "instance" : ENGINE_DOMAIN[e.domain]
      const domains: DomainName[] = preferred ? [preferred, "point", "edge", "face", "corner", "instance"] : ["point", "edge", "face", "corner", "instance"]
      for (const domain of domains) {
        const buffer = state.domains[domain].attributes[name]
        if (!buffer) continue
        const count = state.domains[domain].count
        let sum = 0
        let absSum = 0
        for (let i = 0; i < count * buffer.itemSize; i += 1) {
          const value = Number(buffer.data[i] ?? 0)
          sum += value
          absSum += Math.abs(value)
        }
        const blenderDomain = key === "instances" && domain === "instance" ? e.domain : (Object.entries(ENGINE_DOMAIN).find(([, d]) => d === domain)?.[0] ?? domain)
        attributes[name] = { domain: blenderDomain, count, sum, absSum }
        break
      }
    }
    component.attributes = attributes
  }
}

function fmt(values: number[]) {
  return `[${values.map((value) => value.toFixed(3)).join(", ")}]`
}

export function evaluateGolden(testCase: GoldenCase) {
  const [active, ...rest] = testCase.trees
  const result = executeNodeTree(active, { nodeTrees: rest })
  const summary = summarizeComponents(result.geometry)
  if (testCase.expected.volume !== undefined) summary.volume = summarizeVolume(result.geometry)
  attachAttributeSummaries(result.geometry, summary, testCase.expected)
  return { result, summary }
}

