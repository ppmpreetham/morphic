import { readdirSync, readFileSync } from "node:fs"
import { join } from "node:path"
import { beforeAll, describe, expect, it } from "vitest"
import { executeNodeTree } from "../src/engine/graph"
import { summarize, type GeometrySummary } from "./harness"
import type { BlenderNodeTree } from "../src/engine/types"

interface GoldenCase {
  name: string
  trees: BlenderNodeTree[]
  expected: GeometrySummary
}

const GOLDEN_DIR = join(__dirname, "golden")

const cases: Array<{ file: string; testCase: GoldenCase }> = (() => {
  try {
    return readdirSync(GOLDEN_DIR)
      .filter((file) => file.endsWith(".json"))
      .map((file) => ({
        file,
        testCase: JSON.parse(readFileSync(join(GOLDEN_DIR, file), "utf-8")) as GoldenCase,
      }))
  } catch {
    return []
  }
})()

beforeAll(() => {
  if (cases.length === 0) {
    console.warn(
      "[parity] No golden fixtures found in tests/golden. Generate them with:\n" +
        "  blender --background scene.blend --python tools/blender/bake_node_results.py -- " +
        "--object MyObject --output tests/golden/my_case.json",
    )
  }
})

describe.skipIf(cases.length === 0)("blender parity", () => {
  for (const { file, testCase } of cases) {
    it(`matches Blender output: ${testCase.name} (${file})`, () => {
      const trees = testCase.trees
      const active = trees[0]
      const result = executeNodeTree(active ?? { name: "Empty", nodes: [] }, {
        nodeTrees: trees.slice(1),
      })

      const actual = summarize(result.geometry)
      const expected = testCase.expected

      expect(actual.kind).toBe(expected.kind)
      expect(actual.domains).toEqual(expected.domains)

      for (const axis of [0, 1, 2]) {
        expect(Math.abs(actual.bounds.min[axis] - expected.bounds.min[axis])).toBeLessThanOrEqual(
          0.01,
        )
        expect(Math.abs(actual.bounds.max[axis] - expected.bounds.max[axis])).toBeLessThanOrEqual(
          0.01,
        )
      }

      // Checksums agree within a fraction of a percent; large meshes accumulate
      // floating-point drift through different evaluation orders.
      const tolerance =
        Math.max(1e-3, Math.abs(expected.positionChecksum) * 0.002) || 1e-3
      expect(Math.abs(actual.positionChecksum - expected.positionChecksum)).toBeLessThanOrEqual(
        tolerance,
      )
    })
  }
})

describe("parity harness", () => {
  it("loads the golden directory without crashing when empty", () => {
    expect(Array.isArray(cases)).toBe(true)
  })
})
