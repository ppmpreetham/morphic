import { describe, expect, it } from "vitest"
import sample from "../src/engine/samples/scatterRingShowcase.json"
import { treeParameters, withParameterValues } from "../src/engine/document"
import { evaluateDocument } from "../src/engine/evaluate"
import { executeNodeTree } from "../src/engine/graph"
import type { BlenderNodeTree } from "../src/engine/types"

const tree = (sample as unknown as BlenderNodeTree[])[0]

function maxX(result: ReturnType<typeof executeNodeTree>) {
  const { count } = result.geometry.domains.point
  const data = result.geometry.domains.point.attributes.position.data
  let max = -Infinity
  for (let i = 0; i < count; i += 1) max = Math.max(max, Number(data[i * 3]))
  return max
}

describe("group input parameters", () => {
  it("lists the sample's adjustable inputs with their ranges", () => {
    const parameters = treeParameters(tree)
    expect(parameters.map((p) => p.name)).toEqual([
      "Density",
      "Seed",
      "Cube Size",
      "Show Cubes",
      "Ring Radius",
      "Ring Thickness",
      "Ring Height",
      "Smoothing",
    ])
    const density = parameters.find((p) => p.name === "Density")!
    expect(density).toMatchObject({ kind: "float", min: 0, max: 10 })
    expect(density.value).toBeCloseTo(1.1, 5)
    expect(parameters.find((p) => p.name === "Smoothing")).toMatchObject({ kind: "int", value: 1, min: 0, max: 3 })
    expect(parameters.find((p) => p.name === "Show Cubes")).toMatchObject({ kind: "bool", value: true })
  })

  it("re-evaluates with overridden values", () => {
    const parameters = treeParameters(tree)
    const id = (name: string) => parameters.find((p) => p.name === name)!.identifier
    const base = executeNodeTree(tree, {})

    const ringOnly = executeNodeTree(withParameterValues(tree, { [id("Show Cubes")]: false, [id("Smoothing")]: 0 }), {})
    // 64 rail points x 12 profile points, unsmoothed.
    expect(ringOnly.geometry.domains.point.count).toBe(768)
    expect(ringOnly.geometry.domains.point.count).toBeLessThan(base.geometry.domains.point.count)

    const wide = executeNodeTree(withParameterValues(tree, { [id("Show Cubes")]: false, [id("Smoothing")]: 0, [id("Ring Radius")]: 6 }), {})
    expect(maxX(wide)).toBeCloseTo(6 + 0.14, 2)
  })

  it("leaves the tree untouched without overrides", () => {
    expect(withParameterValues(tree, {})).toBe(tree)
  })

  it("evaluates through the worker's code path (evaluateDocument)", () => {
    const trees = sample as unknown as BlenderNodeTree[]
    const showCubes = treeParameters(tree).find((p) => p.name === "Show Cubes")!.identifier
    const smoothing = treeParameters(tree).find((p) => p.name === "Smoothing")!.identifier
    const evaluation = evaluateDocument(trees, tree.name, { [showCubes]: false, [smoothing]: 0 })
    expect(evaluation.geometry.domains.point.count).toBe(768)
    expect(evaluation.executionOrder.length).toBeGreaterThan(0)
    expect(evaluation.unsupportedNodes).toEqual([])
  })
})
