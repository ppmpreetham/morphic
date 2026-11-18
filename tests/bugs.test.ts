import { describe, expect, it } from "vitest"
import { statisticOfValues } from "../src/engine/nodes/attributeNodes"
import { run, summarize } from "./harness"

describe("Attribute Statistic (Blender 5.1 semantics: no weights, population variance)", () => {
  it("computes mean, sum, median and extremes like node_geo_attribute_statistic.cc", () => {
    const stats = statisticOfValues([1, 3, 8])
    expect(stats.mean).toBeCloseTo(4, 6)
    expect(stats.sum).toBeCloseTo(12, 6)
    expect(stats.min).toBe(1)
    expect(stats.max).toBe(8)
    expect(stats.median).toBe(3)
    // Population variance: ((1-4)^2 + (3-4)^2 + (8-4)^2) / 3
    expect(stats.variance).toBeCloseTo(26 / 3, 5)
    expect(stats.stdDev).toBeCloseTo(Math.sqrt(26 / 3), 5)
  })

  it("averages the middle pair for an even count", () => {
    const stats = statisticOfValues([2, 4])
    expect(stats.mean).toBe(3)
    expect(stats.sum).toBe(6)
    expect(stats.median).toBe(3)
    expect(stats.variance).toBeCloseTo(1, 6)
  })

  it("returns zeros for an empty selection", () => {
    const stats = statisticOfValues([])
    expect(stats.mean).toBe(0)
    expect(stats.variance).toBe(0)
  })
})

describe("SORT_ELEMENTS topology integrity (regression)", () => {
  function sortedGrid() {
    return run([
      { type: "MESH_PRIMITIVE_GRID", name: "Grid", inputs: { "Size X": { value: 1 }, "Size Y": { value: 1 }, "Vertices X": { value: 2 }, "Vertices Y": { value: 2 } } },
      { type: "INDEX", name: "Idx" },
      { type: "MATH", name: "Neg", operation: "MULTIPLY", inputs: { Value: { links: [["Idx", "Value"]] }, Value_001: { value: -1 } } },
      {
        type: "SORT_ELEMENTS",
        domain: "point",
        inputs: {
          Geometry: { links: [["Grid", "Mesh"]] },
          Selection: { value: true },
          "Group ID": { value: 0 },
          "Sort Weight": { links: [["Neg", "Value"]] },
        },
      },
      { type: "GROUP_OUTPUT", name: "Output", inputs: { Geometry: {} }, outputs: [] },
    ])
  }

  it("permutes positions with the sort order", () => {
    const unsorted = summarize(
      run([
        { type: "MESH_PRIMITIVE_GRID", name: "G", inputs: { "Size X": { value: 1 }, "Size Y": { value: 1 }, "Vertices X": { value: 2 }, "Vertices Y": { value: 2 } } },
        { type: "GROUP_OUTPUT", name: "Output", inputs: { Geometry: {} }, outputs: [] },
      ]).geometry,
    )
    const result = sortedGrid()
    const summary = summarize(result.geometry)

    // Sorting is a permutation: counts, bounds, and checksum must be identical.
    expect(summary.domains).toEqual(unsorted.domains)
    expect(summary.bounds).toEqual(unsorted.bounds)
    expect(summary.positionChecksum).toBe(unsorted.positionChecksum)

    // Weight = -index sorts descending by index: vertex order must reverse.
    const positions = result.geometry.domains.point.attributes.position
    const grid = run([
      { type: "MESH_PRIMITIVE_GRID", name: "G", inputs: { "Size X": { value: 1 }, "Size Y": { value: 1 }, "Vertices X": { value: 2 }, "Vertices Y": { value: 2 } } },
      { type: "GROUP_OUTPUT", name: "Output", inputs: { Geometry: {} }, outputs: [] },
    ]).geometry
    const originalPositions = grid.domains.point.attributes.position

    const count = 4
    for (let index = 0; index < count; index += 1) {
      const sortedX = Number(positions.data[index * 3])
      const sortedY = Number(positions.data[index * 3 + 1])
      const mirroredIndex = count - 1 - index
      const expectedX = Number(originalPositions.data[mirroredIndex * 3])
      const expectedY = Number(originalPositions.data[mirroredIndex * 3 + 1])
      expect(Math.abs(sortedX - expectedX)).toBeLessThan(1e-5)
      expect(Math.abs(sortedY - expectedY)).toBeLessThan(1e-5)
    }
  })

  it("keeps faces referencing their (moved) points", () => {
    const result = sortedGrid()
    const topology = result.geometry.topology
    expect(topology).toBeDefined()
    if (!topology) {
      return
    }

    // Every corner must point at a valid vertex whose position matches a corner of
    // the unit square; scrambled sorting would leave stale references.
    const positions = result.geometry.domains.point.attributes.position
    for (let corner = 0; corner < topology.cornerPointIndices.length; corner += 1) {
      const point = topology.cornerPointIndices[corner]
      expect(point).toBeLessThan(result.geometry.domains.point.count)
      const x = Number(positions.data[point * 3])
      const y = Number(positions.data[point * 3 + 1])
      expect(Math.abs(x)).toBeCloseTo(0.5, 3)
      expect(Math.abs(y)).toBeCloseTo(0.5, 3)
    }
  })
})
