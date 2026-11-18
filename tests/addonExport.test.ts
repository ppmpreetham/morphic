import { describe, expect, it } from "vitest"
import fixture from "./fixtures/addon_export.json"
import { documentGeometryInput } from "../src/engine/document"
import { executeNodeTree } from "../src/engine/graph"
import type { BlenderNodeTree } from "../src/engine/types"

/**
 * tests/fixtures/addon_export.json was written by the Blender add-on (blender_addon/) for a
 * cube with a Subdivision modifier above a Geometry Nodes modifier whose "Height" input was
 * set to 2.5 on the modifier panel. `blender` holds Blender's own evaluated result.
 */
describe("Blender add-on export", () => {
  const trees = fixture.document as unknown as BlenderNodeTree[]

  it("carries the mesh the modifier receives", () => {
    const input = documentGeometryInput(trees)
    expect(input?.domains.point.count).toBe(26)
  })

  it("evaluates like Blender, using modifier panel values and the exported input mesh", () => {
    const input = documentGeometryInput(trees)!
    const result = executeNodeTree(trees[0], { nodeTrees: trees, geometryInput: input })
    const geometry = result.geometry
    const z: number[] = []
    for (let i = 0; i < geometry.domains.point.count; i += 1) {
      z.push(Number(geometry.domains.point.attributes.position.data[i * 3 + 2]))
    }
    expect(geometry.domains.point.count).toBe(fixture.blender.verts)
    expect(geometry.domains.face.count).toBe(fixture.blender.faces)
    expect(Math.min(...z)).toBeCloseTo(fixture.blender.zmin, 4)
    expect(Math.max(...z)).toBeCloseTo(fixture.blender.zmax, 4)
  })
})
