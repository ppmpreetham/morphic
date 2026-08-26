import { it } from "vitest"
import { run, summarize } from "./harness"

it("debug set position", () => {
  const result = run([
    { type: "MESH_PRIMITIVE_GRID", name: "Grid", inputs: { "Size X": { value: 2 }, "Size Y": { value: 2 }, "Vertices X": { value: 2 }, "Vertices Y": { value: 2 } } },
    {
      type: "SET_POSITION",
      inputs: {
        Geometry: { links: [["Grid", "Mesh"]] },
        Selection: { value: true },
        Offset: { value: [0, 0, 1] },
      },
    },
    { type: "GROUP_OUTPUT", name: "Output", inputs: { Geometry: {} }, outputs: [] },
  ])
  console.log(JSON.stringify(summarize(result.geometry)))
  const pos = result.geometry.domains.point.attributes.position
  const flat = Array.from(pos?.data ?? []); console.log("posFlat:", JSON.stringify(flat))
})
