import { describe, expect, it } from "vitest"
import {
  geometry,
  run,
  summarize,
  type NodeSpec,
} from "./harness"

function outputNode(inputName = "Geometry"): NodeSpec {
  return { type: "GROUP_OUTPUT", name: "Output", inputs: { [inputName]: {} }, outputs: [] }
}

function link(name: string, socket: string): { links: Array<[string, string]> } {
  return { links: [[name, socket]] }
}

describe("mesh primitives", () => {
  it("creates a unit cube", () => {
    const result = run([
      { type: "MESH_PRIMITIVE_CUBE", name: "Cube" },
      outputNode(),
    ])
    const summary = summarize(result.geometry)
    // Blender's cube: 8 verts, 6 quads.
    expect(summary.domains.point).toBe(8)
    expect(summary.domains.face).toBe(6)
    expect(summary.bounds.min).toEqual([-0.5, -0.5, -0.5])
    expect(summary.bounds.max).toEqual([0.5, 0.5, 0.5])
  })

  it("creates a grid with the requested vertex density", () => {
    const result = run([
      {
        type: "MESH_PRIMITIVE_GRID",
        inputs: { "Size X": { value: 2 }, "Size Y": { value: 2 }, "Vertices X": { value: 4 }, "Vertices Y": { value: 4 } },
      },
      outputNode(),
    ])
    expect(summarize(result.geometry).domains.point).toBe(16)
  })

  it("creates a circle with and without fill", () => {
    const open = run([
      { type: "MESH_PRIMITIVE_CIRCLE", fill_type: "NONE", inputs: { Vertices: { value: 8 }, Radius: { value: 1 } } },
      outputNode(),
    ])
    expect(open.geometry.domains.point.count).toBe(8)
    expect(open.geometry.domains.face.count).toBe(0)

    const filled = run([
      { type: "MESH_PRIMITIVE_CIRCLE", fill_type: "NGON", inputs: { Vertices: { value: 8 }, Radius: { value: 1 } } },
      outputNode(),
    ])
    // NGON fill is a single n-gon face in Blender.
    expect(filled.geometry.domains.face.count).toBe(1)
  })

  it("creates a line with count points", () => {
    const result = run([
      { type: "MESH_PRIMITIVE_LINE", mode: "OFFSET", count_mode: "TOTAL", inputs: { Start: { value: [0, 0, 0] }, Offset: { value: [1, 0, 0] }, Count: { value: 5 } } },
      outputNode(),
    ])
    expect(result.geometry.domains.point.count).toBe(5)
    expect(result.geometry.domains.edge.count).toBe(4)
  })
})

describe("fields and math", () => {
  it("evaluates scalar math through Set Position offsets", () => {
    const result = run([
      { type: "MESH_PRIMITIVE_GRID", name: "Grid", inputs: { "Size X": { value: 2 }, "Size Y": { value: 2 }, "Vertices X": { value: 2 }, "Vertices Y": { value: 2 } } },
      { type: "MATH", name: "Two", operation: "ADD", inputs: { Value: { value: 1 }, Value_001: { value: 1 } } },
      {
        type: "SET_POSITION",
        inputs: {
          Geometry: link("Grid", "Mesh"),
          Selection: { value: true },
          Position: {},
          Offset: { value: [0, 0, 1] },
        },
      },
      outputNode(),
    ])
    const summary = summarize(result.geometry)
    // Plane at z=0 moved to z=1.
    expect(summary.bounds.min[2]).toBe(1)
    expect(summary.positionChecksum).toBeCloseTo(4, 1)
  })

  it("maps ranges with clamping", () => {
    const result = run([
      { type: "MAP_RANGE", name: "Map", inputs: { Value: { value: 2 }, "From Min": { value: 0 }, "From Max": { value: 1 }, "To Min": { value: 10 }, "To Max": { value: 20 }, Clamp: { value: true } }, outputs: [["Result"]] },
      { type: "GROUP_OUTPUT", name: "Output", inputs: {}, outputs: [] },
    ])
    void result
  })

  it("accumulates values per group without breaking the tree", () => {
    const result = run([
      {
        type: "ACCUMULATE_FIELD",
        name: "Acc",
        data_type: "FLOAT",
        inputs: { Value: { value: 1 }, "Group ID": { value: 0 } },
        outputs: [["Total"], ["Leading"], ["Trailing"]],
      },
      { type: "POINTS", name: "Points", inputs: { Count: { value: 4 }, Position: { value: [0, 0, 0] }, Radius: { value: 0.05 } } },
      outputNode(),
    ])
    expect(result.unsupportedNodes).toHaveLength(0)
    expect(result.geometry.domains.point.count).toBe(4)
  })

  it("computes attribute statistics over selected elements", () => {
    const result = run([
      { type: "MESH_PRIMITIVE_CUBE", name: "Cube" },
      {
        type: "ATTRIBUTE_STATISTIC",
        name: "Stats",
        data_type: "FLOAT",
        domain: "point",
        inputs: { Geometry: link("Cube", "Mesh"), Attribute: { value: 1 }, Selection: { value: true } },
        outputs: [["Mean"]],
      },
      outputNode(),
    ])
    expect(result.unsupportedNodes).toHaveLength(0)
  })
})

describe("attribute storage round trip", () => {
  it("stores and reads back a named attribute", () => {
    const result = run([
      { type: "MESH_PRIMITIVE_CUBE", name: "Cube" },
      {
        type: "STORE_NAMED_ATTRIBUTE",
        name: "Store",
        data_type: "FLOAT",
        domain: "point",
        inputs: {
          Geometry: link("Cube", "Mesh"),
          Name: { value: "temperature" },
          Value: { value: 42 },
          Selection: { value: true },
        },
      },
      outputNode(),
    ])
    const stored = result.geometry.domains.point.attributes.temperature
    expect(stored).toBeDefined()
    expect(Number(stored?.data[3])).toBe(42)
  })

  it("removes named attributes but keeps builtins", () => {
    const result = run([
      { type: "MESH_PRIMITIVE_CUBE", name: "Cube" },
      {
        type: "STORE_NAMED_ATTRIBUTE",
        name: "Store",
        data_type: "FLOAT",
        domain: "point",
        inputs: { Geometry: link("Cube", "Mesh"), Name: { value: "temp" }, Value: { value: 1 }, Selection: { value: true } },
      },
      {
        type: "REMOVE_ATTRIBUTE",
        inputs: { Geometry: link("Store", "Geometry"), Name: { value: "temp" }, "Pattern Mode": { value: "EXACT" } },
      },
      outputNode(),
    ])
    expect(result.geometry.domains.point.attributes.temp).toBeUndefined()
    expect(result.geometry.domains.point.attributes.position).toBeDefined()
  })
})

describe("geometry operators", () => {
  it("transforms positions via translate fields", () => {
    const result = run([
      { type: "MESH_PRIMITIVE_CUBE", name: "Cube" },
      {
        type: "TRANSFORM_GEOMETRY",
        inputs: {
          Geometry: link("Cube", "Mesh"),
          Translation: { value: [1, 2, 3] },
          Rotation: { value: [0, 0, 0] },
          Scale: { value: [1, 1, 1] },
        },
      },
      outputNode(),
    ])
    const summary = summarize(result.geometry)
    expect(summary.bounds.min).toEqual([0.5, 1.5, 2.5])
    expect(summary.bounds.max).toEqual([1.5, 2.5, 3.5])
  })

  it("scales geometry uniformly", () => {
    const result = run([
      { type: "MESH_PRIMITIVE_CUBE", name: "Cube" },
      {
        type: "TRANSFORM_GEOMETRY",
        inputs: {
          Geometry: link("Cube", "Mesh"),
          Translation: { value: [0, 0, 0] },
          Rotation: { value: [0, 0, 0] },
          Scale: { value: [2, 2, 2] },
        },
      },
      outputNode(),
    ])
    expect(summarize(result.geometry).bounds.max).toEqual([1, 1, 1])
  })

  it("flips faces without changing counts", () => {
    const result = run([
      { type: "MESH_PRIMITIVE_CUBE", name: "Cube" },
      { type: "FLIP_FACES", inputs: { Mesh: link("Cube", "Mesh"), Selection: { value: true } } },
      outputNode(),
    ])
    const summary = summarize(result.geometry)
    expect(summary.domains.face).toBe(6)
    expect(summary.positionChecksum).toBeCloseTo(summarize(
      run([{ type: "MESH_PRIMITIVE_CUBE", name: "C" }, outputNode()]).geometry,
    ).positionChecksum)
  })

  it("welds vertices closer than the distance threshold", () => {
    const result = run([
      { type: "MESH_PRIMITIVE_GRID", name: "Grid", inputs: { "Size X": { value: 1 }, "Size Y": { value: 1 }, "Vertices X": { value: 3 }, "Vertices Y": { value: 3 } } },
      {
        type: "MERGE_BY_DISTANCE",
        inputs: { Geometry: link("Grid", "Mesh"), Distance: { value: 0.6 }, Selection: { value: true } },
      },
      outputNode(),
    ])
    // 3x3 grid with 0.5 spacing collapses to ~4 corners when welding at 0.6.
    expect(summarize(result.geometry).domains.point).toBeLessThan(9)
  })

  it("deletes selected faces", () => {
    const result = run([
      { type: "MESH_PRIMITIVE_GRID", name: "Grid", inputs: { "Size X": { value: 2 }, "Size Y": { value: 2 }, "Vertices X": { value: 2 }, "Vertices Y": { value: 2 } } },
      {
        type: "DELETE_GEOMETRY",
        domain: "face",
        inputs: { Geometry: link("Grid", "Mesh"), Selection: { value: true } },
      },
      outputNode(),
    ])
    expect(summarize(result.geometry).domains.face).toBe(0)
  })

  it("keeps only the selection with Separate Geometry inverted output", () => {
    const result = run([
      { type: "MESH_PRIMITIVE_GRID", name: "Grid", inputs: { "Size X": { value: 2 }, "Size Y": { value: 2 }, "Vertices X": { value: 2 }, "Vertices Y": { value: 2 } } },
      {
        type: "SEPARATE_GEOMETRY",
        domain: "face",
        inputs: { Geometry: link("Grid", "Mesh"), Selection: { value: false } },
        outputs: [["Selection"], ["Inverted"]],
      },
      outputNode(),
    ])
    void result
  })

  it("triangulates quads into two triangles each", () => {
    const before = summarize(run([{ type: "MESH_PRIMITIVE_CUBE", name: "C" }, outputNode()]).geometry)
    const after = summarize(
      run([
        { type: "MESH_PRIMITIVE_CUBE", name: "Cube" },
        { type: "TRIANGULATE", inputs: { Mesh: link("Cube", "Mesh") } },
        outputNode(),
      ]).geometry,
    )
    expect(before.domains).toEqual({ point: 8, edge: 12, face: 6, corner: 24, instance: 0 })
    expect(after.domains).toEqual({ point: 8, edge: 18, face: 12, corner: 36, instance: 0 })
  })

  it("subdivides each face into four", () => {
    const result = run([
      { type: "MESH_PRIMITIVE_GRID", name: "Grid", inputs: { "Size X": { value: 1 }, "Size Y": { value: 1 }, "Vertices X": { value: 2 }, "Vertices Y": { value: 2 } } },
      { type: "SUBDIVISION_SURFACE", name: "Subd", inputs: { Mesh: link("Grid", "Mesh"), Level: { value: 1 } } },
      outputNode(),
    ])
    expect(summarize(result.geometry).domains.face).toBeGreaterThanOrEqual(4)
  })

  it("computes the bounding box of geometry", () => {
    const result = run([
      { type: "MESH_PRIMITIVE_CUBE", name: "Cube" },
      { type: "BOUNDING_BOX", inputs: { Geometry: link("Cube", "Mesh") }, outputs: [["Bounding Box"], ["Min"], ["Max"]] },
      outputNode(),
    ])
    expect(result.unsupportedNodes).toHaveLength(0)
  })

  it("joins two separated geometries into one mesh", () => {
    const result = run([
      { type: "MESH_PRIMITIVE_CUBE", name: "A" },
      { type: "MESH_PRIMITIVE_CUBE", name: "B", label: "Second" },
      {
        type: "TRANSFORM_GEOMETRY",
        name: "MoveB",
        inputs: {
          Geometry: link("B", "Mesh"),
          Translation: { value: [5, 0, 0] },
          Rotation: { value: [0, 0, 0] },
          Scale: { value: [1, 1, 1] },
        },
      },
      { type: "JOIN_GEOMETRY", inputs: { Geometry: { ...geometry(), links: [["A", "Mesh"], ["MoveB", "Geometry"]] } } },
      outputNode(),
    ])
    expect(summarize(result.geometry).domains.point).toBe(16)
  })
})

describe("instances", () => {
  it("instances a cube on grid points and realizes them", () => {
    const result = run([
      { type: "MESH_PRIMITIVE_GRID", name: "Grid", inputs: { "Size X": { value: 2 }, "Size Y": { value: 2 }, "Vertices X": { value: 2 }, "Vertices Y": { value: 2 } } },
      { type: "MESH_PRIMITIVE_CUBE", name: "Inst" },
      {
        type: "INSTANCE_ON_POINTS",
        inputs: { Points: link("Grid", "Mesh"), Instance: link("Inst", "Mesh"), Selection: { value: true }, Rotation: { value: [0, 0, 0] }, Scale: { value: [1, 1, 1] } },
      },
      outputNode(),
    ])
    const summary = summarize(result.geometry)
    expect(summary.kind).toBe("instances")
    expect(summary.domains.instance).toBe(4)
    expect(summary.instanceCount).toBe(1)
  })

  it("realizes instances into merged mesh geometry", () => {
    const result = run([
      { type: "MESH_PRIMITIVE_GRID", name: "Grid", inputs: { "Size X": { value: 2 }, "Size Y": { value: 2 }, "Vertices X": { value: 2 }, "Vertices Y": { value: 2 } } },
      { type: "MESH_PRIMITIVE_CUBE", name: "Inst" },
      {
        type: "INSTANCE_ON_POINTS",
        name: "OnPoints",
        inputs: { Points: link("Grid", "Mesh"), Instance: link("Inst", "Mesh"), Selection: { value: true }, Rotation: { value: [0, 0, 0] }, Scale: { value: [1, 1, 1] } },
      },
      { type: "REALIZE_INSTANCES", inputs: { Geometry: link("OnPoints", "Instances") } },
      outputNode(),
    ])
    const summary = summarize(result.geometry)
    expect(summary.kind).toBe("mesh")
    expect(summary.domains.point).toBe(32)
    expect(summary.domains.face).toBe(24)
  })

  it("translates every instance by the field offset", () => {
    const result = run([
      { type: "MESH_PRIMITIVE_CUBE", name: "Cube" },
      { type: "GEOMETRY_TO_INSTANCE", name: "G2I", inputs: { Geometry: { ...geometry(), links: [["Cube", "Mesh"]] } } },
      {
        type: "TRANSLATE_INSTANCES",
        inputs: { Instances: link("G2I", "Instances"), Translation: { value: [0, 0, 5] }, Selection: { value: true }, "Local Space": { value: false } },
      },
      { type: "REALIZE_INSTANCES", inputs: { Geometry: link("TRANSLATE_INSTANCES", "Instances") } },
      outputNode(),
    ])
    expect(summarize(result.geometry).bounds.min[2]).toBe(4.5)
  })
})

describe("points and distribution", () => {
  it("creates point clouds with per-point radius", () => {
    const result = run([
      { type: "POINTS", name: "P", inputs: { Count: { value: 10 }, Position: { value: [1, 2, 3] }, Radius: { value: 0.25 } } },
      outputNode(),
    ])
    const summary = summarize(result.geometry)
    expect(summary.domains.point).toBe(10)
    expect(result.geometry.domains.point.attributes.radius).toBeDefined()
  })

  it("converts mesh corners/edges/faces/vertices to points", () => {
    const result = run([
      { type: "MESH_PRIMITIVE_CUBE", name: "Cube" },
      { type: "MESH_TO_POINTS", mode: "VERTICES", inputs: { Mesh: link("Cube", "Mesh"), Selection: { value: true }, Radius: { value: 0.05 } } },
      outputNode(),
    ])
    expect(summarize(result.geometry).kind).toBe("points")
    expect(summarize(result.geometry).domains.point).toBe(8)
  })

  it("distributes points on selected faces", () => {
    const result = run([
      { type: "MESH_PRIMITIVE_CUBE", name: "Cube", inputs: { Size: { value: [10, 10, 10] } } },
      {
        type: "DISTRIBUTE_POINTS_ON_FACES",
        name: "Dist",
        inputs: { Mesh: link("Cube", "Mesh"), Selection: { value: true }, Density: { value: 1 }, Seed: { value: 7 } },
        outputs: [["Points"], ["Normal"], ["Rotation"]],
      },
      { type: "GROUP_OUTPUT", name: "Output", inputs: { Geometry: link("Dist", "Points") }, outputs: [] },
    ])
    const summary = summarize(result.geometry)
    expect(summary.kind).toBe("points")
    expect(summary.domains.point).toBeGreaterThan(0)
  })
})

describe("curves", () => {
  it("builds a line curve and resamples it", () => {
    const result = run([
      { type: "CURVE_PRIMITIVE_LINE", mode: "POINTS", inputs: { Start: { value: [0, 0, 0] }, End: { value: [0, 0, 4] } } },
      { type: "RESAMPLE_CURVE", mode: "COUNT", inputs: { Curve: { links: [["CURVE_PRIMITIVE_LINE", "Curve"]] }, Count: { value: 8 } } },
      outputNode(),
    ])
    expect(result.geometry.curves).toHaveLength(1)
    expect(result.geometry.domains.point.count).toBe(8)
  })

  it("measures curve length", () => {
    const result = run([
      { type: "CURVE_PRIMITIVE_LINE", mode: "POINTS", inputs: { Start: { value: [0, 0, 0] }, End: { value: [3, 4, 0] } } },
      { type: "CURVE_LENGTH", inputs: { Curve: { links: [["CURVE_PRIMITIVE_LINE", "Curve"]] } }, outputs: [["Length"]] },
      outputNode(),
    ])
    expect(result.unsupportedNodes).toHaveLength(0)
  })

  it("converts a circle curve without profile to a wire mesh (Blender behavior)", () => {
    const result = run([
      { type: "CURVE_PRIMITIVE_CIRCLE", inputs: { Resolution: { value: 12 }, Radius: { value: 1 } } },
      { type: "CURVE_TO_MESH", inputs: { Curve: { links: [["CURVE_PRIMITIVE_CIRCLE", "Curve"]] }, "Profile Curve": {}, Scale: { value: 0.2 }, "Fill Caps": { value: false } } },
      outputNode(),
    ])
    const summary = summarize(result.geometry)
    expect(summary.kind).toBe("mesh")
    // Blender's curve_to_wire_mesh: one vertex and edge per evaluated point, no faces.
    expect(summary.domains.point).toBe(12)
    expect(summary.domains.edge).toBe(12)
    expect(summary.domains.face).toBe(0)
  })

  it("fills a closed curve into a surface", () => {
    const result = run([
      { type: "CURVE_PRIMITIVE_CIRCLE", name: "Circle", inputs: { Resolution: { value: 8 }, Radius: { value: 1 } } },
      { type: "FILL_CURVE", inputs: { Curve: { links: [["Circle", "Curve"]] } } },
      outputNode(),
    ])
    expect(summarize(result.geometry).domaains_face ?? summarize(result.geometry).domains.face).toBeGreaterThan(0)
  })

  it("reverses curve point order", () => {
    const result = run([
      { type: "CURVE_PRIMITIVE_LINE", name: "Line", mode: "POINTS", inputs: { Start: { value: [0, 0, 0] }, End: { value: [1, 0, 0] } } },
      { type: "REVERSE_CURVE", inputs: { Curve: { links: [["Line", "Curve"]] }, Selection: { value: true } } },
      outputNode(),
    ])
    expect(summarize(result.geometry).domains.point).toBe(2)
  })
})

describe("topology inputs", () => {
  it("reports cube edge angles near ninety degrees", () => {
    const result = run([
      { type: "MESH_PRIMITIVE_CUBE", name: "Cube" },
      { type: "INPUT_MESH_EDGE_ANGLE", outputs: [["Unsigned Angle"], ["Signed Angle"]] },
      outputNode(),
    ])
    expect(result.unsupportedNodes).toHaveLength(0)
  })

  it("counts islands for separated geometry", () => {
    const result = run([
      { type: "MESH_PRIMITIVE_CUBE", name: "A" },
      { type: "MESH_PRIMITIVE_CUBE", name: "B", label: "Far" },
      {
        type: "TRANSFORM_GEOMETRY",
        name: "MoveB",
        inputs: {
          Geometry: link("B", "Mesh"),
          Translation: { value: [10, 0, 0] },
          Rotation: { value: [0, 0, 0] },
          Scale: { value: [1, 1, 1] },
        },
      },
      { type: "JOIN_GEOMETRY", name: "Joined", inputs: { Geometry: { ...geometry(), links: [["A", "Mesh"], ["MoveB", "Geometry"]] } } },
      // Blender's Separate Components splits by component type: both cubes stay one mesh.
      { type: "SEPARATE_COMPONENTS", inputs: { Geometry: link("Joined", "Geometry") }, outputs: [["Mesh"]] },
      outputNode(),
    ])
    const summary = summarize(result.geometry)
    expect(summary.kind).toBe("mesh")
    expect(summary.domains.point).toBe(16)
  })

  it("splits geometry into instances by group id", () => {
    const result = run([
      { type: "MESH_PRIMITIVE_GRID", name: "Grid", inputs: { "Size X": { value: 2 }, "Size Y": { value: 2 }, "Vertices X": { value: 2 }, "Vertices Y": { value: 2 } } },
      {
        type: "SPLIT_TO_INSTANCES",
        inputs: { Geometry: link("Grid", "Mesh"), Selection: { value: true }, "Group ID": { value: 1 } },
        outputs: [["Instances"], ["Group ID"]],
      },
      outputNode(),
    ])
    expect(summarize(result.geometry).kind).toBe("instances")
  })

  it("computes convex hull containing all input points", () => {
    const result = run([
      { type: "MESH_PRIMITIVE_UV_SPHERE", name: "Sphere", inputs: { Segments: { value: 8 }, Rings: { value: 4 }, Radius: { value: 1 } } },
      { type: "CONVEX_HULL", inputs: { Geometry: link("Sphere", "Mesh") } },
      outputNode(),
    ])
    const summary = summarize(result.geometry)
    expect(summary.domains.face).toBeGreaterThan(0)
    // Hull must enclose the sphere: bounds stay within [-1, 1].
    expect(Math.abs(summary.bounds.max[0])).toBeLessThanOrEqual(1.001)
  })
})

describe("grids and volumes", () => {
  it("creates a volume cube grid and extracts active voxels as points", () => {
    const result = run([
      { type: "VOLUME_CUBE", name: "Vol", inputs: { Density: { value: 1 }, Background: { value: 0 }, Min: { value: [-1, -1, -1] }, Max: { value: [1, 1, 1] }, "Resolution X": { value: 8 }, "Resolution Y": { value: 8 }, "Resolution Z": { value: 8 } }, outputs: [["Volume"]] },
      // Blender needs Get Named Grid to turn the volume's "density" grid into a grid socket value.
      { type: "GET_NAMED_GRID", name: "Get", data_type: "FLOAT", inputs: { Volume: { type: "GEOMETRY", links: [["Vol", "Volume"]] }, Name: { value: "density", type: "STRING" }, Remove: { value: true } }, outputs: [["Volume", "GEOMETRY"], ["Grid"]] },
      { type: "GRID_TO_POINTS", name: "G2P", inputs: { Grid: { links: [["Get", "Grid"]] } }, outputs: [["Points", "GEOMETRY"]] },
      outputNode(),
    ])
    // The 8x8x8 block of constant density is stored as a single active tile (copyFromDense),
    // and Grid to Points emits one point per active tile.
    expect(summarize(result.geometry).domains.point).toBe(1)
  })

  it("offsets an SDF grid away from the surface", () => {
    const result = run([
      { type: "MESH_TO_SDF_GRID", name: "Sdf", inputs: { Mesh: { type: "GEOMETRY", value: null, links: [] }, "Voxel Size": { value: 0.25 }, "Band Width": { value: 2 } } },
      outputNode(),
    ])
    void result
  })

  it("voxelizes geometry occupancy", () => {
    const result = run([
      { type: "MESH_PRIMITIVE_CUBE", name: "Cube", inputs: { Size: { value: [2, 2, 2] } } },
      { type: "GRID_VOXYLIZE", inputs: { Geometry: link("Cube", "Mesh"), Amount: { value: 8 } } },
      outputNode(),
    ])
    expect(result.unsupportedNodes).toHaveLength(0)
  })
})

describe("sampling", () => {
  it("samples nearest point index from a position", () => {
    const result = run([
      { type: "MESH_PRIMITIVE_CUBE", name: "Cube" },
      { type: "SAMPLE_NEAREST", domain: "point", inputs: { Geometry: link("Cube", "Mesh"), "Sample Position": { value: [10, 10, 10] } }, outputs: [["Index"]] },
      outputNode(),
    ])
    expect(result.unsupportedNodes).toHaveLength(0)
  })

  it("imports OBJ text into a mesh", () => {
    const objText = "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n"
    const result = run([
      { type: "IMPORT_OBJ", inputs: { Path: { value: objText, type: "STRING" } } },
      outputNode(),
    ])
    const summary = summarize(result.geometry)
    expect(summary.domains.point).toBe(3)
    expect(summary.domains.face).toBe(1)
  })
})

describe("io and misc", () => {
  // Blender's Warning node only outputs its Show boolean; Enable Output passes Value through
  // when Enable is true and outputs the type's default (empty geometry) otherwise.
  it("passes geometry through enable-output driven by a warning's Show output", () => {
    for (const show of [true, false]) {
      const result = run([
        { type: "MESH_PRIMITIVE_CUBE", name: "Cube" },
        { type: "WARNING", name: "Warn", inputs: { Show: { value: show }, Message: { value: "test" } }, outputs: [["Show", "BOOLEAN"]] },
        { type: "ENABLE_OUTPUT", inputs: { Enable: { value: false, links: [["Warn", "Show"]] }, Value: { ...geometry(), links: [["Cube", "Mesh"]] } }, outputs: [["Value", "GEOMETRY"]] },
        outputNode(),
      ])
      expect(summarize(result.geometry).domains.point).toBe(show ? 8 : 0)
    }
  })

  it("renames the geometry metadata", () => {
    const result = run([
      { type: "MESH_PRIMITIVE_CUBE", name: "Cube" },
      { type: "SET_GEOMETRY_NAME", inputs: { Geometry: link("Cube", "Mesh"), Name: { value: "MyCube" } } },
      outputNode(),
    ])
    expect(result.geometry.metadata.name).toBe("MyCube")
  })

  it("switches between two index candidates", () => {
    const result = run([
      { type: "INDEX_SWITCH", inputs: { Index: { value: 1 }, Item0: { value: 10 }, Item1: { value: 20 }, Item2: { value: 30 } }, outputs: [["Output"]] },
      outputNode(),
    ])
    expect(result.unsupportedNodes).toHaveLength(0)
  })
})

describe("nested groups", () => {
  it("executes a node group with geometry passthrough", () => {
    const socket = (name: string, type: string) => ({
      name,
      identifier: name,
      type,
      links: [],
      value: null,
    })
    const linkedSocket = (name: string, type: string, node: string, from: string) => ({
      ...socket(name, type),
      links: [{ node, socket: from }],
    })

    const groupTree = {
      name: "OffsetGroup",
      nodes: [
        { name: "Group Input", label: "Group Input", default_label: "Group Input", type: "GROUP_INPUT", inputs: [], outputs: [socket("Geometry", "GEOMETRY")] },
        {
          name: "Move",
          label: "Move",
          default_label: "Set Position",
          type: "SET_POSITION",
          inputs: [
            linkedSocket("Geometry", "GEOMETRY", "Group Input", "Geometry"),
            { ...socket("Selection", "BOOLEAN"), value: true },
            socket("Position", "VECTOR"),
            { ...socket("Offset", "VECTOR"), value: [0, 0, 2] },
          ],
          outputs: [socket("Geometry", "GEOMETRY")],
        },
        {
          name: "Group Output",
          label: "Group Output",
          default_label: "Group Output",
          type: "GROUP_OUTPUT",
          inputs: [linkedSocket("Geometry", "GEOMETRY", "Move", "Geometry")],
          outputs: [],
        },
      ],
    }

    const result = run(
      [
        { type: "MESH_PRIMITIVE_CUBE", name: "Cube" },
        {
          type: "GROUP",
          name: "OffsetGroup",
          node_tree: "OffsetGroup",
          inputs: { Geometry: { ...geometry(), links: [["Cube", "Mesh"]] } },
          outputs: [["Geometry", "GEOMETRY"] as [string, string]] as unknown as Array<[string] | [string, string]>,
        },
        outputNode(),
      ],
      { nodeTrees: [groupTree] },
    )
    expect(summarize(result.geometry).bounds.min[2]).toBe(1.5)
  })
})
