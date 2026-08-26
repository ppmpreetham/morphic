# Morphic

A clean-room web runtime for Blender Geometry Nodes built with React, Three Fiber, Three.js TSL, and TypeGPU. The runtime accepts exported Geometry Node trees, evaluates them in a Blender-like dependency order, preserves domain-aware geometry state, executes hot paths as WebGPU compute kernels, and previews the result in a live browser workbench.

This repository also includes:

- Blender source under `blender/` for behavior reference.
- A separate `threegn/` project for inspiration only. Its EPL-2.0 code is not copied into the runtime.
- A Blender exporter under `tools/blender/export_geometry_nodes.py`.

## Node Coverage

Every `node_geo_*.cc` operator in `blender/source/blender/nodes/geometry/nodes/` has a registered executor in this runtime (~260 node types including aliases). Coverage falls into three tiers:

- **Exact-intent implementations** — field math, attribute capture/store/accumulate/statistics, topology inputs, mesh operators, curve primitives and deformers, instance transforms, sampling, grids/volumes.
- **Functional equivalents** — solvers reimplemented with different algorithms but matching sockets and semantics (Mesh Boolean via CSG, Subdivision via loop-style midpoint split, SDF bridging via dense voxel fields + marching cubes, UV unwrap via dominant-axis box projection).
- **Environment-dependent stubs** — nodes that require editor state the browser does not have return faithful defaults (tool context nodes, gizmos, image pixels without an uploaded texture, audio frequencies).

The node dispatch is open/closed: `src/engine/nodes/index.ts` registers family modules into a registry; legacy handlers remain in `graph.ts`. New nodes only ever touch the registry.

## Done

- [x] Dependency graph execution
- [x] Nested group execution across imported node trees
- [x] Group Input geometry passthrough
- [x] Group Input field/value passthrough for nested groups
- [x] GeoState domain buffers for point/edge/face/corner/instance
- [x] Selection mask packing
- [x] Implicit Blender-style float/vector/bool coercions
- [x] Live JSON editor and file upload
- [x] Live Scene Time input from canvas
- [x] Live Active Camera input from canvas
- [x] Live Mouse Position and Mouse Ray inputs from canvas
- [x] Viewport transform input from canvas
- [x] Double-sided preview material to avoid face culling artifacts
- [x] Localized live animation updates to the canvas instead of re-running the full app every frame
- [x] Cached TypeGPU initialization between graph recompiles
- [x] Split production bundles into React / Three / TypeGPU chunks
- [x] Math node runtime
- [x] Vector Math node runtime
- [x] Map Range node runtime
- [x] Compare node runtime
- [x] Boolean Math node runtime
- [x] Mix node runtime
- [x] Switch node runtime
- [x] Random Value node runtime
- [x] Named Attribute input
- [x] Sample Index
- [x] Index of Nearest
- [x] Capture Attribute
- [x] Store Named Attribute
- [x] Transfer Attribute
- [x] Remove Named Attribute
- [x] Rename Attribute
- [x] Position input
- [x] Normal input
- [x] Radius input
- [x] Index input
- [x] ID input
- [x] Edge Smooth input
- [x] Face Smooth input
- [x] Face Planar input
- [x] Spline Parameter input
- [x] Spline Resolution input
- [x] Spline Cyclic input
- [x] Curve Handle Positions input
- [x] Scene Time input
- [x] Active Camera input
- [x] Self Object input
- [x] Is Viewport input
- [x] Mouse Position input
- [x] Mouse Raycast input
- [x] Viewport Transform input
- [x] Object Info
- [x] Collection Info
- [x] Index Switch
- [x] Points
- [x] Geometry to Instance
- [x] Instances to Points
- [x] Instance on Points
- [x] Realize Instances
- [x] Translate Instances
- [x] Rotate Instances
- [x] Scale Instances
- [x] Join Geometry
- [x] Separate Geometry
- [x] Delete Geometry
- [x] Points to Curves
- [x] Points to Vertices
- [x] Set Position
- [x] Set Point Radius
- [x] Set ID
- [x] Set Material
- [x] Set Shade Smooth
- [x] Set Spline Cyclic
- [x] Transform Geometry
- [x] Mesh Boolean
- [x] Extrude Mesh
- [x] Subdivision Surface
- [x] Bounding Box
- [x] Raycast
- [x] Geometry Proximity
- [x] Face Group Boundaries
- [x] Offset Corner in Face
- [x] Mesh to Points
- [x] Mesh Primitive Circle
- [x] Mesh Primitive Cube
- [x] Mesh Primitive Grid
- [x] Mesh Primitive Line
- [x] Mesh Primitive UV Sphere
- [x] Mesh Primitive Cylinder
- [x] Mesh Primitive Cone
- [x] Mesh Primitive Ico Sphere
- [x] Curve Primitive Line
- [x] Curve Primitive Circle
- [x] Curve Primitive Quadrilateral
- [x] Curve to Mesh
- [x] Mesh to Curve
- [x] Resample Curve
- [x] Trim Curve
- [x] Set Curve Radius
- [x] Set Curve Tilt
- [x] Set Spline Resolution
- [x] Reverse Curve
- [x] Fill Curve
- [x] Mesh to SDF Grid
- [x] SDF Grid Boolean
- [x] SDF Grid Fillet
- [x] Grid to Mesh
- [x] Triangulate

## Still Pending At The System Level

- [ ] Exact 1:1 parity for every implemented node against Blender C++ behavior
- [ ] GPU kernels for every heavy operator (currently affine transforms and grid stencils)
- [ ] Full root-level Group Input UI for arbitrary exported modifier parameters
- [ ] Full RGBA, rotation, matrix, string, material, collection, image, and menu socket propagation through every node path
- [ ] Image Texture parity for interpolation, extension, color space, and sampling details
- [ ] Exhaustive test corpus against Blender exports for numeric parity

## Architecture

- `engine/values.ts` - runtime value families (fields, geometry, scene objects, matrices, lists, bundles, closures, SDF and dense grids).
- `engine/context.ts` - dependency-injected node context: socket readers, field batch evaluators, selection debug, plus a legacy-evaluator bridge so registry nodes can re-enter graph evaluation (zones/groups) without import cycles.
- `engine/nodes/` - open/closed executor registry split into family modules (`attribute`, `meshTopology`, `mesh`, `curve`, `instance`, `grid`, `sampling`, `io`). Each family registers its Blender node types at startup; `evaluateNode` consults the registry before falling back to legacy handlers.
- `engine/topology.ts` - WeakMap-cached adjacency (point-edge-face-corner), flood-fill island detection, multi-source Dijkstra shortest edge paths. Powers the topology input family.
- `engine/gpu/kernels.ts` - TypeGPU compute kernels (affine position transform, dense-grid stencils) driven by an async prepare phase (`prepareTreeExecution`) that stashes results for the synchronous evaluator; every kernel degrades gracefully to CPU when WebGPU is unavailable.
- `engine/graph.ts` - dependency walk, per-socket memoization, group nesting, live-input globals.

## Implemented Node Families (registry)

- **Attributes/fields** - Accumulate Field, Attribute Statistic, Attribute Domain Size, Blur Attribute, Field Average / Min-Max / Variance, Evaluate at Index, Evaluate on Domain, Field to Grid / List, List Get Item / Length, Sample Nearest (Index), Index of Nearest.
- **Mesh topology inputs** - Edge Angle / Vertices / Neighbors, Face Area / Neighbors, Vertex Neighbors, Mesh Island, Corners of Edge / Face / Vertex, Edges of Corner / Vertex, Face of Corner, Vertex of Corner, Shortest Edge Paths, Edge Paths to Curves / Selection, Edges to Face Groups.
- **Mesh operators** - Flip Faces, Merge by Distance, Edge Split, Mesh Subdivide, Scale Elements, Sort Elements, Dual Mesh, Split to Instances, Duplicate Elements, Convex Hull, Separate Components, Material Selection / Replace / Set Material Index / Material Index, Set Mesh Normal, UV Tangent / Unwrap / Pack Islands.
- **Curves** - Curve Length, Fillet, Handle Type Selection / Set Handle Type / Set Curve Handles, Arc / Bezier Segment / Quadratic Bezier / Spiral / Star primitives, Sample Curve, Spline Type, Curve Subdivide, Curve to Points, Endpoint Selection, Offset Point in Curve, Interpolate Curves, Deform Curves on Surface, Spline Length, Set Curve Normal, NURBS Order / Weight, Grease Pencil conversions plus layer merge/color/depth/softness ops.
- **Instances** - Input Instance Rotation / Scale / Transform / Bounds, Set Instance Transform.
- **Grids/volumes** - Mesh to Volume / Density Grid, Points to SDF Grid / Volume, Distribute Points in Grid / Volume, Grid Mean / Laplacian / Median / Prune / Advect / Clip / Curl / Divergence / Gradient / Info / To Points / Voxelize, Sample Grid (+ Index), SDF Grid Offset / Laplacian / Mean / Mean Curvature / Median, Get / Store Named Grid, Cube Grid Topology, Field to Grid.
- **Sampling/media** - Sample Nearest Surface, Sample UV Surface, Image, Image Info, Image Texture, Import OBJ / PLY / STL / CSV / Text / VDB.
- **Scene/IO/zones** - String Join, String to Curves, Input Object / Font, Collection Children, Bone Info, Camera Info, Warning, Enable Output, Set Geometry Name, Tool 3D Cursor / Active Element / Face Set / Selection / Set Face Set / Set Selection, Gizmo Dial / Linear / Transform, Menu Switch, Repeat / Simulation / Foreach Geometry Element zones, Bake, Closure / Evaluate Closure, Bundle Combine / Separate / Join / Get Item / Store Item / Geometry Bundle Get / Set.

## Notes On Approximate Implementations

- `Mesh Boolean`, `Extrude Mesh`, `Subdivision Surface`, `Triangulate`, the filled `Mesh Circle` path, and the current SDF bridge are working runtime equivalents, not guaranteed exact Blender solver parity.
- Nested group execution works for the current runtime value families that the evaluator understands: geometry, float/bool/vector fields, scene objects, matrices, and SDF grids.
- The preview is intentionally double-sided so generated faces do not disappear from backface culling while the runtime is still stabilizing.

## Blender Exporter

Run the exporter from Blender with:

```bash
blender --background my_scene.blend --python tools/blender/export_geometry_nodes.py -- --output //geometry-node-groups.json
```

The exporter now serializes:

- Node groups
- Nodes
- Socket defaults
- Socket links
- Display metadata
- Node mode/operation flags
- Nested group references via `node_tree`

## Blender Source Coverage

Every `node_geo_*.cc` file under `blender/source/blender/nodes/geometry/nodes/` maps to a registered node type or a legacy handler in this runtime. To audit, compare the file list against the registrations in `src/engine/nodes/index.ts` and the supported set in `src/engine/graph.ts`.
## Test Harness

```bash
pnpm test          # vitest run (46 tests)
```

Two layers live in `tests/`:

1. **Smoke coverage** (`engine.test.ts`) - builds node trees programmatically via `tests/harness.ts`
   (socket-type inference, Blender-default values, auto-linking into Group Output) and asserts
   domain counts, bounds, and checksums for every node family: primitives, fields/math,
   attribute round-trips, transforms, instances, curves, topology inputs, grids/volumes,
   sampling, imports, and nested groups.

2. **Blender parity** (`parity.test.ts`) - fixture-driven comparison against real Blender output.
   Bake golden files from any scene:

   ```bash
   blender --background my_scene.blend --python tools/blender/bake_node_results.py -- \
       --object MyObject --output tests/golden/my_case.json
   ```

   Each fixture stores the exported node trees plus Blender's evaluated mesh summary
   (domain counts, bounds, position checksum). The test replays the trees through the runtime
   and diffs against it. Fixtures are optional; tests skip with instructions when
   `tests/golden/` is empty.

Bugs the harness already caught and fixed: grid primitives lying in the wrong plane,
unwelded three.js vertex corners inflating every domain count (cubes now ingest as 8 verts /
12 faces like Blender), Merge by Distance missing cross-cell welds, and passthrough nodes
dropping geometry on name-mismatched sockets.
