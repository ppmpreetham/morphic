# Morphic

**Run Blender Geometry Nodes in the browser.**

Export a Geometry Nodes tree from Blender, drop it into Morphic, and see the result evaluated
and rendered live with three.js. The runtime is a from-scratch TypeScript port of Blender's node
behaviour, checked against output from Blender itself.

![Morphic showing a scattered-cubes-and-ring node tree](docs/screenshot.png)

## Features

- **Blender-accurate evaluation.** Of Blender 5.1's 333 node types, all are implemented and
  316 are verified against real Blender output across more than 800 comparison cases.
- **Real meshes, curves, point clouds, instances and volumes**, using Blender's data layout
  (n-gon faces, attribute domains, Z-up coordinates, sparse OpenVDB-style volume grids).
- **Exact noise and randomness.** Noise, Voronoi, Random Value and Distribute Points produce the
  same numbers as Blender.
- **Zones and groups:** nested node groups, Repeat, Simulation and For Each zones, closures and
  bundles.
- **Blender add-on** that exports a setup in one click, including modifier values and the object's mesh.
- **Parameter panel.** Group Inputs (the values on Blender's modifier panel) become live sliders,
  toggles, color pickers and menus, with Blender's ranges.
- **Live viewport** with WebGPU (or WebGL 2 as a fallback), auto-framing, and drag-and-drop import.

## Quick start

Requires [Bun](https://bun.sh) and Node.js 20.19 or newer.

```bash
bun install
bun run dev
```

Open the printed URL (usually http://localhost:5173). A sample scene, exported from Blender,
loads by default.

## Use your own node trees

### Blender add-on (recommended)

The **Morphic Exporter** add-on sends any object's Geometry Nodes setup to Morphic. It needs
Blender 4.2 or newer.

1. **Download** the add-on: click **Blender add-on** in Morphic's top bar, or run
   `bun run build:addon` to create `public/morphic-blender-addon.zip`.
2. **Install** it in Blender: drag the zip onto the Blender window, or go to *Edit > Preferences >
   Get Extensions*, open the **⌄** menu in the top right, choose **Install from Disk…** and pick
   the zip.
3. **Export:** select the object with the Geometry Nodes modifier, open the Geometry Node
   Editor's sidebar (**N**) and go to the **Morphic** tab:
   - **Export to Morphic** saves a `.json` file (also under *File > Export > Morphic Geometry
     Nodes*).
   - **Copy for Morphic** copies it to the clipboard, ready to paste into Morphic's **JSON** panel.
4. **Open** the file in Morphic: drop it onto the viewport or click **Import**.

If the tree has Group Inputs, a **Parameters** panel appears in the viewport. Changing a value
re-evaluates the tree, just like editing the modifier panel in Blender, and **Reset to defaults**
restores the exported values.

The export includes the node tree and every group it uses, the values set on the modifier
panel, and the mesh the modifier receives (after any modifiers above it), so the result in
Morphic matches Blender. It also carries the scene data that nodes like Object Info,
Collection Info, Camera Info and Scene Time need. Set the add-on's **Morphic URL** preference
to make **Open Morphic** go to your copy of the app.

### Command line

Without the add-on, Blender can export from the command line:

```bash
blender --background my_scene.blend \
    --python tools/blender/export_geometry_nodes.py -- \
    --object MyObject --output my_tree.json
```

On Windows, the Blender installer doesn't add `blender` to your `PATH`. Use the full path
instead, for example `"C:\Program Files\Blender Foundation\Blender 5.1\blender.exe"`, or add
that folder to `PATH`.

## Blender compatibility

Morphic targets **Blender 5.1**. Exports from Blender 4.x should load too, but aren't tested.

| | |
| --- | --- |
| Node types implemented | 333 of 333 |
| Verified against Blender output | 316 |
| Implemented, no comparison case yet | 17 (mostly small curve inputs) |

Known differences:

- **Mesh Boolean** produces the right shape but doesn't carry attributes (UVs, materials) over
  yet, and some vertex orders differ.
- **UV Unwrap** matches Blender only for flat islands. **UV Tangent** and **Pack UV Islands** are
  not ported.
- **Volume to Mesh** ignores Adaptivity above 0, and **Grid Advect** passes its grid through.
- **Sample Nearest** can pick a different element when several are exactly equally close.
- **Images, fonts and grease pencil** aren't available in the browser: image nodes return
  Blender's no-image defaults, String to Curves draws placeholder boxes, and grease-pencil data
  is only partly supported.

## How it works

1. **Normalize.** `src/engine/normalize.ts` maps Blender's node identifiers to runtime handlers
   and reads node settings, including Blender 4.x/5.x menu sockets.
2. **Evaluate.** `src/engine/graph.ts` walks the tree from the Group Output. Each node family
   lives in `src/engine/nodes/` and registers its handlers in `src/engine/nodes/index.ts`.
   Fields are evaluated lazily per element, as in Blender.
3. **Render.** `src/components/EngineCanvas.tsx` turns the result into three.js geometry and
   rotates Blender's Z-up space into three.js's Y-up space.

Exact ports of Blender algorithms (noise, hashing, polygon fill, OpenVDB operations and so on)
live in `src/engine/blender/` and `src/engine/volume/`.

## Development

| Command | What it does |
| --- | --- |
| `bun run dev` | Start the dev server |
| `bun run build` | Typecheck and build for production |
| `bun run preview` | Serve the production build |
| `bun run test` | Run all tests, including the Blender comparison suite (not `bun test`, which is Bun's own runner) |
| `bun run lint` | Lint the project |
| `bun run build:addon` | Package the Blender add-on into `public/morphic-blender-addon.zip` |

### Testing against Blender

Every comparison case in `tests/golden/` was produced by Blender itself. The test suite replays
each case through Morphic and compares element counts, bounds, positions and selected attribute
values.

To add or change a node, write a case first, regenerate its golden file with Blender 5.1, then
make the test pass:

```bash
blender --background --factory-startup \
    --python tools/blender/generate_parity_goldens.py -- \
    --output tests/golden --only <case-prefix>
```

Cases live in `tools/blender/generate_parity_goldens.py` and the `tools/blender/cases_*.py`
modules, one per node family.

## Project layout

```text
src/
  App.tsx, components/   Viewer UI and three.js canvas
  engine/
    graph.ts             Tree evaluation
    normalize.ts         Blender export -> runtime node mapping
    nodes/               Node implementations, one module per family
    blender/             Exact ports of Blender math (noise, color, matrices, ...)
    volume/              Sparse volume grids (OpenVDB port)
    samples/             Default scene shown on startup
blender_addon/           Blender add-on (packaged by tools/build-addon.mjs)
tools/blender/           Exporter, serializers and Blender-side test generators
tests/                   Unit tests and Blender comparison cases
```

## Acknowledgements

Node behaviour is ported from [Blender](https://www.blender.org)'s source code; a local
checkout under `blender/` is used for reference and is not part of this repository.
