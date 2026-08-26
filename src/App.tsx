import {
  startTransition,
  type ChangeEvent,
  useDeferredValue,
  useEffect,
  useEffectEvent,
  useMemo,
  useRef,
  useState,
} from "react"
import { PlaneGeometry } from "three"
import { EngineCanvas, type EngineCanvasRuntimeInputs } from "./components/EngineCanvas"
import { fromThreeGeometry } from "./engine/geo"
import { executeNodeTree } from "./engine/graph"
import { initGpuRoot, uploadGeoStateToGpu, type GpuUploadSnapshot } from "./engine/gpu"
import { scalarMathOperations } from "./engine/math"
import { sampleNodeTree } from "./engine/sampleGraph"
import { DOMAIN_ORDER, type BlenderNodeTree, type GeoState } from "./engine/types"
import "./App.css"

type GpuPanelState =
  | { status: "loading" }
  | { status: "ready"; snapshot: GpuUploadSnapshot }
  | { status: "error"; message: string }
  | { status: "unsupported"; message: string }

interface ImportedNodeTree extends BlenderNodeTree {
  bl_idname?: string
}

const liveInputNodeTypes = new Set([
  "ACTIVE_CAMERA",
  "INPUT_ACTIVE_CAMERA",
  "INPUT_IS_VIEWPORT",
  "INPUT_SCENE_TIME",
  "INPUT_SELF_OBJECT",
  "IS_VIEWPORT",
  "MOUSE_POSITION",
  "MOUSE_RAYCAST",
  "OBJECT_INFO",
  "SCENE_TIME",
  "SELF_OBJECT",
  "TOOL_MOUSE_POSITION",
  "VIEWPORT_TRANSFORM",
  "VIEWPORT_TRANFORM",
])

const defaultDocumentTrees: ImportedNodeTree[] = [
  {
    ...sampleNodeTree,
    bl_idname: "GeometryNodeTree",
  },
]

const defaultGraphText = JSON.stringify(defaultDocumentTrees, null, 2)

function formatBytes(bytes: number) {
  if (bytes < 1024) {
    return `${bytes} B`
  }
  if (bytes < 1024 * 1024) {
    return `${(bytes / 1024).toFixed(1)} KB`
  }
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`
}

function countAttributes(geometry: GeoState) {
  return DOMAIN_ORDER.reduce((count, domain) => {
    return count + Object.keys(geometry.domains[domain].attributes).length
  }, 0)
}

function isImportedNodeTree(value: unknown): value is ImportedNodeTree {
  return Boolean(
    value &&
    typeof value === "object" &&
    typeof (value as ImportedNodeTree).name === "string" &&
    Array.isArray((value as ImportedNodeTree).nodes),
  )
}

function looksLikeRawNodeArray(value: unknown): value is BlenderNodeTree["nodes"] {
  return Boolean(
    Array.isArray(value) &&
    value.every(
      (entry) =>
        entry &&
        typeof entry === "object" &&
        typeof (entry as { type?: unknown }).type === "string" &&
        Array.isArray((entry as { inputs?: unknown[] }).inputs) &&
        Array.isArray((entry as { outputs?: unknown[] }).outputs),
    ),
  )
}

function normalizeImportedTrees(value: unknown): ImportedNodeTree[] {
  if (isImportedNodeTree(value)) {
    return [value]
  }

  if (Array.isArray(value)) {
    if (value.every(isImportedNodeTree)) {
      return value
    }
    if (looksLikeRawNodeArray(value)) {
      return [
        {
          name: "Imported Node Tree",
          bl_idname: "GeometryNodeTree",
          nodes: value,
        },
      ]
    }
  }

  if (
    value &&
    typeof value === "object" &&
    Array.isArray((value as { node_groups?: unknown[] }).node_groups)
  ) {
    return normalizeImportedTrees((value as { node_groups: unknown[] }).node_groups)
  }

  throw new Error(
    "Expected a node-tree object, an array of node trees, or a raw exported nodes array.",
  )
}

function treeUsesLiveInputs(
  tree: BlenderNodeTree,
  treeRegistry: Map<string, BlenderNodeTree>,
  visited = new Set<string>(),
): boolean {
  if (visited.has(tree.name)) {
    return false
  }
  visited.add(tree.name)

  return tree.nodes.some((node) => {
    if (liveInputNodeTypes.has(node.type)) {
      return true
    }
    if (node.type !== "GROUP") {
      return false
    }
    const childTree =
      (node.node_tree ? treeRegistry.get(node.node_tree) : null) ??
      treeRegistry.get(node.name) ??
      (node.label ? treeRegistry.get(node.label) : undefined)
    return childTree ? treeUsesLiveInputs(childTree, treeRegistry, visited) : false
  })
}

function App() {
  const [gpuState, setGpuState] = useState<GpuPanelState>({ status: "loading" })
  const [graphText, setGraphText] = useState(defaultGraphText)
  const [documentLabel, setDocumentLabel] = useState("sample-node-tree.json")
  const [parsedTrees, setParsedTrees] = useState<ImportedNodeTree[]>(defaultDocumentTrees)
  const [selectedTreeName, setSelectedTreeName] = useState(defaultDocumentTrees[0]?.name ?? "")
  const [parseError, setParseError] = useState<string | null>(null)
  const [runtimeInputs, setRuntimeInputs] = useState<EngineCanvasRuntimeInputs>({
    timeSeconds: 0,
    frame: 0,
    activeCamera: {
      location: [8, 7, 10],
      rotation: [0, 0, 0],
      scale: [1, 1, 1],
      matrix: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 8, 7, 10, 1],
    },
    mousePosition: {
      x: 0,
      y: 0,
      regionWidth: 1,
      regionHeight: 1,
    },
    mouseRay: {
      origin: [8, 7, 10],
      direction: [-0.52, -0.4, -0.75],
    },
    viewport: {
      projection: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
      view: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
      isOrthographic: false,
    },
  })
  const fileInputRef = useRef<HTMLInputElement>(null)
  const gpuRootPromiseRef = useRef<ReturnType<typeof initGpuRoot> | null>(null)
  const deferredGraphText = useDeferredValue(graphText)

  const defaultGeometryInput = useMemo(() => {
    const plane = new PlaneGeometry(6, 6, 48, 48).rotateX(-Math.PI / 2)
    const input = fromThreeGeometry("Group Input Preview", plane)
    plane.dispose()
    return input
  }, [])

  const treeRegistry = useMemo(
    () => new Map(parsedTrees.map((tree) => [tree.name, tree])),
    [parsedTrees],
  )

  const activeTree = useMemo(
    () =>
      parsedTrees.find((tree) => tree.name === selectedTreeName) ??
      parsedTrees[0] ??
      defaultDocumentTrees[0],
    [parsedTrees, selectedTreeName],
  )

  const usesLivePreview = useMemo(
    () => treeUsesLiveInputs(activeTree, treeRegistry),
    [activeTree, treeRegistry],
  )

  const execution = useMemo(
    () =>
      executeNodeTree(activeTree, {
        geometryInput: defaultGeometryInput,
        nodeTrees: parsedTrees,
        timeSeconds: 0,
        frame: 0,
        activeCamera: {
          location: [8, 7, 10],
          rotation: [0, 0, 0],
          scale: [1, 1, 1],
          matrix: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 8, 7, 10, 1],
        },
        selfObject: {
          geometry: defaultGeometryInput,
        },
        isViewport: true,
        mousePosition: {
          x: 0,
          y: 0,
          regionWidth: 1,
          regionHeight: 1,
        },
        mouseRay: {
          origin: [8, 7, 10],
          direction: [-0.52, -0.4, -0.75],
        },
        viewport: {
          projection: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
          view: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
          isOrthographic: false,
        },
      }),
    [activeTree, defaultGeometryInput, parsedTrees],
  )

  const applyGpuState = useEffectEvent((nextState: GpuPanelState) => {
    startTransition(() => {
      setGpuState(nextState)
    })
  })

  const applyParsedTrees = useEffectEvent((nextTrees: ImportedNodeTree[]) => {
    startTransition(() => {
      setParsedTrees(nextTrees)
      setParseError(null)
    })
  })

  const applyParseError = useEffectEvent((message: string) => {
    startTransition(() => {
      setParseError(message)
    })
  })

  useEffect(() => {
    try {
      const parsed = normalizeImportedTrees(JSON.parse(deferredGraphText))
      if (parsed.length === 0) {
        throw new Error("The document parsed, but it does not contain any node trees.")
      }
      applyParsedTrees(parsed)
    } catch (error) {
      applyParseError(
        error instanceof Error ? error.message : "The uploaded JSON could not be parsed.",
      )
    }
  }, [deferredGraphText])

  useEffect(() => {
    let cancelled = false

    applyGpuState({ status: "loading" })

    void (async () => {
      if (!gpuRootPromiseRef.current) {
        gpuRootPromiseRef.current = initGpuRoot()
      }

      const root = await gpuRootPromiseRef.current
      if (cancelled) {
        return
      }

      if (!root) {
        applyGpuState({
          status: "unsupported",
          message:
            "WebGPU is unavailable in this browser, so the workbench is running in CPU preview mode.",
        })
        return
      }

      try {
        const snapshot = uploadGeoStateToGpu(root, execution.geometry, execution.selections)
        if (!cancelled) {
          applyGpuState({ status: "ready", snapshot })
        }
      } catch (error) {
        if (!cancelled) {
          applyGpuState({
            status: "error",
            message:
              error instanceof Error
                ? error.message
                : "The TypeGPU upload stage failed unexpectedly.",
          })
        }
      }
    })()

    return () => {
      cancelled = true
    }
  }, [execution])

  const domainRows = useMemo(
    () =>
      DOMAIN_ORDER.map((domain) => {
        const store = execution.geometry.domains[domain]
        return {
          domain,
          count: store.count,
          attributes: Object.keys(store.attributes),
        }
      }),
    [execution.geometry],
  )

  const cards = [
    {
      label: "Compiled Nodes",
      value: execution.executionOrder.length,
      detail: `${activeTree.nodes.length} in active graph`,
    },
    {
      label: "Math Ops Ready",
      value: Object.keys(scalarMathOperations).length,
      detail: "Scalar field runtime",
    },
    {
      label: "Selection Masks",
      value: execution.selections.length,
      detail: "Packed as GPU bitfields",
    },
    {
      label: "Captured Attributes",
      value: execution.geometry.metadata.captured.length,
      detail: "Stored on Blender domains",
    },
  ]

  function handleFormatDocument() {
    try {
      const parsed = JSON.parse(graphText)
      setGraphText(JSON.stringify(parsed, null, 2))
      setParseError(null)
    } catch (error) {
      setParseError(
        error instanceof Error ? error.message : "The current editor text is not valid JSON.",
      )
    }
  }

  function handleResetDocument() {
    setDocumentLabel("sample-node-tree.json")
    setGraphText(defaultGraphText)
    setSelectedTreeName(defaultDocumentTrees[0]?.name ?? "")
    setParseError(null)
  }

  async function handleFileChange(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0]
    if (!file) {
      return
    }

    try {
      const text = await file.text()
      startTransition(() => {
        setDocumentLabel(file.name)
        setGraphText(text)
        setParseError(null)
      })
    } catch (error) {
      setParseError(error instanceof Error ? error.message : "The selected file could not be read.")
    } finally {
      event.target.value = ""
    }
  }

  return (
    <div className="app-shell">
      <header className="hero-panel panel">
        <div className="eyebrow">GPU-First Geometry Nodes Runtime</div>
        <div className="hero-copy">
          <div>
            <h1>Morphic</h1>
            <p className="lede">
              A clean-room React + Three Fiber + TypeGPU workbench aimed at a Blender Geometry Nodes
              runtime. This slice compiles exported node JSON, evaluates field closures, stores data
              in domain-aware `GeoState` buffers, and previews modifier-style graphs against a
              default input mesh when `Group Input` is the source geometry.
            </p>
          </div>
          <div className="hero-notes">
            <span className="status status-live">Runtime Foundation</span>
            <span className="status">Live JSON Editing</span>
            <span className="status">Blender Export Bridge</span>
          </div>
        </div>
        <div className="hero-cards">
          {cards.map((card) => (
            <article className="stat-card" key={card.label}>
              <div className="stat-label">{card.label}</div>
              <div className="stat-value">{card.value}</div>
              <div className="stat-detail">{card.detail}</div>
            </article>
          ))}
        </div>
      </header>

      <main className="workspace-grid">
        <section className="panel canvas-panel">
          <div className="panel-head">
            <div>
              <p className="panel-kicker">Live Preview</p>
              <h2>Compiled Geometry</h2>
            </div>
          </div>
          <EngineCanvas
            animatePreview={usesLivePreview}
            geometry={execution.geometry}
            geometryInput={defaultGeometryInput}
            nodeTrees={parsedTrees}
            onRuntimeInputsChange={setRuntimeInputs}
            tree={activeTree}
          />
        </section>

        <section className="panel compiler-panel">
          <div className="panel-head">
            <div>
              <p className="panel-kicker">Dependency Graph</p>
              <h2>Execution Order</h2>
            </div>
            <p className="panel-note"> memoized per socket.</p>
          </div>
          <ol className="ordered-list">
            {execution.executionOrder.map((node) => (
              <li key={node.name}>
                <span>{node.default_label || node.type}</span>
                <code>{node.type}</code>
              </li>
            ))}
          </ol>

          <div className="subsection">
            <h3>Selection Sockets</h3>
            <ul className="metric-list">
              {execution.selections.map((selection) => (
                <li key={selection.nodeName}>
                  <span>
                    {selection.nodeName} on {selection.domain}
                  </span>
                  <strong>
                    {selection.selectedCount}/{selection.totalCount}
                  </strong>
                </li>
              ))}
            </ul>
          </div>

          {parseError ? (
            <div className="subsection">
              <h3>Editor Status</h3>
              <p className="panel-note">
                The document has a JSON error, so the preview is still showing the last valid tree.
              </p>
              <p className="error-note">{parseError}</p>
            </div>
          ) : null}

          {execution.unsupportedNodes.length > 0 ? (
            <div className="subsection">
              <h3>Still Unsupported</h3>
              <ul className="tag-list">
                {execution.unsupportedNodes.map((node) => (
                  <li key={node.name}>{node.type}</li>
                ))}
              </ul>
            </div>
          ) : null}
        </section>

        <section className="panel inspector-panel">
          <div className="panel-head">
            <div>
              <p className="panel-kicker">Domain Inspector</p>
              <h2>GeoState</h2>
            </div>
            <p className="panel-note">
              Each Blender domain is tracked separately so fields can evaluate by index without
              losing context.
            </p>
          </div>

          <div className="domain-table">
            {domainRows.map((row) => (
              <div className="domain-row" key={row.domain}>
                <div>
                  <div className="domain-name">{row.domain}</div>
                  <div className="domain-count">{row.count} elements</div>
                </div>
                <div className="domain-attrs">
                  {row.attributes.length > 0 ? row.attributes.join(", ") : "No attributes yet"}
                </div>
              </div>
            ))}
          </div>

          <div className="subsection">
            <h3>Scene Inputs</h3>
            <ul className="metric-list">
              <li>
                <span>Scene Time</span>
                <strong>
                  {runtimeInputs.timeSeconds.toFixed(2)}s / {runtimeInputs.frame.toFixed(1)}f
                </strong>
              </li>
              <li>
                <span>Camera</span>
                <strong>
                  {runtimeInputs.activeCamera.location.map((value) => value.toFixed(2)).join(", ")}
                </strong>
              </li>
              <li>
                <span>Mouse</span>
                <strong>
                  {runtimeInputs.mousePosition.x.toFixed(0)},{" "}
                  {runtimeInputs.mousePosition.y.toFixed(0)}
                </strong>
              </li>
            </ul>
          </div>

          <div className="subsection">
            <h3>GPU Upload</h3>
            {gpuState.status === "loading" ? (
              <p className="panel-note">Initializing TypeGPU and creating storage buffers...</p>
            ) : null}
            {gpuState.status === "unsupported" ? (
              <p className="panel-note">{gpuState.message}</p>
            ) : null}
            {gpuState.status === "error" ? <p className="panel-note">{gpuState.message}</p> : null}
            {gpuState.status === "ready" ? (
              <div className="upload-summary">
                <div className="upload-stat">
                  <span>Geometry Buffers</span>
                  <strong>{formatBytes(gpuState.snapshot.totalBytes)}</strong>
                </div>
                <div className="upload-stat">
                  <span>Selection Masks</span>
                  <strong>
                    {gpuState.snapshot.selectionBuffers} /{" "}
                    {formatBytes(gpuState.snapshot.selectionBytes)}
                  </strong>
                </div>
                <div className="upload-stat">
                  <span>Total Attributes</span>
                  <strong>{countAttributes(execution.geometry)}</strong>
                </div>
              </div>
            ) : null}
          </div>
        </section>
      </main>

      <section className="details-grid">
        <article className="panel">
          <div className="panel-head">
            <div>
              <p className="panel-kicker">Importer Shape</p>
              <h2>Live Node Document</h2>
            </div>
            <p className="panel-note">
              Paste exported JSON, upload a file, or edit the sample directly
            </p>
          </div>

          <div className="editor-toolbar">
            <div className="editor-actions">
              <button
                className="action-button"
                onClick={() => fileInputRef.current?.click()}
                type="button"
              >
                Upload JSON
              </button>
              <button className="action-button" onClick={handleFormatDocument} type="button">
                Format
              </button>
              <button className="action-button" onClick={handleResetDocument} type="button">
                Reset Sample
              </button>
            </div>

            {parsedTrees.length > 1 ? (
              <label className="tree-select">
                <span>Tree</span>
                <select
                  onChange={(event) => setSelectedTreeName(event.target.value)}
                  value={activeTree.name}
                >
                  {parsedTrees.map((tree) => (
                    <option key={tree.name} value={tree.name}>
                      {tree.name}
                    </option>
                  ))}
                </select>
              </label>
            ) : null}
          </div>

          <input
            accept=".json,application/json"
            hidden
            onChange={handleFileChange}
            ref={fileInputRef}
            type="file"
          />

          <textarea
            className="code-editor"
            onChange={(event) => setGraphText(event.target.value)}
            spellCheck={false}
            value={graphText}
          />

          <div className="editor-footer">
            <span>{documentLabel}</span>
            <span>
              {parseError
                ? "Preview locked to last valid tree."
                : `Previewing "${activeTree.name}".`}
            </span>
          </div>
        </article>
      </section>
    </div>
  )
}

export default App
