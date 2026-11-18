import {
  startTransition,
  type ChangeEvent,
  type DragEvent,
  useCallback,
  useDeferredValue,
  useEffect,
  useEffectEvent,
  useMemo,
  useRef,
  useState,
} from "react"
import { EngineCanvas } from "./components/EngineCanvas"
import { ParameterPanel } from "./components/ParameterPanel"
import { useEvaluation } from "./components/useEvaluation"
import type { DocumentEvaluation } from "./engine/evaluate"
import { createEmptyGeoState } from "./engine/geo"
import { useWebGpuAdapter } from "./components/useWebGpuAdapter"
import {
  documentGeometryInput,
  treeParameters,
  withParameterValues,
  type ParameterValue,
} from "./engine/document"
import { createGridMesh, geometryComponents } from "./engine/mesh"
// Default document: a real Blender 5.1 export (tools/blender/export_geometry_nodes.py).
import scatterRingShowcase from "./engine/samples/scatterRingShowcase.json"
import { SCENE_TREE_NAME } from "./engine/scene"
import type { BlenderNodeTree, GeoState } from "./engine/types"
import "./App.css"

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
  "CAMERA_INFO",
  "GeometryNodeCameraInfo",
])

const defaultDocumentTrees = scatterRingShowcase as unknown as ImportedNodeTree[]
const defaultDocumentLabel = "scatter-ring-showcase.json"
const defaultGraphText = JSON.stringify(defaultDocumentTrees, null, 2)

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
      return [{ name: "Imported Node Tree", bl_idname: "GeometryNodeTree", nodes: value }]
    }
  }
  if (value && typeof value === "object" && Array.isArray((value as { node_groups?: unknown[] }).node_groups)) {
    return normalizeImportedTrees((value as { node_groups: unknown[] }).node_groups)
  }
  throw new Error("Expected a node tree, an array of node trees, or an exported nodes array.")
}

function treeUsesLiveInputs(
  tree: BlenderNodeTree,
  registry: Map<string, BlenderNodeTree>,
  visited = new Set<string>(),
): boolean {
  if (visited.has(tree.name)) return false
  visited.add(tree.name)
  return tree.nodes.some((node) => {
    if (liveInputNodeTypes.has(node.type)) return true
    if (node.type !== "GROUP") return false
    const child = (node.node_tree ? registry.get(node.node_tree) : undefined) ?? registry.get(node.name)
    return child ? treeUsesLiveInputs(child, registry, visited) : false
  })
}

const numberFormat = new Intl.NumberFormat("en-US")
const emptyParameterValues: Record<string, ParameterValue> = {}
const emptyEvaluation: DocumentEvaluation = {
  geometry: createEmptyGeoState("Empty"),
  executionOrder: [],
  unsupportedNodes: [],
  milliseconds: 0,
}

/** Short, Blender-statusbar style summary of what the tree produced. */
function describeGeometry(geometry: GeoState): Array<{ label: string; value: number }> {
  const rows = new Map<string, number>()
  const add = (label: string, value: number) => rows.set(label, (rows.get(label) ?? 0) + value)
  for (const component of geometryComponents(geometry)) {
    if (component.kind === "mesh") {
      add("Vertices", component.domains.point.count)
      add("Edges", component.domains.edge.count)
      add("Faces", component.domains.face.count)
    } else if (component.kind === "points") {
      add("Points", component.domains.point.count)
    } else if (component.kind === "curve") {
      add("Curves", component.curves?.length ?? 0)
      add("Control points", component.domains.point.count)
    } else if (component.kind === "instances") {
      add("Instances", component.domains.instance.count)
    }
  }
  return Array.from(rows, ([label, value]) => ({ label, value }))
}

function App() {
  const [graphText, setGraphText] = useState(defaultGraphText)
  const [documentLabel, setDocumentLabel] = useState(defaultDocumentLabel)
  const [parsedTrees, setParsedTrees] = useState<ImportedNodeTree[]>(defaultDocumentTrees)
  const [selectedTreeName, setSelectedTreeName] = useState(defaultDocumentTrees[0]?.name ?? "")
  const [parseError, setParseError] = useState<string | null>(null)
  const [editorOpen, setEditorOpen] = useState(false)
  const [dragActive, setDragActive] = useState(false)
  const fileInputRef = useRef<HTMLInputElement>(null)
  const dragDepth = useRef(0)
  const deferredGraphText = useDeferredValue(graphText)
  const webGpu = useWebGpuAdapter()

  // The mesh the modifier received in Blender (written by the add-on), or a stand-in
  // 6x6 grid in Blender's XY plane for documents that don't carry one.
  const fallbackGeometryInput = useMemo(() => createGridMesh("Group Input", 49, 49, 6, 6), [])
  const defaultGeometryInput = useMemo(
    () => documentGeometryInput(parsedTrees) ?? fallbackGeometryInput,
    [parsedTrees, fallbackGeometryInput],
  )

  const treeRegistry = useMemo(() => new Map(parsedTrees.map((tree) => [tree.name, tree])), [parsedTrees])
  // The exporter appends scene data as a "__scene__" entry; it is not a node tree to pick.
  const nodeTreeList = useMemo(
    () => parsedTrees.filter((tree) => tree.name !== SCENE_TREE_NAME),
    [parsedTrees],
  )
  const activeTree = useMemo(
    () => nodeTreeList.find((tree) => tree.name === selectedTreeName) ?? nodeTreeList[0] ?? defaultDocumentTrees[0],
    [nodeTreeList, selectedTreeName],
  )
  const usesLivePreview = useMemo(() => treeUsesLiveInputs(activeTree, treeRegistry), [activeTree, treeRegistry])

  // Group Input parameters (the modifier panel). Values are kept with the tree they belong to,
  // so switching trees never applies another tree's values.
  const parameters = useMemo(() => treeParameters(activeTree), [activeTree])
  const [parameterState, setParameterState] = useState<{
    tree: BlenderNodeTree
    values: Record<string, ParameterValue>
  } | null>(null)
  const parameterValues = parameterState?.tree === activeTree ? parameterState.values : emptyParameterValues
  const evaluatedTree = useMemo(
    () => withParameterValues(activeTree, parameterValues),
    [activeTree, parameterValues],
  )
  const handleParameterChange = useCallback(
    (values: Record<string, ParameterValue>) => setParameterState({ tree: activeTree, values }),
    [activeTree],
  )

  // Evaluation runs in a Web Worker so parameter drags never block the page.
  const evaluationState = useEvaluation(parsedTrees, activeTree.name, parameterValues)
  const execution = evaluationState.evaluation ?? emptyEvaluation

  const applyParsed = useEffectEvent((trees: ImportedNodeTree[]) => {
    startTransition(() => {
      setParsedTrees(trees)
      setParseError(null)
      if (!trees.some((tree) => tree.name === selectedTreeName)) {
        setSelectedTreeName(trees[0]?.name ?? "")
      }
    })
  })
  const applyError = useEffectEvent((message: string) => startTransition(() => setParseError(message)))

  useEffect(() => {
    try {
      const trees = normalizeImportedTrees(JSON.parse(deferredGraphText))
      if (trees.length === 0) throw new Error("The document contains no node trees.")
      applyParsed(trees)
    } catch (error) {
      applyError(error instanceof Error ? error.message : "The JSON could not be parsed.")
    }
  }, [deferredGraphText])

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") setEditorOpen(false)
    }
    window.addEventListener("keydown", onKey)
    return () => window.removeEventListener("keydown", onKey)
  }, [])

  async function loadFile(file: File) {
    try {
      const text = await file.text()
      startTransition(() => {
        setDocumentLabel(file.name)
        setGraphText(text)
        setParseError(null)
      })
    } catch (error) {
      setParseError(error instanceof Error ? error.message : "The file could not be read.")
    }
  }

  async function handleFileChange(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0]
    if (file) await loadFile(file)
    event.target.value = ""
  }

  function handleDragEnter(event: DragEvent) {
    if (!event.dataTransfer.types.includes("Files")) return
    event.preventDefault()
    dragDepth.current += 1
    setDragActive(true)
  }
  function handleDragLeave() {
    dragDepth.current = Math.max(0, dragDepth.current - 1)
    if (dragDepth.current === 0) setDragActive(false)
  }
  async function handleDrop(event: DragEvent) {
    event.preventDefault()
    dragDepth.current = 0
    setDragActive(false)
    const file = event.dataTransfer.files[0]
    if (file) await loadFile(file)
  }

  function handleFormat() {
    try {
      setGraphText(JSON.stringify(JSON.parse(graphText), null, 2))
    } catch (error) {
      setParseError(error instanceof Error ? error.message : "The document is not valid JSON.")
    }
  }

  function handleReset() {
    setDocumentLabel(defaultDocumentLabel)
    setGraphText(defaultGraphText)
    setSelectedTreeName(defaultDocumentTrees[0]?.name ?? "")
    setParseError(null)
  }

  const stats = describeGeometry(execution.geometry)
  const unsupported = Array.from(new Set(execution.unsupportedNodes.map((node) => node.type)))

  return (
    <div
      className="app"
      onDragEnter={handleDragEnter}
      onDragLeave={handleDragLeave}
      onDragOver={(event) => event.preventDefault()}
      onDrop={handleDrop}
    >
      <header className="topbar">
        <div className="brand">
          <svg aria-hidden="true" className="brand-mark" viewBox="0 0 24 24">
            <path d="M12 2.8 20 7.4v9.2l-8 4.6-8-4.6V7.4z" />
            <path d="M12 12 20 7.4M12 12v9.2M12 12 4 7.4" />
          </svg>
          <span className="brand-name">Morphic</span>
        </div>

        <div className="tree-picker">
          {nodeTreeList.length > 1 ? (
            <label className="select">
              <span className="sr-only">Node tree</span>
              <select onChange={(event) => setSelectedTreeName(event.target.value)} value={activeTree.name}>
                {nodeTreeList.map((tree) => (
                  <option key={tree.name} value={tree.name}>
                    {tree.name}
                  </option>
                ))}
              </select>
              <svg aria-hidden="true" viewBox="0 0 24 24">
                <path d="m6 9 6 6 6-6" />
              </svg>
            </label>
          ) : (
            <span className="tree-name">{activeTree.name}</span>
          )}
        </div>

        <div className="actions">
          <a
            className="button button-quiet"
            download
            href={`${import.meta.env.BASE_URL}morphic-blender-addon.zip`}
            title="Blender add-on: export Geometry Nodes setups for Morphic (Blender 4.2+)"
          >
            <svg aria-hidden="true" viewBox="0 0 24 24">
              <path d="M12 3v12M7 10l5 5 5-5M5 21h14" />
            </svg>
            Blender add-on
          </a>
          <button className="button" onClick={() => fileInputRef.current?.click()} type="button">
            <svg aria-hidden="true" viewBox="0 0 24 24">
              <path d="M12 15V3M7 8l5-5 5 5M5 15v4a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2v-4" />
            </svg>
            Import
          </button>
          <button
            aria-expanded={editorOpen}
            className="button"
            data-active={editorOpen}
            onClick={() => setEditorOpen((open) => !open)}
            type="button"
          >
            <svg aria-hidden="true" viewBox="0 0 24 24">
              <path d="M8 4H7a2 2 0 0 0-2 2v4l-2 2 2 2v4a2 2 0 0 0 2 2h1M16 4h1a2 2 0 0 1 2 2v4l2 2-2 2v4a2 2 0 0 1-2 2h-1" />
            </svg>
            JSON
          </button>
        </div>
        <input accept=".json,application/json" hidden onChange={handleFileChange} ref={fileInputRef} type="file" />
      </header>

      <main className="stage">
        <div className="viewport">
          <EngineCanvas
            animatePreview={usesLivePreview}
            geometry={execution.geometry}
            geometryInput={defaultGeometryInput}
            nodeTrees={parsedTrees}
            frameKey={`${documentLabel}:${activeTree.name}`}
            tree={evaluatedTree}
          />

          {parameters.length > 0 ? (
            <ParameterPanel
              key={`${activeTree.name}:${parsedTrees.length}:${graphText.length}`}
              onChange={handleParameterChange}
              parameters={parameters}
            />
          ) : null}

          {parseError || unsupported.length > 0 ? (
            <div className="notices">
              {parseError ? (
                <div className="notice" data-tone="error" role="alert">
                  <strong>JSON error</strong>
                  <span>{parseError} Showing the last valid tree.</span>
                </div>
              ) : null}
              {unsupported.length > 0 ? (
                <div className="notice" data-tone="warn">
                  <strong>Not supported yet</strong>
                  <span>{unsupported.join(", ")}</span>
                </div>
              ) : null}
            </div>
          ) : null}

          <footer className="statusbar">
            <dl className="stats">
              {stats.length === 0 ? (
                <div>
                  <dt>Result</dt>
                  <dd>Empty</dd>
                </div>
              ) : (
                stats.map((row) => (
                  <div key={row.label}>
                    <dt>{row.label}</dt>
                    <dd>{numberFormat.format(row.value)}</dd>
                  </div>
                ))
              )}
            </dl>
            <div className="meta">
              <span>{execution.executionOrder.length} nodes</span>
              <span>{evaluationState.pending ? "Updating…" : `${execution.milliseconds.toFixed(0)} ms`}</span>
              <span>{webGpu === null ? "…" : webGpu ? "WebGPU" : "WebGL 2"}</span>
            </div>
          </footer>

          <div className="drop-overlay" data-visible={dragActive} aria-hidden={!dragActive}>
            <div className="drop-card">
              <svg aria-hidden="true" viewBox="0 0 24 24">
                <path d="M12 15V3M7 8l5-5 5 5M5 15v4a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2v-4" />
              </svg>
              <strong>Drop a Geometry Nodes export</strong>
              <span>The .json file from the Morphic Blender add-on</span>
            </div>
          </div>
        </div>

        <aside aria-hidden={!editorOpen} className="editor" data-open={editorOpen} inert={!editorOpen}>
          <div className="editor-head">
            <div className="editor-title">
              <span>{documentLabel}</span>
              <small>{parseError ? "Invalid JSON" : `${nodeTreeList.length} tree${nodeTreeList.length === 1 ? "" : "s"}`}</small>
            </div>
            <div className="editor-actions">
              <button className="button button-quiet" onClick={handleFormat} type="button">
                Format
              </button>
              <button className="button button-quiet" onClick={handleReset} type="button">
                Reset
              </button>
              <button aria-label="Close editor" className="icon-button" onClick={() => setEditorOpen(false)} type="button">
                <svg aria-hidden="true" viewBox="0 0 24 24">
                  <path d="M6 6l12 12M18 6 6 18" />
                </svg>
              </button>
            </div>
          </div>
          <textarea
            aria-label="Node tree JSON"
            className="code"
            onChange={(event) => setGraphText(event.target.value)}
            spellCheck={false}
            value={graphText}
          />
        </aside>
      </main>
    </div>
  )
}

export default App
