/**
 * Evaluates one tree of a Morphic document with parameter values. Shared by the evaluation
 * worker (evaluator.worker.ts) and the main-thread fallback, so both give identical results.
 */
import { documentGeometryInput, withParameterValues, type ParameterValue } from "./document"
import { executeNodeTree } from "./graph"
import { createGridMesh } from "./mesh"
import { SCENE_TREE_NAME } from "./scene"
import type { BlenderNodeTree, GeoState } from "./types"

export interface NodeSummary {
  name: string
  type: string
  default_label?: string
}

export interface DocumentEvaluation {
  geometry: GeoState
  executionOrder: NodeSummary[]
  unsupportedNodes: NodeSummary[]
  milliseconds: number
}

const fallbackInput = createGridMesh("Group Input", 49, 49, 6, 6)
const inputCache = new WeakMap<BlenderNodeTree[], GeoState>()

/** The geometry the root tree receives: the exported object mesh, or a stand-in grid. */
export function documentInput(trees: BlenderNodeTree[]): GeoState {
  let input = inputCache.get(trees)
  if (!input) {
    input = documentGeometryInput(trees) ?? fallbackInput
    inputCache.set(trees, input)
  }
  return input
}

export function pickTree(trees: BlenderNodeTree[], treeName: string): BlenderNodeTree | undefined {
  const nodeTrees = trees.filter((tree) => tree.name !== SCENE_TREE_NAME)
  return nodeTrees.find((tree) => tree.name === treeName) ?? nodeTrees[0]
}

const summarize = (node: { name: string; type: string; default_label?: string }): NodeSummary => ({
  name: node.name,
  type: node.type,
  default_label: node.default_label,
})

export function evaluateDocument(
  trees: BlenderNodeTree[],
  treeName: string,
  values: Record<string, ParameterValue>,
): DocumentEvaluation {
  const started = performance.now()
  const tree = pickTree(trees, treeName)
  if (!tree) {
    throw new Error("The document has no node tree to evaluate.")
  }
  const input = documentInput(trees)
  const result = executeNodeTree(withParameterValues(tree, values), {
    geometryInput: input,
    nodeTrees: trees,
    selfObject: { geometry: input },
    isViewport: true,
  })
  return {
    geometry: result.geometry,
    executionOrder: result.executionOrder.map(summarize),
    unsupportedNodes: result.unsupportedNodes.map(summarize),
    milliseconds: performance.now() - started,
  }
}
