/// <reference lib="webworker" />
/**
 * Evaluates node trees off the main thread, so dragging a parameter never blocks the page.
 *
 * Messages in:
 *   { type: "document", trees }                      replace the document
 *   { type: "evaluate", id, treeName, values }       evaluate (latest request wins)
 * Messages out:
 *   { type: "result", id, evaluation }               structured-cloned DocumentEvaluation
 *   { type: "error", id, message, cloneFailed? }     cloneFailed: result can't cross threads
 */
import { evaluateDocument } from "./evaluate"
import type { ParameterValue } from "./document"
import type { BlenderNodeTree } from "./types"

type Incoming =
  | { type: "document"; trees: BlenderNodeTree[] }
  | { type: "evaluate"; id: number; treeName: string; values: Record<string, ParameterValue> }

let trees: BlenderNodeTree[] = []

self.onmessage = (event: MessageEvent<Incoming>) => {
  const message = event.data
  if (message.type === "document") {
    trees = message.trees
    return
  }
  let evaluation
  try {
    evaluation = evaluateDocument(trees, message.treeName, message.values)
  } catch (error) {
    self.postMessage({ type: "error", id: message.id, message: error instanceof Error ? error.message : String(error) })
    return
  }
  try {
    self.postMessage({ type: "result", id: message.id, evaluation })
  } catch (error) {
    // Some runtime values (e.g. volume grids with methods) can't be structured-cloned.
    self.postMessage({
      type: "error",
      id: message.id,
      cloneFailed: true,
      message: error instanceof Error ? error.message : String(error),
    })
  }
}
