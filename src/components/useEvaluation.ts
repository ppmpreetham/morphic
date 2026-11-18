import { useEffect, useRef, useState } from "react"
import type { ParameterValue } from "../engine/document"
import { evaluateDocument, type DocumentEvaluation } from "../engine/evaluate"
import type { BlenderNodeTree } from "../engine/types"

interface Request {
  treeName: string
  values: Record<string, ParameterValue>
}

type WorkerMessage =
  | { type: "result"; evaluation: DocumentEvaluation }
  | { type: "error"; message: string; cloneFailed?: boolean }

export interface EvaluationState {
  evaluation: DocumentEvaluation | null
  error: string | null
  /** True while a newer evaluation than the one shown is being computed. */
  pending: boolean
}

function createWorker(): Worker | null {
  if (typeof Worker === "undefined") return null
  try {
    return new Worker(new URL("../engine/evaluator.worker.ts", import.meta.url), { type: "module" })
  } catch {
    return null
  }
}

/**
 * Evaluates `treeName` of `trees` with `values` in a Web Worker. One evaluation runs at a
 * time; requests made meanwhile replace each other, so a fast slider drag skips intermediate
 * values instead of queueing them. Falls back to the main thread when workers are unavailable
 * or a result can't be transferred between threads.
 */
export function useEvaluation(
  trees: BlenderNodeTree[],
  treeName: string,
  values: Record<string, ParameterValue>,
): EvaluationState {
  const [state, setState] = useState<EvaluationState>({ evaluation: null, error: null, pending: true })
  const workerRef = useRef<Worker | null>(null)
  const treesRef = useRef(trees)
  const runningRef = useRef<Request | null>(null)
  const queuedRef = useRef<Request | null>(null)

  useEffect(() => {
    const showMainThreadResult = (request: Request) => {
      try {
        const evaluation = evaluateDocument(treesRef.current, request.treeName, request.values)
        setState({ evaluation, error: null, pending: false })
      } catch (error) {
        setState((previous) => ({
          ...previous,
          error: error instanceof Error ? error.message : String(error),
          pending: false,
        }))
      }
    }

    const worker = createWorker()
    workerRef.current = worker
    if (worker) {
      worker.onmessage = (event: MessageEvent<WorkerMessage>) => {
        const message = event.data
        const finished = runningRef.current
        const queued = queuedRef.current
        runningRef.current = null
        queuedRef.current = null
        if (message.type === "result") {
          setState({ evaluation: message.evaluation, error: null, pending: Boolean(queued) })
        } else if (message.cloneFailed && finished) {
          showMainThreadResult(finished)
        } else {
          setState((previous) => ({ ...previous, error: message.message, pending: Boolean(queued) }))
        }
        if (queued) {
          runningRef.current = queued
          worker.postMessage({ type: "evaluate", ...queued })
        }
      }
    }
    return () => {
      worker?.terminate()
      workerRef.current = null
    }
  }, [])

  useEffect(() => {
    treesRef.current = trees
    workerRef.current?.postMessage({ type: "document", trees })
  }, [trees])

  useEffect(() => {
    const request: Request = { treeName, values }
    const worker = workerRef.current
    if (!worker) {
      // No worker support: evaluate on the main thread, after this render.
      const timer = setTimeout(() => {
        try {
          const evaluation = evaluateDocument(treesRef.current, request.treeName, request.values)
          setState({ evaluation, error: null, pending: false })
        } catch (error) {
          setState((previous) => ({
            ...previous,
            error: error instanceof Error ? error.message : String(error),
            pending: false,
          }))
        }
      }, 0)
      return () => clearTimeout(timer)
    }
    setState((previous) => (previous.pending ? previous : { ...previous, pending: true }))
    if (runningRef.current) {
      queuedRef.current = request
    } else {
      runningRef.current = request
      worker.postMessage({ type: "evaluate", ...request })
    }
  }, [trees, treeName, values])

  return state
}
