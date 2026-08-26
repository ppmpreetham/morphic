import type { NodeExecutor } from "../context"

const registry = new Map<string, NodeExecutor>()

export function registerNode(types: string | string[], executor: NodeExecutor) {
  const typeList = Array.isArray(types) ? types : [types]
  for (const type of typeList) {
    if (!registry.has(type)) {
      registry.set(type, executor)
    }
  }
}

export function getNodeExecutor(type: string): NodeExecutor | undefined {
  return registry.get(type)
}

export function registeredNodeTypes(): string[] {
  return Array.from(registry.keys())
}
