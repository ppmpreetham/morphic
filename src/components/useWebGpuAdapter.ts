import { useEffect, useState } from "react"

let webGpuAdapterProbe: Promise<boolean> | null = null

/**
 * `navigator.gpu` can exist without any usable adapter (blocklisted GPUs, headless
 * browsers). WebGPURenderer's WebGL2 fallback in that state leaves the canvas at its
 * initial 300x150 viewport, so only pick WebGPU when an adapter is really there.
 * Returns null while probing.
 */
export function useWebGpuAdapter(): boolean | null {
  const [available, setAvailable] = useState<boolean | null>(null)
  useEffect(() => {
    let cancelled = false
    const gpu = (navigator as Navigator & { gpu?: { requestAdapter(): Promise<unknown> } }).gpu
    webGpuAdapterProbe ??= gpu
      ? gpu.requestAdapter().then((adapter) => Boolean(adapter)).catch(() => false)
      : Promise.resolve(false)
    webGpuAdapterProbe.then((value) => {
      if (!cancelled) setAvailable(value)
    })
    return () => {
      cancelled = true
    }
  }, [])
  return available
}
