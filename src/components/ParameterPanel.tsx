import { useEffect, useMemo, useRef, useState } from "react"
import { Leva, LevaPanel, button, useControls, useCreateStore } from "leva"
import type { ParameterValue, TreeParameter } from "../engine/document"

interface ParameterPanelProps {
  parameters: TreeParameter[]
  onChange: (values: Record<string, ParameterValue>) => void
}

const levaTheme = {
  colors: {
    elevation1: "#1a1c1f",
    elevation2: "#1f2124",
    elevation3: "#2a2d32",
    accent1: "#f0a24a",
    accent2: "#f0a24a",
    accent3: "#f5b56b",
    highlight1: "#6b6e74",
    highlight2: "#9a9ca1",
    highlight3: "#ecebe8",
    vivid1: "#f0a24a",
    folderWidgetColor: "#9a9ca1",
    folderTextColor: "#ecebe8",
    toolTipBackground: "#2a2d32",
    toolTipText: "#ecebe8",
  },
  radii: { xs: "4px", sm: "6px", lg: "10px" },
  fonts: {
    mono: "'JetBrains Mono', ui-monospace, Consolas, monospace",
    sans: "Inter, ui-sans-serif, system-ui, sans-serif",
  },
  fontSizes: { root: "12px", toolTip: "12px" },
  sizes: {
    rootWidth: "100%",
    controlWidth: "160px",
    numberInputMinWidth: "58px",
    rowHeight: "26px",
    titleBarHeight: "40px",
  },
  space: { sm: "6px", md: "10px", rowGap: "8px", colGap: "8px" },
  shadows: { level1: "none", level2: "0 8px 24px rgb(0 0 0 / 0.45)" },
}

// Blender stores colors in linear space; color pickers show sRGB.
const toSrgb = (c: number) => (c <= 0.0031308 ? c * 12.92 : 1.055 * Math.pow(c, 1 / 2.4) - 0.055)
const toLinear = (c: number) => (c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4))
const RAD_TO_DEG = 180 / Math.PI

/** Blender leaves unset soft limits at +-FLT_MAX; those mean "no limit". */
function limit(value: number | undefined) {
  return value !== undefined && Math.abs(value) < 1e9 ? value : undefined
}

function controlFor(parameter: TreeParameter) {
  const label = parameter.name
  const hint = parameter.description
  switch (parameter.kind) {
    case "float": {
      const min = limit(parameter.min) ?? (parameter.subtype === "FACTOR" ? 0 : undefined)
      const max = limit(parameter.max) ?? (parameter.subtype === "FACTOR" ? 1 : undefined)
      const span = min !== undefined && max !== undefined ? max - min : 10
      const step = span <= 2 ? 0.01 : span <= 50 ? 0.05 : 0.5
      return { value: parameter.value as number, min, max, step, label, hint }
    }
    case "int":
      return { value: parameter.value as number, min: limit(parameter.min), max: limit(parameter.max), step: 1, label, hint }
    case "bool":
      return { value: parameter.value as boolean, label, hint }
    case "vector": {
      const [x, y, z] = parameter.value as number[]
      return { value: { x, y, z }, step: 0.05, label, hint }
    }
    case "rotation": {
      const [x, y, z] = (parameter.value as number[]).map((v) => v * RAD_TO_DEG)
      return { value: { x, y, z }, step: 1, label: `${label} (°)`, hint }
    }
    case "color": {
      const [r, g, b, a] = parameter.value as number[]
      const byte = (c: number) => Math.round(Math.min(1, Math.max(0, toSrgb(c))) * 255)
      return { value: { r: byte(r), g: byte(g), b: byte(b), a }, label, hint }
    }
    case "menu":
      return { value: parameter.value as string, options: parameter.options ?? [], label, hint }
    default:
      return { value: String(parameter.value), label, hint }
  }
}

function fromControl(parameter: TreeParameter, value: unknown): ParameterValue {
  switch (parameter.kind) {
    case "vector": {
      const v = value as { x: number; y: number; z: number }
      return [v.x, v.y, v.z]
    }
    case "rotation": {
      const v = value as { x: number; y: number; z: number }
      return [v.x / RAD_TO_DEG, v.y / RAD_TO_DEG, v.z / RAD_TO_DEG]
    }
    case "color": {
      const c = value as { r: number; g: number; b: number; a?: number }
      return [toLinear(c.r / 255), toLinear(c.g / 255), toLinear(c.b / 255), c.a ?? 1]
    }
    case "int":
      return Math.round(value as number)
    default:
      return value as ParameterValue
  }
}

/**
 * Live controls for the evaluated tree's Group Inputs, like the modifier panel in Blender.
 * Remount it (via `key`) when the tree changes.
 */
export function ParameterPanel({ parameters, onChange }: ParameterPanelProps) {
  const store = useCreateStore()
  const [collapsed, setCollapsed] = useState(
    () => typeof window !== "undefined" && window.matchMedia("(max-width: 720px)").matches,
  )
  const defaults = useMemo(
    () => Object.fromEntries(parameters.map((parameter) => [parameter.identifier, controlFor(parameter).value])),
    [parameters],
  )
  const setRef = useRef<((values: Record<string, unknown>) => void) | null>(null)

  const [values, set] = useControls(
    () => ({
      ...Object.fromEntries(parameters.map((parameter) => [parameter.identifier, controlFor(parameter)])),
      "Reset to defaults": button(() => setRef.current?.(defaults)),
    }),
    { store },
    [parameters],
  )

  useEffect(() => {
    setRef.current = set as (values: Record<string, unknown>) => void
  }, [set])

  const onChangeRef = useRef(onChange)
  useEffect(() => {
    onChangeRef.current = onChange
  }, [onChange])

  useEffect(() => {
    const record = values as Record<string, unknown>
    onChangeRef.current(
      Object.fromEntries(
        parameters
          .filter((parameter) => parameter.identifier in record)
          .map((parameter) => [parameter.identifier, fromControl(parameter, record[parameter.identifier])]),
      ),
    )
  }, [values, parameters])

  return (
    <div className="parameters">
      {/* Keep Leva's global panel hidden; this panel uses its own store. */}
      <Leva hidden />
      <LevaPanel
        // Start collapsed on phones so the panel doesn't cover the scene.
        collapsed={{ collapsed, onChange: setCollapsed }}
        fill
        flat
        store={store}
        theme={levaTheme}
        titleBar={{ title: "Parameters", filter: false, drag: false }}
      />
    </div>
  )
}
