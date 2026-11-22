import {
  cloneGeoState,
  createCurveGeometry,
  createEmptyGeoState,
  ensureAttribute,
  readAttributeValue,
  readNamedAttribute,
} from "../geo"
import { createField, floatField, namedAttributeField, vec3Field, type Field, type FieldContext } from "../fields"
import {
  emptyFieldContext,
  evaluateFieldArray,
  pushSelectionDebug,
  readBoolField,
  readFloatField,
  readGeometry,
  readInput,
  readLinkedValue,
  readValueField,
  readVec3Field,
  type NodeContext,
} from "../context"
import { isGeometryValue } from "../values"
import {
  AttributeWriter,
  countFromLength,
  createCurves,
  curveArcPoints,
  curveArcRadius,
  curveBezierSegment,
  curveCirclePoints,
  curveCircleRadius,
  curveQuadraticBezier,
  curveQuadrilateral,
  curveSpiral,
  curveStar,
  curveToMesh,
  curveType,
  evaluateCurves,
  fillCurves,
  filletCurves,
  interpolateToEvaluated,
  mapRealGeometry,
  matrixColumnsToEuler,
  meshEdgesToCurves,
  meshFacesToCurves,
  pointLengths,
  pointTangentsOrNormals,
  pointToCurveMap,
  polyCurve,
  readItem,
  resampleCurves,
  reverseCurves,
  sampleAtLength,
  sampleCurveAtLength,
  splineData,
  subdivideCurves,
  totalLength,
  trimCurves,
  v3,
  calculateAutoHandles,
  curveDomainSource,
  markHandlesBaked,
  HANDLE_BASIS,
  evaluateOnCurves,
} from "../curves"
import type { BlenderNode, CurveType, GeoState, Vec3 } from "../types"
import { registerNode } from "./registry"
import { meshNormalField } from "../builtinFields"
import { cachedKeyed } from "./cached"
import { interpolateCurves, normalizeF3 } from "../curveInterpolate"

type AnyField = Field<boolean | number | Vec3>

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/** Enum value from a node property or (Blender 5.x) MENU socket, normalized to UPPER_SNAKE. */
function menu(node: BlenderNode, prop: string, socketName: string, fallback: string) {
  const record = node as unknown as Record<string, unknown>
  const raw = record[prop] ?? readInput(node, socketName)?.value
  if (typeof raw !== "string" || !raw) return fallback
  return raw
    .trim()
    .replace(/[^A-Za-z0-9]+/g, "_")
    .replace(/^_+|_+$/g, "")
    .toUpperCase()
}

const constant = <T>(_ctx: NodeContext, field: Field<T>) => field.evaluate(0, emptyFieldContext())
const num = (ctx: NodeContext, node: BlenderNode, socket: string) => Number(constant(ctx, readFloatField(ctx, node, socket)))
const vec = (ctx: NodeContext, node: BlenderNode, socket: string) => constant(ctx, readVec3Field(ctx, node, socket))
const bool = (ctx: NodeContext, node: BlenderNode, socket: string) => Boolean(constant(ctx, readBoolField(ctx, node, socket)))
const isLinked = (node: BlenderNode, socket: string) => (readInput(node, socket)?.links.length ?? 0) > 0

function curveComponent(components: GeoState[]) {
  return components.find((c) => c.kind === "curve" && (c.curves?.length ?? 0) > 0)
}

/** Applies `fn` to the curve component of every real geometry, keeping the others. */
function modifyCurves(input: GeoState, fn: (curve: GeoState) => GeoState) {
  return mapRealGeometry(input, (components) =>
    components.map((c) => (c.kind === "curve" && (c.curves?.length ?? 0) > 0 ? fn(c) : c)),
  )
}

/** Field over curve control points; values computed once per geometry. */
function curvePointField<T>(label: string, kind: "float" | "vec3" | "bool", compute: (state: GeoState) => T[], fallback: T) {
  const cache = new WeakMap<object, Map<string, T[]>>()
  return createField<T>(label, kind, (index, context) => {
    const proxied = curveDomainSource(context.state)
    const state = proxied ?? context.state
    if (!state || state.kind !== "curve") return fallback
    const values = cachedKeyed(cache, state, `${label}@${String(state.domains.point.attributes.position?.data.length)}`, () => compute(state))
    if (proxied) {
      const spline = state.curves?.[index]
      if (!spline) return fallback
      return averageValues(values.slice(spline.start, spline.start + spline.count), fallback)
    }
    return values[index] ?? fallback
  })
}

function averageValues<T>(values: T[], fallback: T): T {
  if (values.length === 0) return fallback
  const first = values[0] as unknown
  if (typeof first === "boolean") return values.every(Boolean) as unknown as T
  if (typeof first === "number") return ((values as unknown as number[]).reduce((a, b) => a + b, 0) / values.length) as unknown as T
  if (Array.isArray(first)) {
    const sum = [0, 0, 0]
    for (const v of values as unknown as number[][]) for (let k = 0; k < 3; k += 1) sum[k] += v[k]
    return sum.map((s) => s / values.length) as unknown as T
  }
  return first as T
}

/** Field with one value per spline, readable at any of its points (spline-domain convention). */
function splineField<T>(label: string, kind: "float" | "vec3" | "bool", compute: (state: GeoState, spline: number) => T, fallback: T) {
  return curvePointField<T>(
    label,
    kind,
    (state) => {
      const map = pointToCurveMap(state)
      const perSpline = (state.curves ?? []).map((_, i) => compute(state, i))
      return Array.from(map, (s) => perSpline[s])
    },
    fallback,
  )
}

/** Selection socket field; true when the node has no Selection input (hand-built trees). */
function selectionField(ctx: NodeContext, node: BlenderNode) {
  const hasSocket = node.inputs.some((s) => s.name === "Selection" || s.identifier === "Selection")
  return hasSocket ? readBoolField(ctx, node, "Selection") : createField("Selection", "bool", () => true)
}

function selectionPerSpline(ctx: NodeContext, node: BlenderNode, curve: GeoState) {
  return evaluateOnCurves(selectionField(ctx, node), curve).map(Boolean)
}

function perPoint<T>(field: Field<T>, curve: GeoState) {
  return evaluateFieldArray(field, curve.domains.point.count, curve, "point")
}

// ---------------------------------------------------------------------------
// Registration
// ---------------------------------------------------------------------------

export function registerCurveNodes() {
  const register = registerNode

  // --- primitives ---------------------------------------------------------

  register("CURVE_PRIMITIVE_LINE", (ctx, node) => {
    const start = vec(ctx, node, "Start")
    if (menu(node, "mode", "Mode", "POINTS") === "DIRECTION") {
      const direction = v3.normalize(vec(ctx, node, "Direction"))
      const length = num(ctx, node, "Length")
      return polyCurve(node.name, [start, v3.add(v3.scale(direction, length), start)], false)
    }
    return polyCurve(node.name, [start, vec(ctx, node, "End")], false)
  })

  register("CURVE_PRIMITIVE_CIRCLE", (ctx, node, socketId) => {
    const resolution = Math.max(3, Math.round(num(ctx, node, "Resolution")))
    if (menu(node, "mode", "Mode", "RADIUS") === "POINTS") {
      const result = curveCirclePoints(node.name, resolution, vec(ctx, node, "Point 1"), vec(ctx, node, "Point 2"), vec(ctx, node, "Point 3"))
      if (socketId === "Center") return vec3Field(result.center)
      return result.curve ?? createEmptyGeoState(node.name)
    }
    if (socketId === "Center") return vec3Field([0, 0, 0])
    return curveCircleRadius(node.name, resolution, num(ctx, node, "Radius"))
  })

  register("CURVE_PRIMITIVE_QUADRILATERAL", (ctx, node) =>
    curveQuadrilateral(node.name, menu(node, "mode", "Mode", "RECTANGLE"), {
      width: num(ctx, node, "Width"),
      height: num(ctx, node, "Height"),
      bottom: num(ctx, node, "Bottom Width"),
      top: num(ctx, node, "Top Width"),
      offset: num(ctx, node, "Offset"),
      bottomHeight: num(ctx, node, "Bottom Height"),
      topHeight: num(ctx, node, "Top Height"),
      points: [vec(ctx, node, "Point 1"), vec(ctx, node, "Point 2"), vec(ctx, node, "Point 3"), vec(ctx, node, "Point 4")],
    }),
  )

  register("CURVE_PRIMITIVE_STAR", (ctx, node, socketId) => {
    if (socketId === "Outer Points") {
      // Blender stores an anonymous selection: even control points.
      return createField("Outer Points", "bool", (index) => index % 2 === 0)
    }
    return curveStar(
      node.name,
      Math.round(num(ctx, node, "Points")),
      num(ctx, node, "Inner Radius"),
      num(ctx, node, "Outer Radius"),
      num(ctx, node, "Twist"),
    )
  })

  register("CURVE_PRIMITIVE_SPIRAL", (ctx, node) =>
    curveSpiral(
      node.name,
      Math.round(num(ctx, node, "Resolution")),
      num(ctx, node, "Rotations"),
      num(ctx, node, "Start Radius"),
      num(ctx, node, "End Radius"),
      num(ctx, node, "Height"),
      bool(ctx, node, "Reverse"),
    ) ?? createEmptyGeoState(node.name),
  )

  register("CURVE_PRIMITIVE_QUADRATIC_BEZIER", (ctx, node) =>
    curveQuadraticBezier(node.name, vec(ctx, node, "Start"), vec(ctx, node, "Middle"), vec(ctx, node, "End"), Math.round(num(ctx, node, "Resolution"))),
  )

  register("CURVE_PRIMITIVE_BEZIER_SEGMENT", (ctx, node) =>
    curveBezierSegment(
      node.name,
      vec(ctx, node, "Start"),
      vec(ctx, node, "Start Handle"),
      vec(ctx, node, "End Handle"),
      vec(ctx, node, "End"),
      Math.round(num(ctx, node, "Resolution")),
      menu(node, "mode", "Mode", "POSITION") === "OFFSET",
    ),
  )

  register("CURVE_PRIMITIVE_ARC", (ctx, node, socketId) => {
    const resolution = Math.round(num(ctx, node, "Resolution"))
    const connect = bool(ctx, node, "Connect Center")
    const invert = bool(ctx, node, "Invert Arc")
    if (menu(node, "mode", "Mode", "RADIUS") === "POINTS") {
      const result = curveArcPoints(
        node.name,
        resolution,
        vec(ctx, node, "Start"),
        vec(ctx, node, "Middle"),
        vec(ctx, node, "End"),
        num(ctx, node, "Offset Angle"),
        connect,
        invert,
      )
      if (socketId === "Center") return vec3Field(result.center)
      if (socketId === "Normal") return vec3Field(result.normal)
      if (socketId === "Radius") return floatField(result.radius)
      return result.curve ?? createEmptyGeoState(node.name)
    }
    if (socketId === "Center") return vec3Field([0, 0, 0])
    if (socketId === "Normal") return vec3Field([0, 0, 1])
    if (socketId === "Radius") return floatField(0)
    return curveArcRadius(
      node.name,
      resolution,
      num(ctx, node, "Radius"),
      num(ctx, node, "Start Angle"),
      num(ctx, node, "Sweep Angle"),
      connect,
      invert,
    )
  })

  // --- operations ---------------------------------------------------------

  register("RESAMPLE_CURVE", (ctx, node) => {
    const mode = menu(node, "mode", "Mode", "COUNT")
    const keepLast = Boolean(node.keep_last_segment ?? false)
    return modifyCurves(readGeometry(ctx, node, "Curve"), (curve) => {
      const selection = selectionPerSpline(ctx, node, curve)
      if (mode === "EVALUATED") return resampleCurves(curve, { counts: null, selection })
      if (mode === "LENGTH") {
        const lengths = evaluateOnCurves(readFloatField(ctx, node, "Length"), curve).map(Number)
        const evals = evaluateCurves(curve)
        const counts = lengths.map((l, i) => countFromLength(totalLength(evals[i]), l, keepLast))
        return resampleCurves(curve, { counts, selection })
      }
      const counts = evaluateOnCurves(readFloatField(ctx, node, "Count"), curve).map((c) => Math.max(1, Math.round(Number(c))))
      return resampleCurves(curve, { counts, selection })
    })
  })

  register("CURVE_TO_POINTS", (ctx, node, socketId) => {
    const attributeFor = (name: string) => `.curve_to_points:${node.name}:${name}`
    if (socketId === "Tangent" || socketId === "Normal" || socketId === "Rotation") {
      const name = attributeFor(socketId)
      return createField(`Curve to Points ${socketId}`, "vec3", (index, context) => {
        const value = readNamedAttribute(context.state, context.domain, name, index)
        return (Array.isArray(value) ? value.slice(0, 3) : [0, 0, 0]) as Vec3
      })
    }
    const mode = menu(node, "mode", "Mode", "COUNT")
    return mapRealGeometry(readGeometry(ctx, node, "Curve"), (components) => {
      const curve = curveComponent(components)
      if (!curve) return components.filter((c) => c.kind === "points")
      let counts: number[] | null = null
      if (mode === "COUNT") {
        counts = evaluateOnCurves(readFloatField(ctx, node, "Count"), curve).map((c) => Math.max(1, Math.round(Number(c))))
      } else if (mode === "LENGTH") {
        const evals = evaluateCurves(curve)
        counts = evaluateOnCurves(readFloatField(ctx, node, "Length"), curve).map((l, i) =>
          countFromLength(totalLength(evals[i]), Number(l), false),
        )
      }
      const resampled = resampleCurves(curve, {
        counts,
        selection: (curve.curves ?? []).map(() => true),
        tangentName: attributeFor("Tangent"),
        normalName: attributeFor("Normal"),
      })
      return [curvesToPoints(resampled, attributeFor)]
    })
  })

  register("CURVE_TO_MESH", (ctx, node) => {
    const profileValue = readLinkedValue(ctx, readInput(node, "Profile Curve"))
    const profileGeometry = profileValue && isGeometryValue(profileValue) ? profileValue : null
    const profile = profileGeometry
      ? (mapComponents(profileGeometry).find((c) => c.kind === "curve" && (c.curves?.length ?? 0) > 0) ?? null)
      : null
    const fillCaps = Boolean(readInput(node, "Fill Caps")?.value ?? node.fill_caps)
    return mapRealGeometry(readGeometry(ctx, node, "Curve"), (components) => {
      const curve = curveComponent(components)
      const rest = components.filter((c) => c.kind === "mesh")
      if (!curve) return rest
      const scales = profile ? perPoint(readFloatField(ctx, node, "Scale"), curve).map(Number) : null
      const mesh = curveToMesh(curve, profile, scales, fillCaps)
      return mesh.kind === "empty" ? [] : [mesh]
    })
  })

  register("FILL_CURVE", (ctx, node) => {
    const ngons = menu(node, "mode", "Mode", "TRIANGLES").includes("GON")
    return mapRealGeometry(readGeometry(ctx, node, "Curve"), (components) => {
      const curve = curveComponent(components)
      const others = components.filter((c) => c.kind !== "curve")
      if (!curve) return others
      const groups = isLinked(node, "Group ID")
        ? evaluateOnCurves(readFloatField(ctx, node, "Group ID"), curve).map((v) => Math.round(Number(v)))
        : null
      return [...others.filter((c) => c.kind !== "mesh"), fillCurves(curve, ngons, groups)]
    })
  })

  register("MESH_TO_CURVE", (ctx, node) => {
    const faces = menu(node, "mode", "Mode", "EDGES") === "FACES"
    return mapRealGeometry(readGeometry(ctx, node, "Mesh"), (components) => {
      const mesh = components.find((c) => c.kind === "mesh")
      if (!mesh) return []
      const domain = faces ? "face" : "edge"
      const selection = evaluateFieldArray(readBoolField(ctx, node, "Selection"), mesh.domains[domain].count, mesh, domain).map(Boolean)
      pushSelectionDebug(ctx, node, domain, selection)
      const curve = faces ? meshFacesToCurves(mesh, selection) : meshEdgesToCurves(mesh, selection)
      return (curve.curves?.length ?? 0) > 0 ? [curve] : []
    })
  })

  register("TRIM_CURVE", (ctx, node) => {
    const lengthMode = menu(node, "mode", "Mode", "FACTOR") === "LENGTH"
    const startSocket = lengthMode ? "Start_001" : "Start"
    const endSocket = lengthMode ? "End_001" : "End"
    return modifyCurves(readGeometry(ctx, node, "Curve"), (curve) => {
      const selection = selectionPerSpline(ctx, node, curve)
      const starts = evaluateOnCurves(readFloatField(ctx, node, startSocket), curve).map(Number)
      const ends = evaluateOnCurves(readFloatField(ctx, node, endSocket), curve).map(Number)
      return trimCurves(curve, starts, ends, lengthMode, selection)
    })
  })

  register("CURVE_FILLET", (ctx, node) => {
    const poly = menu(node, "mode", "Mode", "BEZIER") === "POLY"
    const limit = bool(ctx, node, "Limit Radius")
    return modifyCurves(readGeometry(ctx, node, "Curve"), (curve) => {
      const radii = perPoint(readFloatField(ctx, node, "Radius"), curve).map(Number)
      const counts = poly ? perPoint(readFloatField(ctx, node, "Count"), curve).map(Number) : null
      return filletCurves(curve, radii, counts, limit, !poly)
    })
  })

  register("CURVE_SUBDIVIDE", (ctx, node) =>
    modifyCurves(readGeometry(ctx, node, "Curve"), (curve) => {
      const cuts = perPoint(readFloatField(ctx, node, "Cuts"), curve).map(Number)
      return subdivideCurves(curve, cuts, (curve.curves ?? []).map(() => true))
    }),
  )

  register("REVERSE_CURVE", (ctx, node) =>
    modifyCurves(readGeometry(ctx, node, "Curve"), (curve) => reverseCurves(curve, selectionPerSpline(ctx, node, curve))),
  )

  const setPointValue = (socket: string, attribute: string, fallback: number) =>
    (ctx: NodeContext, node: BlenderNode) =>
      modifyCurves(readGeometry(ctx, node, "Curve"), (curve) => {
        const result = cloneGeoState(curve)
        const selection = perPoint(selectionField(ctx, node), result)
        const values = perPoint(readFloatField(ctx, node, socket), result)
        pushSelectionDebug(ctx, node, "point", selection.map(Boolean))
        const existed = Boolean(result.domains.point.attributes[attribute])
        const buffer = ensureAttribute(result, "point", attribute, "float")
        if (!existed) buffer.data.fill(fallback)
        selection.forEach((selected, i) => {
          if (selected) buffer.data[i] = Number(values[i])
        })
        return result
      })
  register("SET_CURVE_RADIUS", setPointValue("Radius", "radius", 0.01))
  register("SET_CURVE_TILT", setPointValue("Tilt", "tilt", 0))

  const setSplineProperty = (apply: (spline: NonNullable<GeoState["curves"]>[number], value: number | boolean) => void, socket: string, kind: "float" | "bool") =>
    (ctx: NodeContext, node: BlenderNode) =>
      modifyCurves(readGeometry(ctx, node, readInput(node, "Curve") ? "Curve" : "Geometry"), (curve) => {
        const result = cloneGeoState(curve)
        const selection = selectionPerSpline(ctx, node, result)
        const values =
          kind === "bool"
            ? evaluateOnCurves(readBoolField(ctx, node, socket), result).map(Boolean)
            : evaluateOnCurves(readFloatField(ctx, node, socket), result).map(Number)
        ;(result.curves ?? []).forEach((spline, i) => {
          if (selection[i]) apply(spline, values[i])
        })
        delete result.domains.point.attributes.cyclic
        delete result.domains.point.attributes.resolution
        return result
      })
  register("SET_SPLINE_CYCLIC", setSplineProperty((s, v) => (s.cyclic = Boolean(v)), "Cyclic", "bool"))
  register(
    "SET_SPLINE_RESOLUTION",
    setSplineProperty((s, v) => (s.resolution = Math.max(1, Math.round(Number(v)))), "Resolution", "float"),
  )

  register("SET_CURVE_NORMAL", (ctx, node) => {
    const mode = menu(node, "mode", "Mode", "MINIMUM_TWIST")
    const modeValue = mode === "Z_UP" ? 1 : mode === "FREE" ? 2 : 0
    return modifyCurves(readGeometry(ctx, node, "Curve"), (curve) => {
      const result = cloneGeoState(curve)
      const selection = selectionPerSpline(ctx, node, result)
      ;(result.curves ?? []).forEach((spline, i) => {
        if (selection[i]) spline.normalMode = modeValue
      })
      if (modeValue === 2) {
        const normals = perPoint(readVec3Field(ctx, node, "Normal"), result)
        const buffer = ensureAttribute(result, "point", "custom_normal", "vec3")
        const map = pointToCurveMap(result)
        normals.forEach((n, i) => {
          if (selection[map[i]]) buffer.data.set(n, i * 3)
        })
      }
      return result
    })
  })

  register("CURVE_SPLINE_TYPE", (ctx, node) => {
    const target = menu(node, "spline_type", "Type", "POLY") as CurveType
    return modifyCurves(readGeometry(ctx, node, "Curve"), (curve) => setSplineType(curve, target, selectionPerSpline(ctx, node, curve)))
  })

  register(["CURVE_SET_HANDLE_TYPE", "SET_CURVE_HANDLE_TYPE"], (ctx, node) => {
    const handleType = handleTypeValue(String(node.handle_type ?? node.mode ?? "AUTO"))
    const sides = handleSides(node)
    return modifyCurves(readGeometry(ctx, node, "Curve"), (curve) => {
      if (!(curve.curves ?? []).some((s) => curveType(s) === "BEZIER")) return curve
      const result = cloneGeoState(curve)
      const selection = perPoint(selectionField(ctx, node), result)
      const map = pointToCurveMap(result)
      for (const side of sides) {
        const existed = Boolean(result.domains.point.attributes[`handle_type_${side}`])
        const buffer = ensureAttribute(result, "point", `handle_type_${side}`, "int")
        if (!existed) buffer.data.fill(0)
        selection.forEach((selected, i) => {
          if (selected && curveType(result.curves![map[i]]) === "BEZIER") buffer.data[i] = handleType
        })
      }
      bakeAutoHandles(result)
      return result
    })
  })

  register("SET_CURVE_HANDLES", (ctx, node) => {
    const side = String(node.mode ?? "LEFT").toUpperCase() === "RIGHT" ? "right" : "left"
    return modifyCurves(readGeometry(ctx, node, "Curve"), (curve) => {
      if (!(curve.curves ?? []).some((s) => curveType(s) === "BEZIER")) return curve
      const result = cloneGeoState(curve)
      const count = result.domains.point.count
      const selection = perPoint(selectionField(ctx, node), result)
      const positionLinked = isLinked(node, "Position")
      const positions = positionLinked ? perPoint(readVec3Field(ctx, node, "Position"), result) : null
      const offsets = perPoint(readVec3Field(ctx, node, "Offset"), result)
      bakeAutoHandles(result, false)
      const other = side === "left" ? "right" : "left"
      const handles = ensureAttribute(result, "point", `handle_${side}`, "vec3")
      const otherHandles = ensureAttribute(result, "point", `handle_${other}`, "vec3")
      const types = ensureAttribute(result, "point", `handle_type_${side}`, "int")
      const otherTypes = ensureAttribute(result, "point", `handle_type_${other}`, "int")
      const pos = result.domains.point.attributes.position
      for (let i = 0; i < count; i += 1) {
        if (!selection[i]) continue
        // update_handle_types_for_movement
        const t = types.data[i]
        if (t === 1) {
          if (otherTypes.data[i] === 1) {
            types.data[i] = 3
            otherTypes.data[i] = 3
          } else types.data[i] = 0
        } else if (t === 2) types.data[i] = 0
        else if (t === 3 && otherTypes.data[i] !== 3) types.data[i] = 0
      }
      for (let i = 0; i < count; i += 1) {
        if (!selection[i]) continue
        const current = readItem(handles, i) as Vec3
        const target = v3.add(positions ? positions[i] : current, offsets[i])
        const type = types.data[i]
        if (type === 1 || type === 2) continue
        handles.data.set(target, i * 3)
        if (otherTypes.data[i] === 3) {
          const p = readItem(pos, i) as Vec3
          const length = v3.dist(readItem(otherHandles, i) as Vec3, p)
          const dir = v3.normalize(v3.sub(target, p))
          otherHandles.data.set(v3.sub(p, v3.scale(dir, length)), i * 3)
        }
      }
      bakeAutoHandles(result)
      return result
    })
  })

  // --- sampling / measurement --------------------------------------------

  register("CURVE_LENGTH", (ctx, node) => {
    const curve = curveComponent(mapComponents(readGeometry(ctx, node, "Curve")))
    if (!curve) return floatField(0, "Curve Length")
    return floatField(evaluateCurves(curve).reduce((sum, ev) => sum + totalLength(ev), 0), "Curve Length")
  })

  register("CURVE_SAMPLE", (ctx, node, socketId) => {
    const geometry = readGeometry(ctx, node, readInput(node, "Curves") ? "Curves" : "Curve")
    const curve = curveComponent(mapComponents(geometry))
    const lengthMode = menu(node, "mode", "Mode", "FACTOR") === "LENGTH"
    const useAll = Boolean(node.use_all_curves)
    const amount = readFloatField(ctx, node, lengthMode ? "Length" : "Factor")
    const curveIndex = readFloatField(ctx, node, "Curve Index")
    const valueField = readInput(node, "Value") ? readValueField(ctx, node, "Value") : null
    const outputKind = socketId === "Value" ? (valueField?.valueKind ?? "float") : "vec3"
    const zero = (outputKind === "vec3" ? [0, 0, 0] : outputKind === "bool" ? false : 0) as boolean | number | Vec3
    if (!curve) return createField(`Sample Curve ${socketId}`, outputKind, () => zero)
    const evals = evaluateCurves(curve)
    const accumulated: number[] = []
    let running = 0
    for (const ev of evals) {
      running += totalLength(ev)
      accumulated.push(running)
    }
    const sourceValues =
      socketId === "Value" && valueField
        ? cachedKeyed(new WeakMap(), curve, "values", () =>
            evals.map((ev, i) => {
              const spline = curve.curves![i]
              const raw = Array.from({ length: spline.count }, (_, k) => {
                const v = valueField.evaluate(spline.start + k, { state: curve, domain: "point" })
                return Array.isArray(v) ? v.slice() : [Number(v)]
              })
              return interpolateToEvaluated(ev, raw)
            }),
          )
        : null
    return createField(`Sample Curve ${socketId}`, outputKind, (index, context: FieldContext) => {
      let ci: number
      let length = Number(amount.evaluate(index, context))
      if (useAll) {
        const total = accumulated[accumulated.length - 1] ?? 0
        const sample = lengthMode ? length : length * total
        const [seg, factor] = sampleAtLength(accumulated, Math.min(total, Math.max(0, sample)))
        ci = seg
        const segStart = seg === 0 ? 0 : accumulated[seg - 1]
        length = factor * (accumulated[seg] - segStart)
      } else {
        ci = Math.round(Number(curveIndex.evaluate(index, context)))
        if (ci < 0 || ci >= evals.length) return zero
        if (!lengthMode) length *= totalLength(evals[ci])
      }
      const ev = evals[ci]
      const sample = sampleCurveAtLength(ev, useAll || lengthMode ? length : length)
      if (!sample) return zero
      if (socketId === "Position") return sample.position
      if (socketId === "Tangent") return sample.tangent
      if (socketId === "Normal") return sample.normal
      if (!sourceValues) return zero
      const values = sourceValues[ci]
      const [i, f] = sample.segment
      const a = values[i]
      const b = i === values.length - 1 ? values[0] : values[i + 1]
      const mixed = a.map((x, k) => x + (b[k] - x) * f)
      if (outputKind === "vec3") return mixed.slice(0, 3) as Vec3
      if (outputKind === "bool") return mixed[0] >= 0.5
      return mixed[0]
    })
  })

  // --- input fields ------------------------------------------------------

  register(["SPLINE_PARAMETER", "INPUT_SPLINE_PARAMETER"], (_ctx, _node, socketId) => {
    if (socketId === "Index") {
      return curvePointField("Index on Spline", "float", (state) => {
        const out: number[] = new Array(state.domains.point.count).fill(0)
        for (const s of state.curves ?? []) for (let i = 0; i < s.count; i += 1) out[s.start + i] = i
        return out
      }, 0)
    }
    return curvePointField(`Spline ${socketId}`, "float", (state) => pointLengths(state, socketId !== "Length"), 0)
  })

  register(["INPUT_SPLINE_LENGTH", "SPLINE_LENGTH"], (_ctx, _node, socketId) => {
    if (socketId === "Point Count") return splineField("Spline Point Count", "float", (state, i) => state.curves![i].count, 0)
    return splineField("Spline Length", "float", (state, i) => totalLength(evaluateCurves(state)[i]), 0)
  })

  register(["SPLINE_RESOLUTION", "INPUT_SPLINE_RESOLUTION"], () =>
    splineField("Spline Resolution", "float", (state, i) => state.curves![i].resolution ?? 12, 0),
  )
  register(["INPUT_SPLINE_CYCLIC", "IS_SPLINE_CYCLIC"], () =>
    splineField("Is Spline Cyclic", "bool", (state, i) => state.curves![i].cyclic, false),
  )

  register(["CURVE_TANGENT", "INPUT_TANGENT"], () =>
    curvePointField("Curve Tangent", "vec3", (state) => pointTangentsOrNormals(state, false), [0, 0, 0] as Vec3),
  )

  const curveNormals = curvePointField("Curve Normal", "vec3", (state) => pointTangentsOrNormals(state, true), [0, 0, 0] as Vec3)
  // Mesh normals (and zero for point clouds / instances) come from builtinFields.ts.
  register(["INPUT_NORMAL", "NORMAL"], (_ctx, _node, socketId) => {
    const meshNormals = meshNormalField(socketId === "True Normal")
    return createField("Normal", "vec3", (index, context) =>
      context.state?.kind === "curve" ? curveNormals.evaluate(index, context) : meshNormals.evaluate(index, context),
    )
  })

  register(["INPUT_CURVE_HANDLES", "HANDLE_POSITIONS"], (ctx, node, socketId) => {
    const relative = readBoolField(ctx, node, "Relative")
    const side = socketId === "Left" ? "left" : "right"
    const handles = curvePointField(`Handle ${side}`, "vec3", (state) => {
      const out: Vec3[] = []
      const attribute = state.domains.point.attributes[`handle_${side}`]
      // Blender: lookup_or_default(handle_*, Point, {0, 0, 0}).
      for (let i = 0; i < state.domains.point.count; i += 1) {
        out.push((attribute ? readItem(attribute, i) : [0, 0, 0]) as Vec3)
      }
      // auto / vector handles are derived data
      ;(state.curves ?? []).forEach((spline, s) => {
        if (curveType(spline) !== "BEZIER") return
        const data = splineData(state, s)
        const list = side === "left" ? data.handlesLeft : data.handlesRight
        list.forEach((h, k) => (out[spline.start + k] = h))
      })
      return out
    }, [0, 0, 0] as Vec3)
    return createField(`Curve Handle ${side}`, "vec3", (index, context) => {
      const handle = handles.evaluate(index, context)
      if (!relative.evaluate(index, context) || !context.state) return handle
      const position = readNamedAttribute(context.state, context.domain, "position", index)
      return Array.isArray(position) ? v3.sub(handle, position.slice(0, 3) as Vec3) : handle
    })
  })

  register("CURVE_ENDPOINT_SELECTION", (ctx, node) => {
    const startSize = readFloatField(ctx, node, "Start Size")
    const endSize = readFloatField(ctx, node, "End Size")
    const endpointCache = new WeakMap<object, Map<string, { start: number[]; end: number[] }>>()
    return createField("Endpoint Selection", "bool", (index, context) => {
      const state = context.state
      if (!state || state.kind !== "curve") return false
      const map = pointToCurveMap(state)
      const spline = state.curves![map[index]]
      if (!spline) return false
      const sizes = cachedKeyed(endpointCache, state, "sizes", () => ({
        start: evaluateOnCurves(startSize, state).map(Number),
        end: evaluateOnCurves(endSize, state).map(Number),
      }))
      const start = Math.max(Math.trunc(sizes.start[map[index]]), 0)
      const end = Math.max(Math.trunc(sizes.end[map[index]]), 0)
      const local = index - spline.start
      return local < start || local >= spline.count - end
    })
  })

  register(["POINTS_OF_CURVE", "CURVE_TOPOLOGY_POINTS_OF_CURVE"], (ctx, node, socketId) => {
    const curveIndexField = isLinked(node, "Curve Index") ? readFloatField(ctx, node, "Curve Index") : null
    const sortIndex = readFloatField(ctx, node, "Sort Index")
    const weights = isLinked(node, "Weights") ? readFloatField(ctx, node, "Weights") : null
    const resolveCurve = (index: number, context: FieldContext, state: GeoState) =>
      curveIndexField ? Math.round(Number(curveIndexField.evaluate(index, context))) : (void state, index)
    if (socketId === "Total") {
      return createField("Curve Point Count", "float", (index, context) => {
        const state = curveDomainSource(context.state) ?? context.state
        if (!state || state.kind !== "curve") return 0
        const ci = resolveCurve(index, context, state)
        return state.curves?.[ci]?.count ?? 0
      })
    }
    return createField("Point of Curve", "float", (index, context) => {
      const state = curveDomainSource(context.state) ?? context.state
      if (!state || state.kind !== "curve") return 0
      const ci = resolveCurve(index, context, state)
      const spline = state.curves?.[ci]
      if (!spline) return 0
      const n = spline.count
      const k = ((Math.round(Number(sortIndex.evaluate(index, context))) % n) + n) % n
      if (!weights) return spline.start + k
      const pointContext = { state, domain: "point" } as FieldContext
      const order = Array.from({ length: n }, (_, i) => i)
      const w = order.map((i) => Number(weights.evaluate(spline.start + i, pointContext)))
      order.sort((a, b) => w[a] - w[b] || a - b)
      return spline.start + order[k]
    })
  })

  register(["CURVE_OF_POINT", "CURVE_TOPOLOGY_CURVE_OF_POINT"], (ctx, node, socketId) => {
    const pointIndex = isLinked(node, "Point Index") ? readFloatField(ctx, node, "Point Index") : null
    return createField(socketId === "Index in Curve" ? "Index in Curve" : "Curve of Point", "float", (index, context) => {
      const state = curveDomainSource(context.state) ?? context.state
      if (!state || state.kind !== "curve") return 0
      const p = pointIndex ? Math.round(Number(pointIndex.evaluate(index, context))) : index
      if (p < 0 || p >= state.domains.point.count) return 0
      const map = pointToCurveMap(state)
      const ci = map[p]
      return socketId === "Index in Curve" ? p - state.curves![ci].start : ci
    })
  })

  register("CURVE_HANDLE_TYPE_SELECTION", (_ctx, node) => {
    const handleType = handleTypeValue(String(node.handle_type ?? "AUTO"))
    const sides = handleSides(node)
    return createField(`Handle Type Selection`, "bool", (index, context) => {
      const state = context.state
      if (!state || state.kind !== "curve") return false
      const map = pointToCurveMap(state)
      if (curveType(state.curves![map[index]]) !== "BEZIER") return false
      return sides.some((side) => Number(state.domains.point.attributes[`handle_type_${side}`]?.data[index] ?? 0) === handleType)
    })
  })

  register("OFFSET_POINT_IN_CURVE", (ctx, node, socketId) => {
    const pointIndexField = isLinked(node, "Point Index") ? readFloatField(ctx, node, "Point Index") : null
    const offsetField = readFloatField(ctx, node, "Offset")
    // node_geo_offset_point_in_curve.cc: ControlPointNeighborFieldInput / OffsetValidFieldInput.
    const compute = (index: number, context: FieldContext) => {
      const state = context.state
      if (!state || state.kind !== "curve" || state.domains.point.count === 0) return { valid: false, index: 0 }
      const total = state.domains.point.count
      const requested = pointIndexField ? Math.round(Number(pointIndexField.evaluate(index, context))) : index
      const offset = Math.round(Number(offsetField.evaluate(index, context)))
      const map = pointToCurveMap(state)
      // Point Index output: the input point is clamped; non-cyclic results clamp to all points.
      const point = Math.min(Math.max(requested, 0), total - 1)
      const spline = state.curves![map[point]]
      const shifted = point + offset
      const resultIndex = spline.cyclic
        ? spline.start + ((((shifted - spline.start) % spline.count) + spline.count) % spline.count)
        : Math.min(Math.max(shifted, 0), total - 1)
      // Is Valid Offset uses the unclamped input point.
      let valid = false
      if (requested >= 0 && requested < total) {
        const own = state.curves![map[requested]]
        const target = requested + offset
        valid = own.cyclic || (target >= own.start && target < own.start + own.count)
      }
      return { valid, index: resultIndex }
    }
    if (socketId === "Is Valid Offset") return createField("Offset Valid", "bool", (i, c) => compute(i, c).valid)
    return createField("Offset Point Index", "float", (i, c) => compute(i, c).index)
  })

  // --- legacy / approximations kept from the previous runtime -------------

  register(["SET_NURBS_ORDER"], (ctx, node) =>
    modifyCurves(readGeometry(ctx, node, "Curve"), (curve) => {
      const result = cloneGeoState(curve)
      const selection = selectionPerSpline(ctx, node, result)
      const orders = evaluateOnCurves(readFloatField(ctx, node, "Order"), result).map(Number)
      ;(result.curves ?? []).forEach((spline, i) => {
        if (selection[i]) spline.nurbsOrder = Math.max(2, Math.min(64, Math.round(orders[i])))
      })
      return result
    }),
  )

  register(["SET_NURBS_WEIGHT"], (ctx, node) =>
    modifyCurves(readGeometry(ctx, node, "Curve"), (curve) => {
      const result = cloneGeoState(curve)
      const selection = perPoint(selectionField(ctx, node), result)
      const weights = perPoint(readFloatField(ctx, node, "Weight"), result)
      const existed = Boolean(result.domains.point.attributes.nurbs_weight)
      const attribute = ensureAttribute(result, "point", "nurbs_weight", "float")
      if (!existed) attribute.data.fill(1)
      selection.forEach((selected, i) => {
        if (selected) attribute.data[i] = Number(weights[i])
      })
      return result
    }),
  )

  register("INTERPOLATE_CURVES", (ctx, node, socketId) => {
    const anon = (name: string) => `__anon:${ctx.treeStack.join("/")}/${node.name}:${name}`
    if (socketId === "Closest Index") return namedAttributeField(anon("Closest Index"), floatField(0))
    if (socketId === "Closest Weight") return namedAttributeField(anon("Closest Weight"), floatField(0))
    const components = (state: GeoState) => (state.metadata.componentShell ? state.references.map((r) => r.geometry) : [state])
    const guides = components(readGeometry(ctx, node, "Guide Curves")).find((c) => c.kind === "curve")
    if (!guides || !(guides.curves ?? []).length) return createEmptyGeoState(node.name)
    // Blender uses the point cloud component, else the mesh component.
    const pointComponents = components(readGeometry(ctx, node, "Points"))
    const points = pointComponents.find((c) => c.kind === "points") ?? pointComponents.find((c) => c.kind === "mesh")
    if (!points) return createEmptyGeoState(node.name)
    const pointCount = points.domains.point.count
    const toInt = (v: number) => Math.trunc(Number(v)) | 0
    return interpolateCurves({
      label: node.name,
      guides,
      guidesUp: evaluateOnCurves(readVec3Field(ctx, node, "Guide Up"), guides).map((v) => normalizeF3(v as Vec3)),
      guideGroups: evaluateOnCurves(readFloatField(ctx, node, "Guide Group ID"), guides).map(toInt),
      points,
      pointsUp: evaluateFieldArray(readVec3Field(ctx, node, "Point Up"), pointCount, points, "point").map((v) => normalizeF3(v as Vec3)),
      pointGroups: evaluateFieldArray(readFloatField(ctx, node, "Point Group ID"), pointCount, points, "point").map(toInt),
      maxNeighbors: Math.max(1, toInt(Number(readFloatField(ctx, node, "Max Neighbors").evaluate(0, emptyFieldContext())))),
      indexAttribute: anon("Closest Index"),
      weightAttribute: anon("Closest Weight"),
    })
  })

  register("DEFORM_CURVES_ON_SURFACE", (ctx, node) => cloneGeoState(readGeometry(ctx, node, "Curves")))

  register("CURVES_TO_GREASE_PENCIL", (ctx, node) => {
    const result = cloneGeoState(readGeometry(ctx, node, "Curves"))
    result.metadata.name = `${node.name} GreasePencil`
    return result
  })

  register("GREASE_PENCIL_TO_CURVES", (ctx, node) => {
    const result = cloneGeoState(readGeometry(ctx, node, "Grease Pencil"))
    result.metadata.name = `${node.name} Curves`
    return result
  })

  register("MERGE_LAYERS", (ctx, node) => cloneGeoState(readGeometry(ctx, node, "Grease Pencil")))

  register(["SET_GREASE_PENCIL_COLOR", "SET_GREASE_PENCIL_DEPTH_MODE", "SET_GREASE_PENCIL_SOFTNESS"], (ctx, node) => {
    const inputName = node.inputs.find((input) => input.type === "GEOMETRY")?.name ?? "Grease Pencil"
    return cloneGeoState(readGeometry(ctx, node, inputName))
  })

  register("OFFSET_CORNER_IN_FACE", (ctx, node) => {
    const cornerIndex = readFloatField(ctx, node, "Corner Index")
    const offset = readFloatField(ctx, node, "Offset")
    return createField("Corner Offset", "float", (index, context) => {
      const corner = Math.round(Number(cornerIndex.evaluate(index, context)))
      const shift = Math.round(Number(offset.evaluate(index, context)))
      const state = context.state
      if (!state || !state.topology) return corner
      const faceOffsets = state.topology.faceOffsets
      for (let faceIndex = 0; faceIndex < faceOffsets.length; faceIndex += 1) {
        const start = faceOffsets[faceIndex] ?? 0
        const end = faceIndex + 1 < faceOffsets.length ? faceOffsets[faceIndex + 1] : state.topology.cornerPointIndices.length
        if (corner >= start && corner < end) {
          const size = Math.max(1, end - start)
          return start + ((((corner - start + shift) % size) + size) % size)
        }
      }
      return corner
    })
  })

  void createCurveGeometry
  void readAttributeValue
}

// ---------------------------------------------------------------------------
// Node helpers that need curves.ts internals
// ---------------------------------------------------------------------------

function mapComponents(state: GeoState): GeoState[] {
  if (state.metadata.componentShell) return state.references.map((r) => r.geometry)
  return [state]
}

function handleTypeValue(name: string) {
  switch (name.toUpperCase()) {
    case "FREE":
      return 0
    case "VECTOR":
      return 2
    case "ALIGN":
    case "ALIGNED":
      return 3
    default:
      return 1
  }
}

function handleSides(node: BlenderNode): Array<"left" | "right"> {
  const mode = node.mode as unknown
  const values = Array.isArray(mode) ? mode.map(String) : typeof mode === "string" ? mode.split(/[,\s]+/) : ["LEFT", "RIGHT"]
  const sides: Array<"left" | "right"> = []
  if (values.some((v) => v.toUpperCase().includes("LEFT"))) sides.push("left")
  if (values.some((v) => v.toUpperCase().includes("RIGHT"))) sides.push("right")
  return sides.length ? sides : ["left", "right"]
}

/** Recomputes auto / vector / aligned handles into the stored handle attributes. */
function bakeAutoHandles(state: GeoState, recalculate = true) {
  const attributes = state.domains.point.attributes
  if (recalculate) delete attributes[HANDLE_BASIS]
  ;(state.curves ?? []).forEach((spline, i) => {
    if (curveType(spline) !== "BEZIER") return
    const data = splineData(state, i)
    const left = ensureAttribute(state, "point", "handle_left", "vec3")
    const right = ensureAttribute(state, "point", "handle_right", "vec3")
    data.handlesLeft.forEach((h, k) => left.data.set(h, (spline.start + k) * 3))
    data.handlesRight.forEach((h, k) => right.data.set(h, (spline.start + k) * 3))
  })
  markHandlesBaked(state)
  void attributes
}

/** Set Spline Type (geometry/intern/set_curve_type.cc, simplified for non-NURBS sources). */
function setSplineType(curve: GeoState, target: CurveType, selection: boolean[]): GeoState {
  const result = cloneGeoState(curve)
  const splines = result.curves ?? []
  const count = result.domains.point.count
  const needsHandles = target === "BEZIER" && splines.some((s, i) => selection[i] && curveType(s) !== "BEZIER")
  if (needsHandles) {
    const left = ensureAttribute(result, "point", "handle_left", "vec3")
    const right = ensureAttribute(result, "point", "handle_right", "vec3")
    const typeLeft = ensureAttribute(result, "point", "handle_type_left", "int")
    const typeRight = ensureAttribute(result, "point", "handle_type_right", "int")
    splines.forEach((spline, i) => {
      if (!selection[i] || curveType(spline) === "BEZIER") return
      const handleType = curveType(spline) === "POLY" ? 2 : 1
      const positions: Vec3[] = []
      for (let k = 0; k < spline.count; k += 1) positions.push(readItem(result.domains.point.attributes.position, spline.start + k) as Vec3)
      const tl: number[] = positions.map(() => handleType)
      const tr: number[] = positions.map(() => handleType)
      const hl = positions.map((p) => p.slice() as Vec3)
      const hr = positions.map((p) => p.slice() as Vec3)
      if (handleType === 2) {
        calculateAutoHandles(spline.cyclic, tl, tr, positions, hl, hr)
      } else {
        // catmull_rom_to_bezier_handles (set_curve_type.cc): aligned handles at 1/6 of the neighbor span.
        tl.fill(3)
        tr.fill(3)
        const n = positions.length
        const s = 1 / 6
        if (n > 1) {
          const first = spline.cyclic ? v3.sub(positions[1], positions[n - 1]) : v3.sub(positions[1], positions[0])
          hr[0] = v3.add(positions[0], v3.scale(first, s))
          hl[0] = v3.sub(positions[0], v3.scale(first, s))
          const last = spline.cyclic ? v3.sub(positions[0], positions[n - 2]) : v3.sub(positions[n - 1], positions[n - 2])
          hl[n - 1] = v3.sub(positions[n - 1], v3.scale(last, s))
          hr[n - 1] = v3.add(positions[n - 1], v3.scale(last, s))
          for (let k = 1; k < n - 1; k += 1) {
            hl[k] = v3.add(positions[k], v3.scale(v3.sub(positions[k - 1], positions[k + 1]), s))
            hr[k] = v3.add(positions[k], v3.scale(v3.sub(positions[k + 1], positions[k - 1]), s))
          }
        }
      }
      for (let k = 0; k < spline.count; k += 1) {
        left.data.set(hl[k], (spline.start + k) * 3)
        right.data.set(hr[k], (spline.start + k) * 3)
        typeLeft.data[spline.start + k] = tl[k]
        typeRight.data[spline.start + k] = tr[k]
      }
    })
  }
  splines.forEach((spline, i) => {
    if (!selection[i]) return
    if (target === "POLY") delete spline.type
    else {
      if (target === "NURBS" && curveType(spline) !== "NURBS") {
        // poly_to_nurbs: order 4, endpoint knots unless cyclic.
        spline.nurbsOrder = 4
        spline.knotsMode = spline.cyclic ? 0 : 1
      }
      spline.type = target
    }
  })
  if (!splines.some((s) => curveType(s) === "BEZIER")) {
    for (const name of ["handle_left", "handle_right", "handle_type_left", "handle_type_right", HANDLE_BASIS]) delete result.domains.point.attributes[name]
  } else if (needsHandles) {
    bakeAutoHandles(result)
  }
  void count
  return result
}

const POINTCLOUD_SKIP = new Set([
  HANDLE_BASIS,
  "tilt",
  "handle_left",
  "handle_right",
  "handle_type_left",
  "handle_type_right",
  "nurbs_weight",
  "custom_normal",
  "cyclic",
  "resolution",
])

function curvesToPoints(curves: GeoState, attributeFor: (name: string) => string): GeoState {
  const state = createEmptyGeoState(`${curves.label} Points`)
  state.kind = "points"
  const count = curves.domains.point.count
  state.domains.point.count = count
  for (const [name, attribute] of Object.entries(curves.domains.point.attributes)) {
    if (POINTCLOUD_SKIP.has(name)) continue
    state.domains.point.attributes[name] = { ...attribute, data: attribute.data.slice() }
  }
  const tangents = curves.domains.point.attributes[attributeFor("Tangent")]
  const normals = curves.domains.point.attributes[attributeFor("Normal")]
  if (tangents && normals) {
    const rotation = new AttributeWriter(attributeFor("Rotation"), "vec3", count)
    for (let i = 0; i < count; i += 1) {
      const tangent = readItem(tangents, i) as Vec3
      const binormal = v3.normalize(v3.cross(tangent, readItem(normals, i) as Vec3))
      const normal = v3.cross(binormal, tangent)
      rotation.set(i, matrixColumnsToEuler(normal, binormal, tangent))
    }
    state.domains.point.attributes[rotation.name] = rotation.buffer()
  }
  state.metadata = { ...curves.metadata, captured: curves.metadata.captured.slice(), sourceNodes: curves.metadata.sourceNodes.slice() }
  return state
}

void createCurves
void (null as unknown as AnyField)
