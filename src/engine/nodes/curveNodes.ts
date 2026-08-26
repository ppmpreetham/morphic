import { CatmullRomCurve3, Vector3 } from "three"
import {
  cloneGeoState,
  createCurveGeometry,
  createPointsGeometry,
  ensureAttribute,
  readAttributeValue,
  writeAttributeValue,
} from "../geo"
import { createField, floatField, vec3Field, type Field } from "../fields"
import {
  emptyFieldContext,
  evaluateFieldArray,
  evaluateSplineFieldArray,
  readBoolField,
  readFloatField,
  readGeometry,
  readInput,
  readVec3Field,
} from "../context"
import { resampleCurve } from "../operators"
import type { GeoState, Vec3 } from "../types"
import { registerNode } from "./registry"
import { cachedKeyed, cachedStateValue } from "./cached"

type AnyField = Field<boolean | number | Vec3>

function splinePointVectors(state: GeoState) {
  const positions = state.domains.point.attributes.position
  return (state.curves ?? []).map((spline) => {
    const points: Vec3[] = []
    for (let offset = 0; offset < spline.count; offset += 1) {
      points.push(readAttributeValue(positions, spline.start + offset) as Vec3)
    }
    return points
  })
}

function toThreeCurve(points: Vec3[], cyclic: boolean) {
  return new CatmullRomCurve3(
    points.map((point) => new Vector3(point[0], point[1], point[2])),
    cyclic,
    "centripetal",
    0.5,
  )
}

function splineLengths(state: GeoState): number[] {
  return splinePointVectors(state).map((points, index) => {
    const cyclic = state.curves?.[index]?.cyclic ?? false
    if (points.length < 2) {
      return 0
    }
    return toThreeCurve(points, cyclic).getLength()
  })
}

export function registerCurveNodes() {
  const register = registerNode

  register("CURVE_LENGTH", (ctx, node) => {
    const curve = readGeometry(ctx, node, "Curve")
    const lengths = splineLengths(curve)
    return floatField(lengths.reduce((total, length) => total + length, 0), "Curve Length")
  })

  register("INPUT_SPLINE_LENGTH", (_ctx, _node, socketId) => {
    const cache = new WeakMap<GeoState, Map<string, number[]>>()
    if (socketId === "Point Count") {
      return createField("Spline Point Count", "float", (index, context) => {
        if (!context.state?.curves?.length) {
          return context.state?.domains.point.count ?? 0
        }
        const info = splineAt(context.state, index)
        return context.state.curves[info.splineIndex]?.count ?? 0
      })
    }
    return createField("Spline Length", "float", (index, context) => {
      const state = context.state
      if (!state || state.kind !== "curve") {
        return 0
      }
      const lengths = cachedKeyed(cache, state, "lengths", () => splineLengths(state))
      const info = splineAt(state, index)
      return lengths[info.splineIndex] ?? 0
    })
  })

  register("CURVE_ENDPOINT_SELECTION", (ctx, node) => {
    const startSize = readFloatField(ctx, node, "Start Size")
    const endSize = readFloatField(ctx, node, "End Size")
    return createField("Endpoint Selection", "bool", (index, context) => {
      const state = context.state
      if (!state || state.kind !== "curve") {
        return false
      }
      const info = splineAt(state, index)
      const start = Math.round(Number(startSize.evaluate(index, context)))
      const end = Math.round(Number(endSize.evaluate(index, context)))
      if (info.localIndex < start || info.localIndex >= info.count - end) {
        return true
      }
      // Fractional endpoint sizes select proportional spans.
      const startFraction = startSize.evaluate(index, context)
      const endFraction = endSize.evaluate(index, context)
      const t = info.count > 1 ? info.localIndex / (info.count - 1) : 0
      return t <= clamp01(startFraction) || t >= 1 - clamp01(endFraction)
    })
  })

  register("CURVE_HANDLE_TYPE_SELECTION", (_ctx, node) => {
    const handleType = String(node.custom1 ?? "AUTO")
    return createField(`Handle Type ${handleType}`, "bool", () => handleType === "FREE")
  })

  register("CURVE_SET_HANDLE_TYPE", (ctx, node) => {
    const curve = readGeometry(ctx, node, "Curve")
    const result = cloneGeoState(curve)
    const selection = evaluateFieldArray(
      readBoolField(ctx, node, "Selection"),
      result.domains.point.count,
      result,
      "point",
    ).map(Boolean)
    const mode = String(node.mode ?? node.custom1 ?? "AUTO")
    const attribute = ensureAttribute(result, "point", "__handle_type", "int")
    const typeValue =
      mode === "FREE" ? 0 : mode === "ALIGN" ? 1 : mode === "VECTOR" ? 2 : 3
    selection.forEach((isSelected, index) => {
      if (isSelected) {
        attribute.data[index] = typeValue
      }
    })
    void ctx
    return result
  })

  register("SET_CURVE_HANDLES", (ctx, node) => {
    const curve = readGeometry(ctx, node, "Curve")
    const result = cloneGeoState(curve)
    const count = result.domains.point.count
    const selection = evaluateFieldArray(
      readBoolField(ctx, node, "Selection"),
      count,
      result,
      "point",
    ).map(Boolean)
    const leftType = String(node.custom1 ?? "AUTO")
    const rightType = String(node.custom2 ?? "AUTO")

    const leftHandles = ensureAttribute(result, "point", "handle_left", "vec3")
    const rightHandles = ensureAttribute(result, "point", "handle_right", "vec3")
    for (let index = 0; index < count; index += 1) {
      if (!selection[index]) {
        continue
      }
      const position = readAttributeValue(result.domains.point.attributes.position, index) as Vec3
      const isAuto = leftType === "AUTO" || rightType === "AUTO"
      const offset = isAuto ? 0.1 : 0.05
      writeAttributeValue(leftHandles, index, [
        position[0] - offset,
        position[1],
        position[2],
      ])
      writeAttributeValue(rightHandles, index, [
        position[0] + offset,
        position[1],
        position[2],
      ])
    }

    void ctx
    return result
  })

  register("SET_CURVE_NORMAL", (ctx, node) => {
    const curve = readGeometry(ctx, node, "Curve")
    const result = cloneGeoState(curve)
    const mode = String(node.custom1 ?? node.mode ?? "MINIMUM_TWIST")
    const attribute = ensureAttribute(result, "point", "__normal_mode", "int")
    const modes = ["MINIMUM_TWIST", "Z_UP", "FREE"]
    attribute.data.fill(Math.max(0, modes.indexOf(mode)))
    void ctx
    return result
  })

  register(["SET_NURBS_ORDER"], (ctx, node) => {
    const curve = readGeometry(ctx, node, "Curve")
    const result = cloneGeoState(curve)
    const order = Math.max(2, Math.round(readFloatField(ctx, node, "Order").evaluate(0, emptyFieldContext())))
    const attribute = ensureAttribute(result, "point", "__nurbs_order", "int")
    attribute.data.fill(order)
    void ctx
    return result
  })

  register(["SET_NURBS_WEIGHT"], (ctx, node) => {
    const curve = readGeometry(ctx, node, "Curve")
    const result = cloneGeoState(curve)
    const count = result.domains.point.count
    const selection = evaluateFieldArray(
      readBoolField(ctx, node, "Selection"),
      count,
      result,
      "point",
    ).map(Boolean)
    const weights = evaluateFieldArray(
      readFloatField(ctx, node, "Weight"),
      count,
      result,
      "point",
    ).map(Number)
    const attribute = ensureAttribute(result, "point", "__nurbs_weight", "float")
    selection.forEach((isSelected, index) => {
      if (isSelected) {
        attribute.data[index] = weights[index] ?? 1
      }
    })
    void ctx
    return result
  })

  register("CURVE_FILLET", (ctx, node) => {
    const curve = readGeometry(ctx, node, "Curve")
    const radiusField = readFloatField(ctx, node, "Radius")
    const limitRadius = Boolean(readInput(node, "Limit Radius")?.value)
    const mode = String(node.mode ?? node.custom1 ?? "BEZIER")
    const countMode = Number(node.custom2 ?? 1)

    const splines = splinePointVectors(curve)
    const filletSplines = splines.map((points, splineIndex) => {
      const spline = curve.curves?.[splineIndex]
      const cyclic = spline?.cyclic ?? false
      if (points.length < 3) {
        return points
      }

      const radii = points.map((_, pointIndex) =>
        Number(radiusField.evaluate(spline!.start + pointIndex, { state: curve, domain: "point" })),
      )

      const output: Vec3[] = []
      const lastIndex = cyclic ? points.length : points.length - 1
      for (let index = 0; index < lastIndex; index += 1) {
        const prev = points[(index - 1 + points.length) % points.length]
        const current = points[index]
        const next = points[(index + 1) % points.length]
        let radius = radii[index] ?? 0

        if (limitRadius) {
          const prevDistance = distanceBetween(prev, current) / 2
          const nextDistance = distanceBetween(current, next) / 2
          radius = Math.min(radius, prevDistance, nextDistance)
        }

        if (radius <= 1e-6) {
          output.push(current)
          continue
        }

        const dirIn = normalize(sub(current, prev))
        const dirOut = normalize(sub(next, current))
        output.push(add(current, scale(dirIn, -radius)))
        if (mode !== "POLY" || countMode <= 1) {
          output.push(add(current, scale(dirOut, radius)))
        } else {
          for (let step = 1; step < countMode; step += 1) {
            const t = step / countMode
            output.push(mix(add(current, scale(dirIn, -radius)), add(current, scale(dirOut, radius)), t))
          }
          output.push(add(current, scale(dirOut, radius)))
        }
      }

      if (!cyclic) {
        output.unshift(points[0])
        output.push(points.at(-1) as Vec3)
      }

      return output
    })

    return createCurveGeometry(`${curve.label} Filleted`, filletSplines.map((points, index) => ({
      points,
      cyclic: curve.curves?.[index]?.cyclic ?? false,
    })))
  })

  register("CURVE_PRIMITIVE_ARC", (ctx, node, socketId) => {
    const resolution = Math.max(
      2,
      Math.round(readFloatField(ctx, node, "Resolution").evaluate(0, emptyFieldContext())),
    )
    const a = readVec3Field(ctx, node, "Start").evaluate(0, emptyFieldContext())
    const b = readVec3Field(ctx, node, "Middle").evaluate(0, emptyFieldContext())
    const c = readVec3Field(ctx, node, "End").evaluate(0, emptyFieldContext())

    if (socketId === "Center") {
      const circumcenter = circumcenterOf(a, b, c)
      return circumcenter ? vec3Field(circumcenter) : vec3Field([(a[0]+b[0]+c[0])/3, (a[1]+b[1]+c[1])/3, (a[2]+b[2]+c[2])/3])
    }
    if (socketId === "Normal") {
      const normal = normalOfTriangle(a, b, c)
      return normal ? vec3Field(normal) : vec3Field([0, 0, 1])
    }
    if (node.mode === "RADIUS") {
      const radius = readFloatField(ctx, node, "Radius").evaluate(0, emptyFieldContext())
      const startAngle = readFloatField(ctx, node, "Start Angle").evaluate(0, emptyFieldContext())
      const sweep = readFloatField(ctx, node, "Sweep Angle").evaluate(0, emptyFieldContext())
      const center = readInput(node, "Connect Center")?.value
        ? [readVec3Field(ctx, node, "Offset Angle").evaluate(0, emptyFieldContext())[0], 0, 0]
        : null
      const points: Vec3[] = []
      for (let index = 0; index <= resolution; index += 1) {
        const angle = startAngle + (sweep * index) / resolution
        points.push([Math.cos(angle) * radius, Math.sin(angle) * radius, 0])
      }
      if (center) {
        points.push(center as Vec3)
      }
      return createCurveGeometry(`${node.name} Arc`, [{ points, cyclic: false }])
    }

    const center = circumcenterOf(a, b, c)
    if (!center) {
      return createCurveGeometry(`${node.name} Arc`, [
        { points: [a, b, c], cyclic: false },
      ])
    }
    const radius = distanceBetween(center, b)
    const startVector = normalize(sub(a, center))
    const angleOf = (point: Vec3) => {
      const vector = sub(point, center)
      let angle = Math.atan2(
        vector[1] * startVector[2] - vector[2] * startVector[1],
        vector[0] * startVector[0] + vector[1] * startVector[1],
      )
      void angle
      angle = Math.atan2(vector[1], vector[0]) - Math.atan2(startVector[1], startVector[0])
      while (angle < 0) {
        angle += Math.PI * 2
      }
      return angle
    }
    const totalSweep = (() => {
      const angleB = angleOf(b)
      const angleC = angleOf(c)
      const invert = Boolean(readInput(node, "Invert Arc")?.value)
      if (!invert) {
        return angleB < angleC ? angleC : angleC + Math.PI * 2
      }
      return angleB > angleC ? angleC - Math.PI * 2 : angleC
    })()

    const points: Vec3[] = []
    for (let index = 0; index <= resolution; index += 1) {
      const angle = (totalSweep * index) / resolution
      const cos = Math.cos(angle)
      const sin = Math.sin(angle)
      points.push([
        center[0] + radius * (startVector[0] * cos - startVector[1] * sin),
        center[1] + radius * (startVector[0] * sin + startVector[1] * cos),
        center[2],
      ])
    }
    return createCurveGeometry(`${node.name} Arc`, [{ points, cyclic: false }])
  })

  register("CURVE_PRIMITIVE_BEZIER_SEGMENT", (ctx, node, socketId) => {
    if (socketId !== "Curve") {
      return vec3Field([0, 0, 0])
    }
    const resolution = Math.max(
      2,
      Math.round(readFloatField(ctx, node, "Resolution").evaluate(0, emptyFieldContext())),
    )
    const start = readVec3Field(ctx, node, "Start").evaluate(0, emptyFieldContext())
    const startHandle = readInput(node, "Start Handle")
      ? readVec3Field(ctx, node, "Start Handle").evaluate(0, emptyFieldContext())
      : add(start, [0, 1, 0])
    const end = readVec3Field(ctx, node, "End").evaluate(0, emptyFieldContext())
    const endHandle = readInput(node, "End Handle")
      ? readVec3Field(ctx, node, "End Handle").evaluate(0, emptyFieldContext())
      : sub(end, [0, 1, 0])

    const points: Vec3[] = []
    for (let index = 0; index <= resolution; index += 1) {
      const t = index / resolution
      points.push(cubicBezier(start, startHandle, endHandle, end, t))
    }
    return createCurveGeometry(`${node.name} Bezier`, [{ points, cyclic: false }])
  })

  register("CURVE_PRIMITIVE_QUADRATIC_BEZIER", (ctx, node) => {
    const resolution = Math.max(
      2,
      Math.round(readFloatField(ctx, node, "Resolution").evaluate(0, emptyFieldContext())),
    )
    const start = readVec3Field(ctx, node, "Start").evaluate(0, emptyFieldContext())
    const middle = readVec3Field(ctx, node, "Middle").evaluate(0, emptyFieldContext())
    const end = readVec3Field(ctx, node, "End").evaluate(0, emptyFieldContext())

    const points: Vec3[] = []
    for (let index = 0; index <= resolution; index += 1) {
      const t = index / resolution
      const invT = 1 - t
      points.push([
        invT * invT * start[0] + 2 * invT * t * middle[0] + t * t * end[0],
        invT * invT * start[1] + 2 * invT * t * middle[1] + t * t * end[1],
        invT * invT * start[2] + 2 * invT * t * middle[2] + t * t * end[2],
      ])
    }
    return createCurveGeometry(`${node.name} Quadratic`, [{ points, cyclic: false }])
  })

  register("CURVE_PRIMITIVE_SPIRAL", (ctx, node) => {
    const resolution = Math.max(
      2,
      Math.round(readFloatField(ctx, node, "Resolution").evaluate(0, emptyFieldContext())),
    )
    const rotations = Math.max(
      0.001,
      readFloatField(ctx, node, "Rotations").evaluate(0, emptyFieldContext()),
    )
    const startRadius = readFloatField(ctx, node, "Start Radius").evaluate(0, emptyFieldContext())
    const endRadius = readFloatField(ctx, node, "End Radius").evaluate(0, emptyFieldContext())
    const height = readFloatField(ctx, node, "Height").evaluate(0, emptyFieldContext())
    const reverse = Boolean(readInput(node, "Reverse")?.value)

    const points: Vec3[] = []
    const totalSteps = Math.ceil(resolution * rotations) + 1
    for (let index = 0; index < totalSteps; index += 1) {
      const t = index / Math.max(1, totalSteps - 1)
      const radius = startRadius + (endRadius - startRadius) * t
      const angle = t * rotations * Math.PI * 2
      points.push([Math.cos(angle) * radius, Math.sin(angle) * radius, height * t])
    }
    if (reverse) {
      points.reverse()
    }
    return createCurveGeometry(`${node.name} Spiral`, [{ points, cyclic: false }])
  })

  register("CURVE_PRIMITIVE_STAR", (ctx, node, socketId) => {
    const pointsCount = Math.max(2, Math.round(readFloatField(ctx, node, "Points").evaluate(0, emptyFieldContext())))
    const innerRadius = readFloatField(ctx, node, "Inner Radius").evaluate(0, emptyFieldContext())
    const outerRadius = readFloatField(ctx, node, "Outer Radius").evaluate(0, emptyFieldContext())
    const twist = readFloatField(ctx, node, "Twist").evaluate(0, emptyFieldContext())
    const resolution = Math.max(2, Math.round(readFloatField(ctx, node, "Resolution").evaluate(0, emptyFieldContext())))

    if (socketId === "Outer Points") {
      const outerPoints: Vec3[] = []
      for (let index = 0; index < pointsCount; index += 1) {
        const angle = ((index * 2) / (pointsCount * 2)) * Math.PI * 2
        outerPoints.push([Math.cos(angle) * outerRadius, Math.sin(angle) * outerRadius, 0])
      }
      return createCurveGeometry(`${node.name} Outer`, [{ points: outerPoints, cyclic: true }])
    }

    const points: Vec3[] = []
    const steps = pointsCount * 2 * resolution
    for (let step = 0; step < steps; step += 1) {
      const t = step / steps
      const wave = Math.cos(t * pointsCount * Math.PI * 2)
      const radius = outerRadius + (innerRadius - outerRadius) * (wave + 1) * 0.5
      const angle = t * Math.PI * 2 + twist * t
      points.push([Math.cos(angle) * radius, Math.sin(angle) * radius, 0])
    }
    return createCurveGeometry(`${node.name} Star`, [{ points, cyclic: true }])
  })

  register("CURVE_SAMPLE", (ctx, node, socketId) => {
    void readGeometry(ctx, node, "Curve")
    const allSplines = Boolean(readInput(node, "All Splines")?.value)
    const factorOrLength = readFloatField(ctx, node, socketId === "Length" ? "Length" : "Factor")
    void allSplines

    const sampleCache = new WeakMap<GeoState, Map<string, SampledPoint[]>>()

    const samplePoints = (context: Parameters<AnyField["evaluate"]>[1]) => {
      const state = context.state
      if (!state || state.kind !== "curve") {
        return []
      }
      return (
        cachedStateValue(sampleCache, context, "samples", (target) => {
          const samples: SampledPoint[] = []
          splinePointVectors(target).forEach((points, splineIndex) => {
            const cyclic = target.curves?.[splineIndex]?.cyclic ?? false
            if (points.length < 2) {
              return
            }
            const threeCurve = toThreeCurve(points, cyclic)
            const lengthMode = node.data_type === "LENGTH"
            const divisions = Math.max(1, points.length * 4)
            for (let division = 0; division <= divisions; division += 1) {
              const t = division / divisions
              const point = threeCurve.getPointAt(clamp01(t))
              const tangent = threeCurve.getTangentAt(clamp01(t))
              samples.push({
                position: [point.x, point.y, point.z],
                tangent: [tangent.x, tangent.y, tangent.z],
                length: threeCurve.getLength() * t,
                factor: t,
                splineIndex,
              })
            }
            void lengthMode
          })
          return samples
        }) ?? []
      )
    }

    const pickSample = (value: number, useLength: boolean, samples: SampledPoint[]) => {
      if (samples.length === 0) {
        return null
      }
      const totalLength = samples.at(-1)?.length ?? 0
      const target = useLength ? value : value * totalLength
      let best = samples[0]
      let bestDistance = Infinity
      for (const candidate of samples) {
        const position = useLength ? candidate.length : candidate.factor * totalLength
        const delta = Math.abs(position - target)
        if (delta < bestDistance) {
          bestDistance = delta
          best = candidate
        }
      }
      return best
    }

    switch (socketId) {
      case "Position":
        return createField("Curve Sample Position", "vec3", (index, context) => {
          const samples = samplePoints(context)
          const value = Number(factorOrLength.evaluate(index, context))
          return pickSample(value, node.data_type === "LENGTH", samples)?.position ?? ([0, 0, 0] as Vec3)
        })
      case "Tangent":
        return createField("Curve Sample Tangent", "vec3", (index, context) => {
          const samples = samplePoints(context)
          const value = Number(factorOrLength.evaluate(index, context))
          return pickSample(value, node.data_type === "LENGTH", samples)?.tangent ?? ([0, 0, 1] as Vec3)
        })
      default:
        return createField("Curve Sample Index", "float", (index, context) => {
          const samples = samplePoints(context)
          const value = Number(factorOrLength.evaluate(index, context))
          const picked = pickSample(value, node.data_type === "LENGTH", samples)
          return picked ? samples.indexOf(picked) : 0
        })
    }
  })

  register("CURVE_SPLINE_TYPE", (ctx, node) => {
    const curve = readGeometry(ctx, node, "Curve")
    const splineType = String(node.mode ?? node.custom1 ?? "BEZIER")
    const converted = resampleCurve(
      curve,
      "COUNT",
      12,
      1,
      true,
    )
    converted.label = `${curve.label} ${splineType}`
    void ctx
    return converted
  })

  register("CURVE_SUBDIVIDE", (ctx, node) => {
    const curve = readGeometry(ctx, node, "Curve")
    const cutsField = readFloatField(ctx, node, "Cuts")
    const splines = splinePointVectors(curve)

    const subdivided = splines.map((points, splineIndex) => {
      const spline = curve.curves?.[splineIndex]
      const output: Vec3[] = []
      const segmentCount = spline?.cyclic ? points.length : points.length - 1
      for (let segment = 0; segment < segmentCount; segment += 1) {
        const a = points[segment % points.length]
        const b = points[(segment + 1) % points.length]
        output.push(a)
        const cuts = Math.max(
          0,
          Math.round(Number(cutsField.evaluate(spline!.start + segment, { state: curve, domain: "point" }))),
        )
        for (let cut = 1; cut <= cuts; cut += 1) {
          output.push(mix(a, b, cut / (cuts + 1)))
        }
      }
      if (!spline?.cyclic && points.length > 0) {
        output.push(points.at(-1) as Vec3)
      }
      return output
    })

    return createCurveGeometry(
      `${curve.label} Subdivided`,
      subdivided.map((points, index) => ({
        points,
        cyclic: curve.curves?.[index]?.cyclic ?? false,
      })),
    )
  })

  register("CURVE_TO_POINTS", (ctx, node) => {
    const curve = readGeometry(ctx, node, "Curve")
    const count = Math.max(
      2,
      Math.round(readFloatField(ctx, node, "Count").evaluate(0, emptyFieldContext())),
    )
    const resampled = resampleCurve(curve, "COUNT", count, 1, true)
    const pointCount = resampled.domains.point.count
    const positions = new Float32Array(pointCount * 3)
    const radii = new Float32Array(pointCount)
    const sourcePositions = resampled.domains.point.attributes.position
    const radiusSource = resampled.domains.point.attributes.radius

    for (let index = 0; index < pointCount; index += 1) {
      const position = readAttributeValue(sourcePositions, index) as Vec3
      positions.set(position, index * 3)
      radii[index] = Number(radiusSource?.data[index] ?? 0.05)
    }

    const result = createPointsGeometry(`${resampled.label} Points`, pointCount, positions, radii)
    const tangents = ensureAttribute(result, "point", "tangent", "vec3")
    const normals = ensureAttribute(result, "point", "normal", "vec3")
    for (let index = 0; index < pointCount; index += 1) {
      const info = splineAt(resampled, index)
      const prev = readAttributeValue(sourcePositions, Math.max(info.absoluteStart, index - 1)) as Vec3
      const next = readAttributeValue(
        sourcePositions,
        Math.min(index + 1, info.absoluteStart + info.count - 1),
      ) as Vec3
      const tangent = normalize(sub(next, prev))
      writeAttributeValue(tangents, index, tangent)
      writeAttributeValue(normals, index, [tangent[1], -tangent[0], tangent[2]])
    }
    return result
  })

  register("OFFSET_POINT_IN_CURVE", (ctx, node, socketId) => {
    const curve = readGeometry(ctx, node, "Curve")
    const pointIndexField = readFloatField(ctx, node, "Point Index")
    const offsetField = readFloatField(ctx, node, "Offset")
    const count = curve.domains.point.count

    const computeTarget = (index: number, context: Parameters<AnyField["evaluate"]>[1]) => {
      const source = Math.round(Number(pointIndexField.evaluate(index, context)))
      const offset = Math.round(Number(offsetField.evaluate(index, context)))
      const info = splineAt(curve, clamp01(source < 0 ? 0 : Math.min(source, count - 1)))
      const localTarget = info.localIndex + offset
      if (info.cyclic) {
        return {
          valid: true,
          index: info.absoluteStart + ((localTarget % info.count) + info.count) % info.count,
        }
      }
      return {
        valid: localTarget >= 0 && localTarget < info.count,
        index: info.absoluteStart + clamp01(localTarget < 0 ? 0 : Math.min(localTarget, info.count - 1)),
      }
    }

    if (socketId === "Is Valid Offset") {
      return createField("Offset Valid", "bool", (index, context) => computeTarget(index, context).valid)
    }
    return createField("Offset Point Index", "float", (index, context) => computeTarget(index, context).index)
  })

  register("INTERPOLATE_CURVES", (ctx, node) => {
    const guides = readGeometry(ctx, node, "Guide Curves")
    const curves = readGeometry(ctx, node, "Curves")
    if (guides.kind !== "curve" || curves.kind !== "curve") {
      return curves
    }

    const guideSamples = splinePointVectors(guides)
    const flatGuides = guideSamples.flat()
    const resultSplines = splinePointVectors(curves).map((points) =>
      points.map((point) => nearestPoint(flatGuides, point)),
    )

    return createCurveGeometry(
      `${curves.label} Interpolated`,
      resultSplines.map((points, index) => ({
        points,
        cyclic: curves.curves?.[index]?.cyclic ?? false,
      })),
    )
  })

  register("DEFORM_CURVES_ON_SURFACE", (ctx, node) => {
    const surface = readGeometry(ctx, node, "Surface")
    const curves = readGeometry(ctx, node, "Curves")
    if (surface.kind !== "mesh" || curves.kind !== "curve") {
      return curves
    }

    const surfacePositions = surface.domains.point.attributes.position
    const deformed = splinePointVectors(curves).map((points) =>
      points.map((point) => {
        let closest = point
        let bestDistance = Infinity
        const sampleCount = Math.min(surface.domains.point.count, 4096)
        const stride = Math.max(1, Math.floor(surface.domains.point.count / sampleCount))
        for (let index = 0; index < surface.domains.point.count; index += stride) {
          const candidate = readAttributeValue(surfacePositions, index) as Vec3
          const distance = distanceBetween(candidate, point)
          if (distance < bestDistance) {
            bestDistance = distance
            closest = candidate
          }
        }
        return closest
      }),
    )

    void node
    return createCurveGeometry(
      `${curves.label} Deformed`,
      deformed.map((points, index) => ({
        points,
        cyclic: curves.curves?.[index]?.cyclic ?? false,
      })),
    )
  })

  register("CURVES_TO_GREASE_PENCIL", (ctx, node) => {
    const curves = readGeometry(ctx, node, "Curves")
    const result = cloneGeoState(curves)
    result.metadata.name = `${node.name} GreasePencil`
    void ctx
    return result
  })

  register("GREASE_PENCIL_TO_CURVES", (ctx, node) => {
    const pencil = readGeometry(ctx, node, "Grease Pencil")
    const result = cloneGeoState(pencil)
    result.metadata.name = `${node.name} Curves`
    void ctx
    return result
  })

  register("MERGE_LAYERS", (ctx, node) => {
    const pencil = readGeometry(ctx, node, "Grease Pencil")
    const selection = evaluateSplineFieldArray(readBoolField(ctx, node, "Selection"), pencil).map(Boolean)
    const groups = evaluateSplineFieldArray(readFloatField(ctx, node, "Group ID"), pencil).map((value) =>
      Math.round(Number(value)),
    )
    const splines = splinePointVectors(pencil).filter((_, index) => selection[index])
    void groups
    void node
    return createCurveGeometry(`${pencil.label} Merged`, splines.map((points, index) => ({
      points,
      cyclic: pencil.curves?.[index]?.cyclic ?? false,
    })))
  })

  register(["SET_GREASE_PENCIL_COLOR", "SET_GREASE_PENCIL_DEPTH_MODE", "SET_GREASE_PENCIL_SOFTNESS"], (ctx, node) => {
    const inputName = node.inputs.find((input) => input.type === "GEOMETRY")?.name ?? "Grease Pencil"
    const pencil = readGeometry(ctx, node, inputName)
    void node
    return cloneGeoState(pencil)
  })

  register("OFFSET_CORNER_IN_FACE", (ctx, node, socketId) => {
    if (socketId !== undefined) {
      // Legacy handler already covers this node; registry entry only for completeness.
    }
    const cornerIndex = readFloatField(ctx, node, "Corner Index")
    const offset = readFloatField(ctx, node, "Offset")
    return createField("Corner Offset", "float", (index, context) => {
      const corner = Math.round(Number(cornerIndex.evaluate(index, context)))
      const shift = Math.round(Number(offset.evaluate(index, context)))
      const state = context.state
      if (!state || !state.topology) {
        return corner
      }
      const faceOffsets = state.topology.faceOffsets
      for (let faceIndex = 0; faceIndex < faceOffsets.length; faceIndex += 1) {
        const start = faceOffsets[faceIndex] ?? 0
        const end =
          faceIndex + 1 < faceOffsets.length
            ? faceOffsets[faceIndex + 1]
            : state.topology.cornerPointIndices.length
        if (corner >= start && corner < end) {
          const size = Math.max(1, end - start)
          return start + ((((corner - start + shift) % size) + size) % size)
        }
      }
      return corner
    })
  })
}

interface SplineInfo {
  splineIndex: number
  localIndex: number
  absoluteStart: number
  count: number
  cyclic: boolean
}

function splineAt(state: GeoState, pointIndex: number): SplineInfo {
  const curves = state.curves ?? []
  for (let splineIndex = 0; splineIndex < curves.length; splineIndex += 1) {
    const spline = curves[splineIndex]
    if (pointIndex >= spline.start && pointIndex < spline.start + spline.count) {
      return {
        splineIndex,
        localIndex: pointIndex - spline.start,
        absoluteStart: spline.start,
        count: spline.count,
        cyclic: spline.cyclic,
      }
    }
  }
  const fallback = curves[0]
  return {
    splineIndex: 0,
    localIndex: pointIndex,
    absoluteStart: fallback?.start ?? 0,
    count: fallback?.count ?? state.domains.point.count,
    cyclic: fallback?.cyclic ?? false,
  }
}

interface SampledPoint {
  position: Vec3
  tangent: Vec3
  length: number
  factor: number
  splineIndex: number
}

const clamp01 = (value: number) => Math.min(1, Math.max(0, value))

const sub = (a: Vec3, b: Vec3): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
const add = (a: Vec3, b: Vec3): Vec3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
const scale = (a: Vec3, factor: number): Vec3 => [a[0] * factor, a[1] * factor, a[2] * factor]
const mix = (a: Vec3, b: Vec3, t: number): Vec3 => add(scale(a, 1 - t), scale(b, t))
const distanceBetween = (a: Vec3, b: Vec3) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2])

function normalize(value: Vec3): Vec3 {
  const length = Math.hypot(value[0], value[1], value[2]) || 1
  return [value[0] / length, value[1] / length, value[2] / length]
}

function cubicBezier(p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3, t: number): Vec3 {
  const invT = 1 - t
  const a = scale(p0, invT ** 3)
  const b = scale(p1, 3 * invT ** 2 * t)
  const c = scale(p2, 3 * invT * t ** 2)
  const d = scale(p3, t ** 3)
  return [a[0] + b[0] + c[0] + d[0], a[1] + b[1] + c[1] + d[1], a[2] + b[2] + c[2] + d[2]]
}

function circumcenterOf(a: Vec3, b: Vec3, c: Vec3): Vec3 | null {
  const ab = sub(b, a)
  const ac = sub(c, a)
  const cross = [
    ab[1] * ac[2] - ab[2] * ac[1],
    ab[2] * ac[0] - ab[0] * ac[2],
    ab[0] * ac[1] - ab[1] * ac[0],
  ]
  const denominator = cross[0] ** 2 + cross[1] ** 2 + cross[2] ** 2
  if (denominator < 1e-12) {
    return null
  }
  const d = 2 * denominator
  const alpha =
    (ac[0] ** 2 + ac[1] ** 2 + ac[2] ** 2) *
      (ab[0] ** 2 + ab[1] ** 2 + ab[2] ** 2 -
        (ab[0] * ac[0] + ab[1] * ac[1] + ab[2] * ac[2])) +
    (ab[0] ** 2 + ab[1] ** 2 + ab[2] ** 2) * (ac[0] ** 2 + ac[1] ** 2 + ac[2] ** 2)
  void alpha
  const abLen = ab[0] ** 2 + ab[1] ** 2 + ab[2] ** 2
  const acLen = ac[0] ** 2 + ac[1] ** 2 + ac[2] ** 2
  return [
    a[0] + (acLen * (ab[1] * cross[2] - ab[2] * cross[1]) + abLen * (cross[1] * ac[0] - cross[0] * ac[1])) / d,
    a[1] + (acLen * (ab[2] * cross[0] - ab[0] * cross[2]) + abLen * (cross[2] * ac[1] - cross[1] * ac[2])) / d,
    a[2] + (acLen * (ab[0] * cross[1] - ab[1] * cross[0]) + abLen * (cross[0] * ac[2] - cross[2] * ac[0])) / d,
  ]
}

function normalOfTriangle(a: Vec3, b: Vec3, c: Vec3): Vec3 | null {
  const ab = sub(b, a)
  const ac = sub(c, a)
  const cross = [
    ab[1] * ac[2] - ab[2] * ac[1],
    ab[2] * ac[0] - ab[0] * ac[2],
    ab[0] * ac[1] - ab[1] * ac[0],
  ]
  const length = Math.hypot(cross[0], cross[1], cross[2])
  if (length < 1e-12) {
    return null
  }
  return [cross[0] / length, cross[1] / length, cross[2] / length]
}

function nearestPoint(points: Vec3[], target: Vec3): Vec3 {
  let best = points[0] ?? target
  let bestDistance = Infinity
  for (const candidate of points) {
    const distance = distanceBetween(candidate, target)
    if (distance < bestDistance) {
      bestDistance = distance
      best = candidate
    }
  }
  return best
}
