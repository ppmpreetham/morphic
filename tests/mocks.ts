import { vi } from "vitest"

/**
 * three-mesh-bvh's ESM build has a self-import cycle that crashes under Node
 * (ObjectBVH extends a binding that has not been initialized). The runtime only
 * needs closest-point and raycast queries, so tests get a minimal deterministic
 * stand-in instead.
 */
class MockBVH {
  constructor(_geometry?: unknown) {
    void _geometry
  }

  closestPointToPoint() {
    return null
  }

  raycastFirst() {
    return null
  }

  raycast() {
    return []
  }
}

vi.mock("three-mesh-bvh", () => ({
  MeshBVH: MockBVH,
  BVH: class {},
  INTERSECTED: 1,
  NOT_INTERSECTED: 2,
  acceleratedRaycast: () => undefined,
  computeBoundsTree: () => undefined,
  disposeBoundsTree: () => undefined,
}))

vi.mock("three-bvh-csg", () => {
  class Brush {
    geometry: unknown
    constructor(geometry?: unknown) {
      this.geometry = geometry
    }
    updateMatrixWorld() {}
  }
  class Evaluator {
    evaluate(brushA: Brush) {
      return brushA
    }
  }
  const ADDITION = "addition"
  const SUBTRACTION = "subtraction"
  const INTERSECTION = "intersection"
  const DIFFERENCE = "difference"
  return { Brush, Evaluator, ADDITION, SUBTRACTION, INTERSECTION, DIFFERENCE }
})
