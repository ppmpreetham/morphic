import { describe, expect, it } from "vitest"
import { compareSummaries, evaluateGolden, loadGoldenCases } from "./parityHelpers"

const cases = loadGoldenCases()

describe.skipIf(cases.length === 0)("blender parity", () => {
  for (const { file, testCase } of cases) {
    it(`${testCase.name} (${file})`, () => {
      const { result, summary } = evaluateGolden(testCase)
      const unsupported = result.unsupportedNodes.map((node) => node.type)
      const problems = compareSummaries(summary, testCase.expected, testCase.tolerance ?? {})
      if (unsupported.length > 0) {
        problems.unshift(`unsupported nodes: ${unsupported.join(", ")}`)
      }
      expect(problems, problems.join("\n")).toEqual([])
    })
  }
})
