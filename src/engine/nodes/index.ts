import { registerAttributeNodes } from "./attributeNodes"
import { registerCurveNodes } from "./curveNodes"
import { registerGridNodes } from "./gridNodes"
import { registerInstanceNodes } from "./instanceNodes"
import { registerIoNodes } from "./ioNodes"
import { registerMeshNodes } from "./meshNodes"
import { registerMeshTopologyNodes } from "./meshTopologyNodes"
import { registerSamplingNodes } from "./samplingNodes"

let registered = false

export function registerAllNodes() {
  if (registered) {
    return
  }
  registered = true

  registerAttributeNodes()
  registerCurveNodes()
  registerGridNodes()
  registerInstanceNodes()
  registerIoNodes()
  registerMeshNodes()
  registerMeshTopologyNodes()
  registerSamplingNodes()
}