import { registerAttributeNodes } from "./attributeNodes"
import { registerCurveNodes } from "./curveNodes"
import { registerFunctionNodes } from "./functionNodes"
import { registerGridNodes } from "./gridNodes"
import { registerInstanceNodes } from "./instanceNodes"
import { registerIoNodes, registerIoOverrides } from "./ioNodes"
import { registerMathNodes } from "./mathNodes"
import { registerMeshNodes } from "./meshNodes"
import { registerMeshTopologyNodes } from "./meshTopologyNodes"
import { registerSamplingNodes } from "./samplingNodes"
import { registerTextureNodes } from "./textureNodes"

let registered = false

/**
 * Registration is first-wins (see registry.ts). Each node type must be registered by
 * exactly one family module; replace an old registration in place rather than adding
 * a second one elsewhere.
 */
export function registerAllNodes() {
  if (registered) {
    return
  }
  registered = true

  // Grease pencil, image and layer-selection nodes (owned by ioNodes) replace older entries.
  registerIoOverrides()
  registerMathNodes()
  registerTextureNodes()
  registerFunctionNodes()
  registerAttributeNodes()
  registerSamplingNodes()
  registerMeshTopologyNodes()
  registerCurveNodes()
  registerMeshNodes()
  registerInstanceNodes()
  registerIoNodes()
  registerGridNodes()
}
