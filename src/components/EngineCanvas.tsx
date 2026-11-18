import { Canvas, useFrame, useThree } from "@react-three/fiber"
import {
  Component,
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from "react"
import * as THREE from "three"
import { OrbitControls } from "@react-three/drei"
import { executeNodeTree, executeNodeTreeWithGpu } from "../engine/graph"
import { useWebGpuAdapter } from "./useWebGpuAdapter"
import { buildPreviewPackets, reconcilePreviewPackets, type PreviewPacket } from "../engine/preview"
import type { BlenderNodeTree, GeoState, Vec3 } from "../engine/types"

interface EngineCanvasProps {
  animatePreview?: boolean
  geometry: GeoState
  geometryInput?: GeoState
  nodeTrees?: BlenderNodeTree[]
  onRuntimeInputsChange?: (inputs: EngineCanvasRuntimeInputs) => void
  tree?: BlenderNodeTree
  /** The camera re-frames the result only when this changes (new tree or document). */
  frameKey?: string
}

export interface EngineCanvasRuntimeInputs {
  timeSeconds: number
  frame: number
  activeCamera: {
    location: Vec3
    rotation: Vec3
    scale: Vec3
    matrix: number[]
  }
  mousePosition: {
    x: number
    y: number
    regionWidth: number
    regionHeight: number
  }
  mouseRay: {
    origin: Vec3
    direction: Vec3
  }
  viewport: {
    projection: number[]
    view: number[]
    isOrthographic: boolean
  }
}

const previewFps = 24
const uiFps = 4

class SceneErrorBoundary extends Component<{ children: ReactNode }, { error: Error | null }> {
  state = { error: null as Error | null }

  static getDerivedStateFromError(error: Error) {
    return { error }
  }

  componentDidCatch(error: Error) {
    console.error("[Morphic] preview scene crashed:", error)
  }

  render() {
    if (this.state.error) {
      return (
        <group>
          <mesh position={[0, 1.2, 0]}>
            <boxGeometry args={[0.6, 0.6, 0.6]} />
            <meshStandardMaterial color="#e05555" />
          </mesh>
        </group>
      )
    }
    return this.props.children
  }
}

function PreviewMaterial() {
  const material = useMemo(
    () =>
      new THREE.MeshStandardMaterial({
        color: "#cfcac2",
        metalness: 0.08,
        roughness: 0.48,
        side: THREE.DoubleSide,
        shadowSide: THREE.DoubleSide,
      }),
    [],
  )

  useEffect(() => () => material.dispose(), [material])

  return <primitive object={material} attach="material" />
}

const pointsMaterial = (
  <pointsMaterial size={0.12} color="#f7c873" sizeAttenuation />
)
const lineMaterial = <lineBasicMaterial color="#9fd9ff" linewidth={2} />

function InstancedPacketMesh({
  geometry,
  matrices,
}: {
  geometry: THREE.BufferGeometry
  matrices: THREE.Matrix4[]
}) {
  const ref = useRef<THREE.InstancedMesh>(null)

  useLayoutEffect(() => {
    const mesh = ref.current
    if (!mesh) {
      return
    }

    matrices.forEach((matrix, index) => {
      mesh.setMatrixAt(index, matrix)
    })
    mesh.count = matrices.length
    mesh.instanceMatrix.needsUpdate = true
    mesh.computeBoundingSphere()
  }, [matrices, geometry])

  return (
    <instancedMesh ref={ref} args={[geometry, undefined, Math.max(1, matrices.length)]}>
      <PreviewMaterial />
    </instancedMesh>
  )
}

function PacketView({ packet }: { packet: PreviewPacket }) {
  if (packet.kind === "instancedMesh") {
    return (
      <InstancedPacketMesh key={packet.key} geometry={packet.geometry} matrices={packet.matrices ?? []} />
    )
  }

  if (packet.kind === "points") {
    return (
      <points key={packet.key} geometry={packet.geometry}>
        {pointsMaterial}
      </points>
    )
  }

  if (packet.kind === "line") {
    return (
      <lineSegments key={packet.key} geometry={packet.geometry}>
        {lineMaterial}
      </lineSegments>
    )
  }

  return (
    <mesh key={packet.key} geometry={packet.geometry}>
      <PreviewMaterial />
    </mesh>
  )
}

function PreviewRig({ packets }: { packets: PreviewPacket[] }) {
  // The engine works in Blender coordinates (Z up); three.js is Y up.
  return (
    <SceneErrorBoundary>
      <group rotation={[-Math.PI / 2, 0, 0]}>
        {packets.map((packet) => (
          <PacketView key={`${packet.kind}:${packet.key}`} packet={packet} />
        ))}
      </group>
    </SceneErrorBoundary>
  )
}

/** Blender-style floor: a fading grid plus red X and green Y axis lines. */
function ViewportGrid() {
  const axes = useMemo(() => {
    const geometry = new THREE.BufferGeometry()
    // Blender X -> three X (red); Blender Y -> three -Z (green).
    geometry.setAttribute(
      "position",
      new THREE.Float32BufferAttribute([-20, 0, 0, 20, 0, 0, 0, 0, 20, 0, 0, -20], 3),
    )
    geometry.setAttribute(
      "color",
      new THREE.Float32BufferAttribute(
        [0.86, 0.29, 0.33, 0.86, 0.29, 0.33, 0.47, 0.71, 0.27, 0.47, 0.71, 0.27],
        3,
      ),
    )
    return geometry
  }, [])
  useEffect(() => () => axes.dispose(), [axes])

  return (
    <group position={[0, -0.002, 0]}>
      <gridHelper args={[40, 40, "#33363b", "#2b2e32"]} />
      <gridHelper args={[40, 4, "#40444a", "#40444a"]} position={[0, 0.0005, 0]} />
      <lineSegments geometry={axes} position={[0, 0.001, 0]}>
        <lineBasicMaterial vertexColors transparent opacity={0.8} />
      </lineSegments>
    </group>
  )
}

/**
 * Frames the camera on the result once per `frameKey` (a new tree or document), so tweaking
 * parameters doesn't move the camera.
 */
function FrameOnChange({ packets, frameKey }: { packets: PreviewPacket[]; frameKey: string }) {
  const get = useThree((state) => state.get)
  const framedKey = useRef<string | null>(null)

  useEffect(() => {
    if (framedKey.current === frameKey) return
    const { camera, invalidate } = get()
    const controls = get().controls as unknown as { target: THREE.Vector3; update(): void } | null
    const box = new THREE.Box3()
    for (const packet of packets) {
      packet.geometry.computeBoundingBox()
      const local = packet.geometry.boundingBox
      if (!local) continue
      if (packet.matrices?.length) {
        for (const matrix of packet.matrices) box.union(local.clone().applyMatrix4(matrix))
      } else {
        box.union(local)
      }
    }
    if (box.isEmpty()) return
    framedKey.current = frameKey
    // Same Z-up -> Y-up rotation the PreviewRig applies.
    box.applyMatrix4(new THREE.Matrix4().makeRotationX(-Math.PI / 2))
    const center = box.getCenter(new THREE.Vector3())
    const radius = Math.max(box.getSize(new THREE.Vector3()).length() / 2, 0.5)
    const perspective = camera as THREE.PerspectiveCamera
    const verticalFov = THREE.MathUtils.degToRad(perspective.fov ?? 42)
    // On portrait screens the horizontal field of view is the limiting one.
    const horizontalFov = 2 * Math.atan(Math.tan(verticalFov / 2) * (perspective.aspect || 1))
    const fov = Math.min(verticalFov, horizontalFov)
    const distance = (radius / Math.sin(fov / 2)) * 0.95
    const direction = new THREE.Vector3(0.7, 0.48, 0.82).normalize()
    camera.position.copy(center).addScaledVector(direction, distance)
    camera.near = Math.max(distance / 1000, 0.01)
    camera.far = distance * 100
    camera.updateProjectionMatrix()
    if (controls) {
      controls.target.copy(center)
      controls.update()
    } else {
      camera.lookAt(center)
    }
    invalidate()
  }, [packets, frameKey, get])

  return null
}

/** Cheap change detection so idle scenes skip re-evaluation entirely. */
function inputsSignature(inputs: EngineCanvasRuntimeInputs): string {
  const camera = inputs.activeCamera.matrix
  return [
    Math.round(inputs.timeSeconds * 1000),
    Math.round(inputs.frame * 100),
    Math.round(camera[12] * 100),
    Math.round(camera[13] * 100),
    Math.round(camera[14] * 100),
    Math.round(inputs.mousePosition.x),
    Math.round(inputs.mousePosition.y),
  ].join("|")
}

function RuntimeInputProbe({
  animatePreview,
  geometryInput,
  nodeTrees,
  onPreviewGeometryChange,
  onRuntimeInputsChange,
  tree,
}: Pick<
  EngineCanvasProps,
  "animatePreview" | "geometryInput" | "nodeTrees" | "onRuntimeInputsChange" | "tree"
> & {
  onPreviewGeometryChange: (geometry: GeoState) => void
}) {
  const camera = useThree((state) => state.camera)
  const pointer = useThree((state) => state.pointer)
  const size = useThree((state) => state.size)
  const raycasterRef = useRef(new THREE.Raycaster())
  const startTimeRef = useRef<number | null>(null)
  const lastPreviewUpdateRef = useRef(0)
  const lastUiUpdateRef = useRef(0)
  const lastSignatureRef = useRef("")
  const inFlightRef = useRef(false)

  useEffect(() => {
    startTimeRef.current = performance.now()
  }, [])

  useFrame(() => {
    if (!animatePreview || !tree || !geometryInput) {
      return
    }

    const now = performance.now()
    camera.updateMatrixWorld()
    raycasterRef.current.setFromCamera(pointer, camera)

    const position = new THREE.Vector3()
    const quaternion = new THREE.Quaternion()
    const scale = new THREE.Vector3()
    camera.matrixWorld.decompose(position, quaternion, scale)
    const rotation = new THREE.Euler().setFromQuaternion(quaternion, "XYZ")
    const startedAt = startTimeRef.current ?? now
    const seconds = (now - startedAt) / 1000

    const runtimeInputs: EngineCanvasRuntimeInputs = {
      timeSeconds: seconds,
      frame: seconds * 24,
      activeCamera: {
        location: [position.x, position.y, position.z],
        rotation: [rotation.x, rotation.y, rotation.z],
        scale: [scale.x, scale.y, scale.z],
        matrix: camera.matrixWorld.elements.slice(),
      },
      mousePosition: {
        x: (pointer.x + 1) * 0.5 * size.width,
        y: (1 - pointer.y) * 0.5 * size.height,
        regionWidth: size.width,
        regionHeight: size.height,
      },
      mouseRay: {
        origin: [
          raycasterRef.current.ray.origin.x,
          raycasterRef.current.ray.origin.y,
          raycasterRef.current.ray.origin.z,
        ],
        direction: [
          raycasterRef.current.ray.direction.x,
          raycasterRef.current.ray.direction.y,
          raycasterRef.current.ray.direction.z,
        ],
      },
      viewport: {
        projection: camera.projectionMatrix.elements.slice(),
        view: camera.matrixWorldInverse.elements.slice(),
        isOrthographic: "isOrthographicCamera" in camera && camera.isOrthographicCamera === true,
      },
    }

    if (onRuntimeInputsChange && now - lastUiUpdateRef.current >= 1000 / uiFps) {
      lastUiUpdateRef.current = now
      onRuntimeInputsChange(runtimeInputs)
    }

    const signature = inputsSignature(runtimeInputs)
    if (signature === lastSignatureRef.current || inFlightRef.current) {
      return
    }
    if (now - lastPreviewUpdateRef.current < 1000 / previewFps) {
      return
    }

    lastSignatureRef.current = signature
    lastPreviewUpdateRef.current = now
    inFlightRef.current = true

    const options = {
      geometryInput,
      nodeTrees,
      timeSeconds: runtimeInputs.timeSeconds,
      frame: runtimeInputs.frame,
      activeCamera: runtimeInputs.activeCamera,
      selfObject: { geometry: geometryInput },
      isViewport: true,
      mousePosition: runtimeInputs.mousePosition,
      mouseRay: runtimeInputs.mouseRay,
      viewport: runtimeInputs.viewport,
    }

    executeNodeTreeWithGpu(tree, options)
      .then((result) => onPreviewGeometryChange(result.geometry))
      .catch((error) => {
        console.error("[Morphic] animated evaluation failed; using CPU fallback", error)
        try {
          onPreviewGeometryChange(executeNodeTree(tree, options).geometry)
        } catch (fallbackError) {
          console.error("[Morphic] CPU fallback failed", fallbackError)
        }
      })
      .finally(() => {
        inFlightRef.current = false
      })
  })

  return null
}

export function EngineCanvas({
  animatePreview = false,
  geometry,
  geometryInput,
  nodeTrees,
  onRuntimeInputsChange,
  tree,
  frameKey = "",
}: EngineCanvasProps) {
  const webGpuAdapterAvailable = useWebGpuAdapter()

  // The caller already evaluated the tree for the static case; the animated probe
  // re-evaluates per frame with live inputs.
  const staticPreviewGeometry = geometry

  const staticPackets = useMemo(() => buildPreviewPackets(staticPreviewGeometry), [
    staticPreviewGeometry,
  ])

  useEffect(
    () => () => {
      staticPackets.forEach((packet) => packet.geometry.dispose())
    },
    [staticPackets],
  )

  // Release animated GPU buffers when animation stops or the canvas unmounts;
  // without this, every pause/switch leaked a frame's worth of vertex buffers.
  const animatedPacketsRef = useRef<PreviewPacket[]>([])
  const [animatedPreview, setAnimatedPreview] = useState<{
    packets: PreviewPacket[]
    seed: GeoState
  } | null>(null)

  useEffect(() => {
    if (animatePreview) {
      return
    }
    animatedPacketsRef.current.forEach((packet) => packet.geometry.dispose())
    animatedPacketsRef.current = []
  }, [animatePreview])
  useEffect(
    () => () => {
      animatedPacketsRef.current.forEach((packet) => packet.geometry.dispose())
      animatedPacketsRef.current = []
    },
    [],
  )

  const handleAnimatedGeometry = useCallback(
    (nextGeometry: GeoState) => {
      const nextPackets = reconcilePreviewPackets(animatedPacketsRef.current, nextGeometry)
      animatedPacketsRef.current = nextPackets
      setAnimatedPreview({ packets: nextPackets, seed: staticPreviewGeometry })
    },
    [staticPreviewGeometry],
  )

  const previewPackets =
    animatePreview && animatedPreview?.seed === staticPreviewGeometry
      ? animatedPreview.packets
      : staticPackets

  if (webGpuAdapterAvailable === null) {
    return <div className="engine-canvas" />
  }

  return (
    <div className="engine-canvas">
      <Canvas
        key={webGpuAdapterAvailable ? "webgpu" : "webgl"}
        dpr={[1, 1.75]}
        frameloop={animatePreview ? "always" : "demand"}
        camera={{ position: [8, 7, 10], fov: 42 }}
        gl={
          webGpuAdapterAvailable
            ? async (defaultProps) => {
                try {
                  const { WebGPURenderer } = await import("three/webgpu")
                  const renderer = new WebGPURenderer({
                    ...(defaultProps as ConstructorParameters<typeof WebGPURenderer>[0]),
                    antialias: true,
                    alpha: true,
                    powerPreference: "high-performance",
                  })
                  await renderer.init()
                  renderer.shadowMap.enabled = true
                  return renderer as unknown as THREE.WebGLRenderer
                } catch {
                  const renderer = new THREE.WebGLRenderer({
                    ...defaultProps,
                    antialias: true,
                    alpha: true,
                    powerPreference: "high-performance",
                  })
                  renderer.shadowMap.enabled = true
                  return renderer
                }
              }
            : undefined
        }
        onCreated={({ scene, gl }) => {
          // Transparent: the page paints the viewport backdrop behind the canvas.
          scene.background = null
          gl.toneMapping = THREE.ACESFilmicToneMapping
        }}
      >
        <SceneErrorBoundary>
          <hemisphereLight args={["#dfe6ee", "#2a2420", 0.9]} />
          <directionalLight position={[6, 12, 8]} intensity={1.9} />
          <directionalLight position={[-8, 4, -6]} intensity={0.55} color="#f0b27a" />
          <ViewportGrid />
          <PreviewRig packets={previewPackets} />
          <FrameOnChange frameKey={frameKey} packets={staticPackets} />
          <RuntimeInputProbe
            animatePreview={animatePreview}
            geometryInput={geometryInput}
            nodeTrees={nodeTrees}
            onPreviewGeometryChange={handleAnimatedGeometry}
            onRuntimeInputsChange={onRuntimeInputsChange}
            tree={tree}
          />
          <OrbitControls enableDamping dampingFactor={0.08} makeDefault />
        </SceneErrorBoundary>
      </Canvas>
    </div>
  )
}
