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
import { buildPreviewPackets, reconcilePreviewPackets, type PreviewPacket } from "../engine/preview"
import type { BlenderNodeTree, GeoState, Vec3 } from "../engine/types"

interface EngineCanvasProps {
  animatePreview?: boolean
  geometry: GeoState
  geometryInput?: GeoState
  nodeTrees?: BlenderNodeTree[]
  onRuntimeInputsChange?: (inputs: EngineCanvasRuntimeInputs) => void
  tree?: BlenderNodeTree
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

const defaultRuntimeInputs: EngineCanvasRuntimeInputs = {
  timeSeconds: 0,
  frame: 0,
  activeCamera: {
    location: [8, 7, 10],
    rotation: [0, 0, 0],
    scale: [1, 1, 1],
    matrix: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 8, 7, 10, 1],
  },
  mousePosition: { x: 0, y: 0, regionWidth: 1, regionHeight: 1 },
  mouseRay: { origin: [8, 7, 10], direction: [-0.52, -0.4, -0.75] },
  viewport: {
    projection: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
    view: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
    isOrthographic: false,
  },
}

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
        color: "#d8ceb7",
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
  return (
    <SceneErrorBoundary>
      <group>
        {packets.map((packet) => (
          <PacketView key={`${packet.kind}:${packet.key}`} packet={packet} />
        ))}
      </group>
    </SceneErrorBoundary>
  )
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
}: EngineCanvasProps) {
  const supportsWebGpu = typeof navigator !== "undefined" && "gpu" in navigator

  // Static (non-animated) previews evaluate synchronously and cheaply; only the
  // animated probe path opts into the WebGPU prepare phase.
  const staticPreviewGeometry = useMemo(() => {
    if (!tree || !geometryInput || animatePreview) {
      return geometry
    }
    try {
      return executeNodeTree(tree, {
        geometryInput,
        nodeTrees,
        timeSeconds: defaultRuntimeInputs.timeSeconds,
        frame: defaultRuntimeInputs.frame,
        activeCamera: defaultRuntimeInputs.activeCamera,
        selfObject: { geometry: geometryInput },
        isViewport: true,
        mousePosition: defaultRuntimeInputs.mousePosition,
        mouseRay: defaultRuntimeInputs.mouseRay,
        viewport: defaultRuntimeInputs.viewport,
      }).geometry
    } catch (error) {
      console.error("[Morphic] initial evaluation failed", error)
      return geometry
    }
  }, [animatePreview, geometry, geometryInput, nodeTrees, tree])

  const staticPackets = useMemo(() => buildPreviewPackets(staticPreviewGeometry), [
    staticPreviewGeometry,
  ])

  useEffect(
    () => () => {
      staticPackets.forEach((packet) => packet.geometry.dispose())
    },
    [staticPackets],
  )

  // Animated frames reconcile into the previous frame's GPU buffers. The store
  // lives in a ref that is only touched from callbacks, never during render.
  const animatedPacketsRef = useRef<PreviewPacket[]>([])
  const [animatedPreview, setAnimatedPreview] = useState<{
    packets: PreviewPacket[]
    seed: GeoState
  } | null>(null)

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

  return (
    <div className="engine-canvas">
      <Canvas
        dpr={[1, 1.75]}
        frameloop={animatePreview ? "always" : "demand"}
        camera={{ position: [8, 7, 10], fov: 42 }}
        gl={
          supportsWebGpu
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
          scene.background = new THREE.Color("#10161b")
          scene.fog = new THREE.Fog("#10161b", 10, 24)
          gl.toneMapping = THREE.ACESFilmicToneMapping
        }}
      >
        <SceneErrorBoundary>
          <ambientLight intensity={0.68} />
          <directionalLight position={[8, 10, 6]} intensity={1.85} />
          <pointLight position={[-6, 4, -5]} intensity={5.5} color="#f29d52" />
          <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, -1.45, 0]}>
            <circleGeometry args={[18, 48]} />
            <meshStandardMaterial color="#131b20" roughness={0.98} metalness={0.02} />
          </mesh>
          <gridHelper args={[30, 30, "#41515f", "#1d2b36"]} position={[0, -1.44, 0]} />
          <PreviewRig packets={previewPackets} />
          <RuntimeInputProbe
            animatePreview={animatePreview}
            geometryInput={geometryInput}
            nodeTrees={nodeTrees}
            onPreviewGeometryChange={handleAnimatedGeometry}
            onRuntimeInputsChange={onRuntimeInputsChange}
            tree={tree}
          />
          <OrbitControls
            enableDamping
            dampingFactor={0.08}
            maxPolarAngle={Math.PI / 2.05}
            makeDefault
          />
        </SceneErrorBoundary>
      </Canvas>
    </div>
  )
}
