import { OrbitControls } from "@react-three/drei"
import { Canvas, useFrame, useThree } from "@react-three/fiber"
import * as t3 from "@typegpu/three"
import { useEffect, useLayoutEffect, useMemo, useRef } from "react"
import * as THREE from "three"
import { MeshStandardNodeMaterial } from "three/webgpu"
import { d } from "typegpu"
import { buildPreviewPackets } from "../engine/preview"
import type { GeoState, Vec3 } from "../engine/types"

interface EngineCanvasProps {
  geometry: GeoState
  onRuntimeInputsChange?: (inputs: EngineCanvasRuntimeInputs) => void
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

function PreviewMaterial() {
  const gl = useThree((state) => state.gl as THREE.WebGLRenderer & { backend?: unknown })
  const material = useMemo(() => {
    if ("backend" in gl) {
      const nodeMaterial = new MeshStandardNodeMaterial({
        metalness: 0.08,
        roughness: 0.34,
      })

      nodeMaterial.colorNode = t3.toTSL(() => {
        "use gpu"
        return d.vec4f(0.76, 0.71, 0.62, 1)
      }) as never
      nodeMaterial.side = THREE.DoubleSide
      nodeMaterial.shadowSide = THREE.DoubleSide

      return nodeMaterial
    }

    return new THREE.MeshStandardMaterial({
      color: "#d8ceb7",
      metalness: 0.08,
      roughness: 0.48,
      side: THREE.DoubleSide,
      shadowSide: THREE.DoubleSide,
    })
  }, [gl])

  useEffect(
    () => () => {
      material.dispose()
    },
    [material],
  )

  return <primitive object={material} attach="material" />
}

function InstancedPacketMesh({
  geometry,
  matrices,
}: {
  geometry: THREE.BufferGeometry
  matrices: THREE.Matrix4[]
}) {
  const ref = useRef<THREE.InstancedMesh>(null)

  useLayoutEffect(() => {
    if (!ref.current) {
      return
    }

    matrices.forEach((matrix, index) => {
      ref.current?.setMatrixAt(index, matrix)
    })

    ref.current.instanceMatrix.needsUpdate = true
  }, [matrices])

  return (
    <instancedMesh ref={ref} args={[geometry, undefined, matrices.length]} castShadow receiveShadow>
      <PreviewMaterial />
    </instancedMesh>
  )
}

function PreviewRig({ geometry }: EngineCanvasProps) {
  const packets = useMemo(() => buildPreviewPackets(geometry), [geometry])

  return (
    <group>
      {packets.map((packet) => {
        if (packet.kind === "instancedMesh") {
          return (
            <InstancedPacketMesh
              key={packet.key}
              geometry={packet.geometry}
              matrices={packet.matrices ?? []}
            />
          )
        }

        if (packet.kind === "points") {
          return (
            <points key={packet.key} geometry={packet.geometry}>
              <pointsMaterial size={0.16} color="#f7c873" sizeAttenuation />
            </points>
          )
        }

        if (packet.kind === "line") {
          return (
            <lineSegments key={packet.key} geometry={packet.geometry}>
              <lineBasicMaterial color="#9fd9ff" linewidth={2} />
            </lineSegments>
          )
        }

        return (
          <mesh key={packet.key} geometry={packet.geometry} castShadow receiveShadow>
            <PreviewMaterial />
          </mesh>
        )
      })}
    </group>
  )
}

function RuntimeInputProbe({
  onRuntimeInputsChange,
}: Pick<EngineCanvasProps, "onRuntimeInputsChange">) {
  const camera = useThree((state) => state.camera)
  const pointer = useThree((state) => state.pointer)
  const size = useThree((state) => state.size)
  const raycasterRef = useRef(new THREE.Raycaster())
  const startTimeRef = useRef<number | null>(null)

  useEffect(() => {
    startTimeRef.current = performance.now()
  }, [])

  useFrame(() => {
    if (!onRuntimeInputsChange) {
      return
    }

    camera.updateMatrixWorld()
    raycasterRef.current.setFromCamera(pointer, camera)

    const position = new THREE.Vector3()
    const quaternion = new THREE.Quaternion()
    const scale = new THREE.Vector3()
    camera.matrixWorld.decompose(position, quaternion, scale)
    const rotation = new THREE.Euler().setFromQuaternion(quaternion, "XYZ")
    const startedAt = startTimeRef.current ?? performance.now()
    const seconds = (performance.now() - startedAt) / 1000

    onRuntimeInputsChange({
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
    })
  })

  return null
}

export function EngineCanvas({ geometry, onRuntimeInputsChange }: EngineCanvasProps) {
  const supportsWebGpu = typeof navigator !== "undefined" && "gpu" in navigator
  console.log("WebGPU supported:", supportsWebGpu)
  return (
    <div className="engine-canvas">
      <Canvas
        shadows
        camera={{ position: [8, 7, 10], fov: 42 }}
        gl={
          supportsWebGpu
            ? async (defaultProps) => {
                const { WebGPURenderer } = await import("three/webgpu")
                const renderer = new WebGPURenderer({
                  ...(defaultProps as ConstructorParameters<typeof WebGPURenderer>[0]),
                  antialias: true,
                  alpha: true,
                })
                await renderer.init()
                renderer.shadowMap.enabled = true
                return renderer as unknown as THREE.WebGLRenderer
              }
            : undefined
        }
        onCreated={({ scene, gl }) => {
          scene.background = new THREE.Color("#10161b")
          scene.fog = new THREE.Fog("#10161b", 10, 24)
          gl.toneMapping = THREE.ACESFilmicToneMapping
        }}
      >
        <ambientLight intensity={0.6} />
        <directionalLight
          castShadow
          position={[8, 10, 6]}
          intensity={2.6}
          shadow-mapSize-width={2048}
          shadow-mapSize-height={2048}
        />
        <pointLight position={[-6, 4, -5]} intensity={14} color="#f29d52" />
        <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, -1.45, 0]} receiveShadow>
          <circleGeometry args={[18, 80]} />
          <meshStandardMaterial color="#131b20" roughness={0.98} metalness={0.02} />
        </mesh>
        <gridHelper args={[36, 36, "#41515f", "#1d2b36"]} position={[0, -1.44, 0]} />
        <PreviewRig geometry={geometry} />
        <RuntimeInputProbe onRuntimeInputsChange={onRuntimeInputsChange} />
        <OrbitControls enableDamping dampingFactor={0.08} maxPolarAngle={Math.PI / 2.05} />
      </Canvas>
    </div>
  )
}
