import { useEffect, useRef, useState } from 'react'
import * as THREE from 'three'
import { RotateCw } from 'lucide-react'

interface Anomaly3DViewerProps {
  overlayPng: string
  heatmapPng: string
  status: 'Normal' | 'Anomaly'
  height?: number
}

/**
 * Interactive 3D Anomaly Surface Topology Inspector.
 * Converts the model's real pixel-level heatmap into a live 3D height-displaced terrain
 * textured with the aligned inspection overlay so defects protrude as 3D peaks.
 */
export function Anomaly3DViewer({
  overlayPng,
  heatmapPng,
  status,
  height = 420,
}: Anomaly3DViewerProps) {
  const mountRef = useRef<HTMLDivElement | null>(null)
  const [exaggeration, setExaggeration] = useState(1.1)
  const [autoRotate, setAutoRotate] = useState(true)
  const controlsRef = useRef({ exaggeration, autoRotate })

  useEffect(() => {
    controlsRef.current = { exaggeration, autoRotate }
  }, [exaggeration, autoRotate])

  useEffect(() => {
    const container = mountRef.current
    if (!container) return

    let width = container.clientWidth || 640
    const viewHeight = height

    const scene = new THREE.Scene()
    scene.fog = new THREE.FogExp2(0x080c14, 0.048)

    const camera = new THREE.PerspectiveCamera(40, width / viewHeight, 0.1, 80)
    camera.position.set(0, 3.8, 5.2)

    const renderer = new THREE.WebGLRenderer({
      antialias: true,
      alpha: true,
      powerPreference: 'high-performance',
    })
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.75))
    renderer.setSize(width, viewHeight)
    renderer.toneMapping = THREE.ACESFilmicToneMapping
    renderer.toneMappingExposure = 1.18
    container.appendChild(renderer.domElement)

    scene.add(new THREE.HemisphereLight(0xdbeafe, 0x0f172a, 1.12))
    const dirLight = new THREE.DirectionalLight(0xffffff, 1.42)
    dirLight.position.set(4, 7, 5)
    scene.add(dirLight)

    const accentHex = status === 'Anomaly' ? 0xef4444 : 0x3b82f6
    const ringLight = new THREE.PointLight(accentHex, 1.6, 11)
    ringLight.position.set(0, 3.2, 0)
    scene.add(ringLight)

    // Precision Inspection Base Grid & Calibration Ring
    const grid = new THREE.GridHelper(10, 20, 0x1e3a6e, 0x11192b)
    grid.position.y = -0.15
    scene.add(grid)

    const calibRingMat = new THREE.MeshBasicMaterial({
      color: accentHex,
      transparent: true,
      opacity: 0.45,
    })
    const calibRing = new THREE.Mesh(new THREE.TorusGeometry(2.65, 0.018, 10, 64), calibRingMat)
    calibRing.rotation.x = Math.PI / 2
    calibRing.position.y = -0.12
    scene.add(calibRing)

    // Build 80x80 height-displaced topology plane
    const segs = 80
    const planeGeo = new THREE.PlaneGeometry(3.8, 3.8, segs, segs)
    planeGeo.rotateX(-Math.PI / 2)

    const baseHeights = new Float32Array((segs + 1) * (segs + 1))

    const surfaceMat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      roughness: 0.42,
      metalness: 0.25,
    })
    const surfaceMesh = new THREE.Mesh(planeGeo, surfaceMat)
    scene.add(surfaceMesh)

    // Subtle glowing wireframe overlay synced to the height mesh
    const wireMat = new THREE.MeshBasicMaterial({
      color: status === 'Anomaly' ? 0xf87171 : 0x60a5fa,
      wireframe: true,
      transparent: true,
      opacity: 0.12,
    })
    const wireMesh = new THREE.Mesh(planeGeo, wireMat)
    wireMesh.position.y = 0.008
    scene.add(wireMesh)

    let overlayTexture: THREE.Texture | null = null
    let cancelled = false

    const applyHeights = (scale: number) => {
      const pos = planeGeo.attributes.position as THREE.BufferAttribute
      for (let i = 0; i < pos.count; i++) {
        pos.setY(i, baseHeights[i] * scale)
      }
      pos.needsUpdate = true
      planeGeo.computeVertexNormals()
    }

    // Load live overlay texture + compute vertex height displacement from heatmap
    const overlayImg = new Image()
    overlayImg.crossOrigin = 'anonymous'
    overlayImg.onload = () => {
      if (cancelled) return
      overlayTexture = new THREE.Texture(overlayImg)
      overlayTexture.colorSpace = THREE.SRGBColorSpace
      overlayTexture.needsUpdate = true
      surfaceMat.map = overlayTexture
      surfaceMat.needsUpdate = true
    }
    overlayImg.src = overlayPng

    const heatImg = new Image()
    heatImg.crossOrigin = 'anonymous'
    heatImg.onload = () => {
      if (cancelled) return
      const canvas = document.createElement('canvas')
      canvas.width = segs + 1
      canvas.height = segs + 1
      const ctx = canvas.getContext('2d')
      if (!ctx) return
      ctx.drawImage(heatImg, 0, 0, segs + 1, segs + 1)
      const data = ctx.getImageData(0, 0, segs + 1, segs + 1).data
      for (let i = 0; i < baseHeights.length; i++) {
        const r = data[i * 4] / 255
        const g = data[i * 4 + 1] / 255
        const b = data[i * 4 + 2] / 255
        // Emphasize warm anomaly peaks (red/yellow in turbo/jet/inferno/magma)
        const heatScore = Math.max(0, r * 0.72 + g * 0.28 - b * 0.35)
        baseHeights[i] = Math.pow(heatScore, 1.35) * 0.95
      }
      applyHeights(controlsRef.current.exaggeration)
    }
    heatImg.src = heatmapPng

    // Orbit + Zoom interaction
    let isDragging = false
    let prevX = 0
    let prevY = 0
    let targetAzimuth = 0.55
    let targetElevation = 0.62
    let currentAzimuth = targetAzimuth
    let currentElevation = targetElevation
    let targetRadius = 5.6
    let currentRadius = targetRadius

    const onPointerDown = (e: PointerEvent) => {
      isDragging = true
      prevX = e.clientX
      prevY = e.clientY
      renderer.domElement.setPointerCapture(e.pointerId)
    }
    const onPointerMove = (e: PointerEvent) => {
      if (!isDragging) return
      const dx = e.clientX - prevX
      const dy = e.clientY - prevY
      prevX = e.clientX
      prevY = e.clientY
      targetAzimuth -= dx * 0.009
      targetElevation = Math.max(0.18, Math.min(1.42, targetElevation + dy * 0.007))
    }
    const onPointerUp = () => {
      isDragging = false
    }
    const onWheel = (e: WheelEvent) => {
      e.preventDefault()
      targetRadius = Math.max(3.2, Math.min(9.0, targetRadius + e.deltaY * 0.004))
    }

    renderer.domElement.addEventListener('pointerdown', onPointerDown)
    renderer.domElement.addEventListener('pointermove', onPointerMove)
    renderer.domElement.addEventListener('pointerup', onPointerUp)
    renderer.domElement.addEventListener('pointercancel', onPointerUp)
    renderer.domElement.addEventListener('wheel', onWheel, { passive: false })

    const resizeObserver = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const w = Math.max(240, Math.floor(entry.contentRect.width))
        if (w !== width) {
          width = w
          camera.aspect = width / viewHeight
          camera.updateProjectionMatrix()
          renderer.setSize(width, viewHeight)
        }
      }
    })
    resizeObserver.observe(container)

    let lastExag = controlsRef.current.exaggeration
    let rafId = 0
    const clock = new THREE.Clock()

    const animate = () => {
      rafId = requestAnimationFrame(animate)
      if (document.hidden) return

      const dt = Math.min(clock.getDelta(), 0.05)

      if (Math.abs(controlsRef.current.exaggeration - lastExag) > 1e-4) {
        lastExag = controlsRef.current.exaggeration
        applyHeights(lastExag)
      }

      if (!isDragging && controlsRef.current.autoRotate) {
        targetAzimuth += dt * 0.28
      }

      currentAzimuth += (targetAzimuth - currentAzimuth) * Math.min(1, dt * 8)
      currentElevation += (targetElevation - currentElevation) * Math.min(1, dt * 8)
      currentRadius += (targetRadius - currentRadius) * Math.min(1, dt * 8)

      camera.position.x = Math.cos(currentElevation) * Math.sin(currentAzimuth) * currentRadius
      camera.position.y = Math.sin(currentElevation) * currentRadius
      camera.position.z = Math.cos(currentElevation) * Math.cos(currentAzimuth) * currentRadius
      camera.lookAt(0, 0.25, 0)

      calibRing.rotation.z += dt * 0.35
      renderer.render(scene, camera)
    }

    animate()

    return () => {
      cancelled = true
      cancelAnimationFrame(rafId)
      resizeObserver.disconnect()
      renderer.domElement.removeEventListener('pointerdown', onPointerDown)
      renderer.domElement.removeEventListener('pointermove', onPointerMove)
      renderer.domElement.removeEventListener('pointerup', onPointerUp)
      renderer.domElement.removeEventListener('pointercancel', onPointerUp)
      renderer.domElement.removeEventListener('wheel', onWheel)
      if (overlayTexture) overlayTexture.dispose()
      planeGeo.dispose()
      surfaceMat.dispose()
      wireMat.dispose()
      calibRing.geometry.dispose()
      calibRingMat.dispose()
      renderer.dispose()
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement)
      }
    }
  }, [overlayPng, heatmapPng, status, height])

  return (
    <div style={{ width: '100%', position: 'relative' }}>
      <div
        ref={mountRef}
        style={{ width: '100%', height, cursor: 'grab' }}
        title="Drag to orbit · Scroll to zoom"
      />
      <div className="topology-controls">
        <label style={{ display: 'inline-flex', alignItems: 'center', gap: 8, fontSize: '0.74rem' }}>
          <span>3D Relief</span>
          <input
            type="range"
            min={0.2}
            max={2.2}
            step={0.1}
            value={exaggeration}
            onChange={(e) => setExaggeration(Number(e.target.value))}
            style={{ width: 88 }}
          />
        </label>
        <button
          type="button"
          className={`btn ${autoRotate ? 'btn-primary' : 'btn-secondary'}`}
          style={{ padding: '4px 10px', fontSize: '0.72rem' }}
          onClick={() => setAutoRotate((v) => !v)}
        >
          <RotateCw size={12} /> {autoRotate ? 'Auto-Orbit' : 'Manual'}
        </button>
      </div>
    </div>
  )
}
