import { useEffect, useRef } from 'react'
import * as THREE from 'three'
import type { PredictionStatus } from '../types/api'

interface FactoryCell3DProps {
  status: PredictionStatus | null
  scanning: boolean
  category: string
  height?: number
}

/**
 * Interactive, GPU-optimized 3D Automated Optical Inspection (AOI) Factory Station.
 * Renders a matte dark-titanium conveyor line, optical vision gantry, sweeping volumetric
 * laser plane, and a reactive 3D machined workpiece. Pauses automatically when hidden.
 */
export function FactoryCell3D({
  status,
  scanning,
  category,
  height = 230,
}: FactoryCell3DProps) {
  const mountRef = useRef<HTMLDivElement | null>(null)
  const stateRef = useRef({ status, scanning, category })

  useEffect(() => {
    stateRef.current = { status, scanning, category }
  }, [status, scanning, category])

  useEffect(() => {
    const container = mountRef.current
    if (!container) return

    let width = container.clientWidth || 360
    const viewHeight = height

    const scene = new THREE.Scene()
    scene.fog = new THREE.FogExp2(0x121417, 0.055)

    const camera = new THREE.PerspectiveCamera(38, width / viewHeight, 0.1, 60)
    camera.position.set(4.8, 3.2, 5.2)
    camera.lookAt(0, 0.65, 0)

    const renderer = new THREE.WebGLRenderer({
      antialias: true,
      alpha: true,
      powerPreference: 'high-performance',
    })
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.75))
    renderer.setSize(width, viewHeight)
    renderer.toneMapping = THREE.ACESFilmicToneMapping
    renderer.toneMappingExposure = 1.15
    container.appendChild(renderer.domElement)

    // Lighting — Neutral Factory Overhead Rig (No Sci-Fi Neon Tint)
    const hemi = new THREE.HemisphereLight(0xf3f4f6, 0x181a1e, 0.95)
    scene.add(hemi)

    const keyLight = new THREE.DirectionalLight(0xfffbeb, 1.5)
    keyLight.position.set(5, 8, 6)
    scene.add(keyLight)

    const rimLight = new THREE.DirectionalLight(0xd1d5db, 0.85)
    rimLight.position.set(-6, 4, -4)
    scene.add(rimLight)

    const statusPointLight = new THREE.PointLight(0xe86f2c, 1.8, 7)
    statusPointLight.position.set(0, 2.1, 0)
    scene.add(statusPointLight)

    // Matte Graphite Floor Grid
    const grid = new THREE.GridHelper(16, 28, 0x353a42, 0x1e2126)
    grid.position.y = -0.02
    scene.add(grid)

    const cellGroup = new THREE.Group()
    scene.add(cellGroup)

    // Machined Gunmetal & Matte Industrial Steel Materials
    const matteSteel = new THREE.MeshStandardMaterial({
      color: 0x2a2e35,
      roughness: 0.56,
      metalness: 0.68,
    })
    const darkChassis = new THREE.MeshStandardMaterial({
      color: 0x17191d,
      roughness: 0.72,
      metalness: 0.48,
    })
    const beltMat = new THREE.MeshStandardMaterial({
      color: 0x111316,
      roughness: 0.88,
      metalness: 0.18,
    })
    const chromeMat = new THREE.MeshStandardMaterial({
      color: 0xa1a8b3,
      roughness: 0.28,
      metalness: 0.86,
    })
    const beaconMat = new THREE.MeshStandardMaterial({
      color: 0xe86f2c,
      emissive: 0xe86f2c,
      emissiveIntensity: 1.2,
      roughness: 0.3,
    })

    // Conveyor Base & Side Rails
    const bed = new THREE.Mesh(new THREE.BoxGeometry(7.2, 0.34, 1.75), darkChassis)
    bed.position.y = 0.22
    cellGroup.add(bed)

    const beltTop = new THREE.Mesh(new THREE.BoxGeometry(7.0, 0.06, 1.44), beltMat)
    beltTop.position.y = 0.42
    cellGroup.add(beltTop)

    for (const zSign of [-1, 1]) {
      const rail = new THREE.Mesh(new THREE.BoxGeometry(7.25, 0.14, 0.12), matteSteel)
      rail.position.set(0, 0.46, zSign * 0.84)
      cellGroup.add(rail)
    }

    // Animated Conveyor Slats
    const slats: THREE.Mesh[] = []
    const slatGeo = new THREE.BoxGeometry(0.08, 0.02, 1.38)
    const slatMat = new THREE.MeshStandardMaterial({
      color: 0x1e293b,
      roughness: 0.6,
      metalness: 0.6,
    })
    for (let i = 0; i < 14; i++) {
      const slat = new THREE.Mesh(slatGeo, slatMat)
      slat.position.set(-3.25 + i * 0.5, 0.46, 0)
      cellGroup.add(slat)
      slats.push(slat)
    }

    // Optical Inspection Gantry Arch
    const pillarGeo = new THREE.BoxGeometry(0.32, 2.25, 0.34)
    for (const zSign of [-1, 1]) {
      const pillar = new THREE.Mesh(pillarGeo, matteSteel)
      pillar.position.set(0, 1.15, zSign * 1.12)
      cellGroup.add(pillar)

      const foot = new THREE.Mesh(new THREE.BoxGeometry(0.55, 0.14, 0.52), darkChassis)
      foot.position.set(0, 0.07, zSign * 1.12)
      cellGroup.add(foot)
    }

    const crossBeam = new THREE.Mesh(new THREE.BoxGeometry(0.46, 0.3, 2.66), matteSteel)
    crossBeam.position.set(0, 2.28, 0)
    cellGroup.add(crossBeam)

    // Glowing Status Strip on Gantry Header
    const statusBar = new THREE.Mesh(new THREE.BoxGeometry(0.49, 0.07, 2.1), beaconMat)
    statusBar.position.set(0, 2.34, 0)
    cellGroup.add(statusBar)

    // Precision Optical Camera Pod + Articulated Lens Ring
    const cameraHousing = new THREE.Mesh(new THREE.BoxGeometry(0.68, 0.32, 0.68), darkChassis)
    cameraHousing.position.set(0, 1.98, 0)
    cellGroup.add(cameraHousing)

    const lensBarrel = new THREE.Mesh(new THREE.CylinderGeometry(0.2, 0.24, 0.24, 24), chromeMat)
    lensBarrel.position.set(0, 1.72, 0)
    cellGroup.add(lensBarrel)

    const lensRing = new THREE.Mesh(new THREE.TorusGeometry(0.22, 0.025, 12, 32), beaconMat)
    lensRing.rotation.x = Math.PI / 2
    lensRing.position.set(0, 1.6, 0)
    cellGroup.add(lensRing)

    // Sweeping Industrial Laser Profilometer Plane (Safety Orange)
    const laserMat = new THREE.MeshBasicMaterial({
      color: 0xe86f2c,
      transparent: true,
      opacity: 0.22,
      side: THREE.DoubleSide,
      depthWrite: false,
    })
    const laserPlane = new THREE.Mesh(new THREE.PlaneGeometry(0.06, 1.35), laserMat)
    laserPlane.rotation.y = Math.PI / 2
    laserPlane.position.set(0, 1.05, 0)
    cellGroup.add(laserPlane)

    // Laser Floor Contact Line
    const scanLineMat = new THREE.MeshBasicMaterial({
      color: 0xe86f2c,
      transparent: true,
      opacity: 0.88,
    })
    const scanLine = new THREE.Mesh(new THREE.BoxGeometry(0.03, 0.015, 1.36), scanLineMat)
    scanLine.position.set(0, 0.48, 0)
    cellGroup.add(scanLine)

    // 3D Machined Industrial Workpiece (Precision Housing + Flange + Rotating Calibration Ring)
    const partGroup = new THREE.Group()
    partGroup.position.set(0, 0.46, 0)
    cellGroup.add(partGroup)

    const partBody = new THREE.Mesh(new THREE.CylinderGeometry(0.42, 0.48, 0.46, 32), chromeMat)
    partBody.position.y = 0.23
    partGroup.add(partBody)

    const partCap = new THREE.Mesh(new THREE.CylinderGeometry(0.28, 0.34, 0.2, 24), matteSteel)
    partCap.position.y = 0.56
    partGroup.add(partCap)

    const defectHaloMat = new THREE.MeshBasicMaterial({
      color: 0x06b6d4,
      transparent: true,
      opacity: 0.75,
    })
    const defectHalo = new THREE.Mesh(new THREE.TorusGeometry(0.56, 0.02, 10, 48), defectHaloMat)
    defectHalo.rotation.x = Math.PI / 2
    defectHalo.position.y = 0.05
    partGroup.add(defectHalo)

    // Interactive Drag-to-Orbit Camera Controls
    let isDragging = false
    let prevX = 0
    let prevY = 0
    let targetAzimuth = 0.72
    let targetElevation = 0.46
    let currentAzimuth = targetAzimuth
    let currentElevation = targetElevation
    const radius = 6.6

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
      targetAzimuth -= dx * 0.008
      targetElevation = Math.max(0.16, Math.min(1.15, targetElevation + dy * 0.006))
    }
    const onPointerUp = () => {
      isDragging = false
    }

    renderer.domElement.addEventListener('pointerdown', onPointerDown)
    renderer.domElement.addEventListener('pointermove', onPointerMove)
    renderer.domElement.addEventListener('pointerup', onPointerUp)
    renderer.domElement.addEventListener('pointercancel', onPointerUp)

    const resizeObserver = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const w = Math.max(200, Math.floor(entry.contentRect.width))
        if (w !== width) {
          width = w
          camera.aspect = width / viewHeight
          camera.updateProjectionMatrix()
          renderer.setSize(width, viewHeight)
        }
      }
    })
    resizeObserver.observe(container)

    const colorIdle = new THREE.Color(0xe86f2c)
    const colorScan = new THREE.Color(0xf59e0b)
    const colorPass = new THREE.Color(0x22a06b)
    const colorReject = new THREE.Color(0xde350b)
    const activeColor = colorIdle.clone()

    let rafId = 0
    const clock = new THREE.Clock()

    const animate = () => {
      rafId = requestAnimationFrame(animate)
      if (document.hidden) return

      const dt = Math.min(clock.getDelta(), 0.05)
      const elapsed = clock.elapsedTime
      const { status: st, scanning: isScanning } = stateRef.current

      // Smoothly transition accent LED/laser color to live inspection state
      const targetColor = isScanning
        ? colorScan
        : st === 'Anomaly'
          ? colorReject
          : st === 'Normal'
            ? colorPass
            : colorIdle
      activeColor.lerp(targetColor, Math.min(1, dt * 6))

      beaconMat.color.copy(activeColor)
      beaconMat.emissive.copy(activeColor)
      beaconMat.emissiveIntensity = isScanning
        ? 2.2 + Math.sin(elapsed * 14) * 0.6
        : st === 'Anomaly'
          ? 1.9 + Math.sin(elapsed * 8) * 0.5
          : 1.4
      statusPointLight.color.copy(activeColor)
      laserMat.color.copy(activeColor)
      scanLineMat.color.copy(activeColor)
      defectHaloMat.color.copy(activeColor)

      // Conveyor belt motion
      const speed = isScanning ? 1.8 : st === 'Anomaly' ? 0.15 : 0.65
      for (const slat of slats) {
        slat.position.x += dt * speed
        if (slat.position.x > 3.5) slat.position.x -= 7.0
      }

      // Sweeping optical laser scan plane
      const sweepFreq = isScanning ? 6.5 : 1.7
      const sweepAmp = isScanning ? 0.68 : 0.42
      const sweepX = Math.sin(elapsed * sweepFreq) * sweepAmp
      laserPlane.position.x = sweepX
      scanLine.position.x = sweepX
      laserMat.opacity = isScanning ? 0.42 : 0.18

      // Subtle workpiece rotation + pulse ring
      partGroup.rotation.y += dt * (isScanning ? 1.5 : 0.45)
      const haloScale = 1 + Math.sin(elapsed * (st === 'Anomaly' ? 7 : 2.5)) * 0.06
      defectHalo.scale.set(haloScale, haloScale, 1)

      // Gentle auto-orbit when not dragging
      if (!isDragging) {
        targetAzimuth += dt * 0.14
      }
      currentAzimuth += (targetAzimuth - currentAzimuth) * Math.min(1, dt * 7)
      currentElevation += (targetElevation - currentElevation) * Math.min(1, dt * 7)

      camera.position.x = Math.cos(currentElevation) * Math.sin(currentAzimuth) * radius
      camera.position.y = Math.sin(currentElevation) * radius + 0.55
      camera.position.z = Math.cos(currentElevation) * Math.cos(currentAzimuth) * radius
      camera.lookAt(0, 0.75, 0)

      renderer.render(scene, camera)
    }

    animate()

    return () => {
      cancelAnimationFrame(rafId)
      resizeObserver.disconnect()
      renderer.domElement.removeEventListener('pointerdown', onPointerDown)
      renderer.domElement.removeEventListener('pointermove', onPointerMove)
      renderer.domElement.removeEventListener('pointerup', onPointerUp)
      renderer.domElement.removeEventListener('pointercancel', onPointerUp)

      scene.traverse((obj) => {
        if (obj instanceof THREE.Mesh) {
          obj.geometry.dispose()
          if (Array.isArray(obj.material)) {
            obj.material.forEach((m) => m.dispose())
          } else {
            obj.material.dispose()
          }
        }
      })
      renderer.dispose()
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement)
      }
    }
  }, [height])

  return (
    <div className="factory-3d-wrap">
      <div
        ref={mountRef}
        style={{ width: '100%', height, cursor: 'grab' }}
        title="Drag to orbit the 3D Qualora AOI Inspection Cell"
      />
      <div className="factory-3d-hud-top">
        <span className="hud-chip">AOI CELL · LINE B</span>
        <span className="hud-chip">{category.replace('_', ' ').toUpperCase()}</span>
      </div>
      <div className="factory-3d-hud-bottom">
        <span>3D Digital Twin · Drag to Orbit</span>
        <span className="mono">60 FPS WebGL</span>
      </div>
    </div>
  )
}
