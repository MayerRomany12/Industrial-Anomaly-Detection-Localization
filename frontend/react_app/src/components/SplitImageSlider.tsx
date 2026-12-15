import { useEffect, useState } from 'react'

interface SplitImageSliderProps {
  originalSrc: string
  overlaySrc: string
  leftLabel?: string
  rightLabel?: string
}

export function SplitImageSlider({
  originalSrc,
  overlaySrc,
  leftLabel = 'RAW OPTICS',
  rightLabel = 'DEFECT OVERLAY',
}: SplitImageSliderProps) {
  const [position, setPosition] = useState(18)
  const [introAnimating, setIntroAnimating] = useState(true)

  // Clean spring-glide calibration sweep from 18% -> 52% whenever a new inspection loads
  useEffect(() => {
    setIntroAnimating(true)
    setPosition(16)
    const timer = window.setTimeout(() => {
      setPosition(52)
    }, 35)
    const doneTimer = window.setTimeout(() => {
      setIntroAnimating(false)
    }, 620)
    return () => {
      window.clearTimeout(timer)
      window.clearTimeout(doneTimer)
    }
  }, [overlaySrc])

  const easeTransition = introAnimating
    ? 'clip-path 0.56s cubic-bezier(0.22, 1, 0.36, 1), left 0.56s cubic-bezier(0.22, 1, 0.36, 1)'
    : 'none'

  return (
    <div className="split-viewer shutter-reveal">
      <img src={overlaySrc} alt={rightLabel} />
      <div
        className="split-overlay-layer"
        style={{
          clipPath: `inset(0 ${100 - position}% 0 0)`,
          transition: easeTransition,
        }}
      >
        <img src={originalSrc} alt={leftLabel} />
      </div>
      <div
        className="split-divider"
        style={{ left: `${position}%`, transition: easeTransition }}
      />
      <div
        className="split-handle"
        style={{ left: `${position}%`, transition: easeTransition }}
      >
        ↔
      </div>
      <span className="split-badge left">{leftLabel}</span>
      <span className="split-badge right">{rightLabel}</span>
      <input
        type="range"
        min={0}
        max={100}
        value={position}
        onChange={(e) => {
          setIntroAnimating(false)
          setPosition(Number(e.target.value))
        }}
        className="split-range"
        aria-label="Slide to compare original image and defect overlay"
      />
    </div>
  )
}
