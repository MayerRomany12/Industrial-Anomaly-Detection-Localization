import { useState } from 'react'

interface SplitImageSliderProps {
  originalSrc: string
  overlaySrc: string
  leftLabel?: string
  rightLabel?: string
}

export function SplitImageSlider({
  originalSrc,
  overlaySrc,
  leftLabel = 'Original',
  rightLabel = 'Defect Overlay',
}: SplitImageSliderProps) {
  const [position, setPosition] = useState(50)

  return (
    <div className="split-viewer">
      <img src={overlaySrc} alt={rightLabel} />
      <div
        className="split-overlay-layer"
        style={{ clipPath: `inset(0 ${100 - position}% 0 0)` }}
      >
        <img src={originalSrc} alt={leftLabel} />
      </div>
      <div className="split-divider" style={{ left: `${position}%` }} />
      <div className="split-handle" style={{ left: `${position}%` }}>
        ↔
      </div>
      <span className="split-badge left">{leftLabel}</span>
      <span className="split-badge right">{rightLabel}</span>
      <input
        type="range"
        min={0}
        max={100}
        value={position}
        onChange={(e) => setPosition(Number(e.target.value))}
        className="split-range"
        aria-label="Slide to compare original image and defect overlay"
      />
    </div>
  )
}
