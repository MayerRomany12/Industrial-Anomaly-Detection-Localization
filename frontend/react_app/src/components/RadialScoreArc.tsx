import type { PredictionStatus } from '../types/api'

interface RadialScoreArcProps {
  score: number
  threshold: number | null
  status: PredictionStatus
}

/**
 * Precision SVG 240-degree instrumentation arc gauge with animated stroke-dashoffset
 * and exact threshold notch marker along the perimeter.
 */
export function RadialScoreArc({ score, threshold, status }: RadialScoreArcProps) {
  const safeThr = threshold !== null && threshold > 0 ? threshold : Math.max(score * 1.25, 1)
  const scaleMax = Math.max(score * 1.22, safeThr * 1.75, 1e-4)

  const scoreNorm = Math.min(1, Math.max(0.015, score / scaleMax))
  const thrNorm = threshold !== null ? Math.min(0.97, Math.max(0.03, threshold / scaleMax)) : null

  const size = 124
  const cx = size / 2
  const cy = size / 2 + 6
  const r = 46
  const totalAngleDeg = 230
  const startAngleDeg = 180 + (180 - totalAngleDeg) / 2 // 155 deg -> 385 deg
  const arcLength = (totalAngleDeg / 360) * (2 * Math.PI * r)
  const fullCircumference = 2 * Math.PI * r

  const polarToCartesian = (angleDeg: number, radius: number) => {
    const rad = (angleDeg * Math.PI) / 180
    return {
      x: cx + radius * Math.cos(rad),
      y: cy + radius * Math.sin(rad),
    }
  }

  const thrAngle = thrNorm !== null ? startAngleDeg + thrNorm * totalAngleDeg : null
  const thrInner = thrAngle !== null ? polarToCartesian(thrAngle, r - 7) : null
  const thrOuter = thrAngle !== null ? polarToCartesian(thrAngle, r + 7) : null

  const strokeColor = status === 'Anomaly' ? '#ef4444' : '#10b981'
  const ratio =
    threshold !== null && threshold > 0 ? `${(score / threshold).toFixed(2)}×` : '—'

  return (
    <div className="radial-gauge-wrap">
      <svg width={size} height={size - 10} viewBox={`0 0 ${size} ${size - 10}`}>
        {/* Background Track Arc */}
        <circle
          cx={cx}
          cy={cy}
          r={r}
          fill="none"
          stroke="rgba(148, 163, 184, 0.16)"
          strokeWidth={7}
          strokeLinecap="round"
          strokeDasharray={`${arcLength} ${fullCircumference}`}
          transform={`rotate(${startAngleDeg} ${cx} ${cy})`}
        />
        {/* Animated Live Score Arc */}
        <circle
          cx={cx}
          cy={cy}
          r={r}
          fill="none"
          stroke={strokeColor}
          strokeWidth={7}
          strokeLinecap="round"
          strokeDasharray={`${arcLength} ${fullCircumference}`}
          strokeDashoffset={arcLength * (1 - scoreNorm)}
          transform={`rotate(${startAngleDeg} ${cx} ${cy})`}
          style={{
            transition: 'stroke-dashoffset 0.65s cubic-bezier(0.22, 1, 0.36, 1), stroke 0.3s ease',
          }}
        />
        {/* Calibrated Operating Threshold Tick Mark */}
        {thrInner && thrOuter && (
          <line
            x1={thrInner.x}
            y1={thrInner.y}
            x2={thrOuter.x}
            y2={thrOuter.y}
            stroke="#f8fafc"
            strokeWidth={2.2}
            strokeLinecap="round"
          />
        )}
        {/* Center Readout */}
        <text
          x={cx}
          y={cy - 3}
          textAnchor="middle"
          fill="#f1f5f9"
          fontSize="15"
          fontWeight="700"
          fontFamily="var(--font-mono)"
        >
          {score.toFixed(3)}
        </text>
        <text
          x={cx}
          y={cy + 14}
          textAnchor="middle"
          fill="#94a3b8"
          fontSize="10"
          fontFamily="var(--font-mono)"
        >
          {ratio} THR
        </text>
      </svg>

      <div className="radial-gauge-meta">
        <div>
          <span className="kpi-label">Operating Threshold</span>
          <div className="mono" style={{ fontSize: '0.9rem', fontWeight: 600, color: '#f1f5f9' }}>
            {threshold !== null ? threshold.toFixed(4) : 'N/A'}
          </div>
        </div>
        <div style={{ marginTop: 8 }}>
          <span className="kpi-label">Decision Margin</span>
          <div
            className="mono"
            style={{
              fontSize: '0.84rem',
              fontWeight: 600,
              color: status === 'Anomaly' ? '#f87171' : '#34d399',
            }}
          >
            {threshold !== null
              ? `${score >= threshold ? '+' : ''}${(score - threshold).toFixed(4)}`
              : 'Calibrated'}
          </div>
        </div>
      </div>
    </div>
  )
}
