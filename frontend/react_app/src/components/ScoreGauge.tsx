import type { PredictionStatus } from '../types/api'

interface ScoreGaugeProps {
  score: number
  threshold: number | null
  status: PredictionStatus
}

export function ScoreGauge({ score, threshold, status }: ScoreGaugeProps) {
  const safeThr = threshold !== null && threshold > 0 ? threshold : Math.max(score * 1.25, 1)
  const scaleMax = Math.max(score * 1.22, safeThr * 1.85, 1e-4)
  const scorePct = Math.min(100, Math.max(2, (score / scaleMax) * 100))
  const thrPct = threshold !== null ? Math.min(98, Math.max(2, (threshold / scaleMax) * 100)) : null

  return (
    <div className="gauge-box">
      <div className="gauge-header">
        <span>
          Anomaly Score vs Operating Threshold{' '}
          <strong className="mono" style={{ color: 'var(--text-primary)' }}>
            {score.toFixed(4)}
          </strong>
        </span>
        {threshold !== null && (
          <span className="mono">Threshold: {threshold.toFixed(4)}</span>
        )}
      </div>
      <div className="gauge-track">
        <div
          className={`gauge-fill ${status === 'Anomaly' ? 'reject' : 'pass'}`}
          style={{ width: `${scorePct}%` }}
        />
        {thrPct !== null && (
          <div
            className="gauge-marker"
            style={{ left: `${thrPct}%` }}
            title={`Operating Threshold: ${threshold?.toFixed(4)}`}
          />
        )}
      </div>
    </div>
  )
}
