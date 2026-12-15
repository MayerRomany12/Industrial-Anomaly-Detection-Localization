import { Trash2, X } from 'lucide-react'
import type { HistoryEntry, PredictionResponse } from '../types/api'

interface HistoryDrawerProps {
  open: boolean
  entries: HistoryEntry[]
  onClose: () => void
  onSelect: (prediction: PredictionResponse) => void
  onClear: () => void
}

export function HistoryDrawer({
  open,
  entries,
  onClose,
  onSelect,
  onClear,
}: HistoryDrawerProps) {
  if (!open) return null

  return (
    <div className="drawer-backdrop" onClick={onClose}>
      <div className="drawer-panel animate-in" onClick={(e) => e.stopPropagation()}>
        <div
          style={{
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'center',
            paddingBottom: 12,
            borderBottom: '1px solid var(--border)',
          }}
        >
          <div>
            <h3 className="card-title" style={{ margin: 0 }}>
              Session History
            </h3>
            <span style={{ fontSize: '0.76rem', color: 'var(--text-muted)' }}>
              {entries.length} inspection{entries.length === 1 ? '' : 's'}
            </span>
          </div>
          <div style={{ display: 'flex', gap: 6 }}>
            {entries.length > 0 && (
              <button type="button" className="btn btn-ghost" onClick={onClear} title="Clear">
                <Trash2 size={15} />
              </button>
            )}
            <button type="button" className="btn btn-ghost" onClick={onClose} title="Close">
              <X size={17} />
            </button>
          </div>
        </div>

        <div className="drawer-list">
          {entries.length === 0 ? (
            <div className="empty-state" style={{ padding: '48px 16px' }}>
              <p>No inspections yet in this session.</p>
            </div>
          ) : (
            entries.map((entry) => (
              <button
                key={entry.id}
                type="button"
                className="feed-item"
                onClick={() => {
                  onSelect(entry.prediction)
                  onClose()
                }}
              >
                <img
                  src={entry.prediction.overlay_png}
                  alt={entry.prediction.filename}
                  className="feed-thumb"
                />
                <div style={{ minWidth: 0, flex: 1 }}>
                  <div
                    style={{
                      display: 'flex',
                      justifyContent: 'space-between',
                      alignItems: 'center',
                      gap: 6,
                    }}
                  >
                    <span
                      style={{
                        fontSize: '0.82rem',
                        fontWeight: 600,
                        overflow: 'hidden',
                        textOverflow: 'ellipsis',
                        whiteSpace: 'nowrap',
                      }}
                    >
                      {entry.prediction.filename}
                    </span>
                    <span
                      className={`badge ${
                        entry.prediction.status === 'Anomaly' ? 'badge-reject' : 'badge-pass'
                      }`}
                    >
                      {entry.prediction.status === 'Anomaly' ? 'REJECT' : 'PASS'}
                    </span>
                  </div>
                  <div
                    style={{
                      fontSize: '0.73rem',
                      color: 'var(--text-muted)',
                      marginTop: 3,
                    }}
                  >
                    {entry.prediction.model_display_name} · {entry.prediction.category} ·{' '}
                    <span className="mono">{entry.prediction.anomaly_score.toFixed(3)}</span> ·{' '}
                    {entry.timestamp}
                  </div>
                </div>
              </button>
            ))
          )}
        </div>
      </div>
    </div>
  )
}
