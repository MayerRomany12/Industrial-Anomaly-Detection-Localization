import { useEffect, useRef, useState } from 'react'
import {
  AlertTriangle,
  CheckCircle2,
  Download,
  Grid3X3,
  Image as ImageIcon,
  Play,
  SlidersHorizontal,
  Sparkles,
  Upload,
  XCircle,
} from 'lucide-react'
import { ApiError, fetchSamples, predictSample, predictUpload } from '../api/client'
import type {
  CategoryInfo,
  ColormapName,
  EvaluationSummaryResponse,
  HistoryEntry,
  ModelInfo,
  PredictionResponse,
  SampleItem,
} from '../types/api'
import { ScoreGauge } from './ScoreGauge'
import { SplitImageSlider } from './SplitImageSlider'

interface InspectViewProps {
  models: ModelInfo[]
  categories: CategoryInfo[]
  defaultModel: string
  activePrediction: PredictionResponse | null
  history: HistoryEntry[]
  evalSummary: EvaluationSummaryResponse | null
  onPredictionComplete: (prediction: PredictionResponse) => void
  onSelectHistory: (prediction: PredictionResponse) => void
}

export function InspectView({
  models,
  categories,
  defaultModel,
  activePrediction,
  history,
  evalSummary,
  onPredictionComplete,
  onSelectHistory,
}: InspectViewProps) {
  const [category, setCategory] = useState<string>(categories[0]?.name || 'bottle')
  const [model, setModel] = useState<string>(defaultModel || 'efficientad')

  const [samples, setSamples] = useState<SampleItem[]>([])
  const [selectedSampleId, setSelectedSampleId] = useState<string | null>(null)
  const [uploadedFile, setUploadedFile] = useState<File | null>(null)
  const [includeGroundTruth, setIncludeGroundTruth] = useState(true)

  const [showSettings, setShowSettings] = useState(false)
  const [colormap, setColormap] = useState<ColormapName>('turbo')
  const [overlayAlpha, setOverlayAlpha] = useState(0.48)
  const [drawBoxes, setDrawBoxes] = useState(true)

  const [viewMode, setViewMode] = useState<'split' | 'panels'>('split')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const fileInputRef = useRef<HTMLInputElement | null>(null)

  useEffect(() => {
    if (defaultModel && !models.some((m) => m.name === model && m.available)) {
      setModel(defaultModel)
    }
  }, [defaultModel, models, model])

  useEffect(() => {
    let cancelled = false
    fetchSamples(category, 2)
      .then((res) => {
        if (cancelled) return
        setSamples(res.samples)
        const firstAnom = res.samples.find((s) => s.is_anomalous) || res.samples[0]
        setSelectedSampleId(firstAnom ? firstAnom.sample_id : null)
      })
      .catch(() => {
        if (!cancelled) {
          setSamples([])
          setSelectedSampleId(null)
        }
      })
    return () => {
      cancelled = true
    }
  }, [category])

  const selectedModelInfo = models.find((m) => m.name === model)
  const isCategoryReady = selectedModelInfo
    ? selectedModelInfo.available_categories.includes(category)
    : false

  const catBench = evalSummary?.category_metrics.find(
    (r) => r.model === model && r.category === category,
  )

  const sessionPass = history.filter((h) => h.prediction.status === 'Normal').length
  const sessionReject = history.filter((h) => h.prediction.status === 'Anomaly').length

  const runOnSample = async (sampleId: string) => {
    setError(null)
    setUploadedFile(null)
    setSelectedSampleId(sampleId)
    setLoading(true)
    try {
      const res = await predictSample({
        sampleId,
        model,
        colormap,
        overlayAlpha,
        drawBoxes,
        includeGroundTruth,
      })
      onPredictionComplete(res)
    } catch (err) {
      setError(
        err instanceof ApiError
          ? `HTTP ${err.status}: ${err.message}`
          : err instanceof Error
            ? err.message
            : 'Inspection failed.',
      )
    } finally {
      setLoading(false)
    }
  }

  const runOnFile = async (file: File) => {
    setError(null)
    setUploadedFile(file)
    setSelectedSampleId(null)
    setLoading(true)
    try {
      const res = await predictUpload({
        file,
        model,
        category,
        colormap,
        overlayAlpha,
        drawBoxes,
      })
      onPredictionComplete(res)
    } catch (err) {
      setError(
        err instanceof ApiError
          ? `HTTP ${err.status}: ${err.message}`
          : err instanceof Error
            ? err.message
            : 'Upload inspection failed.',
      )
    } finally {
      setLoading(false)
    }
  }

  const handlePrimaryRun = () => {
    if (uploadedFile) {
      void runOnFile(uploadedFile)
    } else if (selectedSampleId) {
      void runOnSample(selectedSampleId)
    } else {
      fileInputRef.current?.click()
    }
  }

  const handleDownloadOverlay = () => {
    if (!activePrediction) return
    const link = document.createElement('a')
    link.href = activePrediction.overlay_png
    link.download = `overlay_${activePrediction.model_name}_${activePrediction.category}.png`
    link.click()
  }

  return (
    <div>
      {/* Clean Top Header Strip */}
      <div className="page-header">
        <div>
          <h1 className="page-title">Vision Quality Inspection</h1>
          <p className="page-subtitle">
            Real-time industrial defect detection &amp; native-resolution pixel localization.
          </p>
        </div>

        <div className="header-controls">
          <select
            aria-label="Product Category"
            className="select-input"
            value={category}
            onChange={(e) => setCategory(e.target.value)}
          >
            {categories.map((c) => (
              <option key={c.name} value={c.name}>
                {c.display_name}
              </option>
            ))}
          </select>

          <select
            aria-label="Detection Model"
            className="select-input"
            value={model}
            onChange={(e) => setModel(e.target.value)}
          >
            {models.map((m) => {
              const ready = m.available_categories.includes(category)
              return (
                <option key={m.name} value={m.name}>
                  {m.display_name} ({ready ? 'Ready' : 'Weights Needed'})
                </option>
              )
            })}
          </select>

          <button
            type="button"
            className="btn btn-secondary"
            onClick={() => setShowSettings((prev) => !prev)}
          >
            <SlidersHorizontal size={15} /> Settings
          </button>

          <button
            type="button"
            className="btn btn-primary"
            disabled={loading || !isCategoryReady}
            onClick={handlePrimaryRun}
          >
            <Play size={15} /> {loading ? 'Scanning...' : 'Inspect'}
          </button>
        </div>
      </div>

      {/* Collapsible Settings Strip (hidden by default so UI stays super clean) */}
      {showSettings && (
        <div className="settings-bar animate-in">
          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <span className="field-label" style={{ margin: 0 }}>
              Colormap
            </span>
            <select
              className="select-input"
              value={colormap}
              onChange={(e) => setColormap(e.target.value as ColormapName)}
            >
              <option value="turbo">Turbo</option>
              <option value="inferno">Inferno</option>
              <option value="magma">Magma</option>
              <option value="jet">Jet</option>
            </select>
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <span className="field-label" style={{ margin: 0 }}>
              Opacity <span className="mono">{Math.round(overlayAlpha * 100)}%</span>
            </span>
            <input
              type="range"
              min={0}
              max={1}
              step={0.04}
              value={overlayAlpha}
              onChange={(e) => setOverlayAlpha(Number(e.target.value))}
            />
          </div>

          <label style={{ display: 'flex', alignItems: 'center', gap: 7, fontSize: '0.8rem', color: 'var(--text-secondary)', cursor: 'pointer' }}>
            <input type="checkbox" checked={drawBoxes} onChange={(e) => setDrawBoxes(e.target.checked)} />
            Defect Boxes
          </label>

          <label style={{ display: 'flex', alignItems: 'center', gap: 7, fontSize: '0.8rem', color: 'var(--text-secondary)', cursor: 'pointer' }}>
            <input
              type="checkbox"
              checked={includeGroundTruth}
              onChange={(e) => setIncludeGroundTruth(e.target.checked)}
            />
            Ground Truth IoU/Dice
          </label>
        </div>
      )}

      {!isCategoryReady && selectedModelInfo && (
        <div className="alert alert-warn">
          <AlertTriangle size={16} style={{ flexShrink: 0, marginTop: 2 }} />
          <div>
            <strong>{selectedModelInfo.display_name}</strong> weights for <code>{category}</code>{' '}
            are not downloaded locally yet. Place <code>config.json</code> &amp;{' '}
            <code>{selectedModelInfo.artifact_file}</code> inside{' '}
            <code>artifacts/{model}/{category}/</code> (or switch to{' '}
            <strong>EfficientAD-M</strong>, which is Ready on all 15 categories).
          </div>
        </div>
      )}

      {error && (
        <div className="alert alert-error">
          <XCircle size={16} style={{ flexShrink: 0, marginTop: 2 }} />
          <div>{error}</div>
        </div>
      )}

      {/* Clean 4-Metric KPI Strip */}
      <div className="kpi-strip">
        <div className="kpi-tile">
          <span className="kpi-label">Session Pass / Reject</span>
          <div style={{ display: 'flex', alignItems: 'baseline', gap: 12 }}>
            <span className="kpi-value pass">{sessionPass}</span>
            <span style={{ color: 'var(--text-muted)' }}>/</span>
            <span className="kpi-value reject">{sessionReject}</span>
          </div>
          <span className="kpi-sub">Inspected this session</span>
        </div>

        <div className="kpi-tile">
          <span className="kpi-label">Anomaly Score</span>
          <span
            className={`kpi-value ${
              activePrediction
                ? activePrediction.status === 'Anomaly'
                  ? 'reject'
                  : 'pass'
                : ''
            }`}
          >
            {activePrediction ? activePrediction.anomaly_score.toFixed(4) : '—'}
          </span>
          <span className="kpi-sub">
            {activePrediction?.image_threshold !== null && activePrediction?.image_threshold !== undefined
              ? `Threshold ${activePrediction.image_threshold.toFixed(4)}`
              : 'Select a part to inspect'}
          </span>
        </div>

        <div className="kpi-tile">
          <span className="kpi-label">Defect Area</span>
          <span className="kpi-value warn">
            {activePrediction ? `${activePrediction.defect_area_percent.toFixed(2)}%` : '—'}
          </span>
          <span className="kpi-sub">
            {activePrediction
              ? `${activePrediction.bounding_boxes.length} localized region(s)`
              : 'Pixel-level coverage'}
          </span>
        </div>

        <div className="kpi-tile">
          <span className="kpi-label">Inference Latency</span>
          <span className="kpi-value accent">
            {activePrediction ? `${activePrediction.inference_time_ms.toFixed(1)} ms` : '—'}
          </span>
          <span className="kpi-sub">
            {activePrediction
              ? `Native ${activePrediction.original_size[1]}×${activePrediction.original_size[0]} px`
              : selectedModelInfo?.display_name || 'GPU Ready'}
          </span>
        </div>
      </div>

      {/* Main 2-Column Stage + Slim Right Telemetry */}
      <div className="qc-grid">
        {/* Center Visual Inspection Stage */}
        <section className="card">
          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
              flexWrap: 'wrap',
              gap: 10,
              marginBottom: 14,
            }}
          >
            <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
              <h2 className="card-title" style={{ margin: 0 }}>
                Live Inspection
              </h2>
              <span className="live-indicator">
                <span className="live-dot" /> Live
              </span>
              {activePrediction && (
                <span className="mono" style={{ fontSize: '0.76rem', color: 'var(--text-muted)' }}>
                  {activePrediction.filename}
                </span>
              )}
            </div>

            {activePrediction && (
              <div style={{ display: 'flex', gap: 8 }}>
                <button
                  type="button"
                  className="btn btn-secondary"
                  style={{ padding: '6px 11px', fontSize: '0.78rem' }}
                  onClick={() => setViewMode((m) => (m === 'split' ? 'panels' : 'split'))}
                >
                  {viewMode === 'split' ? (
                    <>
                      <Grid3X3 size={14} /> 3-Panel
                    </>
                  ) : (
                    <>
                      <ImageIcon size={14} /> Split Slider
                    </>
                  )}
                </button>
                <button
                  type="button"
                  className="btn btn-secondary"
                  style={{ padding: '6px 11px', fontSize: '0.78rem' }}
                  onClick={handleDownloadOverlay}
                >
                  <Download size={14} /> Save PNG
                </button>
              </div>
            )}
          </div>

          {/* Main Image Viewport with Laser Scan Animation */}
          <div
            className="stage-viewport"
            onDragOver={(e) => e.preventDefault()}
            onDrop={(e) => {
              e.preventDefault()
              const f = e.dataTransfer.files?.[0]
              if (f) void runOnFile(f)
            }}
          >
            {loading && (
              <div className="scan-overlay">
                <div className="scan-beam" />
                <span>Analyzing {category.replace('_', ' ')} surface...</span>
              </div>
            )}

            {activePrediction ? (
              <>
                <div
                  className={`floating-verdict ${
                    activePrediction.status === 'Anomaly' ? 'reject' : 'pass'
                  }`}
                >
                  {activePrediction.status === 'Anomaly' ? (
                    <>
                      <XCircle size={14} /> REJECT · DEFECT
                    </>
                  ) : (
                    <>
                      <CheckCircle2 size={14} /> PASS · NORMAL
                    </>
                  )}
                </div>

                {viewMode === 'split' ? (
                  <SplitImageSlider
                    originalSrc={activePrediction.original_png}
                    overlaySrc={activePrediction.overlay_png}
                    leftLabel="Original"
                    rightLabel={`Overlay (${activePrediction.bounding_boxes.length} zone${
                      activePrediction.bounding_boxes.length === 1 ? '' : 's'
                    })`}
                  />
                ) : (
                  <div className="panel-grid-3">
                    <div className="visual-frame">
                      <img src={activePrediction.original_png} alt="Original" />
                      <div className="visual-caption">Original</div>
                    </div>
                    <div className="visual-frame">
                      <img src={activePrediction.heatmap_png} alt="Heatmap" />
                      <div className="visual-caption">Anomaly Map</div>
                    </div>
                    <div className="visual-frame">
                      <img src={activePrediction.overlay_png} alt="Overlay" />
                      <div className="visual-caption">Localized Overlay</div>
                    </div>
                  </div>
                )}
              </>
            ) : (
              <div className="empty-state">
                <Sparkles size={32} style={{ color: '#818cf8' }} />
                <h3>Click any test sample below or drop an image here</h3>
                <p>
                  Instant pixel-level defect inspection with interactive before/after slider and
                  verified ground-truth comparison.
                </p>
              </div>
            )}
          </div>

          {/* Horizontal Filmstrip (Sentinex style — 1-click unseen test samples + Upload) */}
          <input
            ref={fileInputRef}
            type="file"
            accept="image/*"
            hidden
            onChange={(e) => {
              const f = e.target.files?.[0]
              if (f) void runOnFile(f)
            }}
          />
          <div className="filmstrip">
            <button
              type="button"
              className="film-upload-tile"
              onClick={() => fileInputRef.current?.click()}
              title="Upload your own product image"
            >
              <Upload size={18} />
              <span>Upload</span>
            </button>

            {samples.map((s) => (
              <button
                key={s.sample_id}
                type="button"
                className={`film-tile ${selectedSampleId === s.sample_id ? 'selected' : ''}`}
                disabled={loading || !isCategoryReady}
                onClick={() => void runOnSample(s.sample_id)}
                title={`Click to inspect unseen test sample: ${s.defect_type}/${s.filename}`}
              >
                <img src={s.thumbnail_png} alt={s.filename} />
                <div className={`film-label ${s.is_anomalous ? 'reject' : 'pass'}`}>
                  {s.is_anomalous ? s.defect_type.replace('_', ' ') : 'PASS · good'}
                </div>
              </button>
            ))}
          </div>
        </section>

        {/* Slim Right Telemetry Stack (Clean & Uncluttered) */}
        <aside style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
          {/* 1. Score vs Threshold Gauge */}
          <div className="card" style={{ padding: '16px 18px' }}>
            <h3 className="card-title" style={{ marginBottom: 12 }}>
              Decision Telemetry
            </h3>
            {activePrediction ? (
              <>
                <ScoreGauge
                  score={activePrediction.anomaly_score}
                  threshold={activePrediction.image_threshold}
                  status={activePrediction.status}
                />
                {activePrediction.ground_truth && (
                  <div
                    style={{
                      marginTop: 12,
                      paddingTop: 12,
                      borderTop: '1px solid var(--border)',
                    }}
                  >
                    <div
                      style={{
                        display: 'flex',
                        justifyContent: 'space-between',
                        alignItems: 'center',
                        marginBottom: 8,
                      }}
                    >
                      <span style={{ fontSize: '0.78rem', fontWeight: 600 }}>Ground Truth</span>
                      <span
                        className={`badge ${
                          activePrediction.ground_truth.prediction_correct
                            ? 'badge-pass'
                            : 'badge-reject'
                        }`}
                      >
                        {activePrediction.ground_truth.prediction_correct ? 'Match' : 'Mismatch'}
                      </span>
                    </div>
                    {activePrediction.ground_truth.has_gt_mask && (
                      <div
                        style={{
                          display: 'grid',
                          gridTemplateColumns: '1fr 1fr',
                          gap: 8,
                          marginBottom: 10,
                        }}
                      >
                        <div className="gauge-box" style={{ padding: '8px 10px' }}>
                          <div className="kpi-label">Pixel IoU</div>
                          <div className="mono" style={{ fontWeight: 700, fontSize: '0.95rem' }}>
                            {activePrediction.ground_truth.pixel_iou?.toFixed(3) ?? '—'}
                          </div>
                        </div>
                        <div className="gauge-box" style={{ padding: '8px 10px' }}>
                          <div className="kpi-label">Pixel Dice</div>
                          <div className="mono" style={{ fontWeight: 700, fontSize: '0.95rem' }}>
                            {activePrediction.ground_truth.pixel_dice?.toFixed(3) ?? '—'}
                          </div>
                        </div>
                      </div>
                    )}
                    {activePrediction.ground_truth.gt_mask_png && (
                      <div className="visual-frame">
                        <img
                          src={activePrediction.ground_truth.gt_mask_png}
                          alt="Ground Truth Mask"
                        />
                        <div className="visual-caption">
                          <span>GT Mask ({activePrediction.ground_truth.defect_type})</span>
                        </div>
                      </div>
                    )}
                  </div>
                )}
              </>
            ) : (
              <p style={{ margin: 0, fontSize: '0.82rem', color: 'var(--text-muted)' }}>
                Run an inspection to see live anomaly score vs calibrated operating threshold.
              </p>
            )}
          </div>

          {/* 2. Verified Model Performance Bars (Sentinex bottom-right style!) */}
          {catBench && (
            <div className="card" style={{ padding: '16px 18px' }}>
              <div
                style={{
                  display: 'flex',
                  justifyContent: 'space-between',
                  alignItems: 'center',
                  marginBottom: 12,
                }}
              >
                <h3 className="card-title" style={{ margin: 0 }}>
                  Model Performance
                </h3>
                <span className="badge badge-accent">{category}</span>
              </div>

              <div className="perf-row">
                <div className="perf-top">
                  <span style={{ color: 'var(--text-secondary)' }}>Image AUROC</span>
                  <span className="mono" style={{ fontWeight: 600 }}>
                    {(catBench.image_auroc * 100).toFixed(1)}%
                  </span>
                </div>
                <div className="perf-bar-bg">
                  <div
                    className="perf-bar-fill"
                    style={{ width: `${Math.min(100, catBench.image_auroc * 100)}%` }}
                  />
                </div>
              </div>

              <div className="perf-row">
                <div className="perf-top">
                  <span style={{ color: 'var(--text-secondary)' }}>Pixel AUROC</span>
                  <span className="mono" style={{ fontWeight: 600 }}>
                    {(catBench.pixel_auroc * 100).toFixed(1)}%
                  </span>
                </div>
                <div className="perf-bar-bg">
                  <div
                    className="perf-bar-fill"
                    style={{ width: `${Math.min(100, catBench.pixel_auroc * 100)}%` }}
                  />
                </div>
              </div>

              <div className="perf-row">
                <div className="perf-top">
                  <span style={{ color: 'var(--text-secondary)' }}>Image F1</span>
                  <span className="mono" style={{ fontWeight: 600 }}>
                    {(catBench.image_f1 * 100).toFixed(1)}%
                  </span>
                </div>
                <div className="perf-bar-bg">
                  <div
                    className="perf-bar-fill indigo"
                    style={{ width: `${Math.min(100, catBench.image_f1 * 100)}%` }}
                  />
                </div>
              </div>
            </div>
          )}

          {/* 3. Recent Inspections Feed (top 3, clean & clickable) */}
          {history.length > 0 && (
            <div className="card" style={{ padding: '16px 18px' }}>
              <h3 className="card-title" style={{ marginBottom: 10 }}>
                Recent Inspections
              </h3>
              <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                {history.slice(0, 3).map((entry) => (
                  <button
                    key={entry.id}
                    type="button"
                    className="feed-item"
                    onClick={() => onSelectHistory(entry.prediction)}
                  >
                    <img
                      src={entry.prediction.overlay_png}
                      alt={entry.prediction.filename}
                      className="feed-thumb"
                    />
                    <div style={{ minWidth: 0, flex: 1 }}>
                      <div
                        style={{
                          fontSize: '0.8rem',
                          fontWeight: 600,
                          overflow: 'hidden',
                          textOverflow: 'ellipsis',
                          whiteSpace: 'nowrap',
                        }}
                      >
                        {entry.prediction.filename}
                      </div>
                      <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>
                        {entry.timestamp} ·{' '}
                        <span className="mono">{entry.prediction.anomaly_score.toFixed(3)}</span>
                      </div>
                    </div>
                    <span
                      className={`badge ${
                        entry.prediction.status === 'Anomaly' ? 'badge-reject' : 'badge-pass'
                      }`}
                    >
                      {entry.prediction.status === 'Anomaly' ? 'REJECT' : 'PASS'}
                    </span>
                  </button>
                ))}
              </div>
            </div>
          )}
        </aside>
      </div>
    </div>
  )
}
