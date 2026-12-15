import { useEffect, useRef, useState } from 'react'
import {
  AlertTriangle,
  Box,
  CheckCircle2,
  Crosshair,
  Download,
  Grid3X3,
  Image as ImageIcon,
  Play,
  SlidersHorizontal,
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
import { AnimatedNumber } from './AnimatedNumber'
import { Anomaly3DViewer } from './Anomaly3DViewer'
import { FactoryCell3D } from './FactoryCell3D'
import { RadialScoreArc } from './RadialScoreArc'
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

type ViewportMode = 'split' | 'panels' | '3d'
const VIEW_MODES: ViewportMode[] = ['split', 'panels', '3d']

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

  const [viewMode, setViewMode] = useState<ViewportMode>('split')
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
    link.download = `qualora_${activePrediction.model_name}_${activePrediction.category}.png`
    link.click()
  }

  const activeModeIndex = VIEW_MODES.indexOf(viewMode)

  return (
    <div>
      {/* Precision Industrial Station Header */}
      <div className="page-header">
        <div>
          <div className="station-eyebrow">
            <span>QUALORA AOI · BAY 04</span>
            <span>·</span>
            <span>OPTICAL SURFACE TELEMETRY</span>
          </div>
          <h1 className="page-title">Automated Optical Inspection</h1>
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
            className={`btn btn-secondary ${showSettings ? 'active-mode' : ''}`}
            onClick={() => setShowSettings((prev) => !prev)}
          >
            <SlidersHorizontal size={15} /> Optics
          </button>

          <button
            type="button"
            className="btn btn-primary"
            disabled={loading || !isCategoryReady}
            onClick={handlePrimaryRun}
          >
            <Play size={15} /> {loading ? 'Scanning...' : 'Scan Part'}
          </button>
        </div>
      </div>

      {/* Collapsible Optical Settings Strip */}
      {showSettings && (
        <div className="settings-bar animate-in">
          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <span className="field-label" style={{ margin: 0 }}>
              Thermal Map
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
              Overlay <span className="mono">{Math.round(overlayAlpha * 100)}%</span>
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

          <label
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: 7,
              fontSize: '0.8rem',
              color: 'var(--text-secondary)',
              cursor: 'pointer',
            }}
          >
            <input
              type="checkbox"
              checked={drawBoxes}
              onChange={(e) => setDrawBoxes(e.target.checked)}
            />
            Defect Boxes
          </label>

          <label
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: 7,
              fontSize: '0.8rem',
              color: 'var(--text-secondary)',
              cursor: 'pointer',
            }}
          >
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
            <code>artifacts/{model}/{category}/</code>.
          </div>
        </div>
      )}

      {error && (
        <div className="alert alert-error">
          <XCircle size={16} style={{ flexShrink: 0, marginTop: 2 }} />
          <div>{error}</div>
        </div>
      )}

      {/* Animated Count-Up Telemetry Strip */}
      <div className="kpi-strip">
        <div className="kpi-tile">
          <span className="kpi-label">Line Pass / Reject</span>
          <div style={{ display: 'flex', alignItems: 'baseline', gap: 10 }}>
            <span className="kpi-value pass">
              <AnimatedNumber value={sessionPass} />
            </span>
            <span style={{ color: 'var(--text-muted)' }}>/</span>
            <span className="kpi-value reject">
              <AnimatedNumber value={sessionReject} />
            </span>
          </div>
          <span className="kpi-sub">Active session counter</span>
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
            <AnimatedNumber value={activePrediction?.anomaly_score} decimals={4} />
          </span>
          <span className="kpi-sub">
            {activePrediction?.image_threshold !== null &&
            activePrediction?.image_threshold !== undefined
              ? `Threshold ${activePrediction.image_threshold.toFixed(4)}`
              : 'Awaiting optical scan'}
          </span>
        </div>

        <div className="kpi-tile">
          <span className="kpi-label">Defect Coverage</span>
          <span className="kpi-value warn">
            <AnimatedNumber
              value={activePrediction?.defect_area_percent}
              decimals={2}
              suffix="%"
            />
          </span>
          <span className="kpi-sub">
            {activePrediction
              ? `${activePrediction.bounding_boxes.length} defect zone(s) mapped`
              : 'Pixel-level localization'}
          </span>
        </div>

        <div className="kpi-tile">
          <span className="kpi-label">Cycle Latency</span>
          <span className="kpi-value accent">
            <AnimatedNumber
              value={activePrediction?.inference_time_ms}
              decimals={1}
              suffix=" ms"
            />
          </span>
          <span className="kpi-sub">
            {activePrediction
              ? `Native ${activePrediction.original_size[1]}×${activePrediction.original_size[0]} px`
              : selectedModelInfo?.display_name || 'GPU Accelerated'}
          </span>
        </div>
      </div>

      {/* Main 2-Column Optical Console + 3D Digital Twin Telemetry */}
      <div className="qc-grid">
        {/* Left/Center: Live Optical Stage */}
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
            <div style={{ display: 'flex', alignItems: 'center', gap: 11 }}>
              <h2 className="card-title" style={{ margin: 0 }}>
                Optical Feed
              </h2>
              <span className="live-indicator">
                <span className="live-dot" /> Live
              </span>
              {activePrediction && (
                <span className="mono" style={{ fontSize: '0.74rem', color: 'var(--text-muted)' }}>
                  {activePrediction.filename}
                </span>
              )}
            </div>

            {activePrediction && (
              <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                {/* Spring-Gliding Mode Switcher */}
                <div className="mode-pill-track" role="tablist">
                  <div
                    className="mode-pill-glider"
                    style={{ transform: `translateX(${activeModeIndex * 100}%)` }}
                  />
                  <button
                    type="button"
                    className={`mode-pill-btn ${viewMode === 'split' ? 'active' : ''}`}
                    onClick={() => setViewMode('split')}
                  >
                    <ImageIcon size={13} /> Split
                  </button>
                  <button
                    type="button"
                    className={`mode-pill-btn ${viewMode === 'panels' ? 'active' : ''}`}
                    onClick={() => setViewMode('panels')}
                  >
                    <Grid3X3 size={13} /> 3-Panel
                  </button>
                  <button
                    type="button"
                    className={`mode-pill-btn ${viewMode === '3d' ? 'active' : ''}`}
                    onClick={() => setViewMode('3d')}
                  >
                    <Box size={13} /> 3D Surface
                  </button>
                </div>

                <button
                  type="button"
                  className="btn btn-secondary"
                  style={{ padding: '6px 10px', fontSize: '0.75rem' }}
                  onClick={handleDownloadOverlay}
                >
                  <Download size={13} /> PNG
                </button>
              </div>
            )}
          </div>

          {/* Precision Optical Viewport with Spring-Locking Focus Reticles */}
          <div
            className={`stage-viewport ${loading ? 'is-scanning' : activePrediction ? 'is-locked' : ''}`}
            onDragOver={(e) => e.preventDefault()}
            onDrop={(e) => {
              e.preventDefault()
              const f = e.dataTransfer.files?.[0]
              if (f) void runOnFile(f)
            }}
          >
            <div className="hud-corner tl" />
            <div className="hud-corner tr" />
            <div className="hud-corner bl" />
            <div className="hud-corner br" />

            {loading && (
              <div className="scan-overlay">
                <div className="scan-sensor-trail" />
                <span>ACQUIRING SURFACE PROFILE · {category.replace('_', ' ').toUpperCase()}</span>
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

                {viewMode === 'split' && (
                  <SplitImageSlider
                    originalSrc={activePrediction.original_png}
                    overlaySrc={activePrediction.overlay_png}
                    leftLabel="RAW OPTICS"
                    rightLabel={`DEFECT MAP (${activePrediction.bounding_boxes.length})`}
                  />
                )}

                {viewMode === 'panels' && (
                  <div className="panel-grid-3 shutter-reveal">
                    <div className="visual-frame">
                      <img src={activePrediction.original_png} alt="Original" />
                      <div className="visual-caption">RAW OPTICS</div>
                    </div>
                    <div className="visual-frame">
                      <img src={activePrediction.heatmap_png} alt="Heatmap" />
                      <div className="visual-caption">ANOMALY MAP</div>
                    </div>
                    <div className="visual-frame">
                      <img src={activePrediction.overlay_png} alt="Overlay" />
                      <div className="visual-caption">LOCALIZED OVERLAY</div>
                    </div>
                  </div>
                )}

                {viewMode === '3d' && (
                  <Anomaly3DViewer
                    overlayPng={activePrediction.overlay_png}
                    heatmapPng={activePrediction.heatmap_png}
                    status={activePrediction.status}
                    height={430}
                  />
                )}
              </>
            ) : (
              <div className="empty-state">
                <Crosshair size={30} style={{ color: '#60a5fa' }} />
                <h3>Select a test part on the conveyor strip or drop an image</h3>
                <p>
                  Inspect parts with spring-calibrated split comparison, 3-panel thermal views, and
                  real-time <strong>3D Defect Surface Topology</strong>.
                </p>
              </div>
            )}
          </div>

          {/* Bottom Conveyor Sample Filmstrip */}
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
              title="Upload your own part image"
            >
              <Upload size={18} />
              <span>UPLOAD</span>
            </button>

            {samples.map((s) => (
              <button
                key={s.sample_id}
                type="button"
                className={`film-tile ${selectedSampleId === s.sample_id ? 'selected' : ''}`}
                disabled={loading || !isCategoryReady}
                onClick={() => void runOnSample(s.sample_id)}
                title={`Click to scan unseen test part: ${s.defect_type}/${s.filename}`}
              >
                <img src={s.thumbnail_png} alt={s.filename} />
                <div className={`film-label ${s.is_anomalous ? 'reject' : 'pass'}`}>
                  {s.is_anomalous ? s.defect_type.replace('_', ' ') : 'PASS · GOOD'}
                </div>
              </button>
            ))}
          </div>
        </section>

        {/* Right Telemetry Stack: Live 3D Factory Cell + Radial Precision Arc + Performance */}
        <aside style={{ display: 'flex', flexDirection: 'column', gap: 15 }}>
          {/* 1. Interactive 3D Qualora Factory Inspection Cell */}
          <FactoryCell3D
            status={activePrediction?.status ?? null}
            scanning={loading}
            category={category}
            height={226}
          />

          {/* 2. Precision Radial SVG Arc Gauge + Optional Ground Truth */}
          <div className="card" style={{ padding: '15px 17px' }}>
            <h3 className="card-title" style={{ marginBottom: 10 }}>
              Decision Telemetry
            </h3>
            {activePrediction ? (
              <>
                <RadialScoreArc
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
                      <span style={{ fontSize: '0.76rem', fontWeight: 600 }}>Ground Truth</span>
                      <span
                        className={`badge ${
                          activePrediction.ground_truth.prediction_correct
                            ? 'badge-pass'
                            : 'badge-reject'
                        }`}
                      >
                        {activePrediction.ground_truth.prediction_correct ? 'MATCH' : 'MISMATCH'}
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
                        <div className="gauge-box" style={{ padding: '7px 10px' }}>
                          <div className="kpi-label">Pixel IoU</div>
                          <div className="mono" style={{ fontWeight: 700, fontSize: '0.92rem' }}>
                            {activePrediction.ground_truth.pixel_iou?.toFixed(3) ?? '—'}
                          </div>
                        </div>
                        <div className="gauge-box" style={{ padding: '7px 10px' }}>
                          <div className="kpi-label">Pixel Dice</div>
                          <div className="mono" style={{ fontWeight: 700, fontSize: '0.92rem' }}>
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
                          <span>GT MASK · {activePrediction.ground_truth.defect_type}</span>
                        </div>
                      </div>
                    )}
                  </div>
                )}
              </>
            ) : (
              <p style={{ margin: 0, fontSize: '0.8rem', color: 'var(--text-muted)' }}>
                Click any part in the conveyor strip to stream live optical anomaly telemetry.
              </p>
            )}
          </div>

          {/* 3. Model Performance Bars */}
          {catBench && (
            <div className="card" style={{ padding: '15px 17px' }}>
              <div
                style={{
                  display: 'flex',
                  justifyContent: 'space-between',
                  alignItems: 'center',
                  marginBottom: 11,
                }}
              >
                <h3 className="card-title" style={{ margin: 0 }}>
                  Model Benchmark
                </h3>
                <span className="badge badge-accent">{category.toUpperCase()}</span>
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
                    className="perf-bar-fill accent"
                    style={{ width: `${Math.min(100, catBench.image_f1 * 100)}%` }}
                  />
                </div>
              </div>
            </div>
          )}

          {/* 4. Compact Recent Feed */}
          {history.length > 0 && (
            <div className="card" style={{ padding: '15px 17px' }}>
              <h3 className="card-title" style={{ marginBottom: 10 }}>
                Recent Line Scans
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
                          fontSize: '0.78rem',
                          fontWeight: 600,
                          overflow: 'hidden',
                          textOverflow: 'ellipsis',
                          whiteSpace: 'nowrap',
                        }}
                      >
                        {entry.prediction.filename}
                      </div>
                      <div style={{ fontSize: '0.7rem', color: 'var(--text-muted)' }}>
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
