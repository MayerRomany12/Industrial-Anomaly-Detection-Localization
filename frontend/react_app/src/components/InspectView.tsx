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
  Target,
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
import { CustomSelect } from './CustomSelect'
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
    if (defaultModel && models.some((m) => m.name === defaultModel)) {
      setModel(defaultModel)
    }
  }, [defaultModel, models])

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

  const executeSampleScan = async (sampleId: string, targetModel = model) => {
    setError(null)
    setUploadedFile(null)
    setSelectedSampleId(sampleId)
    setLoading(true)
    try {
      const res = await predictSample({
        sampleId,
        model: targetModel,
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

  const executeFileScan = async (file: File, targetModel = model) => {
    setError(null)
    setUploadedFile(file)
    setSelectedSampleId(null)
    setLoading(true)
    try {
      const res = await predictUpload({
        file,
        model: targetModel,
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

  // Interactive 1-click model pill switch: auto-re-runs if an active inspection exists!
  const handleModelSwitch = (nextModel: string) => {
    setModel(nextModel)
    const info = models.find((m) => m.name === nextModel)
    const ready = info?.available_categories.includes(category)
    if (!ready || loading) return

    if (uploadedFile && activePrediction) {
      void executeFileScan(uploadedFile, nextModel)
    } else if (selectedSampleId && activePrediction && activePrediction.category === category) {
      void executeSampleScan(selectedSampleId, nextModel)
    }
  }

  const handlePrimaryRun = () => {
    if (uploadedFile) {
      void executeFileScan(uploadedFile, model)
    } else if (selectedSampleId) {
      void executeSampleScan(selectedSampleId, model)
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
  const activeModelIndex = Math.max(
    0,
    models.findIndex((m) => m.name === model),
  )

  const categoryOptions = categories.map((c) => ({
    value: c.name,
    label: c.display_name,
    meta: c.group,
  }))

  const colormapOptions = [
    { value: 'turbo', label: 'Turbo' },
    { value: 'inferno', label: 'Inferno' },
    { value: 'magma', label: 'Magma' },
    { value: 'jet', label: 'Jet' },
  ]

  return (
    <div>
      {/* Clean Header + Custom Curved Category Dropdown + Interactive Sliding 4-Model Pill Bar */}
      <div className="page-header">
        <div>
          <div className="station-eyebrow">Live Defect Inspection</div>
          <h1 className="page-title">Visual Quality Control</h1>
          <p className="page-subtitle">
            Detect surface anomalies and localize defective regions at native image resolution.
          </p>
        </div>

        <div className="header-controls">
          <CustomSelect
            ariaLabel="Product Category"
            value={category}
            options={categoryOptions}
            onChange={setCategory}
            minWidth={172}
          />

          {models.length === 4 ? (
            <div className="model-pill-bar" role="tablist" aria-label="Detection Model">
              <div
                className="model-pill-glider"
                style={{ transform: `translateX(${activeModelIndex * 100}%)` }}
              />
              {models.map((m) => (
                <button
                  key={m.name}
                  type="button"
                  className={`model-pill-btn ${model === m.name ? 'active' : ''}`}
                  onClick={() => handleModelSwitch(m.name)}
                >
                  {m.display_name}
                </button>
              ))}
            </div>
          ) : (
            <CustomSelect
              ariaLabel="Detection Model"
              value={model}
              options={models.map((m) => ({ value: m.name, label: m.display_name }))}
              onChange={handleModelSwitch}
            />
          )}

          <button
            type="button"
            className={`btn btn-secondary ${showSettings ? 'active-mode' : ''}`}
            onClick={() => setShowSettings((prev) => !prev)}
          >
            <SlidersHorizontal size={15} /> Display
          </button>

          <button
            type="button"
            className="btn btn-primary"
            disabled={loading || !isCategoryReady}
            onClick={handlePrimaryRun}
          >
            <Play size={15} /> {loading ? 'Inspecting...' : 'Inspect'}
          </button>
        </div>
      </div>

      {/* Collapsible Display Settings */}
      {showSettings && (
        <div className="settings-bar animate-in">
          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <span className="field-label" style={{ margin: 0 }}>
              Heatmap Style
            </span>
            <CustomSelect
              ariaLabel="Heatmap Colormap"
              value={colormap}
              options={colormapOptions}
              onChange={(v) => setColormap(v as ColormapName)}
              minWidth={130}
            />
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <span className="field-label" style={{ margin: 0 }}>
              Overlay Opacity <span className="mono">{Math.round(overlayAlpha * 100)}%</span>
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
              fontSize: '0.82rem',
              color: 'var(--text-secondary)',
              cursor: 'pointer',
            }}
          >
            <input
              type="checkbox"
              checked={drawBoxes}
              onChange={(e) => setDrawBoxes(e.target.checked)}
            />
            Bounding Boxes
          </label>

          <label
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: 7,
              fontSize: '0.82rem',
              color: 'var(--text-secondary)',
              cursor: 'pointer',
            }}
          >
            <input
              type="checkbox"
              checked={includeGroundTruth}
              onChange={(e) => setIncludeGroundTruth(e.target.checked)}
            />
            Ground Truth IoU / Dice
          </label>
        </div>
      )}

      {!isCategoryReady && selectedModelInfo && (
        <div className="alert alert-warn">
          <AlertTriangle size={16} style={{ flexShrink: 0, marginTop: 2 }} />
          <div>
            <strong>{selectedModelInfo.display_name}</strong> weights for <code>{category}</code>{' '}
            are not found in <code>artifacts/{model}/{category}/</code>.
          </div>
        </div>
      )}

      {error && (
        <div className="alert alert-error">
          <XCircle size={16} style={{ flexShrink: 0, marginTop: 2 }} />
          <div>{error}</div>
        </div>
      )}

      {/* 4 Interactive Tilt KPI Cards */}
      <div className="kpi-strip">
        <div className="kpi-tile tilt-card">
          <span className="kpi-label">Session Summary</span>
          <div style={{ display: 'flex', alignItems: 'baseline', gap: 10 }}>
            <span className="kpi-value pass">
              <AnimatedNumber value={sessionPass} />
            </span>
            <span style={{ color: 'var(--text-muted)' }}>/</span>
            <span className="kpi-value reject">
              <AnimatedNumber value={sessionReject} />
            </span>
          </div>
          <span className="kpi-sub">Passed vs. Rejected parts</span>
        </div>

        <div className="kpi-tile tilt-card">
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
              : 'Select a sample below'}
          </span>
        </div>

        <div className="kpi-tile tilt-card">
          <span className="kpi-label">Defect Area</span>
          <span className="kpi-value warn">
            <AnimatedNumber
              value={activePrediction?.defect_area_percent}
              decimals={2}
              suffix="%"
            />
          </span>
          <span className="kpi-sub">
            {activePrediction
              ? `${activePrediction.bounding_boxes.length} region(s) detected`
              : 'Damaged surface ratio'}
          </span>
        </div>

        <div className="kpi-tile tilt-card">
          <span className="kpi-label">Inference Time</span>
          <span className="kpi-value accent">
            <AnimatedNumber
              value={activePrediction?.inference_time_ms}
              decimals={1}
              suffix=" ms"
            />
          </span>
          <span className="kpi-sub">
            {activePrediction
              ? `${activePrediction.original_size[1]} × ${activePrediction.original_size[0]} px`
              : selectedModelInfo?.display_name || 'Ready'}
          </span>
        </div>
      </div>

      {/* Main 2-Column Stage + Interactive 3D & Telemetry Column */}
      <div className="qc-grid">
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
                Inspection Canvas
              </h2>
              <span className="live-indicator">
                <span className="live-dot" /> Ready
              </span>
              {activePrediction && (
                <span style={{ fontSize: '0.78rem', color: 'var(--text-muted)' }}>
                  {activePrediction.model_display_name} · {activePrediction.filename}
                </span>
              )}
            </div>

            {activePrediction && (
              <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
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
                    <ImageIcon size={13} /> Split View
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
                  style={{ height: 34, padding: '0 12px', fontSize: '0.76rem' }}
                  onClick={handleDownloadOverlay}
                >
                  <Download size={13} /> Save PNG
                </button>
              </div>
            )}
          </div>

          <div
            className={`stage-viewport ${loading ? 'is-scanning' : activePrediction ? 'is-locked' : ''}`}
            onDragOver={(e) => e.preventDefault()}
            onDrop={(e) => {
              e.preventDefault()
              const f = e.dataTransfer.files?.[0]
              if (f) void executeFileScan(f, model)
            }}
          >
            <div className="hud-corner tl" />
            <div className="hud-corner tr" />
            <div className="hud-corner bl" />
            <div className="hud-corner br" />

            {loading && (
              <div className="scan-overlay">
                <div className="scan-sensor-trail" />
                <span>
                  Inspecting {category.replace('_', ' ')} with {selectedModelInfo?.display_name}...
                </span>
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
                      <XCircle size={14} /> Defect Detected
                    </>
                  ) : (
                    <>
                      <CheckCircle2 size={14} /> Normal Part
                    </>
                  )}
                </div>

                {viewMode === 'split' && (
                  <SplitImageSlider
                    originalSrc={activePrediction.original_png}
                    overlaySrc={activePrediction.overlay_png}
                    leftLabel="Original"
                    rightLabel="Defect Overlay"
                  />
                )}

                {viewMode === 'panels' && (
                  <div className="panel-grid-3 shutter-reveal">
                    <div className="visual-frame">
                      <img src={activePrediction.original_png} alt="Original" />
                      <div className="visual-caption">Original Image</div>
                    </div>
                    <div className="visual-frame">
                      <img src={activePrediction.heatmap_png} alt="Heatmap" />
                      <div className="visual-caption">Anomaly Heatmap</div>
                    </div>
                    <div className="visual-frame">
                      <img src={activePrediction.overlay_png} alt="Overlay" />
                      <div className="visual-caption">Localized Result</div>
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
                <h3>Pick a test sample below or drop any product photo</h3>
                <p>
                  Compare before/after localization with the split slider, 3-panel heatmaps, or
                  interactive <strong>3D Surface Topology</strong>.
                </p>
              </div>
            )}
          </div>

          {/* Interactive Localized Defect Region Chips */}
          {activePrediction && activePrediction.bounding_boxes.length > 0 && (
            <div className="zone-chips-bar animate-in">
              {activePrediction.bounding_boxes.slice(0, 4).map((box, idx) => (
                <span key={`${box.x}-${box.y}-${idx}`} className="zone-chip">
                  <Target size={12} />
                  Region {idx + 1} · {box.area_percent.toFixed(2)}% area ({box.width}×{box.height}{' '}
                  px)
                </span>
              ))}
            </div>
          )}

          {/* Bottom Test Sample Filmstrip */}
          <input
            ref={fileInputRef}
            type="file"
            accept="image/*"
            hidden
            onChange={(e) => {
              const f = e.target.files?.[0]
              if (f) void executeFileScan(f, model)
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
                onClick={() => void executeSampleScan(s.sample_id, model)}
                title={`Inspect unseen test image: ${s.defect_type}/${s.filename}`}
              >
                <img src={s.thumbnail_png} alt={s.filename} />
                <div className={`film-label ${s.is_anomalous ? 'reject' : 'pass'}`}>
                  {s.is_anomalous ? s.defect_type.replace('_', ' ') : 'Normal'}
                </div>
              </button>
            ))}
          </div>
        </section>

        {/* Right Telemetry Stack */}
        <aside style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
          {/* 1. Interactive 3D Factory Cell */}
          <FactoryCell3D
            status={activePrediction?.status ?? null}
            scanning={loading}
            category={category}
            height={224}
          />

          {/* 2. Radial Precision Arc Gauge + Ground Truth */}
          <div className="card" style={{ padding: '16px 18px' }}>
            <h3 className="card-title" style={{ marginBottom: 11 }}>
              Score vs. Threshold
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
                      marginTop: 13,
                      paddingTop: 13,
                      borderTop: '1px solid var(--border)',
                    }}
                  >
                    <div
                      style={{
                        display: 'flex',
                        justifyContent: 'space-between',
                        alignItems: 'center',
                        marginBottom: 9,
                      }}
                    >
                      <span style={{ fontSize: '0.8rem', fontWeight: 600 }}>
                        Ground Truth Check
                      </span>
                      <span
                        className={`badge ${
                          activePrediction.ground_truth.prediction_correct
                            ? 'badge-pass'
                            : 'badge-reject'
                        }`}
                      >
                        {activePrediction.ground_truth.prediction_correct ? 'Verified' : 'Mismatch'}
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
                        <div className="gauge-box" style={{ padding: '8px 11px' }}>
                          <div className="kpi-label">Pixel IoU</div>
                          <div className="mono" style={{ fontWeight: 700, fontSize: '0.96rem' }}>
                            {activePrediction.ground_truth.pixel_iou?.toFixed(3) ?? '—'}
                          </div>
                        </div>
                        <div className="gauge-box" style={{ padding: '8px 11px' }}>
                          <div className="kpi-label">Pixel Dice</div>
                          <div className="mono" style={{ fontWeight: 700, fontSize: '0.96rem' }}>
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
                          <span>Ground Truth ({activePrediction.ground_truth.defect_type})</span>
                        </div>
                      </div>
                    )}
                  </div>
                )}
              </>
            ) : (
              <p style={{ margin: 0, fontSize: '0.82rem', color: 'var(--text-muted)' }}>
                Click any test sample to inspect live decision score and ground-truth accuracy.
              </p>
            )}
          </div>

          {/* 3. Category Benchmark Bars */}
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
                  Category Accuracy
                </h3>
                <span className="badge badge-accent">{category.replace('_', ' ')}</span>
              </div>

              <div className="perf-row">
                <div className="perf-top">
                  <span style={{ color: 'var(--text-secondary)' }}>Image AUROC</span>
                  <span className="mono" style={{ fontWeight: 700 }}>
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
                  <span className="mono" style={{ fontWeight: 700 }}>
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
                  <span className="mono" style={{ fontWeight: 700 }}>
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

          {/* 4. Recent Scans */}
          {history.length > 0 && (
            <div className="card" style={{ padding: '16px 18px' }}>
              <h3 className="card-title" style={{ marginBottom: 10 }}>
                Recent Scans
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
                        {entry.prediction.model_display_name} ·{' '}
                        <span className="mono">{entry.prediction.anomaly_score.toFixed(3)}</span>
                      </div>
                    </div>
                    <span
                      className={`badge ${
                        entry.prediction.status === 'Anomaly' ? 'badge-reject' : 'badge-pass'
                      }`}
                    >
                      {entry.prediction.status === 'Anomaly' ? 'Defect' : 'Normal'}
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
