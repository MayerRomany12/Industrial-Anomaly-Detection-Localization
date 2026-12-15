import { useEffect, useRef, useState } from 'react'
import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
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
  onPredictionComplete: (prediction: PredictionResponse) => void
}

export function InspectView({
  models,
  categories,
  defaultModel,
  activePrediction,
  onPredictionComplete,
}: InspectViewProps) {
  const [category, setCategory] = useState<string>(categories[0]?.name || 'bottle')
  const [model, setModel] = useState<string>(defaultModel || 'efficientad')
  const [sourceMode, setSourceMode] = useState<'upload' | 'sample'>('sample')

  const [selectedFile, setSelectedFile] = useState<File | null>(null)
  const [previewUrl, setPreviewUrl] = useState<string | null>(null)
  const [isDragging, setIsDragging] = useState(false)

  const [samples, setSamples] = useState<SampleItem[]>([])
  const [samplesLoading, setSamplesLoading] = useState(false)
  const [selectedSampleId, setSelectedSampleId] = useState<string | null>(null)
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
    setSamplesLoading(true)
    fetchSamples(category, 2)
      .then((res) => {
        if (cancelled) return
        setSamples(res.samples)
        if (res.samples.length > 0) {
          // Prefer first anomalous sample so first-click demo immediately highlights a defect
          const firstAnom = res.samples.find((s) => s.is_anomalous) || res.samples[0]
          setSelectedSampleId(firstAnom.sample_id)
        } else {
          setSelectedSampleId(null)
          setSourceMode('upload')
        }
      })
      .catch(() => {
        if (!cancelled) {
          setSamples([])
          setSelectedSampleId(null)
        }
      })
      .finally(() => {
        if (!cancelled) setSamplesLoading(false)
      })
    return () => {
      cancelled = true
    }
  }, [category])

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl)
    }
  }, [previewUrl])

  const selectedModelInfo = models.find((m) => m.name === model)
  const isCategoryReady = selectedModelInfo
    ? selectedModelInfo.available_categories.includes(category)
    : false

  const handleFilePick = (file: File | null) => {
    if (!file) return
    if (previewUrl) URL.revokeObjectURL(previewUrl)
    setSelectedFile(file)
    setPreviewUrl(URL.createObjectURL(file))
    setError(null)
  }

  const handleRun = async () => {
    setError(null)
    setLoading(true)
    try {
      let result: PredictionResponse
      if (sourceMode === 'upload') {
        if (!selectedFile) {
          setError('Please select an image file first.')
          setLoading(false)
          return
        }
        result = await predictUpload({
          file: selectedFile,
          model,
          category,
          colormap,
          overlayAlpha,
          drawBoxes,
        })
      } else {
        if (!selectedSampleId) {
          setError('Please pick a test sample first.')
          setLoading(false)
          return
        }
        result = await predictSample({
          sampleId: selectedSampleId,
          model,
          colormap,
          overlayAlpha,
          drawBoxes,
          includeGroundTruth,
        })
      }
      onPredictionComplete(result)
    } catch (err) {
      if (err instanceof ApiError) {
        setError(`HTTP ${err.status}: ${err.message}`)
      } else {
        setError(err instanceof Error ? err.message : 'Inference request failed.')
      }
    } finally {
      setLoading(false)
    }
  }

  const handleDownloadOverlay = () => {
    if (!activePrediction) return
    const link = document.createElement('a')
    link.href = activePrediction.overlay_png
    link.download = `overlay_${activePrediction.model_name}_${activePrediction.category}.png`
    link.click()
  }

  const canRun =
    !loading &&
    ((sourceMode === 'upload' && selectedFile !== null) ||
      (sourceMode === 'sample' && selectedSampleId !== null))

  return (
    <div className="inspect-grid">
      {/* Left Control Card — Clean & Uncluttered */}
      <aside className="card">
        <h2 className="card-title">Inspection Setup</h2>
        <p className="card-subtitle">Select category, model, and part image.</p>

        <div className="field">
          <label className="field-label" htmlFor="cat-select">
            Product Category
          </label>
          <select
            id="cat-select"
            className="select-input"
            value={category}
            onChange={(e) => setCategory(e.target.value)}
          >
            {categories.map((c) => (
              <option key={c.name} value={c.name}>
                {c.display_name} ({c.group})
              </option>
            ))}
          </select>
        </div>

        <div className="field">
          <label className="field-label" htmlFor="model-select">
            Detection Model
          </label>
          <select
            id="model-select"
            className="select-input"
            value={model}
            onChange={(e) => setModel(e.target.value)}
          >
            {models.map((m) => {
              const ready = m.available_categories.includes(category)
              return (
                <option key={m.name} value={m.name}>
                  {m.display_name} — {ready ? 'Ready' : 'Checkpoint Missing'}
                </option>
              )
            })}
          </select>
        </div>

        {!isCategoryReady && selectedModelInfo && (
          <div className="alert alert-warn">
            <AlertTriangle size={16} style={{ flexShrink: 0, marginTop: 2 }} />
            <div>
              <strong>{selectedModelInfo.display_name}</strong> checkpoint for{' '}
              <code>{category}</code> is not in <code>artifacts/{model}/{category}/</code>.
            </div>
          </div>
        )}

        <div className="segmented" role="tablist">
          <button
            type="button"
            className={`segmented-btn ${sourceMode === 'sample' ? 'active' : ''}`}
            onClick={() => setSourceMode('sample')}
          >
            Quick Test Sample
          </button>
          <button
            type="button"
            className={`segmented-btn ${sourceMode === 'upload' ? 'active' : ''}`}
            onClick={() => setSourceMode('upload')}
          >
            Upload Image
          </button>
        </div>

        {sourceMode === 'upload' ? (
          <div
            className={`dropzone ${isDragging ? 'dragging' : ''}`}
            onClick={() => fileInputRef.current?.click()}
            onDragOver={(e) => {
              e.preventDefault()
              setIsDragging(true)
            }}
            onDragLeave={() => setIsDragging(false)}
            onDrop={(e) => {
              e.preventDefault()
              setIsDragging(false)
              handleFilePick(e.dataTransfer.files[0] || null)
            }}
          >
            <input
              ref={fileInputRef}
              type="file"
              accept="image/*"
              hidden
              onChange={(e) => handleFilePick(e.target.files?.[0] || null)}
            />
            {previewUrl ? (
              <>
                <img src={previewUrl} alt="Preview" className="dropzone-preview" />
                <div style={{ fontSize: '0.8rem', fontWeight: 600 }}>{selectedFile?.name}</div>
                <div style={{ fontSize: '0.74rem', color: 'var(--text-muted)' }}>
                  Click or drop to replace
                </div>
              </>
            ) : (
              <>
                <Upload size={24} style={{ color: 'var(--primary)', marginBottom: 6 }} />
                <div style={{ fontSize: '0.86rem', fontWeight: 600 }}>
                  Drop product image here
                </div>
                <div style={{ fontSize: '0.76rem', color: 'var(--text-muted)', marginTop: 2 }}>
                  PNG, JPG, BMP, or TIFF
                </div>
              </>
            )}
          </div>
        ) : (
          <div>
            <div
              style={{
                display: 'flex',
                justifyContent: 'space-between',
                alignItems: 'center',
                marginBottom: 8,
              }}
            >
              <span className="field-label" style={{ margin: 0 }}>
                Unseen Official Test Samples
              </span>
              <span style={{ fontSize: '0.73rem', color: 'var(--text-muted)' }}>
                {samplesLoading ? 'Loading...' : `${samples.length} available`}
              </span>
            </div>

            {samples.length === 0 && !samplesLoading ? (
              <div className="alert alert-warn">
                No local MVTec samples detected. Switch to <strong>Upload Image</strong>.
              </div>
            ) : (
              <div className="sample-grid">
                {samples.map((s) => (
                  <button
                    key={s.sample_id}
                    type="button"
                    className={`sample-tile ${selectedSampleId === s.sample_id ? 'selected' : ''}`}
                    onClick={() => setSelectedSampleId(s.sample_id)}
                    title={`${s.defect_type} / ${s.filename}`}
                  >
                    <img src={s.thumbnail_png} alt={s.filename} />
                    <div className={`sample-tag ${s.is_anomalous ? 'anom' : 'good'}`}>
                      {s.is_anomalous ? s.defect_type.replace('_', ' ') : 'good'}
                    </div>
                  </button>
                ))}
              </div>
            )}

            <label
              style={{
                display: 'flex',
                alignItems: 'center',
                gap: 8,
                fontSize: '0.82rem',
                color: 'var(--text-secondary)',
                marginBottom: 14,
                cursor: 'pointer',
              }}
            >
              <input
                type="checkbox"
                checked={includeGroundTruth}
                onChange={(e) => setIncludeGroundTruth(e.target.checked)}
              />
              Show Ground Truth &amp; Live IoU / Dice
            </label>
          </div>
        )}

        {/* Collapsible Display Options */}
        <button
          type="button"
          className="settings-toggle"
          onClick={() => setShowSettings((prev) => !prev)}
        >
          <span style={{ display: 'inline-flex', alignItems: 'center', gap: 7 }}>
            <SlidersHorizontal size={14} /> Display Settings
          </span>
          {showSettings ? <ChevronUp size={15} /> : <ChevronDown size={15} />}
        </button>

        {showSettings && (
          <div className="settings-panel">
            <div className="field">
              <label className="field-label" htmlFor="cmap-select">
                Heatmap Colormap
              </label>
              <select
                id="cmap-select"
                className="select-input"
                value={colormap}
                onChange={(e) => setColormap(e.target.value as ColormapName)}
              >
                <option value="turbo">Turbo (Recommended)</option>
                <option value="inferno">Inferno</option>
                <option value="magma">Magma</option>
                <option value="jet">Jet</option>
              </select>
            </div>
            <div className="field">
              <label className="field-label" htmlFor="alpha-slider">
                Overlay Opacity: <span className="mono">{Math.round(overlayAlpha * 100)}%</span>
              </label>
              <input
                id="alpha-slider"
                type="range"
                min={0}
                max={1}
                step={0.04}
                value={overlayAlpha}
                onChange={(e) => setOverlayAlpha(Number(e.target.value))}
                style={{ width: '100%' }}
              />
            </div>
            <label
              style={{
                display: 'flex',
                alignItems: 'center',
                gap: 8,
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
              Draw defect bounding boxes
            </label>
          </div>
        )}

        <button
          type="button"
          className="btn btn-primary btn-full"
          disabled={!canRun}
          onClick={handleRun}
        >
          <Play size={16} />
          {loading ? 'Inspecting Part...' : 'Run Inspection'}
        </button>
      </aside>

      {/* Right Main Inspection Stage */}
      <section className="card">
        {error && (
          <div className="alert alert-error">
            <XCircle size={17} style={{ flexShrink: 0, marginTop: 2 }} />
            <div>{error}</div>
          </div>
        )}

        {!activePrediction ? (
          <div className="empty-state">
            <Sparkles size={34} style={{ color: 'var(--primary)', opacity: 0.7 }} />
            <h3>Ready for Visual Inspection</h3>
            <p>
              Pick an unseen official MVTec test sample or upload a product photo on the left, then
              click <strong>Run Inspection</strong> to inspect pixel-level localization.
            </p>
          </div>
        ) : (
          <div>
            {/* Clean Verdict Banner */}
            <div
              className={`verdict-banner ${
                activePrediction.status === 'Anomaly' ? 'reject' : 'pass'
              }`}
            >
              <div>
                <h2 className="verdict-heading">
                  {activePrediction.status === 'Anomaly' ? (
                    <>
                      <XCircle size={20} /> DEFECT DETECTED — REJECT
                    </>
                  ) : (
                    <>
                      <CheckCircle2 size={20} /> PASS — NORMAL PART
                    </>
                  )}
                </h2>
                <div className="verdict-sub">
                  {activePrediction.model_display_name} ·{' '}
                  {activePrediction.category.replace('_', ' ')} · {activePrediction.filename} ·{' '}
                  <span className="mono">
                    {activePrediction.original_size[1]}×{activePrediction.original_size[0]} px
                  </span>
                </div>
              </div>
              <div style={{ display: 'flex', gap: 8 }}>
                <button
                  type="button"
                  className="btn btn-secondary"
                  onClick={() => setViewMode((m) => (m === 'split' ? 'panels' : 'split'))}
                >
                  {viewMode === 'split' ? (
                    <>
                      <Grid3X3 size={15} /> 3-Panel View
                    </>
                  ) : (
                    <>
                      <ImageIcon size={15} /> Split Slider
                    </>
                  )}
                </button>
                <button type="button" className="btn btn-secondary" onClick={handleDownloadOverlay}>
                  <Download size={15} /> Save Overlay
                </button>
              </div>
            </div>

            {/* 4 Clean KPI Cards */}
            <div className="kpi-grid">
              <div className="kpi-card">
                <div className="kpi-label">Anomaly Score</div>
                <div className="kpi-value">{activePrediction.anomaly_score.toFixed(4)}</div>
              </div>
              <div className="kpi-card">
                <div className="kpi-label">Threshold</div>
                <div className="kpi-value">
                  {activePrediction.image_threshold !== null
                    ? activePrediction.image_threshold.toFixed(4)
                    : 'N/A'}
                </div>
              </div>
              <div className="kpi-card">
                <div className="kpi-label">Defect Area</div>
                <div className="kpi-value">
                  {activePrediction.defect_area_percent.toFixed(2)}%
                </div>
              </div>
              <div className="kpi-card">
                <div className="kpi-label">Latency</div>
                <div className="kpi-value">{activePrediction.inference_time_ms.toFixed(1)} ms</div>
              </div>
            </div>

            {/* Visual Score vs Threshold Gauge */}
            <ScoreGauge
              score={activePrediction.anomaly_score}
              threshold={activePrediction.image_threshold}
              status={activePrediction.status}
            />

            {/* Main Visual Inspector: Interactive Split Slider or 3-Panel Grid */}
            {viewMode === 'split' ? (
              <div>
                <SplitImageSlider
                  originalSrc={activePrediction.original_png}
                  overlaySrc={activePrediction.overlay_png}
                  leftLabel="Original Image"
                  rightLabel={`Overlay (${activePrediction.bounding_boxes.length} region${
                    activePrediction.bounding_boxes.length === 1 ? '' : 's'
                  })`}
                />
                <p
                  style={{
                    textAlign: 'center',
                    fontSize: '0.78rem',
                    color: 'var(--text-muted)',
                    marginTop: 10,
                  }}
                >
                  Drag the slider handle left or right to compare the original part with localized
                  defects at native {activePrediction.original_size[1]}×
                  {activePrediction.original_size[0]} resolution.
                </p>
              </div>
            ) : (
              <div className="panel-grid-3">
                <div className="visual-frame">
                  <img src={activePrediction.original_png} alt="Original" />
                  <div className="visual-caption">
                    <span>Original</span>
                    <span className="mono">
                      {activePrediction.original_size[1]}×{activePrediction.original_size[0]}
                    </span>
                  </div>
                </div>
                <div className="visual-frame">
                  <img src={activePrediction.heatmap_png} alt="Heatmap" />
                  <div className="visual-caption">
                    <span>Anomaly Map</span>
                    <span>{activePrediction.colormap}</span>
                  </div>
                </div>
                <div className="visual-frame">
                  <img src={activePrediction.overlay_png} alt="Overlay" />
                  <div className="visual-caption">
                    <span>Localized Overlay</span>
                    <span>{activePrediction.bounding_boxes.length} box(es)</span>
                  </div>
                </div>
              </div>
            )}

            {/* Ground Truth Verification Panel (for Official Unseen Test Samples) */}
            {activePrediction.ground_truth && (
              <div className="gt-card">
                <div>
                  <div
                    style={{
                      display: 'flex',
                      alignItems: 'center',
                      gap: 8,
                      marginBottom: 8,
                      flexWrap: 'wrap',
                    }}
                  >
                    <strong style={{ fontSize: '0.9rem' }}>Ground Truth Verification</strong>
                    <span
                      className={`badge ${
                        activePrediction.ground_truth.prediction_correct
                          ? 'badge-pass'
                          : 'badge-reject'
                      }`}
                    >
                      {activePrediction.ground_truth.prediction_correct
                        ? 'Prediction Matches GT'
                        : 'Prediction Mismatch'}
                    </span>
                  </div>
                  <p style={{ margin: '0 0 12px', fontSize: '0.84rem', color: 'var(--text-secondary)' }}>
                    Official unseen test label:{' '}
                    <strong>{activePrediction.ground_truth.true_status}</strong> (defect type:{' '}
                    <code>{activePrediction.ground_truth.defect_type}</code>).
                  </p>
                  {activePrediction.ground_truth.has_gt_mask && (
                    <div
                      style={{
                        display: 'grid',
                        gridTemplateColumns: 'repeat(3, 1fr)',
                        gap: 10,
                      }}
                    >
                      <div className="kpi-card" style={{ background: '#ffffff' }}>
                        <div className="kpi-label">Pixel IoU</div>
                        <div className="kpi-value" style={{ fontSize: '1.05rem' }}>
                          {activePrediction.ground_truth.pixel_iou?.toFixed(3) ?? 'N/A'}
                        </div>
                      </div>
                      <div className="kpi-card" style={{ background: '#ffffff' }}>
                        <div className="kpi-label">Pixel Dice</div>
                        <div className="kpi-value" style={{ fontSize: '1.05rem' }}>
                          {activePrediction.ground_truth.pixel_dice?.toFixed(3) ?? 'N/A'}
                        </div>
                      </div>
                      <div className="kpi-card" style={{ background: '#ffffff' }}>
                        <div className="kpi-label">GT Area</div>
                        <div className="kpi-value" style={{ fontSize: '1.05rem' }}>
                          {activePrediction.ground_truth.gt_area_percent.toFixed(2)}%
                        </div>
                      </div>
                    </div>
                  )}
                </div>

                {activePrediction.ground_truth.gt_mask_png && (
                  <div className="visual-frame">
                    <img
                      src={activePrediction.ground_truth.gt_mask_png}
                      alt="Ground Truth Mask"
                    />
                    <div className="visual-caption">
                      <span>Official Ground Truth Mask</span>
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>
        )}
      </section>
    </div>
  )
}
