import { useEffect, useRef, useState } from 'react'
import { CheckCircle2, Download, Layers, PackageCheck, Play, Upload, XCircle } from 'lucide-react'
import { ApiError, fetchBatchPresets, predictBatch, predictPresetBatch } from '../api/client'
import type {
  BatchItemResult,
  BatchPresetId,
  BatchPresetInfo,
  BatchResponse,
  CategoryInfo,
  ColormapName,
  ModelInfo,
} from '../types/api'
import { CustomSelect } from './CustomSelect'

interface BatchViewProps {
  models: ModelInfo[]
  categories: CategoryInfo[]
  defaultModel: string
}

export function BatchView({ models, categories, defaultModel }: BatchViewProps) {
  const [category, setCategory] = useState(categories[0]?.name || 'bottle')
  const [model, setModel] = useState(defaultModel || 'efficientad')
  const [colormap, setColormap] = useState<ColormapName>('turbo')
  const [batchSource, setBatchSource] = useState<'preset' | 'upload'>('preset')

  const [presets, setPresets] = useState<BatchPresetInfo[]>([])
  const [presetsLoading, setPresetsLoading] = useState(false)
  const [selectedPreset, setSelectedPreset] = useState<BatchPresetId>('balanced_shift')

  const [files, setFiles] = useState<File[]>([])
  const [result, setResult] = useState<BatchResponse | null>(null)
  const [selectedItem, setSelectedItem] = useState<BatchItemResult | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const inputRef = useRef<HTMLInputElement | null>(null)

  useEffect(() => {
    let cancelled = false
    setPresetsLoading(true)
    fetchBatchPresets(category)
      .then((res) => {
        if (cancelled) return
        setPresets(res.presets)
        if (res.presets.length > 0) {
          const keep = res.presets.some((p) => p.preset_id === selectedPreset)
          if (!keep) setSelectedPreset(res.presets[0].preset_id)
        } else {
          setBatchSource('upload')
        }
      })
      .catch(() => {
        if (!cancelled) setPresets([])
      })
      .finally(() => {
        if (!cancelled) setPresetsLoading(false)
      })
    return () => {
      cancelled = true
    }
  }, [category, selectedPreset])

  const runPreset = async (presetToRun: BatchPresetId = selectedPreset) => {
    setSelectedPreset(presetToRun)
    setLoading(true)
    setError(null)
    setSelectedItem(null)
    try {
      const res = await predictPresetBatch({
        category,
        model,
        presetId: presetToRun,
        colormap,
        overlayAlpha: 0.48,
        drawBoxes: true,
      })
      setResult(res)
      const firstAnom =
        res.items.find((it) => it.status === 'Anomaly' && it.prediction !== null) ||
        res.items.find((it) => it.prediction !== null) ||
        null
      setSelectedItem(firstAnom)
    } catch (err) {
      setError(
        err instanceof ApiError
          ? `HTTP ${err.status}: ${err.message}`
          : err instanceof Error
            ? err.message
            : 'Preset batch inspection failed.',
      )
    } finally {
      setLoading(false)
    }
  }

  const runCustomUpload = async () => {
    if (files.length === 0) return
    setLoading(true)
    setError(null)
    setSelectedItem(null)
    try {
      const res = await predictBatch({
        files,
        model,
        category,
        colormap,
        overlayAlpha: 0.48,
        drawBoxes: true,
      })
      setResult(res)
      const firstValid = res.items.find((it) => it.prediction !== null) || null
      setSelectedItem(firstValid)
    } catch (err) {
      setError(
        err instanceof ApiError
          ? `HTTP ${err.status}: ${err.message}`
          : err instanceof Error
            ? err.message
            : 'Batch inspection failed.',
      )
    } finally {
      setLoading(false)
    }
  }

  const exportCsv = () => {
    if (!result) return
    const headers = [
      'filename',
      'status',
      'true_status',
      'anomaly_score',
      'image_threshold',
      'defect_area_percent',
      'num_defect_regions',
      'inference_time_ms',
      'error',
    ]
    const rows = result.items.map((it) =>
      [
        it.filename,
        it.status ?? 'Error',
        it.prediction?.ground_truth?.true_status ?? '',
        it.anomaly_score ?? '',
        it.image_threshold ?? '',
        it.defect_area_percent ?? '',
        it.num_defect_regions,
        it.inference_time_ms ?? '',
        (it.error ?? '').replace(/,/g, ';'),
      ].join(','),
    )
    const blob = new Blob([[headers.join(','), ...rows].join('\n')], { type: 'text/csv' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `batch_qa_${result.model_name}_${result.category}.csv`
    a.click()
    URL.revokeObjectURL(url)
  }

  const exportJson = () => {
    if (!result) return
    const slim = {
      ...result,
      items: result.items.map(({ prediction, ...rest }) => ({
        ...rest,
        true_status: prediction?.ground_truth?.true_status ?? null,
        prediction_correct: prediction?.ground_truth?.prediction_correct ?? null,
      })),
    }
    const blob = new Blob([JSON.stringify(slim, null, 2)], { type: 'application/json' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `batch_qa_${result.model_name}_${result.category}.json`
    a.click()
    URL.revokeObjectURL(url)
  }

  const hasGtColumn = Boolean(result?.items.some((it) => it.prediction?.ground_truth))

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 20 }}>
      <div className="card">
        <div
          style={{
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'flex-start',
            flexWrap: 'wrap',
            gap: 14,
            marginBottom: 18,
          }}
        >
          <div>
            <h2 className="card-title">Batch Factory-Line Inspection</h2>
            <p className="card-subtitle" style={{ marginBottom: 0 }}>
              Run ready-made official MVTec test batches in one click, or upload your own images.
            </p>
          </div>

          <div className="segmented">
            <button
              type="button"
              className={`segmented-btn ${batchSource === 'preset' ? 'active' : ''}`}
              onClick={() => setBatchSource('preset')}
            >
              Ready Test Batches
            </button>
            <button
              type="button"
              className={`segmented-btn ${batchSource === 'upload' ? 'active' : ''}`}
              onClick={() => setBatchSource('upload')}
            >
              Upload Files
            </button>
          </div>
        </div>

        <div
          style={{
            display: 'flex',
            flexWrap: 'wrap',
            gap: 14,
            marginBottom: 18,
          }}
        >
          <div>
            <span className="field-label">Product Category</span>
            <CustomSelect
              value={category}
              options={categories.map((c) => ({
                value: c.name,
                label: c.display_name,
                meta: c.group,
              }))}
              onChange={setCategory}
              minWidth={210}
            />
          </div>
          <div>
            <span className="field-label">Detection Model</span>
            <CustomSelect
              value={model}
              options={models.map((m) => ({
                value: m.name,
                label: m.display_name,
                meta: m.available_categories.includes(category) ? 'Ready' : 'Missing',
              }))}
              onChange={setModel}
              minWidth={210}
            />
          </div>
          <div>
            <span className="field-label">Heatmap Style</span>
            <CustomSelect
              value={colormap}
              options={[
                { value: 'turbo', label: 'Turbo' },
                { value: 'inferno', label: 'Inferno' },
                { value: 'magma', label: 'Magma' },
                { value: 'jet', label: 'Jet' },
              ]}
              onChange={(v) => setColormap(v as ColormapName)}
              minWidth={165}
            />
          </div>
        </div>

        {batchSource === 'preset' ? (
          <div>
            {presetsLoading ? (
              <div style={{ padding: '18px 0', color: 'var(--text-secondary)', fontSize: '0.86rem' }}>
                Loading official test batches for {category.replace('_', ' ')}...
              </div>
            ) : presets.length === 0 ? (
              <div className="alert alert-warn">
                No local MVTec test batches found. Switch to <strong>Upload Files</strong>.
              </div>
            ) : (
              <div className="preset-batch-grid">
                {presets.map((p) => {
                  const active = selectedPreset === p.preset_id
                  return (
                    <div
                      key={p.preset_id}
                      className={`preset-batch-card ${active ? 'selected' : ''}`}
                      onClick={() => setSelectedPreset(p.preset_id)}
                    >
                      <div
                        style={{
                          display: 'flex',
                          justifyContent: 'space-between',
                          alignItems: 'center',
                          gap: 8,
                          marginBottom: 6,
                        }}
                      >
                        <span style={{ fontWeight: 700, fontSize: '0.94rem' }}>{p.title}</span>
                        <span className="badge badge-accent">{p.total_count} parts</span>
                      </div>

                      <p
                        style={{
                          margin: '0 0 12px',
                          fontSize: '0.8rem',
                          color: 'var(--text-secondary)',
                          lineHeight: 1.45,
                        }}
                      >
                        {p.description}
                      </p>

                      {p.thumbnails.length > 0 && (
                        <div className="preset-thumbs">
                          {p.thumbnails.map((src, i) => (
                            <img key={i} src={src} alt="Sample preview" />
                          ))}
                        </div>
                      )}

                      <div
                        style={{
                          display: 'flex',
                          justifyContent: 'space-between',
                          alignItems: 'center',
                          marginTop: 12,
                          gap: 8,
                        }}
                      >
                        <div style={{ display: 'flex', gap: 6 }}>
                          <span className="badge badge-pass">{p.normal_count} Normal</span>
                          <span className="badge badge-reject">{p.anomalous_count} Defect</span>
                        </div>
                        <button
                          type="button"
                          className={`btn ${active ? 'btn-primary' : 'btn-secondary'}`}
                          style={{ height: 34, padding: '0 13px', fontSize: '0.78rem' }}
                          disabled={loading}
                          onClick={(e) => {
                            e.stopPropagation()
                            void runPreset(p.preset_id)
                          }}
                        >
                          <Play size={13} />
                          {loading && active ? 'Running...' : 'Run Batch'}
                        </button>
                      </div>
                    </div>
                  )
                })}
              </div>
            )}
          </div>
        ) : (
          <>
            <div
              className="dropzone"
              onClick={() => inputRef.current?.click()}
              onDragOver={(e) => e.preventDefault()}
              onDrop={(e) => {
                e.preventDefault()
                setFiles(Array.from(e.dataTransfer.files))
              }}
            >
              <input
                ref={inputRef}
                type="file"
                accept="image/*"
                multiple
                hidden
                onChange={(e) => setFiles(Array.from(e.target.files || []))}
              />
              <Upload size={22} style={{ color: 'var(--accent-light)', marginBottom: 6 }} />
              <div style={{ fontSize: '0.88rem', fontWeight: 600 }}>
                {files.length > 0
                  ? `${files.length} image(s) queued for inspection`
                  : 'Click or drop multiple product images (up to 32)'}
              </div>
              {files.length > 0 && (
                <div style={{ fontSize: '0.76rem', color: 'var(--text-muted)', marginTop: 4 }}>
                  {files
                    .slice(0, 5)
                    .map((f) => f.name)
                    .join(', ')}
                  {files.length > 5 ? ` +${files.length - 5} more` : ''}
                </div>
              )}
            </div>

            <button
              type="button"
              className="btn btn-primary"
              disabled={loading || files.length === 0}
              onClick={runCustomUpload}
            >
              <Play size={16} />
              {loading ? `Inspecting ${files.length} parts...` : 'Run Custom Batch'}
            </button>
          </>
        )}

        {error && (
          <div className="alert alert-error" style={{ marginTop: 14, marginBottom: 0 }}>
            <XCircle size={17} style={{ flexShrink: 0, marginTop: 2 }} />
            <div>{error}</div>
          </div>
        )}
      </div>

      {result && (
        <div className="card animate-in">
          <div
            style={{
              display: 'flex',
              justifyContent: 'space-between',
              alignItems: 'center',
              flexWrap: 'wrap',
              gap: 12,
              marginBottom: 16,
            }}
          >
            <div>
              <h3 className="card-title" style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                <Layers size={17} style={{ color: '#60a5fa' }} /> Batch QA Report ·{' '}
                {result.model_display_name} ({result.category.replace('_', ' ')})
              </h3>
              <p className="card-subtitle" style={{ marginBottom: 0 }}>
                Click any row below to inspect its aligned anomaly heatmap and localized overlay.
              </p>
            </div>
            <div style={{ display: 'flex', gap: 8 }}>
              <button type="button" className="btn btn-secondary" onClick={exportCsv}>
                <Download size={15} /> CSV
              </button>
              <button type="button" className="btn btn-secondary" onClick={exportJson}>
                <Download size={15} /> JSON
              </button>
            </div>
          </div>

          <div className="kpi-strip">
            <div className="kpi-tile">
              <div className="kpi-label">Total Parts</div>
              <div className="kpi-value">{result.total}</div>
            </div>
            <div className="kpi-tile">
              <div className="kpi-label">Passed</div>
              <div className="kpi-value pass">{result.passed}</div>
            </div>
            <div className="kpi-tile">
              <div className="kpi-label">Rejected</div>
              <div className="kpi-value reject">{result.rejected}</div>
            </div>
            <div className="kpi-tile">
              <div className="kpi-label">Pass Rate</div>
              <div className="kpi-value accent">{result.pass_rate_percent.toFixed(1)}%</div>
            </div>
          </div>

          <div className="table-wrap" style={{ marginBottom: selectedItem?.prediction ? 20 : 0 }}>
            <table className="qa-table">
              <thead>
                <tr>
                  <th>Part Image</th>
                  <th>Decision</th>
                  {hasGtColumn && <th>Ground Truth</th>}
                  <th>Score</th>
                  <th>Threshold</th>
                  <th>Defect Area</th>
                  <th>Latency</th>
                </tr>
              </thead>
              <tbody>
                {result.items.map((item) => {
                  const gt = item.prediction?.ground_truth
                  return (
                    <tr
                      key={`${item.index}-${item.filename}`}
                      className={item.prediction ? 'clickable' : ''}
                      style={
                        selectedItem?.index === item.index
                          ? { backgroundColor: 'var(--accent-soft)' }
                          : undefined
                      }
                      onClick={() => item.prediction && setSelectedItem(item)}
                    >
                      <td style={{ fontWeight: 600 }}>{item.filename}</td>
                      <td>
                        {item.error ? (
                          <span className="badge badge-reject">Error</span>
                        ) : item.status === 'Anomaly' ? (
                          <span className="badge badge-reject">
                            <XCircle size={13} /> Reject
                          </span>
                        ) : (
                          <span className="badge badge-pass">
                            <CheckCircle2 size={13} /> Pass
                          </span>
                        )}
                      </td>
                      {hasGtColumn && (
                        <td>
                          {gt ? (
                            <span
                              className={`badge ${
                                gt.prediction_correct ? 'badge-pass' : 'badge-reject'
                              }`}
                            >
                              <PackageCheck size={12} />
                              {gt.true_status === 'Anomaly' ? 'Defect' : 'Normal'} ·{' '}
                              {gt.prediction_correct ? 'Match' : 'Miss'}
                            </span>
                          ) : (
                            '—'
                          )}
                        </td>
                      )}
                      <td className="mono">
                        {item.anomaly_score !== null ? item.anomaly_score.toFixed(4) : '—'}
                      </td>
                      <td className="mono">
                        {item.image_threshold !== null ? item.image_threshold.toFixed(4) : '—'}
                      </td>
                      <td className="mono">
                        {item.defect_area_percent !== null
                          ? `${item.defect_area_percent.toFixed(2)}%`
                          : '—'}
                      </td>
                      <td className="mono">
                        {item.inference_time_ms !== null
                          ? `${item.inference_time_ms.toFixed(1)} ms`
                          : item.error || '—'}
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>

          {selectedItem?.prediction && (
            <div>
              <h4 style={{ margin: '0 0 12px', fontSize: '0.92rem' }}>
                Selected Part: <strong>{selectedItem.filename}</strong>
              </h4>
              <div className="panel-grid-3">
                <div className="visual-frame">
                  <img src={selectedItem.prediction.original_png} alt="Original" />
                  <div className="visual-caption">Original Image</div>
                </div>
                <div className="visual-frame">
                  <img src={selectedItem.prediction.heatmap_png} alt="Heatmap" />
                  <div className="visual-caption">Anomaly Heatmap</div>
                </div>
                <div className="visual-frame">
                  <img src={selectedItem.prediction.overlay_png} alt="Overlay" />
                  <div className="visual-caption">Localized Result</div>
                </div>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  )
}
