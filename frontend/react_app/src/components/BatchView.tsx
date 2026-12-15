import { useRef, useState } from 'react'
import { CheckCircle2, Download, Layers, Play, Upload, XCircle } from 'lucide-react'
import { ApiError, predictBatch } from '../api/client'
import type { BatchItemResult, BatchResponse, CategoryInfo, ColormapName, ModelInfo } from '../types/api'

interface BatchViewProps {
  models: ModelInfo[]
  categories: CategoryInfo[]
  defaultModel: string
}

export function BatchView({ models, categories, defaultModel }: BatchViewProps) {
  const [category, setCategory] = useState(categories[0]?.name || 'bottle')
  const [model, setModel] = useState(defaultModel || 'efficientad')
  const [colormap, setColormap] = useState<ColormapName>('turbo')
  const [files, setFiles] = useState<File[]>([])
  const [result, setResult] = useState<BatchResponse | null>(null)
  const [selectedItem, setSelectedItem] = useState<BatchItemResult | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const inputRef = useRef<HTMLInputElement | null>(null)

  const handleRun = async () => {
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
      items: result.items.map(({ prediction: _p, ...rest }) => rest),
    }
    const blob = new Blob([JSON.stringify(slim, null, 2)], { type: 'application/json' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `batch_qa_${result.model_name}_${result.category}.json`
    a.click()
    URL.revokeObjectURL(url)
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 20 }}>
      <div className="card">
        <h2 className="card-title">Batch Factory-Line Inspection</h2>
        <p className="card-subtitle">
          Upload a batch of parts from the same category for automated Pass/Reject QA and report
          export.
        </p>

        <div
          style={{
            display: 'grid',
            gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 1fr))',
            gap: 14,
            marginBottom: 16,
          }}
        >
          <div>
            <label className="field-label" htmlFor="batch-cat">
              Product Category
            </label>
            <select
              id="batch-cat"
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
          </div>
          <div>
            <label className="field-label" htmlFor="batch-model">
              Detection Model
            </label>
            <select
              id="batch-model"
              className="select-input"
              value={model}
              onChange={(e) => setModel(e.target.value)}
            >
              {models.map((m) => (
                <option key={m.name} value={m.name}>
                  {m.display_name}{' '}
                  {m.available_categories.includes(category) ? '· Ready' : '· Missing'}
                </option>
              ))}
            </select>
          </div>
          <div>
            <label className="field-label" htmlFor="batch-cmap">
              Colormap
            </label>
            <select
              id="batch-cmap"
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
        </div>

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
          <Upload size={22} style={{ color: 'var(--primary)', marginBottom: 6 }} />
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

        {error && (
          <div className="alert alert-error">
            <XCircle size={17} style={{ flexShrink: 0, marginTop: 2 }} />
            <div>{error}</div>
          </div>
        )}

        <button
          type="button"
          className="btn btn-primary"
          disabled={loading || files.length === 0}
          onClick={handleRun}
        >
          <Play size={16} />
          {loading ? `Inspecting ${files.length} parts...` : 'Run Batch QA'}
        </button>
      </div>

      {result && (
        <div className="card">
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
                <Layers size={17} /> Batch QA Report · {result.model_display_name} ({result.category})
              </h3>
              <p className="card-subtitle" style={{ marginBottom: 0 }}>
                Click any row below to inspect its aligned anomaly map and localized overlay.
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

          <div className="kpi-grid">
            <div className="kpi-card">
              <div className="kpi-label">Total Parts</div>
              <div className="kpi-value">{result.total}</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Passed</div>
              <div className="kpi-value" style={{ color: 'var(--pass)' }}>
                {result.passed}
              </div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Rejected</div>
              <div className="kpi-value" style={{ color: 'var(--reject)' }}>
                {result.rejected}
              </div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Pass Rate</div>
              <div className="kpi-value">{result.pass_rate_percent.toFixed(1)}%</div>
            </div>
          </div>

          <div className="table-wrap" style={{ marginBottom: selectedItem?.prediction ? 20 : 0 }}>
            <table className="qa-table">
              <thead>
                <tr>
                  <th>File</th>
                  <th>Status</th>
                  <th>Score</th>
                  <th>Threshold</th>
                  <th>Defect Area</th>
                  <th>Latency</th>
                </tr>
              </thead>
              <tbody>
                {result.items.map((item) => (
                  <tr
                    key={`${item.index}-${item.filename}`}
                    className={item.prediction ? 'clickable' : ''}
                    style={
                      selectedItem?.index === item.index
                        ? { backgroundColor: 'var(--primary-soft)' }
                        : undefined
                    }
                    onClick={() => item.prediction && setSelectedItem(item)}
                  >
                    <td style={{ fontWeight: 500 }}>{item.filename}</td>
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
                ))}
              </tbody>
            </table>
          </div>

          {selectedItem?.prediction && (
            <div>
              <h4 style={{ margin: '0 0 12px', fontSize: '0.9rem' }}>
                Selected Part: <strong>{selectedItem.filename}</strong>
              </h4>
              <div className="panel-grid-3">
                <div className="visual-frame">
                  <img src={selectedItem.prediction.original_png} alt="Original" />
                  <div className="visual-caption">Original</div>
                </div>
                <div className="visual-frame">
                  <img src={selectedItem.prediction.heatmap_png} alt="Heatmap" />
                  <div className="visual-caption">Anomaly Map</div>
                </div>
                <div className="visual-frame">
                  <img src={selectedItem.prediction.overlay_png} alt="Overlay" />
                  <div className="visual-caption">Localized Overlay</div>
                </div>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  )
}
