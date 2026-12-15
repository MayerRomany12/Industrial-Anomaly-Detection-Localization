import { useEffect, useRef, useState } from 'react'
import { AlertCircle, CheckCircle2, Play, Upload, XCircle } from 'lucide-react'
import { ApiError, compareSample, compareUpload, fetchSamples } from '../api/client'
import type { CategoryInfo, CompareResponse, ModelInfo, SampleItem } from '../types/api'

interface CompareViewProps {
  models: ModelInfo[]
  categories: CategoryInfo[]
}

export function CompareView({ models, categories }: CompareViewProps) {
  const [category, setCategory] = useState(categories[0]?.name || 'bottle')
  const [selectedModels, setSelectedModels] = useState<string[]>(models.map((m) => m.name))
  const [sourceMode, setSourceMode] = useState<'sample' | 'upload'>('sample')
  const [file, setFile] = useState<File | null>(null)
  const [samples, setSamples] = useState<SampleItem[]>([])
  const [sampleId, setSampleId] = useState<string | null>(null)
  const [result, setResult] = useState<CompareResponse | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const fileRef = useRef<HTMLInputElement | null>(null)

  useEffect(() => {
    let cancelled = false
    fetchSamples(category, 2)
      .then((res) => {
        if (cancelled) return
        setSamples(res.samples)
        const firstAnom = res.samples.find((s) => s.is_anomalous) || res.samples[0]
        setSampleId(firstAnom ? firstAnom.sample_id : null)
        if (res.samples.length === 0) setSourceMode('upload')
      })
      .catch(() => {
        if (!cancelled) {
          setSamples([])
          setSampleId(null)
        }
      })
    return () => {
      cancelled = true
    }
  }, [category])

  const toggleModel = (name: string) => {
    setSelectedModels((prev) =>
      prev.includes(name) ? prev.filter((m) => m !== name) : [...prev, name],
    )
  }

  const handleRun = async () => {
    if (selectedModels.length === 0) return
    setLoading(true)
    setError(null)
    try {
      const res =
        sourceMode === 'upload' && file
          ? await compareUpload({
              file,
              category,
              models: selectedModels,
              colormap: 'turbo',
              overlayAlpha: 0.48,
              drawBoxes: true,
            })
          : await compareSample({
              sampleId: sampleId || '',
              models: selectedModels,
              colormap: 'turbo',
              overlayAlpha: 0.48,
              drawBoxes: true,
              includeGroundTruth: true,
            })
      setResult(res)
    } catch (err) {
      setError(
        err instanceof ApiError
          ? `HTTP ${err.status}: ${err.message}`
          : err instanceof Error
            ? err.message
            : 'Comparison failed.',
      )
    } finally {
      setLoading(false)
    }
  }

  const canRun =
    !loading &&
    selectedModels.length > 0 &&
    ((sourceMode === 'upload' && file !== null) || (sourceMode === 'sample' && sampleId !== null))

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 20 }}>
      <div className="card">
        <h2 className="card-title">Multi-Model Side-by-Side Comparison</h2>
        <p className="card-subtitle">
          Compare localization quality, decision scores, and latency across models on the exact same
          part image.
        </p>

        <div
          style={{
            display: 'grid',
            gridTemplateColumns: 'repeat(auto-fit, minmax(240px, 1fr))',
            gap: 16,
            marginBottom: 16,
          }}
        >
          <div>
            <label className="field-label" htmlFor="cmp-cat">
              Product Category
            </label>
            <select
              id="cmp-cat"
              className="select-input full"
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
            <span className="field-label">Models to Compare</span>
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }}>
              {models.map((m) => {
                const active = selectedModels.includes(m.name)
                const ready = m.available_categories.includes(category)
                return (
                  <button
                    key={m.name}
                    type="button"
                    className={`btn ${active ? 'btn-primary' : 'btn-secondary'}`}
                    style={{ padding: '7px 12px', fontSize: '0.8rem' }}
                    onClick={() => toggleModel(m.name)}
                  >
                    {m.display_name} {!ready && '(Weights Needed)'}
                  </button>
                )
              })}
            </div>
          </div>
        </div>

        <div className="segmented" style={{ maxWidth: 320 }}>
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

        {sourceMode === 'sample' ? (
          <div className="field" style={{ maxWidth: 420 }}>
            <select
              className="select-input"
              value={sampleId || ''}
              onChange={(e) => setSampleId(e.target.value)}
            >
              {samples.map((s) => (
                <option key={s.sample_id} value={s.sample_id}>
                  {s.is_anomalous ? `Defect: ${s.defect_type}` : 'Normal (good)'} · {s.filename}
                </option>
              ))}
            </select>
          </div>
        ) : (
          <div className="dropzone" onClick={() => fileRef.current?.click()}>
            <input
              ref={fileRef}
              type="file"
              accept="image/*"
              hidden
              onChange={(e) => setFile(e.target.files?.[0] || null)}
            />
            <Upload size={20} style={{ color: 'var(--primary)', marginBottom: 4 }} />
            <div style={{ fontSize: '0.86rem', fontWeight: 600 }}>
              {file ? file.name : 'Click to choose an image to compare across models'}
            </div>
          </div>
        )}

        {error && (
          <div className="alert alert-error">
            <XCircle size={17} style={{ flexShrink: 0, marginTop: 2 }} />
            <div>{error}</div>
          </div>
        )}

        <button type="button" className="btn btn-primary" disabled={!canRun} onClick={handleRun}>
          <Play size={16} />
          {loading ? 'Comparing Models...' : 'Run Comparison'}
        </button>
      </div>

      {result && (
        <div className="compare-grid">
          {result.results.map((item) => (
            <div key={item.model_name} className="card" style={{ padding: 16 }}>
              <div
                style={{
                  display: 'flex',
                  justifyContent: 'space-between',
                  alignItems: 'center',
                  marginBottom: 10,
                }}
              >
                <div>
                  <div style={{ fontWeight: 700, fontSize: '0.96rem' }}>
                    {item.model_display_name}
                  </div>
                  <span className="badge badge-neutral" style={{ marginTop: 3 }}>
                    {item.scope}
                  </span>
                </div>
                {item.prediction && (
                  <span
                    className={`badge ${
                      item.prediction.status === 'Anomaly' ? 'badge-reject' : 'badge-pass'
                    }`}
                  >
                    {item.prediction.status === 'Anomaly' ? (
                      <>
                        <XCircle size={13} /> Anomaly
                      </>
                    ) : (
                      <>
                        <CheckCircle2 size={13} /> Normal
                      </>
                    )}
                  </span>
                )}
              </div>

              {!item.available || !item.prediction ? (
                <div className="alert alert-warn" style={{ marginBottom: 0 }}>
                  <AlertCircle size={16} style={{ flexShrink: 0, marginTop: 2 }} />
                  <div style={{ fontSize: '0.8rem' }}>
                    {item.error || 'Checkpoint not yet placed locally.'}
                  </div>
                </div>
              ) : (
                <>
                  <div className="visual-frame" style={{ marginBottom: 12 }}>
                    <img src={item.prediction.overlay_png} alt={item.model_display_name} />
                  </div>
                  <div
                    style={{
                      display: 'grid',
                      gridTemplateColumns: '1fr 1fr',
                      gap: 8,
                      fontSize: '0.8rem',
                    }}
                  >
                    <div className="gauge-box" style={{ padding: '8px 10px' }}>
                      <div className="kpi-label">Score</div>
                      <div className="mono" style={{ fontWeight: 700 }}>
                        {item.prediction.anomaly_score.toFixed(4)}
                      </div>
                    </div>
                    <div className="gauge-box" style={{ padding: '8px 10px' }}>
                      <div className="kpi-label">Latency</div>
                      <div className="mono" style={{ fontWeight: 700 }}>
                        {item.prediction.inference_time_ms.toFixed(1)} ms
                      </div>
                    </div>
                    <div className="gauge-box" style={{ padding: '8px 10px' }}>
                      <div className="kpi-label">Threshold</div>
                      <div className="mono" style={{ fontWeight: 700 }}>
                        {item.prediction.image_threshold?.toFixed(4) ?? 'N/A'}
                      </div>
                    </div>
                    <div className="gauge-box" style={{ padding: '8px 10px' }}>
                      <div className="kpi-label">Defect Area</div>
                      <div className="mono" style={{ fontWeight: 700 }}>
                        {item.prediction.defect_area_percent.toFixed(2)}%
                      </div>
                    </div>
                  </div>
                </>
              )}
            </div>
          ))}
        </div>
      )}
    </div>
  )
}
