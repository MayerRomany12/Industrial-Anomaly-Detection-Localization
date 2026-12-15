import { useEffect, useState } from 'react'
import { Award, BarChart3, Clock, Cpu, ShieldCheck } from 'lucide-react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { fetchEvaluationAssets, fetchEvaluationSummary, resolveStaticUrl } from '../api/client'
import type {
  CategoryInfo,
  EvaluationAssetsResponse,
  EvaluationSummaryResponse,
} from '../types/api'

interface BenchmarkViewProps {
  categories: CategoryInfo[]
  initialSummary?: EvaluationSummaryResponse | null
}

const MODEL_COLORS = ['#6366f1', '#10b981', '#f59e0b', '#38bdf8']

export function BenchmarkView({ categories, initialSummary }: BenchmarkViewProps) {
  const [summary, setSummary] = useState<EvaluationSummaryResponse | null>(initialSummary ?? null)
  const [assets, setAssets] = useState<EvaluationAssetsResponse | null>(null)
  const [loading, setLoading] = useState(!initialSummary)
  const [selectedCat, setSelectedCat] = useState(categories[0]?.name || 'bottle')
  const [selectedChartIdx, setSelectedChartIdx] = useState(0)

  useEffect(() => {
    let cancelled = false
    Promise.all([
      initialSummary ? Promise.resolve(initialSummary) : fetchEvaluationSummary(),
      fetchEvaluationAssets(),
    ])
      .then(([s, a]) => {
        if (cancelled) return
        setSummary(s)
        setAssets(a)
      })
      .finally(() => {
        if (!cancelled) setLoading(false)
      })
    return () => {
      cancelled = true
    }
  }, [initialSummary])

  if (loading) {
    return (
      <div className="card empty-state">
        <h3>Loading Task 5 Benchmark Data...</h3>
      </div>
    )
  }

  if (!summary || !summary.available) {
    return (
      <div className="card empty-state">
        <h3>Evaluation Results Not Found</h3>
        <p>Ensure Task 5 results exist under results/evaluation/tables/.</p>
      </div>
    )
  }

  const macroBarData = [
    {
      metric: 'Image AUROC',
      ...Object.fromEntries(
        summary.macro_summary.map((r) => [
          r.display_name || r.model,
          Number((r.image_auroc * 100).toFixed(2)),
        ]),
      ),
    },
    {
      metric: 'Pixel AUROC',
      ...Object.fromEntries(
        summary.macro_summary.map((r) => [
          r.display_name || r.model,
          Number((r.pixel_auroc * 100).toFixed(2)),
        ]),
      ),
    },
    {
      metric: 'Image F1',
      ...Object.fromEntries(
        summary.macro_summary.map((r) => [
          r.display_name || r.model,
          Number((r.image_f1 * 100).toFixed(2)),
        ]),
      ),
    },
    {
      metric: 'Pixel F1',
      ...Object.fromEntries(
        summary.macro_summary.map((r) => [
          r.display_name || r.model,
          Number((r.pixel_f1 * 100).toFixed(2)),
        ]),
      ),
    },
  ]

  const modelKeys = summary.macro_summary.map((r) => r.display_name || r.model)
  const categoryRows = summary.category_metrics.filter((r) => r.category === selectedCat)
  const categoryVisual = assets?.visuals.find((v) => v.name === `compare_${selectedCat}.jpg`)
  const activeChart = assets?.charts[selectedChartIdx]

  const advisorIcon = (idx: number) => {
    if (idx === 0) return <ShieldCheck size={17} style={{ color: '#818cf8' }} />
    if (idx === 1) return <Award size={17} style={{ color: '#34d399' }} />
    if (idx === 2) return <Clock size={17} style={{ color: '#fbbf24' }} />
    return <Cpu size={17} style={{ color: '#38bdf8' }} />
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 22 }}>
      <div className="page-header" style={{ marginBottom: 0 }}>
        <div>
          <h1 className="page-title">Benchmark &amp; Deployment Advisor</h1>
          <p className="page-subtitle">
            Verified Task 5 4-model macro results across all 15 MVTec AD categories (Tesla T4,
            batch size 1).
          </p>
        </div>
      </div>

      {/* Factory Use-Case Advisor */}
      <div className="advisor-grid">
        {summary.advisor_recommendations.map((rec, idx) => (
          <div key={rec.use_case} className="card" style={{ padding: '16px 18px' }}>
            <div
              style={{
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'space-between',
                marginBottom: 8,
              }}
            >
              <span
                style={{
                  fontSize: '0.7rem',
                  fontWeight: 700,
                  textTransform: 'uppercase',
                  letterSpacing: '0.05em',
                  color: '#a5b4fc',
                }}
              >
                {rec.use_case}
              </span>
              {advisorIcon(idx)}
            </div>
            <div style={{ fontSize: '1.1rem', fontWeight: 700, marginBottom: 6 }}>
              {rec.model_display_name}
            </div>
            <div className="badge badge-accent" style={{ marginBottom: 10 }}>
              {rec.highlight_metric}
            </div>
            <p style={{ margin: 0, fontSize: '0.8rem', color: 'var(--text-secondary)' }}>
              {rec.rationale}
            </p>
          </div>
        ))}
      </div>

      {/* Macro Chart + Summary Table */}
      <div className="card">
        <h3 className="card-title" style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          <BarChart3 size={17} style={{ color: '#818cf8' }} /> 15-Category Macro Performance (%)
        </h3>
        <p className="card-subtitle">
          Macro average across all 15 MVTec categories (Image AUROC, Pixel AUROC, Image F1, Pixel
          F1).
        </p>

        <div style={{ width: '100%', height: 320, marginBottom: 20 }}>
          <ResponsiveContainer>
            <BarChart data={macroBarData} margin={{ top: 8, right: 16, left: 0, bottom: 4 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.14)" />
              <XAxis dataKey="metric" tick={{ fontSize: 12, fill: '#94a3b8' }} />
              <YAxis domain={[0, 100]} tick={{ fontSize: 12, fill: '#94a3b8' }} unit="%" />
              <Tooltip
                formatter={(val: number) => [`${val.toFixed(1)}%`, '']}
                contentStyle={{
                  backgroundColor: '#0f1626',
                  borderRadius: 10,
                  border: '1px solid rgba(148,163,184,0.24)',
                  color: '#f8fafc',
                  fontSize: '0.82rem',
                }}
              />
              <Legend wrapperStyle={{ fontSize: '0.82rem', color: '#94a3b8' }} />
              {modelKeys.map((key, idx) => (
                <Bar
                  key={key}
                  dataKey={key}
                  fill={MODEL_COLORS[idx % MODEL_COLORS.length]}
                  radius={[5, 5, 0, 0]}
                />
              ))}
            </BarChart>
          </ResponsiveContainer>
        </div>

        <div className="table-wrap">
          <table className="qa-table">
            <thead>
              <tr>
                <th>Model</th>
                <th>Scope</th>
                <th>Img AUROC</th>
                <th>Pix AUROC</th>
                <th>Img F1</th>
                <th>Pix F1</th>
                <th>Internal ms</th>
                <th>Peak VRAM</th>
                <th>15-Cat Disk</th>
              </tr>
            </thead>
            <tbody>
              {summary.macro_summary.map((row) => (
                <tr key={row.model}>
                  <td style={{ fontWeight: 700 }}>{row.display_name || row.model}</td>
                  <td>
                    <span className="badge badge-neutral">{row.scope}</span>
                  </td>
                  <td className="mono">{(row.image_auroc * 100).toFixed(1)}%</td>
                  <td className="mono">{(row.pixel_auroc * 100).toFixed(1)}%</td>
                  <td className="mono">{(row.image_f1 * 100).toFixed(1)}%</td>
                  <td className="mono">{(row.pixel_f1 * 100).toFixed(1)}%</td>
                  <td className="mono">{row.latency_internal_ms_mean.toFixed(1)} ms</td>
                  <td className="mono">{row.gpu_mem_peak_mb.toFixed(0)} MB</td>
                  <td className="mono">{row.artifact_total_mb_15cat.toFixed(0)} MB</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Per-Category Explorer */}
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
            <h3 className="card-title">Per-Category Explorer</h3>
            <p className="card-subtitle" style={{ marginBottom: 0 }}>
              Inspect exact 4-model metrics and Task 5 visual overlays for any MVTec category.
            </p>
          </div>
          <select
            className="select-input"
            style={{ width: 220 }}
            value={selectedCat}
            onChange={(e) => setSelectedCat(e.target.value)}
          >
            {categories.map((c) => (
              <option key={c.name} value={c.name}>
                {c.display_name}
              </option>
            ))}
          </select>
        </div>

        <div
          style={{
            display: 'grid',
            gridTemplateColumns: categoryVisual ? '1.15fr 1fr' : '1fr',
            gap: 20,
            alignItems: 'start',
          }}
        >
          <div className="table-wrap">
            <table className="qa-table">
              <thead>
                <tr>
                  <th>Model</th>
                  <th>Img AUROC</th>
                  <th>Pix AUROC</th>
                  <th>Img F1</th>
                  <th>Pix F1</th>
                  <th>FP / FN</th>
                </tr>
              </thead>
              <tbody>
                {categoryRows.map((row) => (
                  <tr key={`${row.model}-${row.category}`}>
                    <td style={{ fontWeight: 600 }}>{row.model}</td>
                    <td className="mono">{(row.image_auroc * 100).toFixed(1)}%</td>
                    <td className="mono">{(row.pixel_auroc * 100).toFixed(1)}%</td>
                    <td className="mono">{(row.image_f1 * 100).toFixed(1)}%</td>
                    <td className="mono">{(row.pixel_f1 * 100).toFixed(1)}%</td>
                    <td className="mono">
                      {row.fp} / {row.fn}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {categoryVisual && (
            <div className="visual-frame">
              <img src={resolveStaticUrl(categoryVisual.url)} alt={categoryVisual.label} />
              <div className="visual-caption">
                <span>Task 5 Visual Comparison · {selectedCat.replace('_', ' ')}</span>
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Task 5 Publication Charts Gallery */}
      {assets && assets.charts.length > 0 && activeChart && (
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
              <h3 className="card-title">Task 5 Evaluation Charts</h3>
              <p className="card-subtitle" style={{ marginBottom: 0 }}>
                High-resolution charts generated during the unified 15-category benchmark.
              </p>
            </div>
            <select
              className="select-input"
              style={{ width: 280 }}
              value={selectedChartIdx}
              onChange={(e) => setSelectedChartIdx(Number(e.target.value))}
            >
              {assets.charts.map((c, idx) => (
                <option key={c.name} value={idx}>
                  {c.label}
                </option>
              ))}
            </select>
          </div>
          <div className="visual-frame" style={{ maxWidth: 940, margin: '0 auto' }}>
            <img src={resolveStaticUrl(activeChart.url)} alt={activeChart.label} />
          </div>
        </div>
      )}
    </div>
  )
}
