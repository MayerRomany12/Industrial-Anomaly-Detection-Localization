import { useEffect, useState } from 'react'
import { Activity, Award, BarChart3, Clock, Cpu, ShieldCheck } from 'lucide-react'
import {
  Area,
  AreaChart,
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
import { CustomSelect } from './CustomSelect'

interface BenchmarkViewProps {
  categories: CategoryInfo[]
  initialSummary?: EvaluationSummaryResponse | null
}

type CurveMetricKey = 'image_auroc' | 'pixel_auroc' | 'image_f1' | 'pixel_f1'

const MODEL_COLORS = ['#3b82f6', '#10b981', '#f59e0b', '#94a3b8']

export function BenchmarkView({ categories, initialSummary }: BenchmarkViewProps) {
  const [summary, setSummary] = useState<EvaluationSummaryResponse | null>(initialSummary ?? null)
  const [assets, setAssets] = useState<EvaluationAssetsResponse | null>(null)
  const [loading, setLoading] = useState(!initialSummary)
  const [selectedCat, setSelectedCat] = useState(categories[0]?.name || 'bottle')
  const [selectedChartIdx, setSelectedChartIdx] = useState(0)
  const [curveMetric, setCurveMetric] = useState<CurveMetricKey>('image_auroc')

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
        <h3>Loading Benchmark Results...</h3>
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

  const displayForModel: Record<string, string> = Object.fromEntries(
    summary.macro_summary.map((r) => [r.model, r.display_name || r.model]),
  )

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

  // Build smooth 15-category spline curve data across all 4 models
  const splineData = categories.map((c) => {
    const rowsForCat = summary.category_metrics.filter((r) => r.category === c.name)
    const entry: Record<string, string | number> = {
      category: c.display_name,
    }
    for (const r of rowsForCat) {
      const label = displayForModel[r.model] || r.model
      entry[label] = Number(((r[curveMetric] ?? 0) * 100).toFixed(2))
    }
    return entry
  })

  const modelKeys = summary.macro_summary.map((r) => r.display_name || r.model)
  const categoryRows = summary.category_metrics.filter((r) => r.category === selectedCat)
  const categoryVisual = assets?.visuals.find((v) => v.name === `compare_${selectedCat}.jpg`)
  const activeChart = assets?.charts[selectedChartIdx]

  const advisorIcon = (idx: number) => {
    if (idx === 0) return <ShieldCheck size={17} style={{ color: '#60a5fa' }} />
    if (idx === 1) return <Award size={17} style={{ color: '#34d399' }} />
    if (idx === 2) return <Clock size={17} style={{ color: '#fbbf24' }} />
    return <Cpu size={17} style={{ color: '#94a3b8' }} />
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 22 }}>
      <div className="page-header" style={{ marginBottom: 0 }}>
        <div>
          <div className="station-eyebrow">15-Category Official Test Evaluation</div>
          <h1 className="page-title">Benchmark &amp; Deployment Guide</h1>
          <p className="page-subtitle">
            Verified performance across all 15 MVTec AD categories on identical official test
            splits.
          </p>
        </div>
      </div>

      {/* Factory Use-Case Advisor (3D Tilt Cards) */}
      <div className="advisor-grid">
        {summary.advisor_recommendations.map((rec, idx) => (
          <div key={rec.use_case} className="card tilt-card" style={{ padding: '18px 20px' }}>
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
                  fontSize: '0.72rem',
                  fontWeight: 700,
                  textTransform: 'uppercase',
                  letterSpacing: '0.04em',
                  color: '#60a5fa',
                }}
              >
                {rec.use_case}
              </span>
              {advisorIcon(idx)}
            </div>
            <div style={{ fontSize: '1.14rem', fontWeight: 800, marginBottom: 6 }}>
              {rec.model_display_name}
            </div>
            <div className="badge badge-accent" style={{ marginBottom: 10 }}>
              {rec.highlight_metric}
            </div>
            <p style={{ margin: 0, fontSize: '0.82rem', color: 'var(--text-secondary)' }}>
              {rec.rationale}
            </p>
          </div>
        ))}
      </div>

      {/* Interactive Smooth Spline Curve Across All 15 Categories */}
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
              <Activity size={17} style={{ color: '#60a5fa' }} /> 15-Category Performance Curves (%)
            </h3>
            <p className="card-subtitle" style={{ marginBottom: 0 }}>
              Interactive smooth trajectory across every industrial product &amp; texture category.
            </p>
          </div>

          <div className="segmented" style={{ gridTemplateColumns: 'repeat(4, auto)' }}>
            {(
              [
                ['image_auroc', 'Image AUROC'],
                ['pixel_auroc', 'Pixel AUROC'],
                ['image_f1', 'Image F1'],
                ['pixel_f1', 'Pixel F1'],
              ] as const
            ).map(([key, label]) => (
              <button
                key={key}
                type="button"
                className={`segmented-btn ${curveMetric === key ? 'active' : ''}`}
                onClick={() => setCurveMetric(key)}
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        <div style={{ width: '100%', height: 310 }}>
          <ResponsiveContainer>
            <AreaChart data={splineData} margin={{ top: 10, right: 16, left: 0, bottom: 8 }}>
              <defs>
                {modelKeys.map((key, idx) => (
                  <linearGradient key={key} id={`curveGrad-${idx}`} x1="0" y1="0" x2="0" y2="1">
                    <stop
                      offset="5%"
                      stopColor={MODEL_COLORS[idx % MODEL_COLORS.length]}
                      stopOpacity={0.26}
                    />
                    <stop
                      offset="95%"
                      stopColor={MODEL_COLORS[idx % MODEL_COLORS.length]}
                      stopOpacity={0}
                    />
                  </linearGradient>
                ))}
              </defs>
              <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
              <XAxis
                dataKey="category"
                tick={{ fontSize: 11, fill: '#94a3b8' }}
                interval={0}
                angle={-22}
                textAnchor="end"
                height={50}
              />
              <YAxis domain={[0, 100]} tick={{ fontSize: 12, fill: '#94a3b8' }} unit="%" />
              <Tooltip
                cursor={false}
                formatter={(val: number, name: string) => [`${val.toFixed(1)}%`, name]}
                contentStyle={{
                  backgroundColor: '#0e1626',
                  borderRadius: 12,
                  border: '1px solid rgba(96,165,250,0.3)',
                  color: '#f8fafc',
                  fontSize: '0.82rem',
                }}
                labelStyle={{ color: '#94a3b8', fontWeight: 600 }}
                itemStyle={{ color: '#f8fafc' }}
              />
              <Legend wrapperStyle={{ fontSize: '0.82rem', color: '#94a3b8' }} />
              {modelKeys.map((key, idx) => (
                <Area
                  key={key}
                  type="monotone"
                  dataKey={key}
                  stroke={MODEL_COLORS[idx % MODEL_COLORS.length]}
                  strokeWidth={2.4}
                  fill={`url(#curveGrad-${idx})`}
                  activeDot={{ r: 5 }}
                />
              ))}
            </AreaChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Macro Summary Bar Chart + Table */}
      <div className="card">
        <h3 className="card-title" style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          <BarChart3 size={17} style={{ color: '#60a5fa' }} /> Overall Macro Summary (%)
        </h3>
        <p className="card-subtitle">
          Equal-weighted macro average across all 15 categories.
        </p>

        <div style={{ width: '100%', height: 300, marginBottom: 20 }}>
          <ResponsiveContainer>
            <BarChart data={macroBarData} margin={{ top: 8, right: 16, left: 0, bottom: 4 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
              <XAxis dataKey="metric" tick={{ fontSize: 12, fill: '#94a3b8' }} />
              <YAxis domain={[0, 100]} tick={{ fontSize: 12, fill: '#94a3b8' }} unit="%" />
              <Tooltip
                cursor={false}
                formatter={(val: number, name: string) => [`${val.toFixed(1)}%`, name]}
                contentStyle={{
                  backgroundColor: '#0e1626',
                  borderRadius: 12,
                  border: '1px solid rgba(96,165,250,0.3)',
                  color: '#f8fafc',
                  fontSize: '0.82rem',
                }}
                labelStyle={{ color: '#94a3b8', fontWeight: 600 }}
                itemStyle={{ color: '#f8fafc' }}
              />
              <Legend wrapperStyle={{ fontSize: '0.82rem', color: '#94a3b8' }} />
              {modelKeys.map((key, idx) => (
                <Bar
                  key={key}
                  dataKey={key}
                  fill={MODEL_COLORS[idx % MODEL_COLORS.length]}
                  radius={[7, 7, 0, 0]}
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
                <th>Owner</th>
                <th>Img AUROC</th>
                <th>Pix AUROC</th>
                <th>Img F1</th>
                <th>Pix F1</th>
                <th>GPU Latency</th>
                <th>Peak VRAM</th>
                <th>15-Cat Disk</th>
              </tr>
            </thead>
            <tbody>
              {summary.macro_summary.map((row) => (
                <tr key={row.model}>
                  <td style={{ fontWeight: 700 }}>{row.display_name || row.model}</td>
                  <td>
                    <span className="badge badge-neutral">{row.owner || row.scope}</span>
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
            <h3 className="card-title">Category Breakdown</h3>
            <p className="card-subtitle" style={{ marginBottom: 0 }}>
              Detailed metrics and side-by-side localization overlays per product category.
            </p>
          </div>
          <CustomSelect
            ariaLabel="Select category"
            value={selectedCat}
            options={categories.map((c) => ({
              value: c.name,
              label: c.display_name,
              meta: c.group,
            }))}
            onChange={setSelectedCat}
            minWidth={200}
          />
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
                    <td style={{ fontWeight: 600 }}>
                      {displayForModel[row.model] || row.model}
                    </td>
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
                <span>4-Model Comparison · {selectedCat.replace('_', ' ')}</span>
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Publication Charts Gallery */}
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
              <h3 className="card-title">Evaluation Charts Gallery</h3>
              <p className="card-subtitle" style={{ marginBottom: 0 }}>
                High-resolution charts generated from the 15-category evaluation run.
              </p>
            </div>
            <CustomSelect
              ariaLabel="Select chart"
              value={String(selectedChartIdx)}
              options={assets.charts.map((c, idx) => ({
                value: String(idx),
                label: c.label,
              }))}
              onChange={(v) => setSelectedChartIdx(Number(v))}
              minWidth={260}
            />
          </div>
          <div className="visual-frame" style={{ maxWidth: 940, margin: '0 auto' }}>
            <img src={resolveStaticUrl(activeChart.url)} alt={activeChart.label} />
          </div>
        </div>
      )}
    </div>
  )
}
