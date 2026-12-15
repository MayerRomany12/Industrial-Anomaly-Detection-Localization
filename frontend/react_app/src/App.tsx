import { type MouseEvent as ReactMouseEvent, useEffect, useState } from 'react'
import {
  BarChart3,
  Cpu,
  GitCompare,
  History,
  Layers,
  RefreshCw,
  ScanSearch,
} from 'lucide-react'
import {
  API_BASE_URL,
  fetchCategories,
  fetchEvaluationSummary,
  fetchHealth,
  fetchModels,
} from './api/client'
import { BatchView } from './components/BatchView'
import { BenchmarkView } from './components/BenchmarkView'
import { CompareView } from './components/CompareView'
import { HistoryDrawer } from './components/HistoryDrawer'
import { InspectView } from './components/InspectView'
import { QualoraLogo } from './components/QualoraLogo'
import type {
  CategoryInfo,
  EvaluationSummaryResponse,
  HealthResponse,
  HistoryEntry,
  ModelInfo,
  PredictionResponse,
} from './types/api'

type TabId = 'inspect' | 'batch' | 'compare' | 'benchmark'
const TAB_ORDER: TabId[] = ['inspect', 'batch', 'compare', 'benchmark']

export default function App() {
  const [activeTab, setActiveTab] = useState<TabId>('inspect')
  const [health, setHealth] = useState<HealthResponse | null>(null)
  const [models, setModels] = useState<ModelInfo[]>([])
  const [defaultModel, setDefaultModel] = useState<string>('efficientad')
  const [categories, setCategories] = useState<CategoryInfo[]>([])
  const [evalSummary, setEvalSummary] = useState<EvaluationSummaryResponse | null>(null)
  const [bootLoading, setBootLoading] = useState(true)
  const [bootError, setBootError] = useState<string | null>(null)

  const [activePrediction, setActivePrediction] = useState<PredictionResponse | null>(null)
  const [history, setHistory] = useState<HistoryEntry[]>([])
  const [historyOpen, setHistoryOpen] = useState(false)

  const loadBootstrap = () => {
    setBootLoading(true)
    setBootError(null)
    Promise.all([fetchHealth(), fetchModels(), fetchCategories(), fetchEvaluationSummary()])
      .then(([h, m, c, ev]) => {
        setHealth(h)
        setModels(m.models)
        setDefaultModel(m.default_model)
        setCategories(c.categories)
        setEvalSummary(ev)
      })
      .catch((err) => {
        setHealth(null)
        setBootError(
          err instanceof Error
            ? err.message
            : `Cannot connect to Qualora API at ${API_BASE_URL}.`,
        )
      })
      .finally(() => setBootLoading(false))
  }

  useEffect(() => {
    loadBootstrap()
  }, [])

  const handlePredictionComplete = (prediction: PredictionResponse) => {
    setActivePrediction(prediction)
    const entry: HistoryEntry = {
      id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
      timestamp: new Date().toLocaleTimeString([], {
        hour: '2-digit',
        minute: '2-digit',
        second: '2-digit',
      }),
      prediction,
    }
    setHistory((prev) => [entry, ...prev].slice(0, 25))
  }

  // Passive cursor-tracked specular rim highlight across cards
  const handleWorkspacePointerMove = (e: ReactMouseEvent<HTMLElement>) => {
    const cards = e.currentTarget.querySelectorAll<HTMLElement>('.card, .kpi-tile')
    for (const el of cards) {
      const rect = el.getBoundingClientRect()
      el.style.setProperty('--mx', `${e.clientX - rect.left}px`)
      el.style.setProperty('--my', `${e.clientY - rect.top}px`)
    }
  }

  const activeNavIndex = TAB_ORDER.indexOf(activeTab)

  return (
    <div className="app-shell">
      {/* Qualora Matte Factory Command Rail */}
      <aside className="sidebar">
        <div>
          <div className="brand">
            <QualoraLogo size={38} />
            <div>
              <span className="brand-title">Qualora</span>
              <span className="brand-sub">AOI Vision OS</span>
            </div>
          </div>

          <nav className="sidebar-nav" aria-label="Primary navigation">
            {/* Physical Spring-Gliding Active Nav Indicator */}
            <div
              className="nav-glider"
              style={{ transform: `translateY(${activeNavIndex * 44}px)` }}
            />

            <button
              type="button"
              className={`nav-item ${activeTab === 'inspect' ? 'active' : ''}`}
              onClick={() => setActiveTab('inspect')}
            >
              <span className="nav-item-left">
                <ScanSearch size={16} /> Optical QC
              </span>
            </button>
            <button
              type="button"
              className={`nav-item ${activeTab === 'batch' ? 'active' : ''}`}
              onClick={() => setActiveTab('batch')}
            >
              <span className="nav-item-left">
                <Layers size={16} /> Conveyor Batch
              </span>
            </button>
            <button
              type="button"
              className={`nav-item ${activeTab === 'compare' ? 'active' : ''}`}
              onClick={() => setActiveTab('compare')}
            >
              <span className="nav-item-left">
                <GitCompare size={16} /> Model Compare
              </span>
            </button>
            <button
              type="button"
              className={`nav-item ${activeTab === 'benchmark' ? 'active' : ''}`}
              onClick={() => setActiveTab('benchmark')}
            >
              <span className="nav-item-left">
                <BarChart3 size={16} /> Benchmark
              </span>
            </button>
            <button
              type="button"
              className="nav-item"
              onClick={() => setHistoryOpen(true)}
            >
              <span className="nav-item-left">
                <History size={16} /> Inspection Log
              </span>
              <span className="nav-count">{history.length}</span>
            </button>
          </nav>
        </div>

        {/* Bottom Factory Cell Hardware Status */}
        <div className="station-card">
          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
              marginBottom: 8,
            }}
          >
            <span
              className="live-indicator"
              style={{ color: health ? 'var(--pass)' : 'var(--reject)' }}
            >
              <span className={`live-dot ${health ? '' : 'offline'}`} />
              {health ? 'Cell Live' : 'Offline'}
            </span>
            <span className="mono" style={{ color: 'var(--text-muted)', fontSize: '0.7rem' }}>
              {health ? `${health.available_models_count}/4 READY` : '0/4'}
            </span>
          </div>
          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: 7,
              color: 'var(--text-secondary)',
              fontSize: '0.72rem',
              marginBottom: 6,
            }}
          >
            <Cpu size={14} style={{ flexShrink: 0, color: '#60a5fa' }} />
            <span
              style={{
                overflow: 'hidden',
                textOverflow: 'ellipsis',
                whiteSpace: 'nowrap',
              }}
              title={health?.gpu_name || health?.device || 'Disconnected'}
            >
              {health?.gpu_name
                ? health.gpu_name.replace('NVIDIA GeForce ', '')
                : health
                  ? health.device.toUpperCase()
                  : 'Engine Disconnected'}
            </span>
          </div>
          <div
            className="mono"
            style={{
              fontSize: '0.67rem',
              color: 'var(--text-muted)',
              display: 'flex',
              justifyContent: 'space-between',
            }}
          >
            <span>STATION 04</span>
            <span>LINE B · AOI</span>
          </div>
        </div>
      </aside>

      {/* Main Content Workspace with Cursor-Tracked Specular Border Rim */}
      <main className="workspace spotlight-surface" onMouseMove={handleWorkspacePointerMove}>
        {bootLoading ? (
          <div className="card empty-state animate-in">
            <h3>Initializing Qualora AOI Station...</h3>
            <p className="mono">{API_BASE_URL}</p>
          </div>
        ) : bootError || !health ? (
          <div className="card empty-state animate-in">
            <h3>Qualora Inference Engine Offline</h3>
            <p style={{ marginBottom: 16 }}>
              Could not reach <code>{API_BASE_URL}</code> ({bootError}). Start the FastAPI server
              with <code>uvicorn backend.main:app --host 127.0.0.1 --port 8000</code> and retry.
            </p>
            <button type="button" className="btn btn-primary" onClick={loadBootstrap}>
              <RefreshCw size={15} /> Reconnect Engine
            </button>
          </div>
        ) : (
          <div className="animate-in" key={activeTab}>
            {activeTab === 'inspect' && (
              <InspectView
                models={models}
                categories={categories}
                defaultModel={defaultModel}
                activePrediction={activePrediction}
                history={history}
                evalSummary={evalSummary}
                onPredictionComplete={handlePredictionComplete}
                onSelectHistory={(pred) => setActivePrediction(pred)}
              />
            )}
            {activeTab === 'batch' && (
              <BatchView
                models={models}
                categories={categories}
                defaultModel={defaultModel}
              />
            )}
            {activeTab === 'compare' && (
              <CompareView models={models} categories={categories} />
            )}
            {activeTab === 'benchmark' && (
              <BenchmarkView categories={categories} initialSummary={evalSummary} />
            )}
          </div>
        )}
      </main>

      <HistoryDrawer
        open={historyOpen}
        entries={history}
        onClose={() => setHistoryOpen(false)}
        onSelect={(pred) => {
          setActivePrediction(pred)
          setActiveTab('inspect')
        }}
        onClear={() => setHistory([])}
      />
    </div>
  )
}
