import { useEffect, useState } from 'react'
import {
  BarChart3,
  GitCompare,
  History,
  Layers,
  RefreshCw,
  ScanSearch,
  ShieldCheck,
} from 'lucide-react'
import { API_BASE_URL, fetchCategories, fetchHealth, fetchModels } from './api/client'
import { BatchView } from './components/BatchView'
import { BenchmarkView } from './components/BenchmarkView'
import { CompareView } from './components/CompareView'
import { HistoryDrawer } from './components/HistoryDrawer'
import { InspectView } from './components/InspectView'
import type {
  CategoryInfo,
  HealthResponse,
  HistoryEntry,
  ModelInfo,
  PredictionResponse,
} from './types/api'

type TabId = 'inspect' | 'batch' | 'compare' | 'benchmark'

export default function App() {
  const [activeTab, setActiveTab] = useState<TabId>('inspect')
  const [health, setHealth] = useState<HealthResponse | null>(null)
  const [models, setModels] = useState<ModelInfo[]>([])
  const [defaultModel, setDefaultModel] = useState<string>('efficientad')
  const [categories, setCategories] = useState<CategoryInfo[]>([])
  const [bootLoading, setBootLoading] = useState(true)
  const [bootError, setBootError] = useState<string | null>(null)

  const [activePrediction, setActivePrediction] = useState<PredictionResponse | null>(null)
  const [history, setHistory] = useState<HistoryEntry[]>([])
  const [historyOpen, setHistoryOpen] = useState(false)

  const loadBootstrap = () => {
    setBootLoading(true)
    setBootError(null)
    Promise.all([fetchHealth(), fetchModels(), fetchCategories()])
      .then(([h, m, c]) => {
        setHealth(h)
        setModels(m.models)
        setDefaultModel(m.default_model)
        setCategories(c.categories)
      })
      .catch((err) => {
        setHealth(null)
        setBootError(
          err instanceof Error
            ? err.message
            : `Cannot connect to FastAPI backend at ${API_BASE_URL}.`,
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
      timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' }),
      prediction,
    }
    setHistory((prev) => [entry, ...prev].slice(0, 25))
  }

  return (
    <div>
      {/* Clean Minimal Top Bar */}
      <header className="topbar">
        <div className="topbar-inner">
          <div className="brand">
            <div className="brand-mark">
              <ShieldCheck size={19} />
            </div>
            <div>
              <span className="brand-title">VisionQA</span>
              <span className="brand-sub">Industrial Anomaly Localization</span>
            </div>
          </div>

          <nav className="nav-pills" aria-label="Main navigation">
            <button
              type="button"
              className={`nav-pill ${activeTab === 'inspect' ? 'active' : ''}`}
              onClick={() => setActiveTab('inspect')}
            >
              <ScanSearch size={15} /> Inspect
            </button>
            <button
              type="button"
              className={`nav-pill ${activeTab === 'batch' ? 'active' : ''}`}
              onClick={() => setActiveTab('batch')}
            >
              <Layers size={15} /> Batch QA
            </button>
            <button
              type="button"
              className={`nav-pill ${activeTab === 'compare' ? 'active' : ''}`}
              onClick={() => setActiveTab('compare')}
            >
              <GitCompare size={15} /> Compare
            </button>
            <button
              type="button"
              className={`nav-pill ${activeTab === 'benchmark' ? 'active' : ''}`}
              onClick={() => setActiveTab('benchmark')}
            >
              <BarChart3 size={15} /> Benchmark
            </button>
          </nav>

          <div className="topbar-actions">
            <button
              type="button"
              className="btn btn-secondary"
              style={{ padding: '6px 12px', fontSize: '0.8rem' }}
              onClick={() => setHistoryOpen(true)}
            >
              <History size={15} /> History ({history.length})
            </button>
            <div className={`status-chip ${health ? 'online' : 'offline'}`}>
              <span className="status-dot" />
              {health
                ? `${health.gpu_name ? 'GPU' : 'CPU'} · ${health.available_models_count}/4 Ready`
                : 'Backend Offline'}
            </div>
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="main-container">
        {bootLoading ? (
          <div className="card empty-state">
            <h3>Connecting to VisionQA API...</h3>
            <p className="mono">{API_BASE_URL}</p>
          </div>
        ) : bootError || !health ? (
          <div className="card empty-state">
            <h3>FastAPI Backend Unavailable</h3>
            <p style={{ marginBottom: 16 }}>
              Could not reach <code>{API_BASE_URL}</code> ({bootError}). Start the backend with{' '}
              <code>uvicorn backend.main:app --host 127.0.0.1 --port 8000</code> and retry.
            </p>
            <button type="button" className="btn btn-primary" onClick={loadBootstrap}>
              <RefreshCw size={15} /> Retry Connection
            </button>
          </div>
        ) : (
          <>
            {activeTab === 'inspect' && (
              <InspectView
                models={models}
                categories={categories}
                defaultModel={defaultModel}
                activePrediction={activePrediction}
                onPredictionComplete={handlePredictionComplete}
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
            {activeTab === 'benchmark' && <BenchmarkView categories={categories} />}
          </>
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
