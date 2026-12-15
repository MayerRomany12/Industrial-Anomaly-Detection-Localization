import { type MouseEvent as ReactMouseEvent, useEffect, useState } from 'react'
import {
  BarChart3,
  GitCompare,
  History,
  Layers,
  RefreshCw,
  ScanSearch,
  Users,
} from 'lucide-react'
import {
  fetchCategories,
  fetchEvaluationSummary,
  fetchHealth,
  fetchModels,
  getApiBaseUrl,
  setApiBaseUrl,
} from './api/client'
import { BatchView } from './components/BatchView'
import { BenchmarkView } from './components/BenchmarkView'
import { CompareView } from './components/CompareView'
import { HistoryDrawer } from './components/HistoryDrawer'
import { InspectView } from './components/InspectView'
import { QualoraLogo } from './components/QualoraLogo'
import { QUALORA_TEAM, TeamShowcase } from './components/TeamShowcase'
import type {
  CategoryInfo,
  EvaluationSummaryResponse,
  HealthResponse,
  HistoryEntry,
  ModelInfo,
  PredictionResponse,
} from './types/api'

type TabId = 'inspect' | 'batch' | 'compare' | 'benchmark' | 'team'
const TAB_ORDER: TabId[] = ['inspect', 'batch', 'compare', 'benchmark', 'team']

export default function App() {
  const [activeTab, setActiveTab] = useState<TabId>('inspect')
  const [health, setHealth] = useState<HealthResponse | null>(null)
  const [models, setModels] = useState<ModelInfo[]>([])
  const [defaultModel, setDefaultModel] = useState<string>('efficientad')
  const [forcedModel, setForcedModel] = useState<string | null>(null)
  const [categories, setCategories] = useState<CategoryInfo[]>([])
  const [evalSummary, setEvalSummary] = useState<EvaluationSummaryResponse | null>(null)
  const [bootLoading, setBootLoading] = useState(true)
  const [bootError, setBootError] = useState<string | null>(null)

  const [activePrediction, setActivePrediction] = useState<PredictionResponse | null>(null)
  const [history, setHistory] = useState<HistoryEntry[]>([])
  const [historyOpen, setHistoryOpen] = useState(false)
  const [apiUrlInput, setApiUrlInput] = useState<string>(() => getApiBaseUrl())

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
            : `Cannot connect to Qualora API at ${getApiBaseUrl()}.`,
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

  // Passive cursor-tracked specular rim + subtle 3D perspective tilt on interactive cards
  const handleWorkspacePointerMove = (e: ReactMouseEvent<HTMLElement>) => {
    const cards = e.currentTarget.querySelectorAll<HTMLElement>('.card, .kpi-tile')
    for (const el of cards) {
      const rect = el.getBoundingClientRect()
      const x = e.clientX - rect.left
      const y = e.clientY - rect.top
      el.style.setProperty('--mx', `${x}px`)
      el.style.setProperty('--my', `${y}px`)

      if (el.classList.contains('tilt-card')) {
        const inside = x >= 0 && x <= rect.width && y >= 0 && y <= rect.height
        if (inside) {
          const rx = (((y - rect.height / 2) / (rect.height / 2)) * -2.8).toFixed(2)
          const ry = (((x - rect.width / 2) / (rect.width / 2)) * 2.8).toFixed(2)
          el.style.setProperty('--rx', `${rx}deg`)
          el.style.setProperty('--ry', `${ry}deg`)
        } else {
          el.style.setProperty('--rx', '0deg')
          el.style.setProperty('--ry', '0deg')
        }
      }
    }
  }

  const activeNavIndex = TAB_ORDER.indexOf(activeTab)

  return (
    <div className="app-shell">
      {/* Qualora Left Navigation Rail (Clean, zero hardware clutter box!) */}
      <aside className="sidebar">
        <div>
          <div className="brand">
            <QualoraLogo size={38} />
            <div>
              <span className="brand-title">Qualora</span>
              <span className="brand-sub">Industrial Defect AI</span>
            </div>
          </div>

          <nav className="sidebar-nav" aria-label="Primary navigation">
            {/* Physical Spring-Gliding Active Nav Indicator */}
            <div
              className="nav-glider"
              style={{ transform: `translateY(${activeNavIndex * 47}px)` }}
            />

            <button
              type="button"
              className={`nav-item ${activeTab === 'inspect' ? 'active' : ''}`}
              onClick={() => setActiveTab('inspect')}
            >
              <span className="nav-item-left">
                <ScanSearch size={16} /> Inspect
              </span>
            </button>
            <button
              type="button"
              className={`nav-item ${activeTab === 'batch' ? 'active' : ''}`}
              onClick={() => setActiveTab('batch')}
            >
              <span className="nav-item-left">
                <Layers size={16} /> Batch QA
              </span>
            </button>
            <button
              type="button"
              className={`nav-item ${activeTab === 'compare' ? 'active' : ''}`}
              onClick={() => setActiveTab('compare')}
            >
              <span className="nav-item-left">
                <GitCompare size={16} /> Compare Models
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
              className={`nav-item ${activeTab === 'team' ? 'active' : ''}`}
              onClick={() => setActiveTab('team')}
            >
              <span className="nav-item-left">
                <Users size={16} /> Our Team
              </span>
            </button>
            <button
              type="button"
              className="nav-item"
              onClick={() => setHistoryOpen(true)}
            >
              <span className="nav-item-left">
                <History size={16} /> History
              </span>
              <span className="nav-count">{history.length}</span>
            </button>
          </nav>
        </div>

        {/* Clean Interactive Team Avatars Pill (Replaces the old GPU/Station card!) */}
        <button
          type="button"
          className="sidebar-team-pill"
          onClick={() => setActiveTab('team')}
          title="View Qualora Project Team"
        >
          <div className="avatar-stack">
            {QUALORA_TEAM.map((m) => (
              <span key={m.name} className="mini-avatar" title={`${m.name} — ${m.role}`}>
                {m.initials}
              </span>
            ))}
          </div>
          <div style={{ fontSize: '0.78rem', fontWeight: 700, color: '#f1f5f9' }}>
            Team Qualora
          </div>
          <div style={{ fontSize: '0.7rem', color: 'var(--text-muted)', marginTop: 1 }}>
            Mayer · Menna · Sedeq · Galal · Areej · Magy
          </div>
        </button>
      </aside>

      {/* Main Content Workspace */}
      <main className="workspace spotlight-surface" onMouseMove={handleWorkspacePointerMove}>
        {bootLoading ? (
          <div className="card empty-state animate-in">
            <h3>Connecting to Qualora Engine...</h3>
            <p className="mono">{getApiBaseUrl()}</p>
          </div>
        ) : bootError || !health ? (
          <div className="card empty-state animate-in">
            <h3>Connect to Local / Tunnel FastAPI Backend</h3>
            <p style={{ marginBottom: 16 }}>
              Could not reach <code>{getApiBaseUrl()}</code> ({bootError}). Paste your running
              FastAPI or Cloudflare/ngrok HTTPS tunnel URL below:
            </p>
            <div
              style={{
                display: 'flex',
                gap: 8,
                justifyContent: 'center',
                flexWrap: 'wrap',
                maxWidth: 520,
                margin: '0 auto',
              }}
            >
              <input
                type="url"
                className="select-input"
                style={{ flex: 1, minWidth: 260 }}
                placeholder="https://xxxx.trycloudflare.com or http://127.0.0.1:8000"
                value={apiUrlInput}
                onChange={(e) => setApiUrlInput(e.target.value)}
              />
              <button
                type="button"
                className="btn btn-primary"
                onClick={() => {
                  setApiBaseUrl(apiUrlInput)
                  loadBootstrap()
                }}
              >
                <RefreshCw size={15} /> Connect
              </button>
            </div>
          </div>
        ) : (
          <div className="animate-in" key={activeTab}>
            {activeTab === 'inspect' && (
              <InspectView
                models={models}
                categories={categories}
                defaultModel={forcedModel || defaultModel}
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
            {activeTab === 'team' && (
              <TeamShowcase
                onLaunchModel={(modelKey) => {
                  setForcedModel(modelKey)
                  setActiveTab('inspect')
                }}
                onOpenBenchmark={() => setActiveTab('benchmark')}
              />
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
