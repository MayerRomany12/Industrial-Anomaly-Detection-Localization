import { ArrowUpRight, BarChart3, Cpu, Database, Layers, Presentation, Sparkle } from 'lucide-react'

interface TeamMember {
  name: string
  initials: string
  role: string
  contribution: string
  badge: string
  accent: string
  modelKey?: string
}

export const QUALORA_TEAM: TeamMember[] = [
  {
    name: 'Mayer',
    initials: 'MY',
    role: 'Data Pipeline, EfficientAD-M & Full-Stack Lead',
    contribution:
      'Designed the shared 15-category MVTec data pipeline, trained Authentic EfficientAD-M, and built the FastAPI engine & Qualora 3D web platform.',
    badge: 'EfficientAD-M · FastAPI · UI',
    accent: '#3b82f6',
    modelKey: 'efficientad',
  },
  {
    name: 'Menna',
    initials: 'MN',
    role: 'PatchCore Architecture & Memory Bank',
    contribution:
      'Implemented greedy coreset memory-bank subsampling and nearest-neighbor patch scoring, achieving 98.8% macro Image AUROC.',
    badge: 'PatchCore · 98.8% AUROC',
    accent: '#10b981',
    modelKey: 'patchcore',
  },
  {
    name: 'Sedeq',
    initials: 'SD',
    role: 'PaDiM Probabilistic Feature Modeling',
    contribution:
      'Built multi-scale ResNet feature extraction and spatial Mahalanobis distance scoring with ultra-fast 6.9 ms GPU latency.',
    badge: 'PaDiM · 6.9 ms Inference',
    accent: '#0ea5e9',
    modelKey: 'padim',
  },
  {
    name: 'Galal',
    initials: 'GL',
    role: 'ConvAutoencoder Reconstruction Baseline',
    contribution:
      'Engineered the lightweight L1 + SSIM convolutional reconstruction model with a compact 45 MB peak VRAM footprint.',
    badge: 'Autoencoder · L1 + SSIM',
    accent: '#6366f1',
    modelKey: 'autoencoder',
  },
  {
    name: 'Areej',
    initials: 'AR',
    role: 'Unified Evaluation & Statistical Benchmark',
    contribution:
      'Audited all 4 models across 15 MVTec categories on official test splits with streaming pixel AUROC, confusion matrices, and failure analysis.',
    badge: '15-Category Benchmark',
    accent: '#f59e0b',
  },
  {
    name: 'Magy',
    initials: 'MG',
    role: 'Project Synthesis & Technical Presentation',
    contribution:
      'Synthesized architecture trade-offs, industrial deployment recommendations, and visual storytelling for the final defense.',
    badge: 'Presentation & Strategy',
    accent: '#38bdf8',
  },
]

interface TeamShowcaseProps {
  onLaunchModel: (modelName: string) => void
  onOpenBenchmark: () => void
}

export function TeamShowcase({ onLaunchModel, onOpenBenchmark }: TeamShowcaseProps) {
  const iconFor = (idx: number) => {
    if (idx === 0) return <Database size={16} />
    if (idx === 1) return <Layers size={16} />
    if (idx === 2) return <Cpu size={16} />
    if (idx === 3) return <Sparkle size={16} />
    if (idx === 4) return <BarChart3 size={16} />
    return <Presentation size={16} />
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 22 }}>
      <div className="page-header" style={{ marginBottom: 4 }}>
        <div>
          <div className="station-eyebrow">QUALORA ENGINEERING TEAM</div>
          <h1 className="page-title">Built by Our Team</h1>
          <p className="page-subtitle">
            End-to-end industrial anomaly detection &amp; pixel localization across all 15 MVTec AD
            categories.
          </p>
        </div>
      </div>

      <div className="team-grid">
        {QUALORA_TEAM.map((member, idx) => (
          <div key={member.name} className="card team-card tilt-card">
            <div className="team-card-top">
              <div
                className="team-avatar"
                style={{
                  borderColor: `${member.accent}55`,
                  background: `${member.accent}1a`,
                  color: '#f8fafc',
                }}
              >
                <span>{member.initials}</span>
              </div>
              <span className="badge badge-accent" style={{ gap: 6 }}>
                {iconFor(idx)} {member.badge}
              </span>
            </div>

            <div style={{ marginTop: 14 }}>
              <h3 className="team-name">{member.name}</h3>
              <div className="team-role">{member.role}</div>
              <p className="team-desc">{member.contribution}</p>
            </div>

            <div className="team-card-footer">
              {member.modelKey ? (
                <button
                  type="button"
                  className="btn btn-secondary team-action-btn"
                  onClick={() => onLaunchModel(member.modelKey!)}
                >
                  <span>Test {member.badge.split(' · ')[0]} Live</span>
                  <ArrowUpRight size={15} />
                </button>
              ) : idx === 4 ? (
                <button
                  type="button"
                  className="btn btn-secondary team-action-btn"
                  onClick={onOpenBenchmark}
                >
                  <span>Explore Benchmark Results</span>
                  <ArrowUpRight size={15} />
                </button>
              ) : (
                <span className="team-pill-note">MVTec AD · 15 Categories</span>
              )}
            </div>
          </div>
        ))}
      </div>
    </div>
  )
}
