import type {
  BatchPresetId,
  BatchPresetsResponse,
  BatchResponse,
  CategoriesResponse,
  ColormapName,
  CompareResponse,
  EvaluationAssetsResponse,
  EvaluationSummaryResponse,
  HealthResponse,
  ModelsResponse,
  PredictionResponse,
  SamplesResponse,
} from '../types/api'

const STORAGE_KEY = 'qualora_api_base_url'
const ENV_DEFAULT_URL = (import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000').replace(
  /\/+$/,
  '',
)

export function getApiBaseUrl(): string {
  if (typeof window !== 'undefined') {
    const host = window.location.hostname
    const port = window.location.port
    if (
      port === '8000' ||
      host.endsWith('.trycloudflare.com') ||
      host.endsWith('.lhr.life') ||
      host.endsWith('.ngrok-free.app')
    ) {
      return window.location.origin
    }
  }
  try {
    const saved = window.localStorage.getItem(STORAGE_KEY)
    if (saved && saved.trim()) {
      return saved.trim().replace(/\/+$/, '')
    }
  } catch {
    // ignore storage restriction
  }
  return ENV_DEFAULT_URL
}

export function setApiBaseUrl(url: string): void {
  try {
    const clean = url.trim().replace(/\/+$/, '')
    if (clean) {
      window.localStorage.setItem(STORAGE_KEY, clean)
    } else {
      window.localStorage.removeItem(STORAGE_KEY)
    }
  } catch {
    // ignore storage restriction
  }
}

export const API_BASE_URL = ENV_DEFAULT_URL

const COMMON_HEADERS: Record<string, string> = {
  'ngrok-skip-browser-warning': 'true',
}

function apiFetch(path: string, init?: RequestInit): Promise<Response> {
  const base = getApiBaseUrl()
  const mergedHeaders = {
    ...COMMON_HEADERS,
    ...(init?.headers || {}),
  }
  return fetch(`${base}${path}`, { ...init, headers: mergedHeaders })
}

export class ApiError extends Error {
  status: number
  constructor(status: number, message: string) {
    super(message)
    this.status = status
  }
}

async function handleResponse<T>(resp: Response): Promise<T> {
  if (!resp.ok) {
    let detail = resp.statusText || 'Request failed'
    try {
      const body = await resp.json()
      if (body && typeof body.detail === 'string') {
        detail = body.detail
      }
    } catch {
      // ignore json parse failure
    }
    throw new ApiError(resp.status, detail)
  }
  return (await resp.json()) as T
}

export function resolveStaticUrl(path: string): string {
  if (path.startsWith('http://') || path.startsWith('https://')) return path
  const base = getApiBaseUrl()
  return `${base}${path.startsWith('/') ? '' : '/'}${path}`
}

export async function fetchHealth(): Promise<HealthResponse> {
  return handleResponse(await apiFetch('/api/health'))
}

export async function fetchModels(): Promise<ModelsResponse> {
  return handleResponse(await apiFetch('/api/models'))
}

export async function fetchCategories(): Promise<CategoriesResponse> {
  return handleResponse(await apiFetch('/api/categories'))
}

export async function fetchSamples(category: string, maxPerDefect = 2): Promise<SamplesResponse> {
  const qs = new URLSearchParams({ category, max_per_defect: String(maxPerDefect) })
  return handleResponse(await apiFetch(`/api/samples?${qs.toString()}`))
}

export async function fetchBatchPresets(category: string): Promise<BatchPresetsResponse> {
  const qs = new URLSearchParams({ category })
  return handleResponse(await apiFetch(`/api/samples/presets?${qs.toString()}`))
}

export async function predictPresetBatch(params: {
  category: string
  model: string
  presetId: BatchPresetId
  colormap: ColormapName
  overlayAlpha: number
  drawBoxes: boolean
}): Promise<BatchResponse> {
  return handleResponse(
    await apiFetch('/api/samples/batch', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        category: params.category,
        model: params.model,
        preset_id: params.presetId,
        colormap: params.colormap,
        overlay_alpha: params.overlayAlpha,
        draw_boxes: params.drawBoxes,
        include_ground_truth: true,
      }),
    }),
  )
}

export async function predictUpload(params: {
  file: File
  model: string
  category: string
  colormap: ColormapName
  overlayAlpha: number
  drawBoxes: boolean
}): Promise<PredictionResponse> {
  const form = new FormData()
  form.append('file', params.file)
  form.append('model', params.model)
  form.append('category', params.category)
  form.append('colormap', params.colormap)
  form.append('overlay_alpha', String(params.overlayAlpha))
  form.append('draw_boxes', String(params.drawBoxes))
  return handleResponse(await apiFetch('/api/predict', { method: 'POST', body: form }))
}

export async function predictSample(params: {
  sampleId: string
  model: string
  colormap: ColormapName
  overlayAlpha: number
  drawBoxes: boolean
  includeGroundTruth: boolean
}): Promise<PredictionResponse> {
  return handleResponse(
    await apiFetch('/api/samples/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        sample_id: params.sampleId,
        model: params.model,
        colormap: params.colormap,
        overlay_alpha: params.overlayAlpha,
        draw_boxes: params.drawBoxes,
        include_ground_truth: params.includeGroundTruth,
      }),
    }),
  )
}

export async function compareUpload(params: {
  file: File
  category: string
  models: string[]
  colormap: ColormapName
  overlayAlpha: number
  drawBoxes: boolean
}): Promise<CompareResponse> {
  const form = new FormData()
  form.append('file', params.file)
  form.append('category', params.category)
  form.append('models', params.models.join(','))
  form.append('colormap', params.colormap)
  form.append('overlay_alpha', String(params.overlayAlpha))
  form.append('draw_boxes', String(params.drawBoxes))
  return handleResponse(await apiFetch('/api/predict/compare', { method: 'POST', body: form }))
}

export async function compareSample(params: {
  sampleId: string
  models: string[]
  colormap: ColormapName
  overlayAlpha: number
  drawBoxes: boolean
  includeGroundTruth: boolean
}): Promise<CompareResponse> {
  return handleResponse(
    await apiFetch('/api/samples/compare', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        sample_id: params.sampleId,
        models: params.models,
        colormap: params.colormap,
        overlay_alpha: params.overlayAlpha,
        draw_boxes: params.drawBoxes,
        include_ground_truth: params.includeGroundTruth,
      }),
    }),
  )
}

export async function predictBatch(params: {
  files: File[]
  model: string
  category: string
  colormap: ColormapName
  overlayAlpha: number
  drawBoxes: boolean
}): Promise<BatchResponse> {
  const form = new FormData()
  params.files.forEach((f) => form.append('files', f))
  form.append('model', params.model)
  form.append('category', params.category)
  form.append('colormap', params.colormap)
  form.append('overlay_alpha', String(params.overlayAlpha))
  form.append('draw_boxes', String(params.drawBoxes))
  return handleResponse(await apiFetch('/api/predict/batch', { method: 'POST', body: form }))
}

export async function fetchEvaluationSummary(): Promise<EvaluationSummaryResponse> {
  return handleResponse(await apiFetch('/api/evaluation/summary'))
}

export async function fetchEvaluationAssets(): Promise<EvaluationAssetsResponse> {
  return handleResponse(await apiFetch('/api/evaluation/assets'))
}
