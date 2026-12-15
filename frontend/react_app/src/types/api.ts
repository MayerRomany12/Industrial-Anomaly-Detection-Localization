export type ColormapName = 'turbo' | 'jet' | 'inferno' | 'magma'
export type PredictionStatus = 'Normal' | 'Anomaly'

export interface HealthResponse {
  status: 'ok'
  device: string
  cuda_available: boolean
  gpu_name: string | null
  artifacts_root: string
  mvtec_available: boolean
  evaluation_available: boolean
  loaded_models_count: number
  available_models_count: number
}

export interface ModelInfo {
  name: string
  display_name: string
  scope: 'core' | 'extension'
  owner: string
  tagline: string
  artifact_file: string
  available: boolean
  available_categories: string[]
  missing_categories: string[]
  available_count: number
  total_categories: number
}

export interface ModelsResponse {
  models: ModelInfo[]
  default_model: string
}

export interface CategoryInfo {
  name: string
  display_name: string
  group: 'object' | 'texture'
  available_models: string[]
  has_demo_samples: boolean
}

export interface CategoriesResponse {
  categories: CategoryInfo[]
}

export interface BoundingBox {
  x: number
  y: number
  width: number
  height: number
  area_px: number
  area_percent: number
  max_score: number
  x_norm: number
  y_norm: number
  w_norm: number
  h_norm: number
}

export interface GroundTruthResult {
  true_status: PredictionStatus
  defect_type: string
  prediction_correct: boolean
  has_gt_mask: boolean
  gt_mask_png: string | null
  pixel_iou: number | null
  pixel_dice: number | null
  gt_area_percent: number
}

export interface PredictionResponse {
  model_name: string
  model_display_name: string
  category: string
  filename: string
  status: PredictionStatus
  anomaly_score: number
  image_threshold: number | null
  pixel_threshold: number | null
  score_ratio: number | null
  inference_time_ms: number
  original_size: [number, number]
  anomaly_map_size: [number, number]
  colormap: ColormapName
  overlay_alpha: number
  defect_area_percent: number
  bounding_boxes: BoundingBox[]
  original_png: string
  heatmap_png: string
  overlay_png: string
  ground_truth: GroundTruthResult | null
}

export interface CompareModelResult {
  model_name: string
  model_display_name: string
  scope: 'core' | 'extension'
  available: boolean
  error: string | null
  prediction: PredictionResponse | null
}

export interface CompareResponse {
  category: string
  filename: string
  original_size: [number, number]
  results: CompareModelResult[]
}

export interface BatchItemResult {
  index: number
  filename: string
  status: PredictionStatus | null
  anomaly_score: number | null
  image_threshold: number | null
  score_ratio: number | null
  defect_area_percent: number | null
  inference_time_ms: number | null
  num_defect_regions: number
  error: string | null
  prediction: PredictionResponse | null
}

export interface BatchResponse {
  model_name: string
  model_display_name: string
  category: string
  total: number
  passed: number
  rejected: number
  failed: number
  pass_rate_percent: number
  total_inference_time_ms: number
  items: BatchItemResult[]
}

export interface SampleItem {
  sample_id: string
  category: string
  defect_type: string
  is_anomalous: boolean
  filename: string
  has_gt_mask: boolean
  thumbnail_png: string
}

export interface SamplesResponse {
  category: string
  mvtec_available: boolean
  samples: SampleItem[]
}

export type BatchPresetId = 'balanced_shift' | 'defect_stress' | 'clean_line'

export interface BatchPresetInfo {
  preset_id: BatchPresetId
  title: string
  description: string
  total_count: number
  normal_count: number
  anomalous_count: number
  thumbnails: string[]
}

export interface BatchPresetsResponse {
  category: string
  mvtec_available: boolean
  presets: BatchPresetInfo[]
}

export interface AdvisorRecommendation {
  use_case: string
  recommended_model: string
  model_display_name: string
  scope: 'core' | 'extension'
  highlight_metric: string
  rationale: string
}

export interface MacroSummaryRow {
  model: string
  display_name?: string
  scope: string
  owner?: string
  image_auroc: number
  pixel_auroc: number
  image_precision: number
  image_recall: number
  image_f1: number
  pixel_precision: number
  pixel_recall: number
  pixel_f1: number
  latency_wall_ms_mean: number
  latency_internal_ms_mean: number
  gpu_mem_peak_mb: number
  artifact_size_mb: number
  artifact_total_mb_15cat: number
}

export interface CategoryMetricRow {
  model: string
  category: string
  n_normal: number
  n_anomalous: number
  image_auroc: number
  pixel_auroc: number
  image_f1: number
  pixel_f1: number
  latency_internal_ms_mean: number
  tn: number
  fp: number
  fn: number
  tp: number
}

export interface ConfusionRow {
  model: string
  tn: number
  fp: number
  fn: number
  tp: number
}

export interface WinnerRow {
  category: string
  best_image_auroc: string
  best_pixel_auroc: string
  best_image_f1: string
  fastest: string
}

export interface EvaluationSummaryResponse {
  available: boolean
  macro_summary: MacroSummaryRow[]
  category_metrics: CategoryMetricRow[]
  winners: WinnerRow[]
  confusion_overall: ConfusionRow[]
  advisor_recommendations: AdvisorRecommendation[]
  summary_markdown: string
}

export interface EvaluationAssetItem {
  name: string
  label: string
  url: string
  kind: 'chart' | 'visual'
}

export interface EvaluationAssetsResponse {
  available: boolean
  charts: EvaluationAssetItem[]
  visuals: EvaluationAssetItem[]
}

export interface HistoryEntry {
  id: string
  timestamp: string
  prediction: PredictionResponse
}
