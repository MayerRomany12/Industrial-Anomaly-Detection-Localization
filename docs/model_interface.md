# Shared Model Interface, Threshold Calibration & Evaluation Contract

This contract (implemented in [`src/models/base.py`](../src/models/base.py)) ensures all models integrate seamlessly into **Evaluation & Comparison (Areej)** and the **FastAPI Backend / Streamlit / React Apps (Mayer)**.

---

## 1. Model Scope

- **Core Models (Required)**:
  1. **Autoencoder** — Galal (`feature/autoencoder`)
  2. **PaDiM** — Sedeq (`feature/padim`)
  3. **PatchCore** — Menna (`feature/patchcore`)
- **Optional Extension (Time Permitting)**:
  - **EfficientAD** — Mayer (decoupled from core completion; plugs into the exact same `PredictionResult`, `ModelConfig`, evaluation pipeline, and FastAPI endpoints if implemented).

All models are trained and evaluated **independently per MVTec AD category** (15 separate per-category models/configs) unless a cross-category strategy is explicitly approved.

---

## 2. Core Directionality & Scoring Rules

1. **Directionality Rule (Mandatory)**:
   > **Higher anomaly scores and higher anomaly-map values must always indicate a stronger anomaly.**
2. **Image-Level `anomaly_score` Ownership**:
   - Each model is responsible for computing its own scalar `anomaly_score` (e.g., Autoencoder: max/mean/top-k reconstruction error; PaDiM: max Mahalanobis spatial map value; PatchCore: nearest-neighbor / re-weighted patch distance score).
   - Every model **must document its exact scoring formula** inside `ModelConfig.scoring_method` and its model README so comparisons across models remain transparent and consistent.

---

## 3. Standardized `PredictionResult` Schema

Every model's reusable `predict()` function must return a `PredictionResult` instance:

| Field | Type | Constraints / Description |
| :--- | :--- | :--- |
| `model_name` | `str` | e.g., `"autoencoder"`, `"padim"`, `"patchcore"` |
| `category` | `str` | One of the 15 MVTec AD categories |
| `status` | `"Normal" \| "Anomaly"` | Derived using the saved per-`(model, category)` `image_threshold` & `comparison_op` |
| `anomaly_score` | `float` | Scalar image-level anomaly score (higher = more anomalous) |
| `anomaly_map` | `np.ndarray` | 2D continuous single-channel array, **`dtype=np.float32`**, shape `(H, W)` (higher = more anomalous) |
| `anomaly_map_size` | `tuple[int, int]` | Explicit `(H, W)` matching `anomaly_map.shape` |
| `inference_time_ms` | `float` | Measured single-image inference latency in milliseconds (`>= 0.0`) |
| `image_threshold` | `float \| None` | Image-level operating threshold for this `(model_name, category)` |
| `pixel_threshold` | `float \| None` | Optional pixel-level threshold (strictly separate from `image_threshold`) |

---

## 4. Anomaly Map Alignment & Evaluation Aggregation

### Spatial Alignment (`align_anomaly_map`)
- **Unified Target Resolution for Evaluation**: Before computing per-category Pixel AUROC, Evaluation **must** align every model's continuous (unbinarized) `anomaly_map` to **`original_size`** so it matches `batch["original_mask"]` at native ground-truth resolution.
- **Interpolation**: `align_anomaly_map()` accepts both `np.ndarray` and `torch.Tensor` (`(H, W)`, `(B, H, W)`, or `(B, 1, H, W)`), uses **bilinear interpolation with `align_corners=False`** to preserve continuous score values (never nearest-neighbor), and returns `np.ndarray (float32)` by default (or `torch.Tensor` when `return_tensor=True`). For mixed-resolution batches, it aligns each sample independently and returns a `list`.

### Metric Threshold Requirements

| Metric | Requires Threshold? | How It Is Computed |
| :--- | :--- | :--- |
| **Image AUROC** | **No** | Continuous `anomaly_score` vs binary image `label` (`0`/`1`) |
| **Pixel AUROC** | **No** | Continuous `anomaly_map` aligned to `original_size` vs binary `original_mask` |
| **Image Precision / Recall / F1 & Confusion Matrix** | **Yes (`image_threshold`)** | Compare `anomaly_score` against fixed `image_threshold` using `comparison_op` |
| **Pixel Precision / Recall / F1** | **Yes (`pixel_threshold`)** | Binarize aligned `anomaly_map` using fixed `pixel_threshold` & `comparison_op` |

### Cross-Category Aggregation (Macro Average)
- **Per-Category Image AUROC & Pixel AUROC**: Computed independently for each of the 15 categories.
- **Overall Image AUROC & Overall Pixel AUROC**: Computed as the unweighted arithmetic mean across the 15 categories (**Macro Average**).
- Never pool all images or pixels across different categories into a **Micro Average** and label it "Overall" without explicit labeling.

---

## 5. Per-(Model, Category) Threshold Calibration (Zero Data Leakage)

Because anomaly score scales differ across both models and categories, every `(model_name, category)` pair calibrates and persists its own `ThresholdConfig`:

1. **Formula**:
   $$T = Q_{1 - \text{target\_fpr}}(S_{\text{normal}})$$
   implemented via `calibrate_quantile_threshold(normal_scores, target_fpr, quantile_method)`.
2. **Finite-Sample Caveat**: `target_fpr` is a *nominal target*, not an exact empirical guarantee on finite validation sets (especially with small `num_val_samples` or quantile interpolation).
3. **Reproducibility Fields**: `ThresholdConfig` persists `num_val_samples`, `target_fpr`, `quantile_method`, and `comparison_op` (`">"` default or `">="`).
4. **Freeze Before Testing**: Thresholds are calibrated strictly on normal validation outputs (`loaders["val"]`), frozen, and applied unchanged to `loaders["test"]`.
5. **`val_ratio=0.0` Guardrail**: If `val_ratio=0.0`, validation-based threshold calibration raises `ValueError`. Never substitute `test` data.
6. **Pixel Threshold Alignment & Interpretation**:
   - `pixel_threshold` is strictly separate from `image_threshold` and must be calibrated on normal validation anomaly maps **after applying the exact same `align_anomaly_map(..., target_size=original_size)` alignment used in Evaluation**.
   - Calibrating `pixel_threshold` from normal-only validation controls False Positives on normal pixels rather than optimizing separation between normal and defective pixels; this avoids test-set leakage and must be noted transparently when reporting pixel Precision/Recall/F1.

---

## 6. Persisting Preprocessing & Model Configs (`ModelConfig`)

Every saved checkpoint/artifact directory should include a `config.json` saved via `ModelConfig.save_json(...)` storing:
- `model_name`, `category`, `scoring_method`, `hyperparameters`
- `thresholds` (`ThresholdConfig`)
- `preprocessing` (`PreprocessingConfig`): `image_size`, `center_crop`, `final_size`, `normalization`, `normalization_mean`/`std`, `model_specific_preprocessing`, and declarative `image_transform_config` (**never raw Python callables**):

```json
{
  "transform_name": "custom_normalization",
  "parameters": {
    "mean": [0.5, 0.5, 0.5],
    "std": [0.5, 0.5, 0.5]
  }
}
```

Reloading via `ModelConfig.load_json(...)` guarantees identical train-time preprocessing and thresholds during Evaluation and Backend Inference.
