# PaDiM (Patch Distribution Modeling) — Anomaly Detection & Localization

PyTorch implementation of **PaDiM** (Defard et al., ICPR 2021: *PaDiM: a Patch Distribution Modeling Framework for Anomaly Detection and Localization*), integrated with the shared MVTec AD data pipeline (`src/data/`) and prediction/config contract (`src/models/base.py`).

---

## 1. Architecture, Layer Selection & Feature Dimensionality

| Setting | Value | Rationale |
| :--- | :--- | :--- |
| **Backbone** | `resnet18` (`ResNet18_Weights.IMAGENET1K_V1`, frozen, `eval()`) | Lightweight official PaDiM backbone; per-category precision matrices (`~165 MB`) fit comfortably inside 4 GB GPU VRAM and disk budgets. (`wide_resnet50_2` is also supported in `BACKBONE_REGISTRY`.) |
| **Selected Layers** | `("layer1", "layer2", "layer3")` | Combines fine spatial localization (`layer1`: 64 ch @ `64×64`) with mid-level (`layer2`: 128 ch @ `32×32`) and higher-level semantic structure (`layer3`: 256 ch @ `16×16`). `layer4` is omitted because it is overly ImageNet-class-specific. |
| **Multi-Scale Embedding** | Nearest-neighbor upsampling of `layer2` and `layer3` to `layer1` spatial size (`64×64`), concatenated along channels | Produces a `448`-dimensional embedding at each of the `4,096` spatial patch locations (`64 × 64`). |
| **Dimensionality Reduction** | Uniform random channel sampling `d = 100` out of `448` (`torch.randperm` with `seed=42`, sorted & saved as `channel_indices`) | Defard et al. show random channel selection matches PCA while eliminating PCA fitting overhead and shrinking per-position covariance matrices from `448²` to `100²`. |
| **Preprocessing** | `create_dataloaders(..., image_size=(256, 256), center_crop=None, normalization="imagenet")` | Intentional deviation from the paper's `224×224` center crop: keeping the full `256×256` field of view ensures edge defects are preserved and `anomaly_map` aligns cleanly to `original_size` without cropped borders. |

---

## 2. Gaussian Estimation, Mahalanobis Scoring & Calibration (Zero Leakage)

- **Streaming Gaussian Estimation (`loaders["train"]` only)**:
  For each spatial position $p \in \{1, \dots, 4096\}$, PaDiM accumulates first and second moments $\sum x_p$ and $\sum x_p x_p^T$ in `float64` across normal training batches (`80%` of `train/good`, `seed=42`), then computes:
  $$\mu_p = \frac{1}{N} \sum_{i=1}^{N} x_{p,i}, \qquad \Sigma_p = \frac{1}{N - 1} \left(\sum_{i=1}^{N} x_{p,i} x_{p,i}^T - N \mu_p \mu_p^T\right) + \varepsilon I_d \quad (\varepsilon = 0.01)$$
  and precomputes the symmetric precision matrix $\Sigma_p^{-1}$ via Cholesky factorization (`torch.linalg.cholesky` + `torch.cholesky_inverse`), stored as `float32`.
- **Mahalanobis Distance**:
  At test time, each spatial patch computes:
  $$M_p(x) = \sqrt{(x_p - \mu_p)^T \Sigma_p^{-1} (x_p - \mu_p)}$$
- **Pixel-Level Map & Image-Level Score**:
  The `64×64` distance grid is bilinearly upsampled to `256×256`, smoothed with a separable 2D Gaussian filter ($\sigma = 4.0$), and aligned to native `original_size` via `align_anomaly_map(..., mode="bilinear", align_corners=False)`.
  Image-level `anomaly_score` (`scoring_method="max_mahalanobis_map"`) is `float(np.max(anomaly_map))` (higher = stronger anomaly).
- **Validation Calibration (`loaders["val"]` only)**:
  `calibrate_threshold_config(...)` calibrates separate per-`(padim, category)` `image_threshold` (`target_fpr=0.05`) and `pixel_threshold` (`pixel_target_fpr=0.01`) strictly on normal validation images (`20%` of `train/good`), never touching `loaders["test"]`.

---

## 3. Artifact Persistence & Large-File Policy

Saved per-category artifacts live outside ordinary Git commits under gitignored `artifacts/padim/<category>/`:
- `stats.pt` (`~165.5 MB` per category: `mean`, `inv_covariance`, `channel_indices`, `feature_map_hw`, and hyperparameters)
- `config.json` (`ModelConfig` JSON containing preprocessing, thresholds, and scoring metadata)

Share `artifacts/padim/` across teammates via the team's shared Google Drive alongside `config.json`. Lightweight metrics (`results/padim/metrics_summary.csv`, `metrics_summary.json`, `reload_check.json`) and representative sample overlays (`results/padim/samples/*.png`) are tracked in Git.

---

## 4. Training, Reload Verification & Evaluation CLI

```bash
# Fit, calibrate, reload-verify, and evaluate a single category:
python scripts/train_padim.py --categories bottle

# Fit, calibrate, reload-verify, and evaluate all 15 MVTec AD categories:
python scripts/train_padim.py --categories all
```

---

## 5. Reusable Prediction API

```python
from src.models.padim import PaDiMDetector

detector = PaDiMDetector.load("artifacts/padim/bottle")
result = detector.predict("mvtec_anomaly_detection/bottle/test/broken_large/000.png")

print(result.model_name)        # "padim"
print(result.category)          # "bottle"
print(result.status)            # "Anomaly" or "Normal"
print(result.anomaly_score)     # float (higher = stronger anomaly)
print(result.anomaly_map.shape) # (900, 900) float32 aligned to original_size
print(result.inference_time_ms) # millisecond inference latency
```

---

## 6. Official 15-Category MVTec AD Results (Reloaded Artifacts, Zero Test Leakage)

Fitted independently per category on `loaders["train"]` (`80%` of `train/good`, `seed=42`, `resnet18` layers `layer1+layer2+layer3`, `d=100` random channels, `eps=0.01`, `gaussian_sigma=4.0`, `256×256` without center crop), calibrated strictly on `loaders["val"]` (`target_fpr=0.05`, `pixel_target_fpr=0.01`), reloaded from `artifacts/padim/<category>/` (`ParityDiff=0.00e+00` across all 15 categories), and evaluated on `loaders["test"]` (RTX 3050 Laptop GPU 4 GB):

| Category | Image AUROC | Pixel AUROC (`original_size`) | Image F1 | Pixel F1 | Latency (ms/img) | Fit Time (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bottle` | 99.52% | 98.31% | 97.64% | 54.97% | 19.36 | 10.63 |
| `cable` | 84.48% | 95.88% | 71.05% | 41.03% | 19.34 | 19.55 |
| `capsule` | 86.84% | 98.49% | 52.98% | 27.50% | 21.17 | 19.17 |
| `carpet` | 97.23% | 98.78% | 94.12% | 33.46% | 25.77 | 26.43 |
| `grid` | 90.39% | 92.50% | 86.54% | 20.92% | 14.85 | 9.29 |
| `hazelnut` | 83.00% | 98.14% | 85.14% | 52.75% | 28.35 | 26.72 |
| `leather` | 100.00% | 99.21% | 94.85% | 6.48% | 16.36 | 6.57 |
| `metal_nut` | 96.63% | 96.51% | 95.70% | 73.38% | 13.86 | 8.20 |
| `pill` | 84.51% | 95.27% | 60.10% | 54.43% | 16.95 | 14.69 |
| `screw` | 70.81% | 97.92% | 52.33% | 14.55% | 19.07 | 12.71 |
| `tile` | 96.36% | 91.64% | 85.71% | 49.69% | 16.66 | 14.62 |
| `toothbrush` | 86.67% | 98.74% | 86.67% | 36.18% | 22.92 | 5.51 |
| `transistor` | 84.88% | 96.53% | 66.67% | 62.23% | 18.59 | 16.28 |
| `wood` | 97.72% | 93.15% | 93.91% | 38.16% | 24.77 | 20.70 |
| `zipper` | 87.92% | 98.50% | 68.09% | 34.81% | 5.89 | 12.67 |
| **Macro Average** | **89.80%** | **96.64%** | **79.43%** | **40.04%** | **18.93** | **14.92** |

