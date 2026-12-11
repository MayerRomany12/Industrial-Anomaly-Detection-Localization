# Convolutional Autoencoder — Unsupervised Industrial Anomaly Detection

PyTorch **Convolutional Autoencoder (`ConvAutoencoder`)** for unsupervised visual anomaly detection and pixel-level defect localization on **MVTec AD**, integrated with the shared data pipeline (`src/data/`) and standardized prediction/config contract (`src/models/base.py`).

---

## 1. Architecture & Preprocessing

| Component | Design | Details |
| :--- | :--- | :--- |
| **Input / Normalization** | `(B, 3, 256, 256)` in `[0, 1]` | Loaded via shared `create_dataloaders(..., image_size=(256, 256), normalization="zero_one")`. Grayscale categories (`grid`, `screw`, `zipper`) are converted cleanly to 3-channel RGB by `MVTecDataset`. |
| **Encoder** | 5-stage strided Conv2d (`32 -> 64 -> 128 -> 256 -> 512`) | Each stage uses `Conv2d(k=4, s=2, p=1) + BatchNorm2d + LeakyReLU(0.2)` + `Conv2d(k=3, s=1, p=1) + BatchNorm2d + LeakyReLU(0.2)`. Reduces `256×256` → `8×8`. |
| **Bottleneck** | `Conv2d(512 -> 64, k=1)` + `Dropout2d(0.1)` + `Conv2d(64 -> 512, k=1)` | True spatial information bottleneck (`64×8×8 = 4,096`, `48×` compression). **No shallow UNet skip connections** are used so anomalies cannot bypass reconstruction. |
| **Decoder** | 5-stage bilinear upsampling (`512 -> 256 -> 128 -> 64 -> 32 -> 3`) | `Upsample(scale_factor=2, mode="bilinear", align_corners=False)` + two `3×3` conv blocks per stage (eliminates transposed-conv checkerboard artifacts), ending with `Sigmoid()`. |

---

## 2. Hyperparameters, Loss Function & Scoring Formula

| Parameter | Value | Purpose |
| :--- | :--- | :--- |
| **Image Size** | `256 × 256` | Uniform resolution across all 15 MVTec AD categories |
| **Batch Size** | `16` | Fits comfortably within 4 GB VRAM (RTX 3050) and Colab T4 |
| **Optimizer** | `AdamW(lr=1e-3, weight_decay=1e-4)` + `grad_clip_norm=1.0` | Regularizes small normal-only training sets (`60–391` images); trained in FP32 across 14 categories (`bottle` used `use_amp=True` from the initial pilot run, recorded in `metrics_summary.json`) |
| **LR Schedule** | `CosineAnnealingLR(T_max=150, eta_min=1e-5)` | Smooth convergence |
| **Epochs & Early Stopping** | `150` max epochs (`patience=30`) | Monitors normal `val_loss` every epoch and restores the **best validation checkpoint** |
| **Loss Function** | `0.5 * L1 + 0.5 * (1 - SSIM)` | Pure-PyTorch reflection-padded `11×11` Gaussian SSIM (`sigma=1.5`) + L1 loss preserves sharp edges and structure (diagnostic MSE also logged) |
| **Pixel-Level Anomaly Map** | `GaussianBlur(0.5 * L1_map + 0.5 * 0.5 * (1 - SSIM_map))` | Reflection-padded Gaussian smoothing (`kernel=15, sigma=3.0`), bilinearly aligned (`align_corners=False`) to native `original_size` (`np.float32`) |
| **Image-Level Anomaly Score** | `topk_smoothed_l1_ssim_reconstruction_error` (`topk_ratio=0.005`) | Mean of the top `0.5%` highest-error pixels in the aligned anomaly map (higher ALWAYS = stronger anomaly) |
| **Threshold Calibration** | Normal-only `loaders["val"]` quantile (`target_fpr=0.05`, `pixel_target_fpr=0.01`, `comparison_op=">"`) | Calibrated via `calibrate_threshold_config(...)` strictly on validation data (**zero test-set leakage**) |

---

## 3. Training & Evaluation CLI

```bash
# Train, reload-verify, and evaluate a single category (pilot run):
python scripts/train_autoencoder.py --categories bottle

# Train, reload-verify, and evaluate all 15 MVTec AD categories independently:
python scripts/train_autoencoder.py --categories all --skip-existing
```

Checkpoints are saved outside Git under `artifacts/autoencoder/<category>/` (`checkpoint.pt` + `config.json`). Lightweight metrics, training histories, and 5-panel visual examples (Input / Reconstruction / Ground Truth / Anomaly Map / Heatmap Overlay) are exported to `results/autoencoder/`.

---

## 4. Reloading a Saved Checkpoint for Inference (Evaluation & Backend)

```python
from src.models.autoencoder import AutoencoderDetector

detector = AutoencoderDetector.load("artifacts/autoencoder/bottle")
result = detector.predict("mvtec_anomaly_detection/bottle/test/broken_large/000.png")

print(result.model_name)        # "autoencoder"
print(result.category)          # "bottle"
print(result.status)            # "Anomaly" or "Normal"
print(result.anomaly_score)     # float (higher = stronger anomaly)
print(result.anomaly_map.shape) # (900, 900) float32 aligned to original_size
print(result.inference_time_ms) # single-image latency in milliseconds
```

---

## 5. Official 15-Category MVTec AD Results (Reloaded Best Checkpoints, Zero Test Leakage)

Trained independently per category (`150` max epochs, `patience=30`, `batch_size=16`, `AdamW(lr=1e-3, weight_decay=1e-4)`, `CosineAnnealingLR`, `grad_clip_norm=1.0`, combined `0.5 * L1 + 0.5 * (1 - SSIM)` loss, best validation checkpoint restored before normal-only quantile calibration at `target_fpr=0.05`, `pixel_target_fpr=0.01`, RTX 3050 Laptop GPU 4 GB):

| Category | Image AUROC | Pixel AUROC (`original_size`) | Image F1 | Pixel F1 | Latency (ms/img) | Best Epoch |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bottle` | 96.19% | 95.04% | 90.76% | 57.52% | 6.13 | 136 / 150 |
| `cable` | 64.45% | 67.95% | 24.76% | 4.06% | 16.33 | 147 / 150 |
| `capsule` | 58.52% | 95.56% | 31.58% | 24.95% | 6.89 | 141 / 150 |
| `carpet` | 59.55% | 84.24% | 70.51% | 10.52% | 7.39 | 125 / 150 |
| `grid` | 94.07% | 97.22% | 88.24% | 27.22% | 6.12 | 146 / 150 |
| `hazelnut` | 95.50% | 98.12% | 86.61% | 59.46% | 7.10 | 147 / 150 |
| `leather` | 81.28% | 90.59% | 83.02% | 3.93% | 7.22 | 118 / 148 |
| `metal_nut` | 74.98% | 87.67% | 51.56% | 28.44% | 9.35 | 146 / 150 |
| `pill` | 63.56% | 94.63% | 37.93% | 40.22% | 6.06 | 140 / 150 |
| `screw` | 65.96% | 97.85% | 11.11% | 20.12% | 6.90 | 125 / 150 |
| `tile` | 48.63% | 55.52% | 11.24% | 6.16% | 6.89 | 72 / 102 |
| `toothbrush` | 83.89% | 96.83% | 57.14% | 38.46% | 7.94 | 144 / 150 |
| `transistor` | 79.17% | 81.95% | 61.54% | 24.13% | 6.05 | 147 / 150 |
| `wood` | 93.25% | 77.95% | 62.07% | 29.42% | 8.54 | 114 / 144 |
| `zipper` | 85.71% | 90.64% | 89.59% | 44.53% | 6.62 | 149 / 150 |
| **Macro Average (15 Categories)** | **76.31%** | **87.45%** | **57.18%** | **27.94%** | **7.70** | — |

*(Full machine-readable metrics, training histories, and 5-panel visual examples are stored in `results/autoencoder/`.)*
