# EfficientAD-M (Medium) — Student–Teacher–Autoencoder Anomaly Detection

Paper-faithful PyTorch implementation of **EfficientAD-M** (Batzner et al., WACV 2024: *EfficientAD: Accurate Visual Anomaly Detection at Millisecond-Level Latencies*), integrated with the shared MVTec AD data pipeline (`src/data/`) and prediction/config contract (`src/models/base.py`).

---

## 1. Architecture & Preprocessing

| Component | Architecture | Details |
| :--- | :--- | :--- |
| **Teacher ($T$)** | `PDNMedium(out_channels=384, padding=False)` | Frozen, loaded (`strict=True`) with official WideResNet-101-distilled `pretrained_teacher_medium.pth` (SHA-256 verified). Per-channel `(teacher_mean, teacher_std)` fitted strictly on `loaders["train"]`. |
| **Student ($S$)** | `PDNMedium(out_channels=768, padding=False)` | First `384` channels match normalized Teacher features ($S_T$, local anomalies); last `384` channels match AutoEncoder output ($S_{AE}$, global anomalies). |
| **AutoEncoder ($AE$)** | `AutoEncoder(out_channels=384, padding=False)` | 6-layer strided conv encoder (`latent_dim=64`) + 8-layer bilinear-upsampling conv decoder (`dropout=0.2`), outputting `(B, 384, 56, 56)` for `256×256` input. |

- **Single Internal ImageNet Normalization**: `create_dataloaders(..., normalization="zero_one", image_size=(256, 256))` supplies `[0, 1]` RGB tensors, and `EfficientADModel.normalize_image()` applies ImageNet normalization **once internally** (preventing double normalization).
- **Artifact-Free Spatial Alignment**: `padding=False` + `pad_maps=True` pads `(56, 56)` raw maps by `(4, 4, 4, 4)` -> `(64, 64)` before bilinear upsampling (`align_corners=False`) to native `original_size`.

---

## 2. Official Training, Calibration & Evaluation Protocol (Zero Leakage)

- **Hard Feature Loss**: `p_hard = 0.999` over $(T_{\text{norm}}(x) - S_T(x))^2$.
- **Pretraining Penalty Loss**: Official `imagenette2.tgz` (SHA-256 verified, stored under gitignored `artifacts/efficientad/pretraining_data/`), penalizing $\text{mean}(S_T(x_{\text{penalty}})^2)$.
- **AutoEncoder & Student–AE Losses**: $\text{MSE}(T_{\text{norm}}(x_{\text{aug}}), AE(x_{\text{aug}})) + \text{MSE}(AE(x_{\text{aug}}), S_{AE}(x_{\text{aug}}))$ using non-geometric photometric jitter on normal `train/good` images.
- **Optimizer & Schedule**: `Adam(lr=1e-4, weight_decay=1e-5)` + `StepLR` (`×0.1` decay at 95% of steps). Retains the final scheduled checkpoint while logging `val_loss` strictly for training stability monitoring.
- **Validation Calibration (`loaders["val"]` ONLY)**:
  - Quantile Map Normalization (`q_a = 0.9`, `q_b = 0.995`) scaling each branch to `[0, 0.1]`, combined as $M_{\text{combined}} = 0.5 M_{\text{st,norm}} + 0.5 M_{\text{ae,norm}}$.
  - Aligns combined maps to `original_size` (`bilinear`, `align_corners=False`), scores via `max_combined_quantile_normalized_map`, and calibrates separate per-`(efficientad, category)` `image_threshold` and `pixel_threshold` via `calibrate_threshold_config(...)`.
- **Official Test Evaluation (`loaders["test"]` ONLY)**: Reports **Image AUROC**, **Pixel AUROC** (at `original_size`), **Image F1**, **Pixel F1**, and **Inference Time (ms/image)** per category + **Macro Average** across all 15 MVTec AD categories.

---

## 3. Official Pretrained Weights & Penalty Dataset (Auto-Verified)

Both assets are downloaded automatically into gitignored `artifacts/efficientad/` and verified by SHA-256:
- **Pretrained Teacher Weights**: `efficientad_pretrained_weights.zip` (`SHA-256: c09aeaa2b33f244b3261a5efdaeae8f8284a949470a4c5a526c61275fe62684a`) -> `pretrained_teacher_medium.pth`
- **Pretraining Penalty Dataset**: `imagenette2.tgz` (`SHA-256: 6cbfac238434d89fe99e651496f0812ebc7a10fa62bd42d6874042bf01de4efd`)

---

## 4. Training & Evaluation CLI

```bash
# Train & evaluate a single category (pilot run):
python scripts/train_efficientad.py --categories bottle --train-steps 10000 --batch-size 1

# Train & evaluate all 15 MVTec AD categories independently (supports --skip-existing to resume):
python scripts/train_efficientad.py --categories all --train-steps 10000 --batch-size 1 --skip-existing
```

Checkpoints are saved outside Git under `artifacts/efficientad/<category>/` (`checkpoint.pt` + `config.json`). Lightweight metrics and representative visual samples are written to `results/efficientad/`.

---

## 5. Reloading a Saved Checkpoint for Inference (Backend & Evaluation)

```python
from src.models.efficientad import EfficientADDetector

detector = EfficientADDetector.load("artifacts/efficientad/bottle")
result = detector.predict("mvtec_anomaly_detection/bottle/test/broken_large/000.png")

print(result.model_name)        # "efficientad"
print(result.category)          # "bottle"
print(result.status)            # "Anomaly" or "Normal"
print(result.anomaly_score)     # float (higher = stronger anomaly)
print(result.anomaly_map.shape) # (900, 900) float32 aligned to original_size
print(result.inference_time_ms) # millisecond inference latency
```

---

## 6. Official 15-Category MVTec AD Results (Reloaded Checkpoints, Zero Test Leakage)

Trained independently per category (`5,000` steps, `batch_size=1`, CUDA AMP, `Adam(lr=1e-4, weight_decay=1e-5)` + `StepLR`, `p_hard=0.999`, official `pretrained_teacher_medium.pth`, official `imagenette2.tgz` Penalty Loss, normal-only validation calibration at `q_a=0.9, q_b=0.995`, `target_fpr=0.05`, `pixel_target_fpr=0.01`, RTX 3050 Laptop GPU 4 GB):

| Category | Image AUROC | Pixel AUROC (`original_size`) | Image F1 | Pixel F1 | Latency (ms/img) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `bottle` | 99.44% | 94.72% | 96.83% | 66.74% | 47.52 |
| `cable` | 95.90% | 96.81% | 91.10% | 59.19% | 46.76 |
| `capsule` | 82.21% | 87.29% | 54.67% | 32.39% | 47.05 |
| `carpet` | 98.64% | 97.58% | 92.55% | 11.57% | 47.55 |
| `grid` | 99.42% | 97.82% | 99.12% | 16.60% | 46.95 |
| `hazelnut` | 92.50% | 88.22% | 78.63% | 60.28% | 46.76 |
| `leather` | 96.71% | 97.70% | 88.46% | 3.11% | 47.06 |
| `metal_nut` | 95.89% | 95.53% | 96.22% | 77.57% | 47.32 |
| `pill` | 97.38% | 96.68% | 85.83% | 63.12% | 46.64 |
| `screw` | 83.01% | 98.81% | 41.33% | 21.55% | 67.34 |
| `tile` | 99.93% | 94.82% | 98.80% | 68.36% | 47.04 |
| `toothbrush` | 99.72% | 97.40% | 96.67% | 39.79% | 47.01 |
| `transistor` | 96.17% | 90.17% | 86.49% | 66.27% | 46.92 |
| `wood` | 98.25% | 91.48% | 94.74% | 37.77% | 46.36 |
| `zipper` | 95.98% | 98.01% | 96.72% | 49.05% | 47.79 |
| **Macro Average (15 Categories)** | **95.41%** | **94.87%** | **86.54%** | **44.89%** | **48.41** |

*(Full machine-readable metrics, training histories, and visual sample overlays are stored in `results/efficientad/`.)*
