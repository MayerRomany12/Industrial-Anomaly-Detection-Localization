# AI-Based Industrial Anomaly Detection & Localization (MVTec AD)

End-to-end PyTorch anomaly detection and pixel-level defect localization system built on the **MVTec Anomaly Detection (MVTec AD)** benchmark across all 15 industrial categories.

---

## Project Architecture & Team Scope

```text
MVTec AD Dataset (15 Categories · Original Structure)
        │
        ▼
Dataset Verification & Shared PyTorch Data Pipeline  ──  Mayer (Phase 1)
        │
        ├──▶ Autoencoder (Core)  ──  Galal   (feature/autoencoder)
        ├──▶ PaDiM       (Core)  ──  Sedeq   (feature/padim)
        ├──▶ PatchCore   (Core)  ──  Menna   (feature/patchcore)
        └──▶ EfficientAD (Optional Extension, time permitting)  ──  Mayer
        │
        ▼
Unified Evaluation & Comparison  ──  Areej
        │
        ▼
FastAPI Backend + Streamlit + React UI + Integration  ──  Mayer
        │
        ▼
Final Project Presentation  ──  Magy
```

> **Core Experimental Protocol**: All models are trained using **normal images only** (`train/good`), trained and evaluated **independently per MVTec AD category**, and calibrated using normal-only validation splits without ever touching the official test set for tuning.

---

## Repository Structure

```text
Industrial-Anomaly-Detection-Localization/
├── .gitignore                          # Excludes dataset dirs, checkpoints/artifacts, .venv/
├── README.md
├── requirements.txt                    # Portable dependencies (install PyTorch per-platform first)
├── docs/
│   ├── data_pipeline.md                # Shared Dataset/DataLoader API & batch dictionary schema
│   ├── model_interface.md              # PredictionResult, ThresholdConfig, PreprocessingConfig & evaluation rules
│   ├── dataset_summary.md              # Verified statistics across all 15 MVTec AD categories
│   └── dataset_stats.json              # Machine-readable dataset statistics
├── notebooks/
│   └── 01_dataset_and_data_pipeline.ipynb  # Deliverable notebook: verification, EDA, visuals & batch tests
├── scripts/
│   └── verify_dataset.py               # Read-only integrity gate (verify+load, bidirectional masks, exit code 1 on errors)
├── src/
│   ├── data/
│   │   ├── constants.py                # 15 categories, ImageNet stats, supported extensions, MVTEC_ROOT helper
│   │   ├── transforms.py               # GeometricConfig, separated image/mask transforms, align_anomaly_map
│   │   ├── mvtec.py                    # MVTecDataset & single-pass split_train_val_records
│   │   └── dataloaders.py              # create_dataloaders & resolution-safe mvtec_collate_fn
│   └── models/
│       └── base.py                     # PredictionResult, PreprocessingConfig, ThresholdConfig, ModelConfig
└── tests/
    ├── test_data_pipeline_unit.py      # CI-safe synthetic-data unit tests (no MVTec download needed)
    └── test_data_pipeline_mvtec.py     # Real local MVTec AD integration tests (skips cleanly if absent)
```

---

## Environment Setup (Portable PyTorch / CUDA)

1. **Create and activate a virtual environment**:
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .\.venv\Scripts\Activate.ps1
   # Linux / macOS:
   source .venv/bin/activate
   ```

2. **Install a compatible `torch` and `torchvision` pair** for your machine from the official PyTorch selector ([pytorch.org/get-started/locally](https://pytorch.org/get-started/locally/)):
   ```bash
   # Example for NVIDIA CUDA 12.4:
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

   # Example for CPU-only machines:
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
   ```

3. **Install portable core requirements**:
   ```bash
   pip install -r requirements.txt
   ```
   *(Optional: install `matplotlib` and `ipykernel` if running the deliverable notebook locally.)*

4. **Verify PyTorch & GPU availability**:
   ```python
   import torch
   import torchvision

   print(torch.__version__)
   print(torchvision.__version__)
   print(torch.cuda.is_available())
   if torch.cuda.is_available():
       print(torch.cuda.get_device_name(0))
   ```

---

## Dataset Setup & Verification

1. Place the extracted MVTec AD dataset at `./mvtec_anomaly_detection/` (or set the `MVTEC_ROOT` environment variable). **Never commit dataset files or large model artifacts to Git.**
2. Run the dataset verification gate across all 15 categories:
   ```bash
   python scripts/verify_dataset.py
   ```
   Verified totals: **15 categories**, **3,629** `train/good` images, **467** `test/good` images, **1,258** `test/anomalous` images, **1,258** 1:1 matched ground-truth masks (**5,354** total images, **0** errors).

---

## Running Automated Tests

```bash
python -m pytest -v tests/
```
- `tests/test_data_pipeline_unit.py` runs everywhere using synthetic temporary fixtures (zero dataset download required).
- `tests/test_data_pipeline_mvtec.py` tests against the real local MVTec AD dataset (`$MVTEC_ROOT` or `./mvtec_anomaly_detection`) and skips cleanly if the dataset is absent.

---

## Quickstart: Using the Shared Data Pipeline

```python
from src.data import create_dataloaders

loaders = create_dataloaders(
    category="bottle",
    batch_size=16,
    image_size=(256, 256),
    center_crop=(224, 224),
    normalization="imagenet",
    val_ratio=0.2,
    seed=42,
)

batch = next(iter(loaders["test"]))
print(batch["image"].shape)          # (B, 3, 224, 224)
print(batch["mask"].shape)           # (B, 1, 224, 224)
print(batch["original_mask"].shape)  # (B, 1, 900, 900)
print(batch["original_size"][0])     # tensor([900, 900])
```

For complete documentation, see:
- [`docs/data_pipeline.md`](docs/data_pipeline.md)
- [`docs/model_interface.md`](docs/model_interface.md)
- [`docs/dataset_summary.md`](docs/dataset_summary.md)

---

## Git Workflow (Team Rules)

- Never push model experiments directly to `main`.
- Branch off `main` using feature branches:
  - `feature/autoencoder` (Galal)
  - `feature/padim` (Sedeq)
  - `feature/patchcore` (Menna)
- Open a Pull Request targeting `main` for review and merge.
- Keep dataset files and large model checkpoints/memory banks outside ordinary Git commits (`.gitignore` protects dataset & artifact directories).
