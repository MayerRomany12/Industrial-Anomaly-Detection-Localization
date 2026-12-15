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
├── .gitignore                          # Excludes dataset dirs, checkpoints/artifacts, node_modules, .venv/
├── README.md
├── requirements.txt                    # Portable ML core dependencies (install PyTorch per-platform first)
├── requirements-app.txt                # Backend (FastAPI/Uvicorn) + Streamlit QA UI dependencies
├── backend/                            # Unified FastAPI inference, batch QA & Task 5 benchmark server
│   ├── main.py                             # FastAPI app factory, CORS, /api/health & static evaluation mount
│   ├── config.py                           # Env-configurable paths (ARTIFACTS_ROOT, MVTEC_ROOT, device, LRU cache)
│   ├── schemas.py                          # Pydantic v2 response models
│   ├── routers/                            # /api/predict*, /api/samples*, /api/models, /api/categories, /api/evaluation/*
│   └── services/                           # ModelRegistry (LRU VRAM-safe), aligned visualization, inference & evaluation
├── frontend/
│   ├── streamlit_app/                      # Clean light-mode Streamlit QA client (pure HTTP -> FastAPI)
│   └── react_app/                          # Clean light-mode React + Vite + TypeScript Web App (pure HTTP -> FastAPI)
├── docs/
│   ├── data_pipeline.md                    # Shared Dataset/DataLoader API & batch dictionary schema
│   ├── model_interface.md                  # PredictionResult, ThresholdConfig, PreprocessingConfig & evaluation rules
│   ├── dataset_summary.md                  # Verified statistics across all 15 MVTec AD categories
│   ├── dataset_stats.json                  # Machine-readable dataset statistics
│   ├── Evaluation_Comparison_Summary.md    # Final 4-model evaluation & comparison summary (Task 5)
│   └── app_setup.md                        # Setup, env vars, API reference & launch guide for FastAPI, Streamlit & React
├── notebooks/
│   ├── 01_dataset_and_data_pipeline.ipynb  # Phase 1: verification, EDA, visuals & batch tests
│   ├── 02_autoencoder_training.ipynb       # Autoencoder: training, histories, metrics & overlays
│   ├── 03_padim_training.ipynb             # PaDiM: fitting, reload check, metrics & overlays
│   ├── 04_patchcore_training.ipynb         # PatchCore: memory bank, ablations, metrics & overlays
│   ├── 05_efficientad_training.ipynb       # EfficientAD-M (Optional): training, metrics & overlays
│   └── 06_evaluation_and_comparison.ipynb  # Unified 4-model evaluation, charts & failure analysis
├── results/
│   ├── autoencoder/                        # ConvAutoencoder metrics, histories & sample overlays
│   ├── efficientad/                        # EfficientAD-M metrics, histories & sample overlays
│   ├── padim/                              # PaDiM metrics, reload parity check & sample overlays
│   ├── patchcore/                          # PatchCore metrics, post-hoc ablations & sample overlays
│   └── evaluation/                         # Unified comparison tables, charts, visuals & auto-summary
├── scripts/
│   ├── verify_dataset.py                   # Read-only integrity gate (verify+load, bidirectional masks)
│   ├── train_autoencoder.py                # CLI to train, calibrate, reload-verify & evaluate Autoencoder
│   ├── train_padim.py                      # CLI to fit, calibrate, reload-verify & evaluate PaDiM
│   ├── train_patchcore.py                  # CLI to build, calibrate, reload-verify & evaluate PatchCore
│   ├── train_efficientad.py                # CLI to train, calibrate, reload-verify & evaluate EfficientAD-M
│   ├── evaluate_models.py                  # Unified 4-model evaluator on the official MVTec AD test split
│   └── make_report.py                      # Generates comparison tables, charts, visuals & summary
├── src/
│   ├── data/
│   │   ├── constants.py                    # 15 categories, ImageNet stats, supported extensions, MVTEC_ROOT helper
│   │   ├── transforms.py                   # GeometricConfig, separated image/mask transforms, align_anomaly_map
│   │   ├── mvtec.py                        # MVTecDataset & single-pass split_train_val_records
│   │   └── dataloaders.py                  # create_dataloaders & resolution-safe mvtec_collate_fn
│   ├── evaluation/
│   │   └── metrics.py                      # Shared image/pixel AUROC (131k-bin streaming) & threshold metrics
│   └── models/
│       ├── base.py                         # PredictionResult, PreprocessingConfig, ThresholdConfig, ModelConfig
│       ├── autoencoder/                    # ConvAutoencoder package, trainer, detector & README
│       ├── padim/                          # PaDiM package, feature extractor, trainer, detector & README
│       ├── patchcore/                      # PatchCore package, coreset, memory bank, detector & README
│       └── efficientad/                    # EfficientAD-M package, trainer, detector & README
└── tests/
    ├── test_data_pipeline_unit.py          # CI-safe synthetic-data unit tests (no MVTec download needed)
    ├── test_data_pipeline_mvtec.py         # Real local MVTec AD integration tests (skips cleanly if absent)
    ├── test_autoencoder.py                 # Autoencoder architecture, SSIM & reload parity tests
    ├── test_padim.py                       # PaDiM feature extraction, Gaussian/Mahalanobis & reload tests
    ├── test_patchcore.py                   # PatchCore feature, coreset, NN & reload unit tests
    ├── test_patchcore_mvtec.py             # Real local MVTec AD PatchCore integration tests
    ├── test_efficientad.py                 # EfficientAD-M architecture & reload parity unit tests
    └── test_backend_api.py                 # FastAPI end-to-end tests (all 4 models + live EfficientAD-M + errors)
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
- [`src/models/autoencoder/README.md`](src/models/autoencoder/README.md) (ConvAutoencoder architecture, settings & 15-category results)
- [`src/models/padim/README.md`](src/models/padim/README.md) (PaDiM settings, layers, dimensionality & 15-category results)
- [`src/models/patchcore/README.md`](src/models/patchcore/README.md) (PatchCore memory bank, coreset, post-hoc ablations & 15-category results)
- [`src/models/efficientad/README.md`](src/models/efficientad/README.md) (EfficientAD-M architecture, official weights & 15-category results)
- [`docs/Evaluation_Comparison_Summary.md`](docs/Evaluation_Comparison_Summary.md) (Unified 4-model comparison, trade-offs, failure analysis & tables/charts under `results/evaluation/`)
- [`docs/app_setup.md`](docs/app_setup.md) (FastAPI backend, Streamlit QA app & React + Vite + TypeScript web app setup and API guide)

### Quickstart: Reloading Any Model for Inference

All 4 models expose the same `BaseAnomalyDetector` contract (`load(artifact_dir) -> predict(image) -> PredictionResult`):

```python
from src.models.autoencoder import AutoencoderDetector
from src.models.padim import PaDiMDetector
from src.models.patchcore import PatchCoreDetector
from src.models.efficientad import EfficientADDetector

detector = PatchCoreDetector.load("artifacts/patchcore/bottle")
result = detector.predict("mvtec_anomaly_detection/bottle/test/broken_large/000.png")
print(result.model_name, result.status, result.anomaly_score, result.anomaly_map_size, result.inference_time_ms)
```

Large per-category model artifacts (`artifacts/<model>/<category>/`) are strictly excluded from Git via `.gitignore` and shared alongside `config.json` via the team's shared Google Drive.

---

## Team Onboarding & Collaboration Guide (Start Here!)

Everything in Phase 1 (`src/data/` and `src/models/base.py`) is ready so **Galal**, **Sedeq**, **Menna**, and **Areej** can begin training and evaluation immediately without rewriting any data loading, resizing, splitting, or mask-alignment code.

### 1. Dataset Setup (Required Locally or on Google Drive)
Because MVTec AD is ~5 GB and strictly excluded from Git (`.gitignore`), each contributor needs a local copy of the extracted dataset (or a shared team Google Drive copy if training on Google Colab):
- **Local machine**: Extract into `./mvtec_anomaly_detection/` at the repo root (or place it anywhere and set the `MVTEC_ROOT` environment variable).
- **Google Colab**: Mount Google Drive and pass `root="/content/drive/MyDrive/mvtec_anomaly_detection"` to `create_dataloaders(...)`.
- Verify dataset integrity once after placing it:
  ```bash
  python scripts/verify_dataset.py
  ```

### 2. Keeping Environments Consistent Across Teammates
- Always use an isolated virtual environment (`.venv`) locally rather than global Python.
- Install `torch` + `torchvision` matching your own OS/GPU from the official PyTorch selector first, then run:
  ```bash
  pip install -r requirements.txt
  ```
- **Adding new libraries**: If your model or evaluation stage requires an extra package (e.g., `scikit-learn`, `scipy`, `timm`), add it with a clean minimum version to `requirements.txt` inside your Pull Request so teammates pick it up with `pip install -r requirements.txt`.
- **Running on Google Colab**: PyTorch + CUDA are preinstalled in Colab runtimes. Simply clone the repo, install any missing lightweight packages, and import directly:
  ```python
  !git clone https://github.com/MayerRomany12/Industrial-Anomaly-Detection-Localization.git
  %cd Industrial-Anomaly-Detection-Localization
  from src.data import create_dataloaders
  ```

### 3. Branch, Code & Notebook Ownership (Zero Merge Conflicts)
Each member works on their own feature branch and owns **both** a reusable Python package under `src/` **and** a training/deliverable Jupyter Notebook under `notebooks/`:

| Owner | Feature Branch | Reusable Code (Imported by Eval & FastAPI) | Training / Deliverable Notebook |
| :--- | :--- | :--- | :--- |
| **Mayer** (Done) | `main` | `src/data/` + `src/models/base.py` | `notebooks/01_dataset_and_data_pipeline.ipynb` |
| **Galal** (Done — Autoencoder) | `feature/autoencoder` | `src/models/autoencoder/` | `notebooks/02_autoencoder_training.ipynb` |
| **Sedeq** (Done — PaDiM) | `feature/padim` | `src/models/padim/` | `notebooks/03_padim_training.ipynb` |
| **Menna** (Done — PatchCore) | `feature/patchcore` | `src/models/patchcore/` | `notebooks/04_patchcore_training.ipynb` |
| **Mayer** (Done — EfficientAD-M, Optional) | `feature/efficientad` | `src/models/efficientad/` | `notebooks/05_efficientad_training.ipynb` |
| **Areej** (Done — Evaluation) | `feature/evaluation` | `src/evaluation/` | `notebooks/06_evaluation_and_comparison.ipynb` |
| **Mayer** (Done — Backend & Frontends) | `feature/backend-frontend` | `backend/` + `frontend/streamlit_app/` + `frontend/react_app/` | `docs/app_setup.md` |

> **Why keep model classes in `src/models/<model>/` in addition to your Notebook?**
> Notebooks are great for training, visual inspection, and project submission, but **Evaluation (Areej)** and the **FastAPI Backend (Mayer)** cannot `import` directly from `.ipynb` files. Put your model architecture, checkpoint reloader, and standardized `predict() -> PredictionResult` inside `src/models/<model>/`, then call it from your training notebook!

### 4. Git Pull Request & Large Artifact Rules
- Create your branch from the latest `main`:
  ```bash
  git checkout main
  git pull origin main
  git checkout -b feature/<your-task>
  ```
- Never push directly to `main`; open a **Pull Request targeting `main`** for review and merge.
- **Never commit dataset files or large model artifacts** (`checkpoints/`, `artifacts/`, `weights/`, `*.pth`, `*.pt`, `*.ckpt`). Share large checkpoints/memory banks via the team's shared cloud storage (Google Drive) along with each `(model, category)` `ModelConfig` JSON file.
