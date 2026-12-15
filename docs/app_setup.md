# VisionQA — FastAPI Backend, Streamlit & React Web App Setup Guide

This guide explains how to install, configure, run, and test the **Task 6** end-to-end application stack for **Industrial Anomaly Detection & Localization (MVTec AD)**.

---

## 1. Architecture Overview

All model loading, preprocessing, inference, threshold classification, exact `original_size` heatmap/overlay rendering, defect bounding-box extraction, and Task 5 benchmark reporting live exclusively inside the **FastAPI Backend (`backend/`)**.

Both frontends are **pure HTTP clients** with zero duplicated ML/PyTorch logic:

```text
React + Vite + TypeScript UI (:5173) ──┐
                                       ├──► FastAPI Backend (:8000) ──► ModelRegistry (LRU cache, VRAM-safe)
Streamlit Industrial QA UI   (:8501) ──┘           │                       ├── Autoencoder  (src/models/autoencoder)
                                                   │                       ├── PaDiM        (src/models/padim)
                                                   │                       ├── PatchCore    (src/models/patchcore)
                                                   │                       └── EfficientAD-M(src/models/efficientad)
                                                   └──► Task 5 Benchmark Service (results/evaluation/)
```

---

## 2. Prerequisites & Installation

### A. Python Environment (Backend + Streamlit)

Activate the project virtual environment (`.venv`) and install the app dependencies:

```powershell
# Windows PowerShell
.\.venv\Scripts\pip.exe install -r requirements-app.txt
```

```bash
# macOS / Linux
source .venv/bin/activate
pip install -r requirements-app.txt
```

### B. React + Vite + TypeScript Frontend

Requires **Node.js >= 18** (`npm >= 9`):

```powershell
cd frontend/react_app
npm install
```

---

## 3. Model Artifacts & Dataset Layout (Gitignored)

Trained model checkpoints and the MVTec AD dataset are intentionally excluded from Git. The backend scans `ARTIFACTS_ROOT` dynamically at runtime, so any model whose files are placed in the expected folder activates automatically with **zero code changes**:

```text
artifacts/
├── autoencoder/<category>/   (config.json + checkpoint.pt)
├── padim/<category>/         (config.json + stats.pt)
├── patchcore/<category>/     (config.json + memory_bank.pt)
└── efficientad/<category>/   (config.json + checkpoint.pt)
```

> If a user requests a `(model, category)` pair whose checkpoint has not been downloaded locally yet, the backend returns a clear **HTTP `503`** explaining the exact folder path needed.

For the **Quick Test Sample Picker** and **Live Ground Truth Verification (IoU / Dice)** features, place the official MVTec AD dataset at `mvtec_anomaly_detection/` (or point `MVTEC_ROOT` to its location). Both frontends still work via custom image upload even if `mvtec_anomaly_detection/` is absent.

---

## 4. Environment Variables (Optional)

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `ARTIFACTS_ROOT` | `artifacts` | Root directory containing per-model/per-category checkpoints |
| `MVTEC_ROOT` | `mvtec_anomaly_detection` | Optional local MVTec AD root for unseen test samples & Ground Truth IoU/Dice |
| `EVAL_RESULTS_DIR` | `results/evaluation` | Directory containing Task 5 CSV tables, charts, and comparison visuals |
| `ANOMALY_DEVICE` | `auto` | Inference device: `auto` (`cuda` if available else `cpu`), `cuda`, or `cpu` |
| `MODEL_CACHE_SIZE` | `2` | Maximum detectors kept loaded simultaneously in LRU cache (protects 4 GB VRAM GPUs) |
| `API_BASE_URL` | `http://127.0.0.1:8000` | Backend base URL used by the Streamlit app |
| `VITE_API_BASE_URL` | `http://127.0.0.1:8000` | Backend base URL used by the React app |

---

## 5. Running the Application Locally

Open **two terminals** (one for FastAPI, one for your preferred frontend):

### Terminal 1 — Start FastAPI Backend (`http://127.0.0.1:8000`)

```powershell
# Windows PowerShell (from repository root)
.\.venv\Scripts\uvicorn.exe backend.main:app --host 127.0.0.1 --port 8000 --reload
```

Interactive OpenAPI documentation (Swagger UI) is immediately available at:
- `http://127.0.0.1:8000/docs`

### Terminal 2A — Launch React + Vite Web App (`http://127.0.0.1:5173`)

```powershell
cd frontend/react_app
npm run dev
```

To build a production bundle:

```powershell
cd frontend/react_app
npm run build
```

### Terminal 2B — Launch Streamlit QA App (`http://127.0.0.1:8501`)

```powershell
# From repository root
.\.venv\Scripts\streamlit.exe run frontend/streamlit_app/app.py
```

---

## 6. Key Features Included in Both UIs

1. **Single-Part Defect Inspector**: Upload any product image or select an unseen official MVTec test sample; view PASS/REJECT verdict, Anomaly Score vs. Operating Threshold gauge, Defect Area %, automatic bounding boxes, selectable colormaps (`turbo`, `inferno`, `magma`, `jet`), overlay opacity slider, interactive Split Curtain Slider (React) / 3-panel aligned views, and PNG overlay export.
2. **Ground Truth Verification (Demo Mode)**: When inspecting unseen official MVTec test samples, toggle **Show Ground Truth** to compare the model's prediction directly against the official test label & binary mask with live **Pixel IoU** and **Pixel Dice**.
3. **Batch Factory-Line QA**: Upload up to 32 images at once for automated Pass/Reject triage, Pass Rate %, interactive row inspection, and downloadable **CSV / JSON** QA reports.
4. **Multi-Model Side-by-Side Comparison**: Run multiple models on the exact same image to compare localization quality, scores, and latency side by side.
5. **Session History**: Review and reload previous inspections from the current session without cluttering the workspace.
6. **Task 5 Benchmark & Factory Deployment Advisor**: Interactive dashboard backed by verified Task 5 15-category macro results, Factory Use-Case recommendations, per-category breakdown tables, and high-resolution Task 5 visuals.

---

## 7. API Endpoints Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Service health, CUDA/GPU status, loaded & available model counts |
| `GET` | `/api/models` | List all 4 models with per-category local checkpoint availability |
| `GET` | `/api/categories` | List all 15 MVTec categories, object/texture group, and available models |
| `POST` | `/api/predict` | Single-image upload inference returning aligned `original_png`, `heatmap_png`, `overlay_png`, score, threshold, and defect boxes |
| `POST` | `/api/predict/compare` | Multi-model comparison on a single uploaded image |
| `POST` | `/api/predict/batch` | Multi-file batch QA inspection with Pass/Reject summary |
| `GET` | `/api/samples?category=...` | List unseen official MVTec test samples with compact thumbnails |
| `GET` | `/api/samples/presets?category=...` | List ready-made official MVTec test batches (`balanced_shift`, `defect_stress`, `clean_line`) |
| `POST` | `/api/samples/predict` | Run inference on a demo test sample with optional live Ground Truth IoU/Dice |
| `POST` | `/api/samples/compare` | Multi-model comparison on a demo test sample |
| `POST` | `/api/samples/batch` | Run a preset unseen official test batch without uploading files |
| `GET` | `/api/evaluation/summary` | Task 5 macro summary, 60-row per-category metrics, winners, confusion counts, and Factory Advisor |
| `GET` | `/api/evaluation/assets` | Lists Task 5 charts & comparison visuals served under `/static/evaluation/` |

---

## 8. Running Automated Tests

```powershell
# Backend API integration tests (all 4 model classes + live EfficientAD-M + error handling)
.\.venv\Scripts\python.exe -m pytest -v tests/test_backend_api.py

# Full repository test suite (Data Pipeline + all 4 Models + Backend API)
.\.venv\Scripts\python.exe -m pytest -v tests/test_data_pipeline_unit.py tests/test_autoencoder.py tests/test_padim.py tests/test_patchcore.py tests/test_efficientad.py tests/test_backend_api.py
```
