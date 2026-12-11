# PatchCore — Locally Aware Memory-Bank Anomaly Detection & Localization

Modular PyTorch implementation of **PatchCore** (Roth et al., CVPR 2022: *Towards Total Recall in Industrial Anomaly Detection*) aligned with `amazon-science/patchcore-inspection` and integrated with the shared MVTec AD data pipeline (`src/data/`) and model contract (`src/models/base.py`).

All real-data experiments, normal-only threshold calibrations, official test evaluations, and post-hoc controlled ablations were executed on the **MVTec AD** dataset (`./mvtec_anomaly_detection`, `5,354` total images across 15 categories) on an NVIDIA **Quadro T2000 with Max-Q Design (4 GB VRAM)**.

---

## 1. Architecture & Inference Flow

| Stage | Module | Behavior & Tensor Shapes (`224×224` Input) |
| :--- | :--- | :--- |
| **Shared Input Preprocessing** | `src/data/` (`create_dataloaders` / `build_image_transform`) | `Resize((256, 256))` → `CenterCrop((224, 224))` → ImageNet normalization → `(B, 3, 224, 224)`. Grayscale categories (`grid`, `screw`, `zipper`) are auto-converted to 3-channel RGB. |
| **Frozen Backbone** | `src/models/patchcore/backbone.py` (`PatchCoreBackbone`) | `wide_resnet50_2` (`Wide_ResNet50_2_Weights.IMAGENET1K_V1`), frozen (`requires_grad=False`) and locked in `.eval()`. Stops early after `layer3`: `layer2: (B, 512, 28, 28)`, `layer3: (B, 1024, 14, 14)`. |
| **Patch Feature Extraction** | `src/models/patchcore/feature_extractor.py` (`PatchCoreFeatureExtractor`) | Default `aggregation_mode="patchcore"`: `PatchMaker` (`nn.Unfold(3, 1, 1)`) → bilinear alignment of `layer3` patches onto `(28, 28)` → Stage 1 per-layer `MeanMapper(1024)` → Stage 2 `PatchAggregator(1024)` → `(B, 784, 1024)`. Alternative `avgpool_single_stage` is configurable for ablations. |
| **Coreset Selection** | `src/models/patchcore/coreset.py` (`CoresetSelector`) | `approx_greedy` (10 random starting anchors + JL `projection_dim=128` for chunked distance computation, `chunk_size=65536`) or exact `greedy`. Selected vectors always index the **original** `1024`-D embeddings (`10%` baseline ratio). |
| **Category Memory Bank** | `src/models/patchcore/memory_bank.py` (`PatchCoreMemoryBank`, `PatchCoreMemoryBankBuilder`) | Strictly one memory bank per MVTec category (`train/good` only), incrementally accumulated on CPU and stored as contiguous `float32` `(K, 1024)` with provenance metadata. |
| **Nearest-Neighbor Search** | `src/models/patchcore/nearest_neighbor.py` (`ChunkedExactNearestNeighbor`) | Exact 2D-chunked Euclidean L2 search (`query_chunk_size=1024`, `memory_chunk_size=4096`) streaming CPU-backed memory slices to GPU (`keep_memory_on_cpu=True`) + exact `linalg.vector_norm` refinement on winning matches. Optional `faiss` guard included. |
| **Scoring & Anomaly Map** | `src/models/patchcore/anomaly_map.py` (`PatchCoreAnomalyScorer`) | Patch distances `(B, 28, 28)` → Roth et al. Eq. 7 `reweighted_max_patch_distance` (`reweight_num_nn=9`) or `max_patch_distance` → shared `align_anomaly_map` (`bilinear`, `align_corners=False`) + `gaussian_filter(sigma=4.0)` at `final_size` (`(224, 224)`) → aligned to native `original_size`. |
| **Detector Wrapper** | `src/models/patchcore/detector.py` (`PatchCoreDetector`) | Implements `BaseAnomalyDetector`: `predict(image) -> PredictionResult`, `save(artifact_dir)`, and `load(artifact_dir, device=..., map_location=...)`. |
| **Evaluation & Ablations** | `src/models/patchcore/evaluator.py` | Reloaded `evaluate_patchcore_category(...)` with per-defect breakdown, `compute_macro_average(...)`, 4-panel `save_representative_samples(...)`, and `run_controlled_ablations(...)`. |

---

## 2. Artifact Structure & Versioning (`save` / `load`)

All trained artifacts are stored **outside Git-tracked source directories** under `artifacts/patchcore/<category>/` (gitignored):

```text
artifacts/patchcore/<category>/
├── config.json         # ModelConfig (model_name, category, scoring_method, PreprocessingConfig, ThresholdConfig, hyperparameters)
└── memory_bank.pt      # Versioned payload (torch.load(..., weights_only=True) safe)
```

- **Format Identifier & Version:** `artifact_format = "patchcore_artifact_v1"`, `format_version = 1`.
- **Storage Footprint (15 Categories):** Individual `memory_bank.pt` files range from `14.73 MB` (`toothbrush`) to `96.05 MB` (`hazelnut`), totaling **`890.83 MB`** (`890.89 MB` including `config.json`). Pretrained `WideResNet50-2` weights (`IMAGENET1K_V1`) are resolved cleanly once via PyTorch's hub cache rather than duplicated per category (`backbone_state_dict` is only embedded when `weights_name=None` in offline unit tests).
- **Load-Time Validation:** `PatchCoreDetector.load(...)` supports `device` and `map_location` across CPU and CUDA and rejects missing files, mismatched format/version, category mismatches, non-finite tensors, or shape mismatches.

---

## 3. Setup, CLI Reproduction & Inference API

### Dataset Verification & Pipeline Commands

```bash
# 1. Verify MVTec AD structure across all 15 categories
python scripts/verify_dataset.py --dataset-root mvtec_anomaly_detection --no-write-docs

# 2. Normal-only training, validation calibration & reload verification (zero test access)
python scripts/train_patchcore.py --stage train --categories all --dataset-root mvtec_anomaly_detection

# 3. Reload artifacts, evaluate on official test splits, save overlays & run post-hoc ablations
python scripts/train_patchcore.py --stage evaluate --categories all --run-ablations --dataset-root mvtec_anomaly_detection
```

### Python Reusable Inference Example (`PredictionResult`)

```python
from src.models.patchcore import PatchCoreDetector

reloaded = PatchCoreDetector.load("artifacts/patchcore/bottle", map_location="cpu")
result = reloaded.predict("mvtec_anomaly_detection/bottle/test/broken_large/000.png")

print(result.status)             # "Normal" or "Anomaly"
print(result.anomaly_score)      # float image-level PatchCore anomaly score
print(result.anomaly_map.shape)  # (900, 900) float32 aligned to native original_size
print(result.inference_time_ms)  # GPU-synchronized single-image inference latency (ms)
```

### Automated Test Suites

```bash
# Unit & synthetic contract tests
pytest -v tests/test_patchcore.py tests/test_data_pipeline_unit.py

# Real-MVTec integration & end-to-end tests
# (Set MVTEC_ROOT if dataset is outside ./mvtec_anomaly_detection)
pytest -v tests/test_patchcore_mvtec.py tests/test_data_pipeline_mvtec.py
```

---

## 4. Phase 6A Training & Threshold Calibration Summary (Normal-Only)

- **Totals across all 15 categories (`seed=42`, `val_ratio=0.20`):**
  - `2,903` training images (`train/good` 80% split) and `726` validation images (`train/good` 20% split); `0` test images accessed.
  - `2,275,952` original `1024`-D patches subsampled via `10%` `approx_greedy` coreset (`projection_dim=128`, `chunk_size=65536`) to **`227,595`** patches (`889.04 MB` raw float32 tensors; `890.83 MB` `memory_bank.pt` on disk).
  - Total build duration: **`620.77 s`** (`197.91 s` extraction + `307.63 s` coreset selection + `101.71 s` validation calibration); peak build VRAM **`958.52 MB`** across all 15 categories.
- **Calibration Methodology & Limitation:** `calibrate_thresholds_on_val(...)` fits empirical quantiles $Q_{1-\alpha}$ strictly on normal validation images/pixels (`target_fpr=0.05` image-level, `pixel_target_fpr=0.01` pixel-level at `original_size`). Because `loaders["val"]` contains zero anomalous examples, these thresholds enforce a nominal false-positive bound on normal data rather than optimizing F1 or class separation.

---

## 5. Official 15-Category Test Results (Phase 6B — Reloaded Detectors)

Evaluated strictly on `loaders["test"]` (`batch_size=1`, warmed up, GPU-synchronized) from saved disk artifacts using unmodified normal-val thresholds:

| Category | Test (`N`/`A`) | Image AUROC | Pixel AUROC | Image F1 | Image P / R | Pixel F1 | Pixel P / R | Latency (ms) | Bank (MB) | Build (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bottle` | `20` / `63` | **1.0000** | 0.9819 | 0.9921 | 0.9844 / 1.0000 | 0.4095 | 0.2575 / 0.9999 | 135.32 | 51.14 | 26.83 |
| `cable` | `58` / `92` | 0.9914 | 0.9830 | 0.9379 | 0.9765 / 0.9022 | 0.4757 | 0.3176 / 0.9474 | 139.73 | 54.82 | 42.57 |
| `capsule` | `23` / `109` | 0.9757 | 0.9875 | 0.9268 | 0.9896 / 0.8716 | 0.1954 | 0.1085 / 0.9811 | 130.89 | 53.59 | 46.46 |
| `carpet` | `28` / `89` | 0.9876 | 0.9876 | 0.9368 | 0.8812 / 1.0000 | 0.1334 | 0.0715 / 0.9956 | 152.64 | 68.60 | 54.87 |
| `grid` | `21` / `57` | 0.9749 | 0.9712 | 0.9649 | 0.9649 / 0.9649 | 0.1857 | 0.1037 / 0.8911 | 152.87 | 64.62 | 44.27 |
| `hazelnut` | `40` / `70` | **1.0000** | 0.9851 | **1.0000** | 1.0000 / 1.0000 | 0.4443 | 0.2865 / 0.9895 | 209.89 | 95.86 | 72.94 |
| `leather` | `32` / `92` | **1.0000** | **0.9908** | 0.9485 | 0.9020 / 1.0000 | 0.0366 | 0.0186 / 1.0000 | 142.68 | 60.02 | 39.99 |
| `metal_nut` | `22` / `93` | 0.9985 | 0.9638 | 0.9840 | 0.9787 / 0.9892 | **0.6702** | 0.5170 / 0.9524 | 131.76 | 53.90 | 30.65 |
| `pill` | `26` / `141` | 0.9618 | 0.9891 | 0.9363 | 0.9921 / 0.8865 | 0.5933 | 0.4307 / 0.9533 | 149.56 | 65.54 | 42.17 |
| `screw` | `41` / `119` | 0.9738 | 0.9878 | 0.9536 | 0.9576 / 0.9496 | 0.0992 | 0.0524 / 0.9382 | 195.02 | 78.40 | 55.18 |
| `tile` | `33` / `84` | 0.9888 | 0.9511 | 0.9880 | 1.0000 / 0.9762 | 0.5067 | 0.3447 / 0.9564 | 155.07 | 56.35 | 37.06 |
| `toothbrush` | `12` / `30` | 0.9917 | 0.9830 | 0.9524 | 0.9091 / 1.0000 | 0.2726 | 0.1581 / 0.9908 | 73.33 | 14.70 | 7.40 |
| `transistor` | `60` / `40` | **1.0000** | 0.9679 | 0.9877 | 0.9756 / 1.0000 | 0.5826 | 0.4621 / 0.7882 | 139.73 | 52.06 | 38.27 |
| `wood` | `19` / `60` | 0.9868 | 0.9322 | 0.9375 | 0.8824 / 1.0000 | 0.2583 | 0.1498 / 0.9394 | 153.20 | 60.64 | 43.42 |
| `zipper` | `32` / `119` | 0.9947 | 0.9812 | 0.9636 | 0.9297 / 1.0000 | 0.1911 | 0.1057 / 0.9914 | 134.71 | 58.80 | 38.68 |
| **MACRO AVG** | `467` / `1,258` | **0.9884** | **0.9762** | **0.9607** | **0.9549 / 0.9693** | **0.3370** | **0.2256 / 0.9543** | **146.43** | **59.27** | **41.38** |

- **Peak Inference VRAM:** Bounded cleanly at **`360.5–361.2 MB`** across all 15 categories (`batch_size=1`, CPU-backed memory bank).
- Full per-category and per-defect breakdowns live in [`results/patchcore/metrics_summary.json`](../../../results/patchcore/metrics_summary.json), [`metrics_summary.csv`](../../../results/patchcore/metrics_summary.csv), visual overlays in `results/patchcore/samples/<category>_samples.png`, and the executed walkthrough in [`notebooks/04_patchcore_training.ipynb`](../../../notebooks/04_patchcore_training.ipynb).

---

## 6. Post-Hoc Controlled Real-MVTec Ablation Findings

> **Protocol Transparency Note:** These ablations were run strictly **post-hoc** for sensitivity diagnostics across 5 diverse real categories (`bottle`, `carpet`, `metal_nut`, `toothbrush`, `screw`) and were **never** used to select or tune the deployed `10%` baseline hyperparameters (indeed, `coreset_ratio=0.25` and `0.05` scored slightly higher on this 5-category test subset). Full results are saved in [`results/patchcore/ablation_summary.json`](../../../results/patchcore/ablation_summary.json):

| Experiment | Coreset | Aggregation | Scoring | Image AUROC | Pixel AUROC | Image F1 | Bank (MB) | Sel Time (s) | Latency (ms) |
| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `coreset_ratio_0.01` | `1%` | `patchcore` | `reweighted` | 0.9894 | 0.9774 | 0.9583 | 5.33 | 1.92 | **51.44** |
| `coreset_ratio_0.05` | `5%` | `patchcore` | `reweighted` | 0.9911 | 0.9804 | 0.9707 | 26.67 | 8.60 | 91.07 |
| **`coreset_ratio_0.10` (baseline)** | `10%` | `patchcore` | `reweighted` | 0.9903 | 0.9808 | 0.9638 | 53.35 | 17.74 | 135.75 |
| `coreset_ratio_0.25` | `25%` | `patchcore` | `reweighted` | **0.9933** | **0.9814** | **0.9763** | 133.37 | 42.00 | 270.27 |
| `scoring_max_patch_distance` | `10%` | `patchcore` | `max_patch` | 0.9910 | 0.9808 | 0.9647 | 53.35 | 17.74 | 94.59 |
| `aggregation_avgpool_single_stage` | `10%` | `avgpool_single` | `reweighted` | 0.9872 | 0.9820 | 0.9602 | 53.35 | 17.28 | 138.11 |

- **Key Findings:**
  - Authentic two-stage `aggregation_mode="patchcore"` improves fine rotated defect detection (`screw` Image AUROC `0.9738` vs `0.9506` for single-stage `avgpool_single_stage`).
  - `10%` coreset captures the fine-detail accuracy plateau (`0.9808` Pixel AUROC, raising `screw` Pixel AUROC from `0.9723` @ `1%` to `0.9878`) at half the memory & latency of `25%` (`135.75 ms` vs `270.27 ms`).
  - Unweighted `max_patch_distance` eliminates the neighbor-lookup pass and speeds up inference by ~`30%` (`94.59 ms` vs `135.75 ms`) with equivalent Image/Pixel AUROC (`0.9910` / `0.9808`).

---

## 7. Known Limitations

1. **Low Pixel Precision / F1 on Small Defect Fractions:** Because `pixel_threshold` is calibrated strictly on normal validation pixels (`pixel_target_fpr=0.01`) without access to anomaly masks, `Macro Pixel Recall` is high (`0.9543`) while false-positive background pixels lower `Macro Pixel Precision` (`0.2256`) and `Macro Pixel F1` (`0.3370`) on categories with tiny defect areas (`leather`, `carpet`, `screw`). Continuous localization remains very strong (`0.9762 Macro Pixel AUROC`).
2. **Center-Crop Boundary & Native-Size Alignment Note:** Shared `Resize((256, 256)) -> CenterCrop((224, 224))` removes a 16-px (`6.25%` per side) outer border. Because the cropped `(224, 224)` anomaly map is bilinearly resized directly to uncropped `original_size` for full-resolution evaluation against `original_mask`, outer-border defects are cropped and the inner grid is stretched by `256/224 = 1.143×` relative to the uncropped mask.
3. **Host RAM & PCIe Latency Trade-off:** Computing `pixel_auroc` across full `1024×1024` masks temporarily allocates flat target/score vectors (`evaluate_patchcore_category` releases buffers between categories). During inference, `keep_memory_on_cpu=True` caps GPU VRAM at `360.6 MB` at the cost of streaming the 50–96 MB memory bank over PCIe (`146.43 ms` mean latency); setting `keep_memory_on_cpu=False` for backend serving keeps total VRAM `< 460 MB` while substantially reducing latency.
