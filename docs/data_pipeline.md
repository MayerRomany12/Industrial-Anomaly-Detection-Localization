# MVTec AD Shared Data Pipeline Guide

This document defines the shared PyTorch `Dataset` and `DataLoader` interface implemented in [`src/data/`](../src/data/) so all core models (**Autoencoder — Galal**, **PaDiM — Sedeq**, **PatchCore — Menna**), the **Evaluation pipeline (Areej)**, the **FastAPI/Streamlit/React apps (Mayer)**, and any optional extensions (**EfficientAD**) consume identical, leak-free data.

---

## 1. Dataset Placement & Folder Structure

The original MVTec AD folder layout is preserved completely untouched and strictly gitignored:

```text
mvtec_anomaly_detection/
└── <category>/
    ├── train/
    │   └── good/                  # Normal images ONLY (source for train & val splits)
    ├── test/
    │   ├── good/                  # Official normal test images (label = 0)
    │   └── <defect_type>/         # Official anomalous test images (label = 1)
    └── ground_truth/
        └── <defect_type>/         # Binary pixel masks (<stem>_mask.<ext>)
```

- Default root path: `./mvtec_anomaly_detection`
- Override via environment variable: `MVTEC_ROOT=/path/to/mvtec_anomaly_detection` or pass `root=...` explicitly.
- Verify dataset integrity at any time (exits with code `1` on any missing/orphan mask, duplicate stem within a folder, dimension mismatch, or undecodable file):
  ```bash
  python scripts/verify_dataset.py
  ```
- See [`docs/dataset_summary.md`](dataset_summary.md) and [`docs/dataset_stats.json`](dataset_stats.json) for full per-category counts, defect types, native resolutions, and color modes across all 15 categories.

---

## 2. Experimental Rules

1. **Independent Per-Category Training & Evaluation**:
   > *All models must be trained and evaluated independently for each MVTec AD category (15 independent tasks), unless a different cross-category training strategy is explicitly approved.*
   - `category="<name>"` (e.g., `"bottle"`) is the required primary path for training and evaluation.
   - `category="all"` or a list of categories (e.g., `["bottle", "grid"]`) is an opt-in utility for inspection and multi-category pipeline testing only.

2. **Normal-Only Single-Pass Split (Zero Data Leakage)**:
   - `create_dataloaders()` discovers sorted `train/good` files **once**, splits indices **once** deterministically per category using `seed=42`, and constructs **separate `MVTecDataset` instances** for `train` and `val` (never calling `random_split()` on a shared Dataset).
   - `train` may optionally receive `train_photometric_transform` (non-geometric augmentations only).
   - `val` and `test` strictly receive deterministic base preprocessing only (zero random augmentations).
   - The official `test/` split is never used for training or threshold calibration.
   - Default `val_ratio = 0.2`. If `val_ratio = 0.0`, `loaders["val"]` is `None`, validation-based threshold calibration is disallowed, and `test` must never be used as a substitute.

---

## 3. Standardized Sample & Batch Dictionary Format

Every batch yielded by `create_dataloaders()` has the following keys:

| Key | Single Sample Type / Shape | Batched Type / Shape | Description |
| :--- | :--- | :--- | :--- |
| `image` | `FloatTensor (3, H, W)` | `FloatTensor (B, 3, H, W)` | Preprocessed RGB image tensor (grayscale categories `grid`, `screw`, `zipper` are auto-converted to RGB) |
| `label` | `int` (`0` or `1`) | `LongTensor (B,)` | `0` = Normal (`good`), `1` = Anomalous |
| `mask` | `FloatTensor (1, H, W)` | `FloatTensor (B, 1, H, W)` | Binary mask `{0.0, 1.0}` resized via `NEAREST` to match model input `(H, W)`; all zeros for normal |
| `original_mask` | `FloatTensor (1, orig_H, orig_W)` | `FloatTensor (B, 1, orig_H, orig_W)` (or `list[FloatTensor]` if mixed native sizes) | Native-resolution binary mask (`convert("L")` before binarization) for Pixel AUROC at `original_size`; all zeros for normal. **Omitted when `include_original_mask=False`**. |
| `original_size` | `LongTensor (2,)` | `LongTensor (B, 2)` | Native `[orig_H, orig_W]` captured before resizing |
| `category` | `str` | `list[str]` (len `B`) | MVTec category name (e.g., `"bottle"`) |
| `defect_type` | `str` | `list[str]` (len `B`) | `"good"` or exact defect folder name |
| `image_path` | `str` | `list[str]` (len `B`) | Path to source image file |
| `mask_path` | `str` | `list[str]` (len `B`) | Path to ground-truth mask, or `""` for normal images |

> **Important Note on `include_original_mask=False`**: During training on `train/good`, you may pass `include_original_mask=False` to reduce RAM/transfer overhead for all-zero high-resolution masks. When `include_original_mask=False`, the `"original_mask"` key is **omitted** from sample and batch dictionaries — downstream consumers must check `"original_mask" in batch` (or keep `include_original_mask=True` during evaluation) rather than assuming its unconditional presence.

---

## 4. Synchronized Geometry & Separated Transforms

- **`GeometricConfig(image_size=(256, 256), center_crop=None)`** is the sole owner of spatial geometry:
  1. `Resize(image_size)` runs **first**.
  2. Optional `CenterCrop(center_crop)` runs **second** (validated: `center_crop <= image_size`).
  3. `geometric.final_size` exposes the exact `(H, W)` output dimensions expected by the model.
- **Image Transform (`build_image_transform`)**: Bilinear/bicubic resize -> optional center crop -> optional non-geometric `photometric_transform` (train only) -> `ToTensor` -> normalization (`"imagenet"`, `"zero_one"`, `"minus_one_one"`, or `"custom"` with `normalization_mean`/`normalization_std`).
- **Mask Transform (`build_mask_transform`)**: Strictly separate pipeline using `InterpolationMode.NEAREST` -> matching optional center crop -> grayscale `.convert("L")` -> strict `{0.0, 1.0}` binarization (`> 0.5`). Never applies color normalization.
- **Non-Geometric Contract for `train_photometric_transform`**: `train_photometric_transform` MUST perform photometric/non-geometric operations only (e.g., brightness/contrast jitter). A runtime shape guard catches accidental dimension changes, while shape-preserving geometric transforms (flips, rotations) are prohibited by contract because they cannot be detected by shape alone without synchronized mask transforms.

---

## 5. DataLoader Parameters Guidance

| Parameter | Default | Guidance |
| :--- | :--- | :--- |
| `batch_size` | `32` | Tune to available VRAM (e.g., `16`–`32` on 4 GB GPUs like RTX 3050). |
| `eval_batch_size` | `batch_size` | Can be set smaller (e.g., `8`–`16`) if holding native-resolution `original_mask` tensors in memory. |
| `num_workers` | `0` | Default `0` is safest on Windows/Jupyter. On Linux or scripts guarded by `if __name__ == "__main__":`, `2`–`4` improves throughput. |
| `pin_memory` | `torch.cuda.is_available()` | Automatically enabled on CUDA GPUs for faster host-to-GPU copies; disabled on CPU. |
| `drop_last` | `False` | Applied to `train` loader only (never `val`/`test`). Set `True` if BatchNorm layers require uniform batch size. |
| `persistent_workers` | `False` | Automatically ignored when `num_workers == 0`; set `True` with `num_workers > 0` for multi-epoch training (Autoencoder). |

---

## 6. Copy-Paste Usage Examples

### A. Autoencoder (Galal) — `[0, 1]` Reconstruction Normalization + Optional Photometric Augmentation
```python
from PIL import ImageEnhance
from src.data import MVTEC_CATEGORIES, create_dataloaders

def subtle_brightness(img):
    return ImageEnhance.Brightness(img).enhance(1.05)

for category in MVTEC_CATEGORIES:
    loaders = create_dataloaders(
        category=category,
        batch_size=16,
        image_size=(256, 256),
        normalization="zero_one",
        val_ratio=0.2,
        seed=42,
        train_photometric_transform=subtle_brightness,
        include_original_mask=False,  # Save RAM during training; keep True for test/eval
    )
    train_loader, val_loader, test_loader = loaders["train"], loaders["val"], loaders["test"]
    ...
```

### B. PaDiM (Sedeq) & PatchCore (Menna) — Pretrained ImageNet Backbone (`256 -> 224` Center Crop)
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
    include_original_mask=True,
)
# Final image & mask size is (224, 224); original_mask remains (900, 900)
```

### C. Evaluation (Areej) — Aligning Continuous Anomaly Maps to `original_size`
```python
from src.data import align_anomaly_map, create_dataloaders

loaders = create_dataloaders(category="bottle", batch_size=8, include_original_mask=True)
for batch in loaders["test"]:
    # Suppose model outputs continuous anomaly_maps of shape (B, 64, 64)
    aligned_maps = align_anomaly_map(
        anomaly_maps,
        target_size=batch["original_size"],  # Bilinear (align_corners=False) to (900, 900)
    )
    gt_masks = batch["original_mask"]        # Native binary mask (B, 1, 900, 900)
```
