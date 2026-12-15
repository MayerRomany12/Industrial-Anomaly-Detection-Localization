# Evaluation & Comparison Summary

## 1. Protocol

- Models: Autoencoder, PaDiM, PatchCore, EfficientAD-M (extension). All 15 MVTec AD categories, official `test` split (467 normal + 1,258 anomalous test images), one model per (model, category).
- Every model is reloaded from its saved artifacts via the shared `BaseAnomalyDetector.load()/predict()` contract and scored by the **same** evaluation code (`src/evaluation/metrics.py`).
- **Image AUROC**: scalar `anomaly_score` vs. image label. **Pixel AUROC**: anomaly map aligned to the native ground-truth resolution vs. GT mask, over all test pixels of a category (histogram-based, 131k bins; verified against scikit-learn). Overall numbers are the **macro average** (unweighted mean of the 15 categories).
- **Thresholds**: operating thresholds come from each model's normal-only validation calibration (`T = Q_(1-target_fpr)` of normal validation scores; image `target_fpr=0.05`, pixel `target_fpr=0.01`), frozen before testing. The image threshold was re-computed from fresh validation predictions as a cross-check (max relative difference to stored: 1.40e-03). The test set was never used to select a threshold.
- Precision / Recall / F1 / confusion matrices are image-level at that fixed threshold; pixel P/R/F1 use the pixel threshold.
- Timing hardware: `Tesla T4`, torch 2.14.1+cu130, batch size 1, 5 warm-up images excluded. Latency = wall-clock of `predict(image_path)` (decode + preprocessing + forward + map alignment + host copy). Memory: see `run_info.json` for the exact method.


## 2. Overall results (macro average over 15 categories)

| Model | Image AUROC | Pixel AUROC | Image P | Image R | Image F1 | Pixel F1 | Latency ms | Peak GPU MB | Artifacts MB (15 cat.) |
|---|---|---|---|---|---|---|---|---|---|
| Autoencoder | 0.763 | 0.875 | 0.938 | 0.482 | 0.572 | 0.279 | 61.216 | 45.055 | 361.720 |
| PaDiM | 0.898 | 0.966 | 0.920 | 0.733 | 0.794 | 0.400 | 54.526 | 251.323 | 2482.246 |
| PatchCore | 0.988 | 0.976 | 0.955 | 0.969 | 0.961 | 0.337 | 358.476 | 376.952 | 934.166 |
| EfficientAD-M (extension) | 0.954 | 0.949 | 0.954 | 0.834 | 0.865 | 0.449 | 93.977 | 180.462 | 1244.703 |

`*` EfficientAD-M is an optional extension and not part of the three required models.


## 3. Best model by measured result

**Required models (Autoencoder, PaDiM, PatchCore)**

- Image AUROC: **PatchCore** (0.988)
- Pixel AUROC: **PatchCore** (0.976)
- Image F1: **PatchCore** (0.961)
- Pixel F1: **PaDiM** (0.400)
- Latency (ms / image): **PaDiM** (54.526 ms)
- Peak GPU memory (MB): **Autoencoder** (45.055 MB)

**All models incl. extension**

- Image AUROC: **PatchCore** (0.988)
- Pixel AUROC: **PatchCore** (0.976)
- Image F1: **PatchCore** (0.961)
- Pixel F1: **EfficientAD-M (extension)** (0.449)
- Latency (ms / image): **PaDiM** (54.526 ms)
- Peak GPU memory (MB): **Autoencoder** (45.055 MB)

Per-category wins among all evaluated models (exact ties are credited to the first-listed model):

| Model | Image AUROC wins | Pixel AUROC wins | Image F1 wins |
|---|---|---|---|
| Autoencoder | 0 | 0 | 0 |
| PaDiM | 1 | 6 | 2 |
| PatchCore | 10 | 7 | 9 |
| EfficientAD-M (extension) | 4 | 2 | 4 |


## 4. Category-level strengths, weaknesses and failure cases

**Autoencoder**
- Strongest (image AUROC): bottle (0.962), hazelnut (0.955), grid (0.941)
- Weakest (image AUROC): tile (0.486), capsule (0.585), carpet (0.596)
- Weakest pixel localisation (pixel AUROC): tile (0.555), cable (0.680), wood (0.779)
- At the operating threshold: 691 missed anomalies (FN) and 61 false alarms (FP) out of 1258 anomalous / 467 normal test images.
- Hardest defect types (lowest image recall): cable/poke_insulation (0%, n=10), cable/missing_cable (0%, n=12), pill/faulty_imprint (0%, n=19)

**PaDiM**
- Strongest (image AUROC): leather (1.000), bottle (0.995), wood (0.977)
- Weakest (image AUROC): screw (0.708), hazelnut (0.830), cable (0.845)
- Weakest pixel localisation (pixel AUROC): tile (0.916), grid (0.925), wood (0.931)
- At the operating threshold: 390 missed anomalies (FN) and 74 false alarms (FP) out of 1258 anomalous / 467 normal test images.
- Hardest defect types (lowest image recall): capsule/faulty_imprint (0%, n=22), cable/missing_wire (10%, n=10), transistor/cut_lead (10%, n=10)

**PatchCore**
- Strongest (image AUROC): transistor (1.000), hazelnut (1.000), leather (1.000)
- Weakest (image AUROC): pill (0.962), screw (0.974), grid (0.975)
- Weakest pixel localisation (pixel AUROC): wood (0.932), tile (0.951), metal_nut (0.964)
- At the operating threshold: 50 missed anomalies (FN) and 57 false alarms (FP) out of 1258 anomalous / 467 normal test images.
- Hardest defect types (lowest image recall): cable/cable_swap (58%, n=12), capsule/scratch (65%, n=23), pill/crack (65%, n=26)

**EfficientAD-M (extension)**
- Strongest (image AUROC): tile (0.999), toothbrush (0.997), bottle (0.994)
- Weakest (image AUROC): capsule (0.822), screw (0.830), hazelnut (0.925)
- Weakest pixel localisation (pixel AUROC): capsule (0.873), hazelnut (0.882), transistor (0.902)
- At the operating threshold: 247 missed anomalies (FN) and 64 false alarms (FP) out of 1258 anomalous / 467 normal test images.
- Hardest defect types (lowest image recall): capsule/scratch (0%, n=23), screw/thread_side (4%, n=23), hazelnut/cut (6%, n=17)

See `visuals/failures_<model>.jpg` and `tables/failure_cases.csv` for concrete missed defects / false alarms.


## 5. Performance trade-offs

- **Autoencoder**: Image AUROC 0.763, Pixel AUROC 0.875; 61.2 ms/image; peak GPU 45 MB; artifact size 362 MB for 15 categories.
- **PaDiM**: Image AUROC 0.898, Pixel AUROC 0.966; 54.5 ms/image; peak GPU 251 MB; artifact size 2482 MB for 15 categories.
- **PatchCore**: Image AUROC 0.988, Pixel AUROC 0.976; 358.5 ms/image; peak GPU 377 MB; artifact size 934 MB for 15 categories.
- **EfficientAD-M (extension)**: Image AUROC 0.954, Pixel AUROC 0.949; 94.0 ms/image; peak GPU 180 MB; artifact size 1245 MB for 15 categories.

PatchCore is 6.6x slower than PaDiM in this setup. Compare accuracy gains against this cost (`charts/06_accuracy_vs_latency.png`).


## 6. Caveats

- Pixel precision / recall / F1 use a pixel threshold calibrated on **normal-only** validation maps (controls false positives on normal pixels; it does not optimise defect separation), so pixel precision is typically low and recall high. Pixel AUROC is the threshold-free localisation metric.
- Image thresholds likewise target a nominal 5% false-positive rate on normal validation images; with few validation images (60-391 train images split 80/20) the realised FPR on test can differ.
- Latency / memory depend on the hardware and implementation; all models were timed here on the same device with the same protocol, so they are comparable with each other but not with the (different-GPU) numbers in the model READMEs. PatchCore keeps its memory bank on CPU and streams it to the GPU, which affects both its latency and GPU-memory figures.

## 7. Consistency check against the teammates' reported results

| model | metric | team_macro | ours_macro | macro_abs_diff | max_category_abs_diff |
|---|---|---|---|---|---|
| autoencoder | image_auroc | 0.7631 | 0.7633 | 0.0002 | 0.0007 |
| autoencoder | pixel_auroc | 0.8745 | 0.8745 | 0.0000 | 0.0002 |
| padim | image_auroc | 0.8980 | 0.8980 | 0.0000 | 0.0004 |
| padim | pixel_auroc | 0.9664 | 0.9664 | 0.0000 | 0.0000 |
| patchcore | image_auroc | 0.9884 | 0.9884 | 0.0000 | 0.0000 |
| patchcore | pixel_auroc | 0.9762 | 0.9762 | 0.0000 | 0.0000 |
| efficientad | image_auroc | 0.9541 | 0.9541 | 0.0000 | 0.0004 |
| efficientad | pixel_auroc | 0.9487 | 0.9487 | 0.0000 | 0.0000 |
