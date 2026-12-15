# Evaluation & Comparison Summary

Autoencoder, PaDiM and PatchCore (the three required models) plus EfficientAD-M (optional extension), evaluated on all 15 MVTec AD categories with one shared pipeline. All numbers below come from `results/evaluation/tables/*.csv` produced by `scripts/evaluate_models.py` and `scripts/make_report.py`.

## 1. Protocol

- **Data:** official MVTec AD test split, 467 normal and 1,258 anomalous images, with the ground-truth masks. One model per (model, category).
- **Pipeline:** every model is reloaded from its saved artifacts through the shared `load()` / `predict()` contract and scored by the same code (`src/evaluation/metrics.py`).
- **Image AUROC:** scalar `anomaly_score` versus the image label. **Pixel AUROC:** anomaly map aligned to the native mask resolution versus the ground-truth mask, over all test pixels of a category. Overall values are the **macro average** of the 15 categories.
- **Thresholds:** taken from each model's normal-only validation calibration (image `target_fpr = 0.05`, pixel `target_fpr = 0.01`) and frozen before testing. The image threshold was re-computed from fresh validation predictions as a cross-check; the largest relative difference to the stored value is 1.4e-3. The test set was never used to choose a threshold.
- **Timing and memory:** NVIDIA Tesla T4 (Colab), batch size 1, 5 warm-up images excluded. "Wall" latency is the full `predict(image_path)` call (decode, preprocessing, forward pass, map alignment, host copy). "Internal" latency is the model's own forward + alignment time.
- **Validation of the pipeline itself:** Image and Pixel AUROC reproduce the numbers reported in the teammates' READMEs (macro difference at most 0.0002, per-category difference at most 0.0007).

## 2. Overall results (macro average, 15 categories)

| Model | Image AUROC | Pixel AUROC | Image F1 | Image P / R | Pixel F1 | Latency wall / internal (ms) | Peak GPU (MB) | Artifacts, 15 cat. (MB) |
|---|---|---|---|---|---|---|---|---|
| Autoencoder | 0.763 | 0.875 | 0.572 | 0.938 / 0.482 | 0.279 | 61.2 / 9.6 | 45 | 362 |
| PaDiM | 0.898 | 0.966 | 0.794 | 0.920 / 0.733 | 0.400 | 54.5 / 6.9 | 251 | 2,482 |
| **PatchCore** | **0.988** | **0.976** | **0.961** | 0.955 / 0.969 | 0.337 | 358.5 / 309.2 | 377 | 934 |
| EfficientAD-M* | 0.954 | 0.949 | 0.865 | 0.954 / 0.834 | **0.449** | 94.0 / 46.1 | 180 | 1,245 |

\* optional extension, not one of the three required models.

## 3. Best-performing model

Among the three required models, **PatchCore is the best-performing model on the measured detection and localisation metrics**:

- It has the highest macro Image AUROC (0.988), Pixel AUROC (0.976) and Image F1 (0.961).
- Per category, it has the best Image AUROC in 14 of 15 categories (the 15th, leather, is a tie at 1.000 with PaDiM), the best Pixel AUROC in 8, and the best Image F1 in 12.
- Its Image AUROC is at least 0.99 in 8 categories and never falls below 0.962 (pill).
- At the operating threshold it misses 50 of 1,258 anomalies (4.0%) and raises 57 false alarms on 467 normal images (12.2%).

Ranking of the required models: PatchCore, then PaDiM, then Autoencoder, for Image AUROC, Pixel AUROC and Image F1.

Including the extension, EfficientAD-M is second on Image AUROC (0.954) and Image F1 (0.865), and has the highest macro Pixel F1 (0.449). It beats PatchCore on Image AUROC in four categories (grid, pill, tile, toothbrush).

Pixel F1 does **not** follow the same order as the AUROCs: among the required models the Autoencoder and PaDiM each win 6 categories and PatchCore only 3. This is a threshold effect (see section 6), not a localisation-quality effect.

## 4. Per-model analysis

### Autoencoder (weakest overall)
- **Strengths:** competitive on simple, well-aligned objects and some textures: bottle 0.962, hazelnut 0.955, grid 0.941, wood 0.932 Image AUROC. It beats PaDiM on grid (0.941 vs 0.904) and hazelnut (0.955 vs 0.830). It is the lightest model (45 MB peak GPU, 362 MB of artifacts) and has the lowest GPU footprint.
- **Weaknesses:** Image AUROC is below 0.70 in six categories (cable 0.645, capsule 0.585, carpet 0.596, pill 0.636, screw 0.660, tile 0.486; tile is below chance). Pixel AUROC collapses on tile (0.555) and cable (0.680). Seven defect types are never detected (0% image recall), for example cable/poke_insulation, cable/missing_cable and pill/faulty_imprint.
- **Failure mode:** with the shared 5% FPR threshold it misses 691 of 1,258 anomalies (image recall 0.482, precision 0.938). In the screw example the reconstruction-error map lights up the thread and edges regardless of where the defect is, i.e. it responds to high-frequency structure rather than to anomalies.

### PaDiM (strong on textures and localisation, weaker image-level on objects)
- **Strengths:** Pixel AUROC 0.966 is within 0.010 of PatchCore and is equal or higher in 6 categories (bottle, carpet, leather, metal_nut, toothbrush, zipper). Image AUROC is excellent on textures (leather 1.000, wood 0.977, carpet 0.972, tile 0.964). The forward pass is the fastest of all models (6.9 ms, nearly constant across categories).
- **Weaknesses:** Image AUROC below 0.85 in five categories (screw 0.708, hazelnut 0.830, cable 0.845, pill 0.845, transistor 0.849). Image recall is 0.733 (390 missed anomalies). Capsule/faulty_imprint is never detected. Weakest localisation on tile (0.916), grid (0.925) and wood (0.931).
- **Cost:** it has the largest artifacts, 2,482 MB for 15 categories (about 165 MB each, the full precision matrices).

### PatchCore (most accurate, slowest)
- **Weaknesses / failure cases:** the remaining errors are small, low-contrast defects: cable/cable_swap (58% recall), capsule/scratch (65%), pill/crack (65%); see `visuals/failures_patchcore.jpg` (missed cracks on pill and screw thread, glue on grid) and false alarms on normal pills, screws and grid. Weakest localisation on wood (0.932) and tile (0.951).
- **Cost:** 358 ms per image on the T4, 6.6 times slower than PaDiM. Latency scales with memory-bank size, from about 175 ms (toothbrush, 15 MB bank) to about 551 ms (hazelnut, 101 MB bank). The bank is kept on the CPU and streamed to the GPU, so its 377 MB GPU peak understates its total footprint.
- **Note:** the model scores a 224x224 centre crop of the 256x256 resized image, so the outermost border of the image is not evaluated by the network itself.

### EfficientAD-M (extension)
- **Strengths:** second-best Image AUROC and Image F1 and the best macro Pixel F1; excellent on tile (0.999), toothbrush (0.997), carpet (0.986), grid (0.994). Roughly 3.8 times faster than PatchCore (wall) and 6.7 times faster on the forward pass (46 ms vs 309 ms).
- **Weaknesses:** capsule (0.822) and screw (0.830) Image AUROC; weak localisation on capsule (0.873), hazelnut (0.882), transistor (0.902). Capsule/scratch is never detected. Its saved anomaly maps show a constant-valued frame around the image border (visible in `compare_screw.jpg`), which is worth checking if border defects matter.

## 5. Performance trade-offs

| Dimension | Finding |
|---|---|
| Accuracy | PatchCore > EfficientAD-M > PaDiM > Autoencoder (Image AUROC, Image F1) |
| Localisation (Pixel AUROC) | PatchCore 0.976, PaDiM 0.966, EfficientAD-M 0.949, Autoencoder 0.875 |
| Speed (wall) | PaDiM 54.5 ms, Autoencoder 61.2 ms, EfficientAD-M 94.0 ms, PatchCore 358.5 ms |
| GPU memory | Autoencoder 45 MB, EfficientAD-M 180 MB, PaDiM 251 MB, PatchCore 377 MB (bank on CPU) |
| Storage | Autoencoder 362 MB, PatchCore 934 MB, EfficientAD-M 1,245 MB, PaDiM 2,482 MB |

- **PatchCore vs PaDiM:** PatchCore gains +0.090 Image AUROC and +0.167 Image F1 but only +0.010 Pixel AUROC, at 6.6 times the latency. The extra cost buys mainly better image-level detection; for localisation alone PaDiM is almost as good.
- **EfficientAD-M** sits between them: about 3.8 times faster than PatchCore for 0.034 lower Image AUROC and 0.027 lower Pixel AUROC.
- **Wall vs internal latency:** for PaDiM and the Autoencoder most of the wall time (about 48 to 52 ms) is image decoding and preprocessing on the Colab CPU, not the model (6.9 and 9.6 ms), so their wall-clock ranking is partly decided by data loading. With a faster input pipeline the gap to PatchCore would grow.
- **Suggested use:** PatchCore when detection accuracy matters most and about 0.4 s per image is acceptable; PaDiM when low latency and good localisation matter more than the last points of image-level accuracy; EfficientAD-M as the balanced option. The Autoencoder is not competitive on this benchmark.

## 6. Operating-point behaviour (thresholds)

| Model | Test FPR (normal flagged) | Test FNR (anomalies missed) |
|---|---|---|
| Autoencoder | 13.1% (61/467) | 54.9% (691/1,258) |
| PaDiM | 15.8% (74/467) | 31.0% (390/1,258) |
| PatchCore | 12.2% (57/467) | 4.0% (50/1,258) |
| EfficientAD-M* | 13.7% (64/467) | 19.6% (247/1,258) |

- Every model flags 12 to 16% of normal test images although the thresholds target 5% FPR on normal validation images. The validation sets are small (about 12 to 78 normal images per category) and drawn from the same training distribution, so the nominal FPR does not transfer exactly to the test set.
- Thresholds come from normal-only data, so they control false alarms but are not tuned for separating defects. That is why a model with low AUROC (Autoencoder) ends up with high precision and low recall.
- The pixel threshold (1% target FPR on normal pixels) gives low pixel precision and high recall for the strongest models (PatchCore pixel precision 0.226, recall 0.954). Pixel F1 therefore rewards models with tighter, smaller maps and should be read together with Pixel AUROC, which is threshold-free.

## 7. Limitations

- Single run per model and category (one seed, no confidence intervals); differences of about 0.01 AUROC should not be over-interpreted, especially on categories with few test images (toothbrush has 12 normal and 30 anomalous images).
- Latency is measured on a shared Colab T4 and includes CPU-side preprocessing, so it is comparable between models here but not with the README numbers measured on other GPUs. Per-category timings show noise of tens of milliseconds for the fast models.
- The models were trained by different teammates with different input resolutions and preprocessing (for example the Autoencoder at 256x256 without crop, PatchCore at a 224x224 centre crop). The comparison therefore evaluates each team member's complete pipeline, not only the algorithm. EfficientAD-M was trained for 5,000 steps per category.
- Pixel AUROC is computed with a 131,072-bin histogram; it matches scikit-learn to better than 1e-6 on test data and the teammates' numbers to within 0.0002.

## 8. Deliverables

- Code: `src/evaluation/metrics.py`, `scripts/evaluate_models.py`, `scripts/make_report.py`, `notebooks/06_evaluation_and_comparison.ipynb`.
- Results: `<model>/per_image/*.csv`, `<model>/category_json/*.json`, `<model>/run_info.json` (hardware, protocol).
- Report: `results/evaluation/tables/` (per-category and macro tables, pivots, confusion matrices, failure cases, per-defect recall), `results/evaluation/charts/` (macro summary, per-category bars, accuracy versus latency, heatmaps, confusion matrices) and `results/evaluation/visuals/` (original, ground truth, anomaly map and overlay for 3 samples per category and all four models, plus failure cases per model).
