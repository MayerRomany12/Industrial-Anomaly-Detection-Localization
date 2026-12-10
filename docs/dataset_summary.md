# MVTec AD Dataset Verification & Statistics Summary

- **Verification Status**: `PASSED` (`0` critical errors)
- **Verified At (UTC)**: `2026-12-10T12:36:50Z`
- **Categories Verified**: `15 / 15`
- **Total Images**: `5354` (`3629` train/good + `467` test/good + `1258` test/anomalous)
- **Total Ground-Truth Masks**: `1258` (1:1 matched with anomalous test images)
- **Discovered Image Extensions**: `.png (5354)`
- **Discovered Mask Extensions**: `.png (1258)`

> **Color Mode Note**: Grayscale (`L`) categories (`grid`, `screw`, `zipper`) are automatically converted to 3-channel RGB inside `MVTecDataset` so all models receive uniform `(3, H, W)` tensors.

## Per-Category Summary

| Category | Train (Good) | Test (Good) | Test (Anomalous) | Test Total | GT Masks | Defect Types | Native Resolution (H×W) | Color Mode(s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| `bottle` | 209 | 20 | 63 | 83 | 63 | 3 | 900x900 | RGB |
| `cable` | 224 | 58 | 92 | 150 | 92 | 8 | 1024x1024 | RGB |
| `capsule` | 219 | 23 | 109 | 132 | 109 | 5 | 1000x1000 | RGB |
| `carpet` | 280 | 28 | 89 | 117 | 89 | 5 | 1024x1024 | RGB |
| `grid` | 264 | 21 | 57 | 78 | 57 | 5 | 1024x1024 | L |
| `hazelnut` | 391 | 40 | 70 | 110 | 70 | 4 | 1024x1024 | RGB |
| `leather` | 245 | 32 | 92 | 124 | 92 | 5 | 1024x1024 | RGB |
| `metal_nut` | 220 | 22 | 93 | 115 | 93 | 4 | 700x700 | RGB |
| `pill` | 267 | 26 | 141 | 167 | 141 | 7 | 800x800 | RGB |
| `screw` | 320 | 41 | 119 | 160 | 119 | 5 | 1024x1024 | L |
| `tile` | 230 | 33 | 84 | 117 | 84 | 5 | 840x840 | RGB |
| `toothbrush` | 60 | 12 | 30 | 42 | 30 | 1 | 1024x1024 | RGB |
| `transistor` | 213 | 60 | 40 | 100 | 40 | 4 | 1024x1024 | RGB |
| `wood` | 247 | 19 | 60 | 79 | 60 | 5 | 1024x1024 | RGB |
| `zipper` | 240 | 32 | 119 | 151 | 119 | 7 | 1024x1024 | L |
| **Total** | **3629** | **467** | **1258** | **1725** | **1258** | **73** | — | — |

## Defect Breakdown by Category

- **`bottle`**: `broken_large` (20 imgs / 20 masks), `broken_small` (22 imgs / 22 masks), `contamination` (21 imgs / 21 masks)
- **`cable`**: `bent_wire` (13 imgs / 13 masks), `cable_swap` (12 imgs / 12 masks), `combined` (11 imgs / 11 masks), `cut_inner_insulation` (14 imgs / 14 masks), `cut_outer_insulation` (10 imgs / 10 masks), `missing_cable` (12 imgs / 12 masks), `missing_wire` (10 imgs / 10 masks), `poke_insulation` (10 imgs / 10 masks)
- **`capsule`**: `crack` (23 imgs / 23 masks), `faulty_imprint` (22 imgs / 22 masks), `poke` (21 imgs / 21 masks), `scratch` (23 imgs / 23 masks), `squeeze` (20 imgs / 20 masks)
- **`carpet`**: `color` (19 imgs / 19 masks), `cut` (17 imgs / 17 masks), `hole` (17 imgs / 17 masks), `metal_contamination` (17 imgs / 17 masks), `thread` (19 imgs / 19 masks)
- **`grid`**: `bent` (12 imgs / 12 masks), `broken` (12 imgs / 12 masks), `glue` (11 imgs / 11 masks), `metal_contamination` (11 imgs / 11 masks), `thread` (11 imgs / 11 masks)
- **`hazelnut`**: `crack` (18 imgs / 18 masks), `cut` (17 imgs / 17 masks), `hole` (18 imgs / 18 masks), `print` (17 imgs / 17 masks)
- **`leather`**: `color` (19 imgs / 19 masks), `cut` (19 imgs / 19 masks), `fold` (17 imgs / 17 masks), `glue` (19 imgs / 19 masks), `poke` (18 imgs / 18 masks)
- **`metal_nut`**: `bent` (25 imgs / 25 masks), `color` (22 imgs / 22 masks), `flip` (23 imgs / 23 masks), `scratch` (23 imgs / 23 masks)
- **`pill`**: `color` (25 imgs / 25 masks), `combined` (17 imgs / 17 masks), `contamination` (21 imgs / 21 masks), `crack` (26 imgs / 26 masks), `faulty_imprint` (19 imgs / 19 masks), `pill_type` (9 imgs / 9 masks), `scratch` (24 imgs / 24 masks)
- **`screw`**: `manipulated_front` (24 imgs / 24 masks), `scratch_head` (24 imgs / 24 masks), `scratch_neck` (25 imgs / 25 masks), `thread_side` (23 imgs / 23 masks), `thread_top` (23 imgs / 23 masks)
- **`tile`**: `crack` (17 imgs / 17 masks), `glue_strip` (18 imgs / 18 masks), `gray_stroke` (16 imgs / 16 masks), `oil` (18 imgs / 18 masks), `rough` (15 imgs / 15 masks)
- **`toothbrush`**: `defective` (30 imgs / 30 masks)
- **`transistor`**: `bent_lead` (10 imgs / 10 masks), `cut_lead` (10 imgs / 10 masks), `damaged_case` (10 imgs / 10 masks), `misplaced` (10 imgs / 10 masks)
- **`wood`**: `color` (8 imgs / 8 masks), `combined` (11 imgs / 11 masks), `hole` (10 imgs / 10 masks), `liquid` (10 imgs / 10 masks), `scratch` (21 imgs / 21 masks)
- **`zipper`**: `broken_teeth` (19 imgs / 19 masks), `combined` (16 imgs / 16 masks), `fabric_border` (17 imgs / 17 masks), `fabric_interior` (16 imgs / 16 masks), `rough` (17 imgs / 17 masks), `split_teeth` (18 imgs / 18 masks), `squeezed_teeth` (16 imgs / 16 masks)
