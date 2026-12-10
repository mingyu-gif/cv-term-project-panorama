# E9 Parallax (Set 2) - results summary

## Measured (generated from the saved statistics)

- 3 frames of set2_default; panorama attempt: {'placed_frames': [0, 1, 2], 'canvas': [1845, 760], 'clipped': False, 'unbounded': False}
- near/far hand-marked points: not provided (optional: data/checkpoints/set2_default_nearfar.json)

### Set 2 with the single-homography pipeline

| pair | matches | inliers | inlier_ratio | second_layer_inliers | H1_vs_H2_corner_diff_px | residual_median_inliers | residual_median_outliers | displacement_median_inliers | displacement_median_outliers | status |
|---|---|---|---|---|---|---|---|---|---|---|
| 0-1 | 701 | 175 | 0.25 | 12 | 747 | 0.85 | 229 | 264 | 267 | ok |
| 1-2 | 757 | 223 | 0.295 | 32 | 91.4 | 1.08 | 117 | 198 | 232 | ok |

## Figures

- `fig_pair_00_layers.png` - pair 0-1: inlier map and displacement histogram
- `fig_pair_01_layers.png` - pair 1-2: inlier map and displacement histogram
- `fig_overlap_difference.png` - pair 0-1: overlay and difference

## Raw data

- `raw_pairs.json`
- `panorama_attempt.json`

## Interpretation (write this yourself; keep measurement and inference separate)

- Prediction (from logs/predictions.md)
  - _(to be written by the student)_
- Where in the image do the single-homography inliers lie, and where do the outliers lie?
  - _(to be written by the student)_
- Which assumption of the homography model does Set 2 violate (plane / pure rotation)?
  - _(to be written by the student)_
- What does the 50/50 overlay show around the near object?
  - _(to be written by the student)_
