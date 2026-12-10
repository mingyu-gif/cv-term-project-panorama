# E3 Homography estimation - results summary

## Measured (generated from the saved statistics)

- RANSAC 1000 iterations, tau 3.0 px, ratio 0.75, seeds [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
- check-point errors: computed from data/checkpoints/set1_default.json

### Homography conditions (mean over 3 pairs and 10 seeds)

| condition | checkpoint_err_mean_px | checkpoint_err_worst_pair_px | std_over_seeds_px | inliers_mean | inlier_residual_mean_px | cond_AtA_refit_median |
|---|---|---|---|---|---|---|
| 4pt / normalized | 4.29 | 5.16 | 0.317 | 728 | 1.31 | - |
| 4pt / raw pixels | 4.32 | 5.03 | 0.309 | 728 | 1.29 | - |
| refit / normalized | 4.32 | 5.1 | 0.102 | 743 | 1.13 | 19 |
| refit / raw pixels | 4.34 | 5.07 | 0.0951 | 743 | 1.12 | 32805450530683.1 |

### Mean check-point reprojection error per pair (px)

| pair | 4pt / normalized | 4pt / raw pixels | refit / normalized | refit / raw pixels |
|---|---|---|---|---|
| 0-1 | 3.72 | 3.81 | 3.71 | 3.72 |
| 1-2 | 3.99 | 4.11 | 4.15 | 4.22 |
| 2-3 | 5.16 | 5.03 | 5.1 | 5.07 |

### Error at each hand-marked point (x, y in the first frame; y grows downwards)

| pair | point | x | y | err_refit_normalized_px |
|---|---|---|---|---|
| 0-1 | 1 | 1095.5 | 221 | 2.92 |
| 0-1 | 2 | 1183.6 | 74.9 | 2.8 |
| 0-1 | 3 | 730 | 301 | 1.47 |
| 0-1 | 4 | 683 | 514 | 8.26 |
| 0-1 | 5 | 1114.8 | 492 | 3.12 |
| 1-2 | 1 | 1024.5 | 223 | 2.37 |
| 1-2 | 2 | 625 | 245 | 3.95 |
| 1-2 | 3 | 928 | 617 | 7.53 |
| 1-2 | 4 | 1033.1 | 105 | 3.86 |
| 1-2 | 5 | 1194.4 | 503 | 3.06 |
| 2-3 | 1 | 534 | 243 | 5.19 |
| 2-3 | 2 | 532 | 131 | 5.04 |
| 2-3 | 3 | 807 | 131 | 5.76 |
| 2-3 | 4 | 904 | 694 | 7.09 |
| 2-3 | 5 | 1007.3 | 307 | 2.44 |

## Figures

- `fig_error_per_pair.png` - error per pair
- `fig_error_summary.png` - summary

## Raw data

- `raw_runs.csv`

## Interpretation (write this yourself; keep measurement and inference separate)

- Prediction (from logs/predictions.md)
  - _(to be written by the student)_
- Why does refitting on all inliers change the error (or not)?
  - _(to be written by the student)_
- What does normalisation do to the DLT matrix (see cond_AtA) and to the 4-point vs refit models?
  - _(to be written by the student)_
