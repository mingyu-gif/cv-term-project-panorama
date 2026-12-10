# E4 RANSAC iterations and threshold - results summary

## Measured (generated from the saved statistics)

- refit True, normalize True, ratio 0.75; inliers@3.0px makes tau settings comparable
- check-point error: included

### RANSAC settings, 10 runs each (seeds 0..9), mean over 3 pairs

| iterations | tau | inliers_mean | inliers_std | inliers_variance | inliers@3.0px_mean | inliers@3.0px_std | checkpoint_err_mean_px | checkpoint_err_std_px | failed_runs |
|---|---|---|---|---|---|---|---|---|---|
| 20 | 1 | 232 | 69.8 | 5146.4 | 595 | 109 | 5.84 | 1.94 | 0 |
| 20 | 3 | 708 | 36.1 | 1570.5 | 708 | 36.1 | 4.65 | 0.489 | 0 |
| 20 | 10 | 870 | 1.24 | 1.83 | 740 | 6.74 | 4.29 | 0.161 | 0 |
| 100 | 1 | 291 | 47.5 | 2644.2 | 671 | 59.3 | 4.74 | 0.941 | 0 |
| 100 | 3 | 731 | 18.2 | 365 | 731 | 18.2 | 4.45 | 0.304 | 0 |
| 100 | 10 | 870 | 0.161 | 0.0778 | 741 | 2.24 | 4.2 | 0.0332 | 0 |
| 500 | 1 | 339 | 20.1 | 427 | 709 | 25.8 | 4.7 | 0.398 | 0 |
| 500 | 3 | 742 | 3.39 | 13 | 742 | 3.39 | 4.35 | 0.128 | 0 |
| 500 | 10 | 870 | 0 | 0 | 740 | 1.5 | 4.21 | 0.0192 | 0 |

### Degenerate-sample check on/off (1000 iterations, tau 3.0 px, same seeds)

| degenerate_check | degenerate_samples_per_run | inliers_mean | inliers_std | checkpoint_err_mean_px | failed_runs |
|---|---|---|---|---|---|
| on | 32.7 | 743 | 3.12 | 4.32 | 0 |
| off | 32.7 | 743 | 3.12 | 4.32 | 0 |

## Figures

- `fig_inliers_mean.png` - mean inliers
- `fig_inliers_std.png` - std over runs
- `fig_std_vs_iterations.png` - spread vs iterations

## Raw data

- `raw_runs.csv`
- `raw_degenerate_check.csv`

## Interpretation (write this yourself; keep measurement and inference separate)

- Prediction (from logs/predictions.md)
  - _(to be written by the student)_
- Why does the spread shrink (or not) with more iterations?
  - _(to be written by the student)_
- What does a larger tau buy and cost? Compare own-tau inliers with inliers at the common tau.
  - _(to be written by the student)_
