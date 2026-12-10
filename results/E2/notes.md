# E2 Ratio test - results summary

## Measured (generated from the saved statistics)

- 3 adjacent pairs; RANSAC tau 3.0 px, refit True, normalize True, 2000 iterations x 10 seeds per pair (inliers = median over seeds)
- N_needed is computed from the estimated w, not measured; iters_to_95 is measured from the RANSAC trace

### Ratio test settings (mean over adjacent pairs; N_needed = ceil(log(1-p)/log(1-w^4)), p=0.99)

| ratio | pairs | matches_mean | inliers_mean | inlier_ratio_mean | inlier_ratio_min | N_needed_p0.99_median | N_needed_p0.99_worst_pair | empirical_iters_to_95_median |
|---|---|---|---|---|---|---|---|---|
| off | 3 | 6956 | 921 | 0.134 | 0.113 | 18730 | 28192 | 880 |
| 0.6 | 3 | 659 | 512 | 0.774 | 0.718 | 9 | 15 | 84.3 |
| 0.75 | 3 | 1169.7 | 743 | 0.634 | 0.583 | 28 | 38 | 128 |
| 0.9 | 3 | 2745.3 | 952 | 0.349 | 0.32 | 395 | 435 | 675 |

### Per pair

| ratio | pair | matches | inliers | inlier_ratio | empirical_iters_to_95_median | empirical_iters_to_95_max | N_needed_p0.99 | N_needed_p0.999 |
|---|---|---|---|---|---|---|---|---|
| off | 0-1 | 7678 | 868 | 0.113 | 674 | 1914 | 28192 | 42288 |
| off | 1-2 | 6900 | 864 | 0.125 | 1105.5 | 1716 | 18730 | 28095 |
| off | 2-3 | 6290 | 1031 | 0.164 | 862 | 1745 | 6378 | 9567 |
| 0.6 | 0-1 | 695 | 553 | 0.796 | 80 | 160 | 9 | 14 |
| 0.6 | 1-2 | 586 | 421 | 0.718 | 125 | 471 | 15 | 23 |
| 0.6 | 2-3 | 696 | 562 | 0.807 | 48 | 258 | 9 | 13 |
| 0.75 | 0-1 | 1248 | 784 | 0.628 | 65 | 462 | 28 | 41 |
| 0.75 | 1-2 | 1088 | 634 | 0.583 | 218 | 853 | 38 | 57 |
| 0.75 | 2-3 | 1173 | 812 | 0.692 | 102 | 253 | 18 | 27 |
| 0.9 | 0-1 | 2977 | 977 | 0.328 | 982 | 1812 | 395 | 593 |
| 0.9 | 1-2 | 2743 | 879 | 0.32 | 528 | 1917 | 435 | 652 |
| 0.9 | 2-3 | 2516 | 1000 | 0.397 | 516 | 1362 | 183 | 274 |

## Figures

- `fig_matches_inliers.png` - matches and inliers
- `fig_inlier_ratio.png` - inlier ratio
- `fig_iterations.png` - theoretical vs empirical iterations

## Raw data

- `raw_per_pair.csv`

## Interpretation (write this yourself; keep measurement and inference separate)

- Prediction (from logs/predictions.md)
  - _(to be written by the student)_
- How does the ratio threshold trade the number of matches against their inlier ratio?
  - _(to be written by the student)_
- How do the theoretical and empirical iteration counts compare, and why?
  - _(to be written by the student)_
