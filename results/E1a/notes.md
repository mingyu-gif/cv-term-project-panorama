# E1a Detector: Harris vs SIFT - results summary

## Measured (generated from the saved statistics)

- copy frame index 1 (frame_001.jpg), ratio 0.75, descriptor improvements: none (lecture baseline)
- harris: total correct matches over the downscaled copies = 56; mean precision = 0.22282566254197458
- sift: total correct matches over the downscaled copies = 495; mean precision = 0.28290963528957236

### Original vs downscaled copies (exact truth, test_pairs.correct_matches, tol 2 px)

| variant | detector | pair | kp_original | kp_copy | matches | correct | precision |
|---|---|---|---|---|---|---|---|
| natural | harris | frame 1 vs 1.5x down | 509 | 385 | 108 | 44 | 0.407 |
| natural | harris | frame 1 vs 2.0x down | 509 | 323 | 47 | 11 | 0.234 |
| natural | harris | frame 1 vs 3.0x down | 509 | 211 | 37 | 1 | 0.027 |
| natural | sift | frame 1 vs 1.5x down | 1881 | 1073 | 292 | 30 | 0.103 |
| natural | sift | frame 1 vs 2.0x down | 1881 | 616 | 666 | 445 | 0.668 |
| natural | sift | frame 1 vs 3.0x down | 1881 | 308 | 257 | 20 | 0.0778 |
| top509 | harris | frame 1 vs 1.5x down | 509 | 385 | 108 | 44 | 0.407 |
| top509 | harris | frame 1 vs 2.0x down | 509 | 323 | 47 | 11 | 0.234 |
| top509 | harris | frame 1 vs 3.0x down | 509 | 211 | 37 | 1 | 0.027 |
| top509 | sift | frame 1 vs 1.5x down | 509 | 509 | 93 | 7 | 0.0753 |
| top509 | sift | frame 1 vs 2.0x down | 509 | 509 | 215 | 150 | 0.698 |
| top509 | sift | frame 1 vs 3.0x down | 509 | 308 | 81 | 4 | 0.0494 |

### Adjacent frames (approximate truth from hand-marked check points; RANSAC inliers are not truth)

| variant | detector | pair | kp_a | kp_b | matches | ransac_inliers_NOT_GT | ref_H_fit_residual_px | ref_H_vs_ransac_inliers_median_px | approx_correct@2px | approx_correct@5px | approx_correct@10px | approx_precision@5px |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| natural | harris | 0-1 | 587 | 509 | 179 | 131 | 1.8 | 2.44 | 46 | 125 | 134 | 0.698 |
| natural | harris | 1-2 | 509 | 446 | 113 | 59 | 2.08 | 3.32 | 16 | 53 | 63 | 0.469 |
| natural | harris | 2-3 | 446 | 459 | 167 | 138 | 1 | 6.35 | 1 | 36 | 137 | 0.216 |
| natural | sift | 0-1 | 1796 | 1881 | 310 | 123 | 1.8 | 2.33 | 51 | 130 | 144 | 0.419 |
| natural | sift | 1-2 | 1881 | 1695 | 269 | 84 | 2.08 | 3.12 | 30 | 98 | 119 | 0.364 |
| natural | sift | 2-3 | 1695 | 1283 | 365 | 158 | 1 | 6.09 | 6 | 42 | 179 | 0.115 |
| top509 | harris | 0-1 | 509 | 509 | 171 | 130 | 1.8 | 2.43 | 46 | 124 | 132 | 0.725 |
| top509 | harris | 1-2 | 509 | 446 | 113 | 59 | 2.08 | 3.32 | 16 | 53 | 63 | 0.469 |
| top509 | harris | 2-3 | 446 | 459 | 167 | 138 | 1 | 6.35 | 1 | 36 | 137 | 0.216 |
| top509 | sift | 0-1 | 509 | 509 | 87 | 35 | 1.8 | 2.33 | 15 | 37 | 41 | 0.425 |
| top509 | sift | 1-2 | 509 | 509 | 84 | 25 | 2.08 | 3.65 | 12 | 32 | 37 | 0.381 |
| top509 | sift | 2-3 | 509 | 509 | 157 | 50 | 1 | 5.63 | 1 | 14 | 64 | 0.0892 |

## Figures

- `fig_copies_correct.png` - correct matches per downscale factor
- `fig_copies_precision.png` - precision per downscale factor
- `fig_adjacent.png` - adjacent pairs: matches within 5 px of check-point H (approx.)
- `fig_matches_harris_2x.png` - harris matches on the 2x copy
- `fig_matches_sift_2x.png` - sift matches on the 2x copy

## Raw data

- `raw_copies.csv`
- `raw_adjacent.csv`

## Interpretation (write this yourself; keep measurement and inference separate)

- Prediction (copied from logs/predictions.md, written before running)
  - _(to be written by the student)_
- Why does the fixed-scale Harris detector behave as it does on the downscaled copies?
  - _(to be written by the student)_
- How do the adjacent-frame results compare with the copies, and how reliable is the check-point reference (LOO error)?
  - _(to be written by the student)_
- Does equalising the key-point budget change the conclusion?
  - _(to be written by the student)_
