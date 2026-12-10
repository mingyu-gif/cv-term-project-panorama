**Adjacent frames (approximate truth from hand-marked check points; RANSAC inliers are not truth)**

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
