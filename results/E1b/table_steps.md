**Improvements added one at a time (correct matches summed over the 6 test pairs)**

| step | added | kept | decided_by | total_correct | delta_correct | mean_precision | delta_precision | kp_original |
|---|---|---|---|---|---|---|---|---|
| 0 | - | - | - | 2252 | - | 0.487 | - | 1881 |
| 1 | scale_window | yes | auto rule | 2993 | 741 | 0.701 | 0.214 | 1881 |
| 2 | s3_sampling | no | auto rule | 3403 | 410 | 0.615 | -0.0861 | 2466 |
| 3 | orient_gauss | no | experiments/e1b.json keep | 3137 | 144 | 0.702 | 0.00111 | 1881 |
| 4 | orient_interp | yes | auto rule | 3136 | 143 | 0.728 | 0.0276 | 1881 |
| 5 | subpixel | no | auto rule | 2233 | -903 | 0.778 | 0.0496 | 1311 |
| 6 | edge | no | auto rule | 1507 | -1629 | 0.802 | 0.0739 | 708 |
| 7 | trilinear | yes | auto rule | 3500 | 364 | 0.733 | 0.00463 | 1881 |
| 8 | gauss_weight | no | auto rule | 3482 | -18 | 0.73 | -0.0031 | 1881 |
| 9 | clip | yes | auto rule | 3541 | 41 | 0.737 | 0.00429 | 1881 |
| 10 | upsample | yes | auto rule | 9534 | 5993 | 0.747 | 0.00998 | 6003 |
| 11 | multi_orient | yes | auto rule | 11317 | 1783 | 0.763 | 0.0156 | 6900 |
