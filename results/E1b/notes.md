# E1b Improving SIFT - results summary

## Measured (generated from the saved statistics)

- frame 1 (frame_001.jpg); baseline total correct 2252, mean precision 0.4870585949563881
- final version ['scale_window', 'orient_interp', 'trilinear', 'clip', 'upsample', 'multi_orient']: total correct 11317, mean precision 0.7626710515175102
- candidates not kept: s3_sampling, orient_gauss, subpixel, edge, gauss_weight
- selection rule: overrides {'orient_gauss': False}; auto {'min_gain_frac': 0.01, 'max_precision_drop': 0.02}

### Improvements added one at a time (correct matches summed over the 6 test pairs)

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

### Ablation from the final version ['scale_window', 'orient_interp', 'trilinear', 'clip', 'upsample', 'multi_orient']

| removed | total_correct | delta_correct_vs_final | mean_precision | delta_precision_vs_final |
|---|---|---|---|---|
| scale_window | 7859 | -3458 | 0.537 | -0.226 |
| orient_interp | 10940 | -377 | 0.758 | -0.00502 |
| trilinear | 10508 | -809 | 0.734 | -0.0291 |
| clip | 11296 | -21 | 0.757 | -0.00593 |
| upsample | 4363 | -6954 | 0.754 | -0.00844 |
| multi_orient | 9534 | -1783 | 0.747 | -0.0156 |

### Baseline vs final, per test pair

| version | pair | kp_a | kp_b | matches | correct | precision |
|---|---|---|---|---|---|---|
| baseline | down1.5x | 1881 | 1073 | 292 | 30 | 0.103 |
| baseline | down2.0x | 1881 | 616 | 666 | 445 | 0.668 |
| baseline | down3.0x | 1881 | 308 | 257 | 20 | 0.0778 |
| baseline | rot15 | 1881 | 2825 | 208 | 72 | 0.346 |
| baseline | rot30 | 1881 | 3503 | 816 | 653 | 0.8 |
| baseline | rot90 | 1881 | 1107 | 1113 | 1032 | 0.927 |
| scale_window+orient_interp+trilinear+clip+upsample+multi_orient | down1.5x | 6900 | 3626 | 2224 | 1649 | 0.741 |
| scale_window+orient_interp+trilinear+clip+upsample+multi_orient | down2.0x | 6900 | 2207 | 1965 | 1367 | 0.696 |
| scale_window+orient_interp+trilinear+clip+upsample+multi_orient | down3.0x | 6900 | 1255 | 1412 | 747 | 0.529 |
| scale_window+orient_interp+trilinear+clip+upsample+multi_orient | rot15 | 6900 | 9002 | 1989 | 1634 | 0.822 |
| scale_window+orient_interp+trilinear+clip+upsample+multi_orient | rot30 | 6900 | 11310 | 2472 | 2116 | 0.856 |
| scale_window+orient_interp+trilinear+clip+upsample+multi_orient | rot90 | 6900 | 4041 | 4080 | 3804 | 0.932 |

### Failure diagnostics (spatially repeated key-points)

| version | pair | repeated | repeatability | median_abs_orientation_error_deg | frac_orientation_error_gt_10deg |
|---|---|---|---|---|---|
| baseline | down1.5x | 726 | 0.677 | 0.00194 | 0.129 |
| baseline | down2.0x | 504 | 0.818 | 1.4e-14 | 0.0563 |
| baseline | down3.0x | 224 | 0.727 | 0.00389 | 0.133 |
| baseline | rot15 | 1113 | 0.647 | 5 | 0.114 |
| baseline | rot30 | 1095 | 0.726 | 1.4e-14 | 0.0998 |
| baseline | rot90 | 1043 | 0.947 | 1.4e-14 | 0.00192 |
| final | down1.5x | 2286 | 0.749 | 0.152 | 0.0764 |
| final | down2.0x | 1511 | 0.826 | 0.147 | 0.0876 |
| final | down3.0x | 851 | 0.839 | 0.296 | 0.16 |
| final | rot15 | 3454 | 0.639 | 4.15 | 0.107 |
| final | rot30 | 3213 | 0.674 | 0.203 | 0.0956 |
| final | rot90 | 3433 | 0.975 | 1.3e-07 | 0.00764 |

## Figures

- `fig_steps_correct.png` - total correct matches per step: baseline, scale_window, s3_sampling, orient_gauss, orient_interp, subpixel, edge, trilinear, gauss_weight, clip, upsample, multi_orient
- `fig_steps_precision.png` - mean precision per step
- `fig_baseline_vs_final.png` - baseline vs final per pair
- `fig_ablation.png` - ablation
- `fig_orientation_error.png` - orientation error of repeated key-points on the rotated copies

## Raw data

- `raw_per_pair_all_versions.csv`
- `raw_steps.json`

## Interpretation (write this yourself; keep measurement and inference separate)

- For each kept improvement: the failure you OBSERVED in the baseline (diagnostics, figures) that motivated it
  - _(to be written by the student)_
- Check each citation against the paper (sift_variants.py lists the sources)
  - _(to be written by the student)_
- Which improvements did not help, and why?
  - _(to be written by the student)_
- Final descriptor chosen for E2-E9 (then run `python main.py --freeze-descriptor`)
  - _(to be written by the student)_

Sources: see src/sift_variants.py. 'observed_failure' entries come only from experiments/e1b.json.
