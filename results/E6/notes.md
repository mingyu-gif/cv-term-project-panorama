# E6 Blending - results summary

## Measured (generated from the saved statistics)

- inverse/bilinear warping, reference frame 1; metrics defined in src/blending.py
- seam_excess_grad > 0: the blend adds an edge on the seam line; ghost_mean: mixing of disagreeing content

### Blending band widths (mean over adjacent pairs; misalign/exposure do not depend on the band)

| band | pairs | seam_excess_grad | seam_grad_ratio | ghost_mean | ghost_area_px | misalign_mean | exposure_diff |
|---|---|---|---|---|---|---|---|
| 0px | 3 | 0.00557 | 1.35 | 0 | 0 | 0.0295 | 0.00527 |
| 10px | 3 | 0.000778 | 1.07 | 0.000232 | 603 | 0.0295 | 0.00527 |
| 50px | 3 | -0.000754 | 0.967 | 0.00121 | 3287 | 0.0295 | 0.00527 |
| 200px | 3 | -0.00108 | 0.945 | 0.00484 | 12995 | 0.0295 | 0.00527 |
| whole | 3 | -0.00109 | 0.944 | 0.0185 | 47814.3 | 0.0295 | 0.00527 |

### Per pair

| pair | band | overlap_px | strip_px | seam_excess_grad | seam_grad_ratio | ghost_mean | ghost_area_px | misalign_mean | exposure_diff |
|---|---|---|---|---|---|---|---|---|---|
| 0-1 | 0px | 501718 | 2212 | 0.00958 | 1.5 | 0 | 0 | 0.0453 | 0.0207 |
| 0-1 | 10px | 501718 | 2212 | 0.00197 | 1.1 | 0.000391 | 1016 | 0.0453 | 0.0207 |
| 0-1 | 50px | 501718 | 2212 | -0.000307 | 0.984 | 0.00211 | 5806 | 0.0453 | 0.0207 |
| 0-1 | 200px | 501718 | 2212 | -0.000814 | 0.957 | 0.00886 | 23553 | 0.0453 | 0.0207 |
| 0-1 | whole | 501718 | 2212 | -0.000815 | 0.957 | 0.0297 | 79920 | 0.0453 | 0.0207 |
| 1-2 | 0px | 512977 | 2209 | 0.00169 | 1.06 | 0 | 0 | 0.0254 | -0.00865 |
| 1-2 | 10px | 512977 | 2209 | -0.00136 | 0.952 | 0.000183 | 392 | 0.0254 | -0.00865 |
| 1-2 | 50px | 512977 | 2209 | -0.00169 | 0.941 | 0.000874 | 1758 | 0.0254 | -0.00865 |
| 1-2 | 200px | 512977 | 2209 | -0.00177 | 0.938 | 0.00322 | 6114 | 0.0254 | -0.00865 |
| 1-2 | whole | 512977 | 2209 | -0.00177 | 0.938 | 0.0145 | 23346 | 0.0254 | -0.00865 |
| 2-3 | 0px | 1139129 | 3446 | 0.00545 | 1.49 | 0 | 0 | 0.0177 | 0.00374 |
| 2-3 | 10px | 1139129 | 3446 | 0.00173 | 1.16 | 0.000123 | 401 | 0.0177 | 0.00374 |
| 2-3 | 50px | 1139129 | 3446 | -0.000268 | 0.976 | 0.000631 | 2297 | 0.0177 | 0.00374 |
| 2-3 | 200px | 1139129 | 3446 | -0.000652 | 0.941 | 0.00244 | 9318 | 0.0177 | 0.00374 |
| 2-3 | whole | 1139129 | 3446 | -0.000685 | 0.938 | 0.0115 | 40177 | 0.0177 | 0.00374 |

## Figures

- `fig_seam.png` - seam visibility proxy
- `fig_ghost.png` - ghosting proxy
- `fig_zoom_crops.png` - zoomed crops (rows: location, columns: band width)

## Raw data

- `raw_per_pair.csv`

## Interpretation (write this yourself; keep measurement and inference separate)

- Prediction (from logs/predictions.md)
  - _(to be written by the student)_
- What do the zoomed crops show for each band (seam, double edges)?
  - _(to be written by the student)_
- How do misalignment and exposure differences explain the trade-off?
  - _(to be written by the student)_
