# E8 Reference frame - results summary

## Measured (generated from the saved statistics)

- 4 frames; canvas.max_side = 12000 px for rendering

### Reference frame choice (area stretch = projected area / original area)

| reference | ref_index | canvas_w | canvas_h | canvas_megapixels | unbounded | rendered_w | rendered_h | clipped_for_rendering | stretch_first_frame | stretch_last_frame | stretch_max |
|---|---|---|---|---|---|---|---|---|---|---|---|
| first | 0 | inf | inf | inf | yes | 6639 | 11999 | yes | 1 | inf | inf |
| middle | 1 | 6904 | 2720 | 18.8 | no | 6904 | 2720 | no | 1.72 | 8.12 | 8.12 |

### Per frame

| reference | frame | area_stretch |
|---|---|---|
| first | 0 | 1 |
| first | 1 | 1.67 |
| first | 2 | 22.5 |
| first | 3 | inf |
| middle | 0 | 1.72 |
| middle | 1 | 1 |
| middle | 2 | 1.56 |
| middle | 3 | 8.12 |

## Figures

- `fig_stretch.png` - area stretch per frame (unbounded frames are missing points)
- `fig_panoramas.png` - panoramas with frame outlines

## Raw data

- `raw.json`

## Interpretation (write this yourself; keep measurement and inference separate)

- Prediction (from logs/predictions.md)
  - _(to be written by the student)_
- Why does the stretch grow toward the far end with the first frame as reference?
  - _(to be written by the student)_
- What limits a planar panorama of a 60-80 degree sweep?
  - _(to be written by the student)_
