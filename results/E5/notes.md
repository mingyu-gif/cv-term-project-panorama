# E5 Warping - results summary

## Measured (generated from the saved statistics)

- canvas 6904x2720 (clipped: False), reference frame 1, hole margin 1 px
- holes are counted from coverage masks inside the inverse-mapped footprint

### Holes inside the warped footprints (all 4 frames, reference frame 1, margin 1 px)

| method | holes_total | footprint_px_total | hole_fraction | time_s |
|---|---|---|---|---|
| forward/nearest | 7828804 | 11390067 | 0.687 | 0.898 |
| forward/bilinear | 5122828 | 11390067 | 0.45 | 2.03 |
| inverse/nearest | 0 | 11390067 | 0 | 0.464 |
| inverse/bilinear | 0 | 11390067 | 0 | 0.89 |

### Per frame

| method | frame | holes | footprint_px | hole_fraction | area_stretch |
|---|---|---|---|---|---|
| forward/nearest | 0 | 712656 | 1581228 | 0.451 | 1.72 |
| forward/nearest | 1 | 0 | 921600 | 0 | 1 |
| forward/nearest | 2 | 575891 | 1438670 | 0.4 | 1.56 |
| forward/nearest | 3 | 6540257 | 7448569 | 0.878 | 8.12 |
| forward/bilinear | 0 | 61921 | 1581228 | 0.0392 | 1.72 |
| forward/bilinear | 1 | 0 | 921600 | 0 | 1 |
| forward/bilinear | 2 | 16287 | 1438670 | 0.0113 | 1.56 |
| forward/bilinear | 3 | 5044620 | 7448569 | 0.677 | 8.12 |
| inverse/nearest | 0 | 0 | 1581228 | 0 | 1.72 |
| inverse/nearest | 1 | 0 | 921600 | 0 | 1 |
| inverse/nearest | 2 | 0 | 1438670 | 0 | 1.56 |
| inverse/nearest | 3 | 0 | 7448569 | 0 | 8.12 |
| inverse/bilinear | 0 | 0 | 1581228 | 0 | 1.72 |
| inverse/bilinear | 1 | 0 | 921600 | 0 | 1 |
| inverse/bilinear | 2 | 0 | 1438670 | 0 | 1.56 |
| inverse/bilinear | 3 | 0 | 7448569 | 0 | 8.12 |

## Figures

- `fig_holes.png` - total holes
- `fig_zoom_holes.png` - zoomed crops of frames [3, 2]; holes in red

## Raw data

- `raw_per_frame.csv`

## Interpretation (write this yourself; keep measurement and inference separate)

- Prediction (from logs/predictions.md)
  - _(to be written by the student)_
- Where do holes appear (which frames, which part of a frame) and why there?
  - _(to be written by the student)_
- Why does inverse warping not produce holes, and what does bilinear add over nearest?
  - _(to be written by the student)_
