# Baseline panorama (Set 1) - results summary

## Measured (generated from the saved statistics)

- 4 frames, reference frame 1, canvas 6904x2720 (clipped False)
- warping {'method': 'inverse', 'interp': 'bilinear'}, blending {'band': 50}, output check {'shape': [2720, 6904, 3], 'dtype': 'float32', 'finite': True, 'min': 0.0, 'max': 1.0000001192092896, 'coverage': 0.4918420587383273}
- SIFT improvements: ['scale_window', 'orient_interp', 'trilinear', 'clip', 'upsample', 'multi_orient']

### Pairwise homographies (H maps frame i to frame i+1)

| pair | matches | inliers | inlier_ratio | inliers_sample_model | best_iter | status |
|---|---|---|---|---|---|---|
| 0-1 | 1248 | 780 | 0.625 | 762 | 847 | ok |
| 1-2 | 1088 | 633 | 0.582 | 611 | 263 | ok |
| 2-3 | 1173 | 813 | 0.693 | 821 | 245 | ok |

## Figures

- `panorama_preview.jpg` - final panorama (full resolution: panorama.png)

## Interpretation (write this yourself; keep measurement and inference separate)

- Is the planar panorama satisfactory? Where are the visible defects?
  - _(to be written by the student)_
