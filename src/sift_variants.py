"""Registry of the optional SIFT improvements used in E1b.

Each entry says what it changes, which failure it is meant to address (a hypothesis - the failure
must be OBSERVED on your own data before you claim it as the motivation) and where it comes from.
Check every citation against the paper itself before quoting it in the report.

References
  [Lowe04]  D. G. Lowe, "Distinctive Image Features from Scale-Invariant Keypoints",
            International Journal of Computer Vision 60(2), 91-110, 2004.
  [BL02]    M. Brown and D. G. Lowe, "Invariant Features from Interest Point Groups",
            British Machine Vision Conference (BMVC), 2002.
  [AZ12]    R. Arandjelovic and A. Zisserman, "Three things everyone should know to improve object
            retrieval", IEEE CVPR, 2012.
  [VLFeat]  A. Vedaldi and B. Fulkerson, "VLFeat: An Open and Portable Library of Computer Vision
            Algorithms", 2008 (SIFT documentation: descriptor geometry relative to the key-point scale).
"""

IMPROVEMENTS = {
    "s3_sampling": {
        "stage": "detector",
        "what": "Sample 3 scales per octave (k = 2^(1/3), 6 Gaussian / 5 DoG images per octave) instead of "
                "the lecture example k = sqrt(2) (5 Gaussian / 4 DoG images).",
        "addresses": "Coarse scale sampling: the key-point scale (and so the descriptor window and the "
                     "position at coarse levels) is quantised more coarsely, which hurts repeatability under "
                     "scale changes and the accuracy of the matched positions.",
        "source": "[Lowe04] Sec. 3.2 (repeatability is highest with 3 scale samples per octave)",
    },
    "upsample": {
        "stage": "detector",
        "what": "Double the input image (bilinear) before building the scale space; octave -1 is added.",
        "addresses": "Few key-points survive in heavily downscaled copies; fine structure is lost at "
                     "the first octave.",
        "source": "[Lowe04] Sec. 3.3 (doubling the image increases the number of stable key-points)",
    },
    "subpixel": {
        "stage": "detector",
        "what": "Fit a 3-D quadratic to the DoG around each extremum to locate it to sub-pixel/sub-level "
                "accuracy; drop unstable fits and low interpolated contrast.",
        "addresses": "Key-point positions quantised to the octave grid (2^o px) exceed the 2-px tolerance "
                     "of test_pairs.correct_matches at coarse octaves; scale quantised to levels.",
        "source": "[Lowe04] Sec. 4; [BL02]",
    },
    "edge": {
        "stage": "detector",
        "what": "Reject extrema whose principal curvature ratio exceeds r = 10 (tr^2/det test on the "
                "2x2 Hessian of the DoG).",
        "addresses": "Key-points along edges are poorly localised along the edge and produce ambiguous "
                     "matches.",
        "source": "[Lowe04] Sec. 4.1",
    },
    "orient_gauss": {
        "stage": "descriptor",
        "what": "Build the 36-bin orientation histogram from a circular region of radius 3 x 1.5 sigma, "
                "weighting samples by a Gaussian with sigma_w = 1.5 x the key-point scale, instead of the "
                "plain 16 x 16 window of the lecture.",
        "addresses": "The corners of the square window rotate in and out of view under rotation, and far "
                     "samples change the peak; the dominant orientation is then unstable.",
        "source": "[Lowe04] Sec. 5",
    },
    "orient_interp": {
        "stage": "descriptor",
        "what": "Interpolate the orientation peak with a parabola through the 3 bins around it.",
        "addresses": "Orientation quantised to 10-degree bins: rotations that are not multiples of 10 "
                     "degrees leave an orientation error of up to 5 degrees.",
        "source": "[Lowe04] Sec. 5",
    },
    "multi_orient": {
        "stage": "descriptor",
        "what": "Create an extra key-point for every histogram peak within 80 % of the highest one.",
        "addresses": "Key-points with two similar orientation peaks flip between them under rotation "
                     "or noise.",
        "source": "[Lowe04] Sec. 5",
    },
    "scale_window": {
        "stage": "descriptor",
        "what": "Sample spacing of the 16x16 window = sigma(level)/sigma0, so the window covers the same "
                "physical area for every level inside an octave (not only per octave).",
        "addresses": "With a fixed 16-px window per octave, scale changes that are not powers of two "
                     "(e.g. 1.5x, 3x) make the window cover different image content.",
        "source": "[VLFeat] SIFT descriptor docs: each spatial bin has side m*sigma (m = 3), so the window "
                  "scales continuously with sigma. ([Lowe04] Sec. 6.1 only selects the closest Gaussian level, "
                  "as the lecture baseline does.)",
    },
    "gauss_weight": {
        "stage": "descriptor",
        "what": "Weight each sample by a Gaussian with sigma = half the window width.",
        "addresses": "Samples far from the centre are most affected by small mis-registration and "
                     "change the descriptor abruptly.",
        "source": "[Lowe04] Sec. 6.1",
    },
    "trilinear": {
        "stage": "descriptor",
        "what": "Distribute each sample over the neighbouring cells and orientation bins with "
                "trilinear weights instead of hard binning.",
        "addresses": "Boundary effects: a sample shifting slightly between cells/bins changes the "
                     "descriptor abruptly.",
        "source": "[Lowe04] Sec. 6.1",
    },
    "clip": {
        "stage": "descriptor",
        "what": "After unit normalisation, clip values at 0.2 and renormalise.",
        "addresses": "Non-linear illumination changes and saturation produce a few very large "
                     "gradient magnitudes that dominate the descriptor.",
        "source": "[Lowe04] Sec. 6.1",
    },
    "rootsift": {
        "stage": "descriptor",
        "what": "L1-normalise and take the element-wise square root (Hellinger kernel).",
        "addresses": "Euclidean distance on histograms is dominated by large bins.",
        "source": "[AZ12]",
    },
}

# Default candidates: all from the original paper [Lowe04] (named in the assignment) except
# "scale_window" ([VLFeat]). "rootsift" stays available but is not tried unless added to
# experiments/e1b.json "candidates". Section numbers checked against the paper text on 2026-11-24.
DEFAULT_ORDER = ["scale_window", "s3_sampling", "orient_gauss", "orient_interp", "subpixel", "edge",
                 "trilinear", "gauss_weight", "clip", "upsample", "multi_orient"]

DETECTOR_IMPROVEMENTS = {k for k, v in IMPROVEMENTS.items() if v["stage"] == "detector"}
DESCRIPTOR_IMPROVEMENTS = {k for k, v in IMPROVEMENTS.items() if v["stage"] == "descriptor"}


def validate(improvements):
    bad = [i for i in improvements if i not in IMPROVEMENTS]
    if bad:
        raise ValueError(f"unknown SIFT improvement(s) {bad}; known: {sorted(IMPROVEMENTS)}")
    return list(improvements)
