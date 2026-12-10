"""Baseline: the final panorama of Set 1 with the settings in config/pipeline.json."""
from ..pipeline import stitch, save_panorama_outputs
from .common import pipeline_homographies


def run(ctx):
    fs = ctx.frameset("set1_default")
    res, Hp, feats = pipeline_homographies(ctx, fs)
    st = stitch([fs.rgb(i) for i in range(len(fs))], Hp, ctx.cfg)
    stats = save_panorama_outputs(ctx.out.dir, fs, res, st, ctx.cfg, banner=ctx.banner)
    o = ctx.out
    o.save_table("table_pairs", stats["pairs"], ["pair", "matches", "inliers", "inlier_ratio",
                                                 "inliers_sample_model", "best_iter", "status"],
                 title="Pairwise homographies (H maps frame i to frame i+1)")
    for name in ("panorama_preview.jpg",):
        o.add_figure(o.path(name), "final panorama (full resolution: panorama.png)")
    cv = stats["canvas"]
    o.write_notes([f"{len(fs)} frames, reference frame {stats['reference']}, canvas {cv['width']}x{cv['height']} "
                   f"(clipped {cv['clipped']})",
                   f"warping {stats['warping']}, blending {stats['blending']}, output check {stats['output_check']}",
                   f"SIFT improvements: {ctx.cfg['sift']['improvements'] or 'none (lecture baseline)'}"],
                  ["Is the planar panorama satisfactory? Where are the visible defects?"])
