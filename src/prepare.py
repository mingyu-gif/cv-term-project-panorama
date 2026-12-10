"""Frame extraction for every experiment by calling the PROVIDED extract_frames.py (unmodified).

Videos are looked up in data/videos/set1/ and data/videos/set2/ (any .mp4/.mov/.m4v), or as
data/videos/set1.mp4 / set2.mov. Each frame set gets its own output folder (-o), because
extract_frames.py deletes the frame_*.jpg already in its output folder:
  set1_default  --set 1 --overlap 0.6        (baseline, E1a-E6, E8)
  set1_every5/15/30/60  --set 1 --every N    (E7)
  set2_default  --set 2 --overlap 0.6        (E9)
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

from .capture import check_dir, format_report
from .config import CODE_ROOT, FRAME_SETS

VIDEO_EXT = {".mp4", ".mov", ".m4v"}


def find_video(ws, set_id, explicit=None):
    if explicit:
        p = Path(explicit)
        if not p.exists():
            raise FileNotFoundError(f"video not found: {p}")
        return p
    cands = []
    d = ws.videos / f"set{set_id}"
    if d.is_dir():
        cands += [p for p in sorted(d.iterdir()) if p.suffix.lower() in VIDEO_EXT]
    cands += [p for p in sorted(ws.videos.glob(f"set{set_id}.*")) if p.suffix.lower() in VIDEO_EXT]
    # extract_frames.py --ffmpeg writes <name>_h264.mp4 next to the source: prefer the original
    orig = [p for p in cands if not p.stem.endswith("_h264")]
    cands = orig or cands
    if not cands:
        return None
    if len(cands) > 1:
        raise RuntimeError(f"several videos for Set {set_id}: {[str(c) for c in cands]}. Keep one, or pass "
                           f"--set{set_id}-video PATH.")
    return cands[0]


def run_extract(video, out_dir, args, ffmpeg=False, hfov=None, long_side=None, log=print):
    cmd = [sys.executable, str(CODE_ROOT / "extract_frames.py"), str(video), "-o", str(out_dir)] + list(args)
    if hfov is not None:
        cmd += ["--hfov", str(hfov)]
    if long_side is not None:
        cmd += ["--long-side", str(long_side)]
    if ffmpeg:
        cmd.append("--ffmpeg")
    log("    $ " + " ".join(cmd))
    p = subprocess.run(cmd, cwd=str(CODE_ROOT), capture_output=True, text=True)
    out = (p.stdout or "") + (p.stderr or "")
    for line in out.strip().splitlines():
        log("      " + line)
    return p.returncode, out


def prepare_videos(ws, only=None, ffmpeg=False, hfov=None, long_side=None, set1_video=None, set2_video=None,
                   log=print, set2_overlap=None):
    """Extract every frame set whose video exists. Returns a report dict.

    set2_overlap: optional --overlap for set2_default. With the default 0.6, extract_frames.py follows
    the dominant (usually background) shift and may keep only the two ends of the walk, so the near
    object is not visible in both frames of a pair; a higher overlap (e.g. 0.9) keeps more frames."""
    report = {"sets": {}, "missing_videos": [], "ok": True}
    videos = {}
    for sid, explicit in ((1, set1_video), (2, set2_video)):
        v = find_video(ws, sid, explicit)
        if v is None:
            report["missing_videos"].append(sid)
            log(f"  Set {sid}: no video in {ws.videos / f'set{sid}'}/ (or {ws.videos}/set{sid}.mp4)")
        videos[sid] = v
    if ffmpeg and shutil.which("ffmpeg") is None:
        log("  ffmpeg not found. Install it (Ubuntu: sudo apt install ffmpeg; conda: conda install -c conda-forge "
            "ffmpeg; Windows: winget install ffmpeg) or convert the video to H.264 mp4 yourself.")
        report["ok"] = False
        return report
    converted = {}
    for name, spec in FRAME_SETS.items():
        if only and name not in only:
            continue
        sid = spec["set"]
        args = list(spec["args"])
        if name == "set2_default" and set2_overlap is not None:
            args = ["--set", "2", "--overlap", str(set2_overlap)]
        video = videos.get(sid)
        if video is None:
            continue
        use_ffmpeg = ffmpeg and sid not in converted
        src = converted.get(sid, video)
        out_dir = ws.frames_dir(name)
        log(f"\n  [{name}] Set {sid}: {src.name}")
        code, out = run_extract(src, out_dir, args, use_ffmpeg, hfov, long_side, log)
        entry = {"video": str(src), "out": str(out_dir), "args": args, "returncode": code}
        if code != 0:
            report["ok"] = False
            if "Could not open the video" in out:
                log("    The video could not be opened. For iPhone HEVC .mov files re-run with --ffmpeg "
                    "(needs ffmpeg installed), or convert to H.264 mp4.")
            report["sets"][name] = entry
            continue
        if use_ffmpeg:
            h264 = video.with_name(video.stem + "_h264.mp4")
            if h264.exists():
                converted[sid] = h264                       # reuse the converted file for the other sets
        if name == "set2_default":
            n_kept = len(list(out_dir.glob("frame_*.jpg")) + list(out_dir.glob("frame_*.png")))
            if n_kept <= 2:
                log(f"    note: only {n_kept} Set 2 frames kept. Check that the near object appears in both; if not, "
                    "re-extract with more overlap: python main.py --prepare-videos --only set2_default --set2-overlap 0.9")
        rep = check_dir(out_dir, sid)
        if rep:
            entry["capture_check"] = rep["overall"]
            if name in ("set1_default", "set2_default"):
                log(format_report(rep))
        report["sets"][name] = entry
    ws.frames.mkdir(parents=True, exist_ok=True)
    with open(ws.frames / "prepare_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report
