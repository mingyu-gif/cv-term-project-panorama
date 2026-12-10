"""Capture check on top of extract_frames.py's summary.json.

extract_frames.py warns only when the Set 1 sweep is < 40 or > 90 degrees, while Section 2.1 asks
for 60-80 degrees. This module checks the summary against Section 2.1 itself. Every angle here is
an ESTIMATE (assumed horizontal field of view, phase-correlation shifts converted linearly); things
like exposure/focus lock, the lens used, zoom and stabilisation cannot be checked from the file
and are listed as a manual checklist.
"""
import json
from pathlib import Path

MANUAL_CHECKLIST = [
    "Main (1x) lens, no zoom change and no lens switch during the clip (otherwise re-shoot)",
    "Landscape orientation, 4K or 1080p, 30 fps",
    "Exposure and focus locked before recording (AE/AF lock)",
    "Set 1: standing in one place, rotating slowly (< 10 deg/s) in one direction over 60-80 deg",
    "Set 2: same scene, walking 2-3 m sideways with an object within 1 m in view",
    "Not the phone's built-in panorama mode",
    "Record: phone model, resolution, frame rate, whether video stabilisation was on",
]


def _item(name, value, criterion, status, note=""):
    return {"check": name, "value": value, "criterion": criterion, "status": status, "note": note}


def check_summary(summary, set_id=None):
    s = summary
    set_id = set_id or s.get("set", 1)
    items = []
    W, H = s.get("resolution", [0, 0])
    items.append(_item("orientation", f"{W}x{H}", "landscape (width > height)", "ok" if W > H else "fail"))
    items.append(_item("resolution", f"{W}x{H}", "1080p or higher (long side >= 1900 px)",
                       "ok" if max(W, H) >= 1900 else "fail"))
    fps = s.get("fps", 0)
    items.append(_item("frame rate", fps, "30 fps (29-31)", "ok" if 29 <= fps <= 31 else "warn",
                       "E7 intervals assume 30 fps"))
    if set_id == 1:
        sweep = s.get("sweep_deg_estimate")
        hf = s.get("hfov_deg_assumed")
        if sweep is not None:
            items.append(_item("sweep (estimate)", sweep, "60-80 deg (Section 2.1)",
                               "ok" if 60 <= sweep <= 80 else "warn",
                               f"estimated with an assumed HFOV of {hf} deg; extract_frames.py only warns "
                               "outside 40-90 deg"))
        sp = s.get("pan_speed_deg_per_s") or {}
        if sp:
            items.append(_item("pan speed p90 (estimate)", sp.get("p90"), "< 10 deg/s",
                               "ok" if sp.get("p90", 99) < 10 else "warn", f"median {sp.get('median')}, max {sp.get('max')}"))
    n_kept = len(s.get("saved", []))
    need = 3 if set_id == 1 else 2
    items.append(_item("frames kept", n_kept, f">= {need}", "ok" if n_kept >= need else "fail"))
    frames = s.get("frames", 0)
    sharp = s.get("sharp_frames", 0)
    if frames:
        items.append(_item("sharp frames", f"{sharp}/{frames}", ">= 60 % of the median sharpness test",
                           "ok" if sharp >= 0.6 * frames else "warn"))
    for w in s.get("warnings", []):
        items.append(_item("extract_frames.py warning", w, "-", "warn"))
    worst = "fail" if any(i["status"] == "fail" for i in items) else ("warn" if any(i["status"] == "warn" for i in items) else "ok")
    return {"set": set_id, "overall": worst, "items": items, "manual_checklist": MANUAL_CHECKLIST,
            "note": "Angles and speeds are estimates from summary.json; they do not prove that Section 2.1 was met."}


def check_dir(frames_dir, set_id=None, write=True):
    p = Path(frames_dir) / "summary.json"
    if not p.exists():
        return None
    with open(p, encoding="utf-8") as f:
        summary = json.load(f)
    rep = check_summary(summary, set_id)
    rep["frames_dir"] = str(frames_dir)
    if write:
        with open(Path(frames_dir) / "capture_check.json", "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=2, ensure_ascii=False)
    return rep


def format_report(rep):
    lines = [f"Capture check ({rep.get('frames_dir', '')}) - overall: {rep['overall'].upper()}"]
    for i in rep["items"]:
        mark = {"ok": "  ok ", "warn": " WARN", "fail": " FAIL"}[i["status"]]
        lines.append(f"  [{mark}] {i['check']}: {i['value']}  (criterion: {i['criterion']})"
                     + (f"  - {i['note']}" if i["note"] else ""))
    lines.append("  " + rep["note"])
    lines.append("  Manual checklist (cannot be verified from the video file):")
    lines += [f"    [ ] {c}" for c in rep["manual_checklist"]]
    return "\n".join(lines)
