#!/usr/bin/env python3
"""Check extract_frames.py's summary.json against Section 2.1 (60-80 degree sweep, < 10 deg/s, ...).

    python tools/check_capture.py data/frames/set1_default
    python tools/check_capture.py data/frames/set2_default --set 2

extract_frames.py itself warns only outside 40-90 degrees. All angles are estimates (assumed HFOV),
so a passing check does not prove the protocol was followed; see the manual checklist it prints.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.capture import check_dir, format_report  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("frames_dir", nargs="+")
    ap.add_argument("--set", type=int, choices=[1, 2], default=None)
    a = ap.parse_args(argv)
    worst = 0
    for d in a.frames_dir:
        rep = check_dir(d, a.set)
        if rep is None:
            print(f"{d}: no summary.json (run extract_frames.py / main.py --prepare-videos first)")
            worst = 2
            continue
        print(format_report(rep))
        worst = max(worst, {"ok": 0, "warn": 1, "fail": 2}[rep["overall"]])
    return worst


if __name__ == "__main__":
    sys.exit(main())
