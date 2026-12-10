#!/usr/bin/env python3
"""Static check that the submitted pipeline uses OpenCV only for I/O, colour conversion and drawing.

Scans main.py, src/, tools/ and tests/ (except tests/crosscheck/, the declared cross-check folder)
with the Python AST. Every cv2.<name> must be in the allow-list; scipy.ndimage / skimage / sklearn
imports are rejected. The provided files extract_frames.py and test_pairs.py are not scanned (they
are the course's own tools and are used unmodified).
"""
import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

ALLOWED_EXACT = {
    # image / video I/O
    "imread", "imwrite", "imdecode", "imencode", "VideoCapture", "VideoWriter", "VideoWriter_fourcc",
    # colour conversion
    "cvtColor",
    # drawing
    "line", "circle", "rectangle", "polylines", "fillPoly", "ellipse", "putText", "arrowedLine", "drawMarker",
    # misc
    "error", "__version__",
}
ALLOWED_PREFIX = ("COLOR_", "IMREAD_", "IMWRITE_", "CAP_PROP_", "FONT_", "LINE_", "MARKER_")
FORBIDDEN_MODULES = ("scipy.ndimage", "scipy.signal", "scipy.spatial", "skimage", "sklearn", "kornia")


def scan_file(path):
    tree = ast.parse(Path(path).read_text(encoding="utf-8"), filename=str(path))
    bad = []
    cv2_names = {"cv2"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name == "cv2" and a.asname:
                    cv2_names.add(a.asname)
                if a.name.startswith(FORBIDDEN_MODULES):
                    bad.append((node.lineno, f"import {a.name}"))
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod == "cv2":
                for a in node.names:
                    if not (a.name in ALLOWED_EXACT or a.name.startswith(ALLOWED_PREFIX)):
                        bad.append((node.lineno, f"from cv2 import {a.name}"))
            if mod.startswith(FORBIDDEN_MODULES):
                bad.append((node.lineno, f"from {mod} import ..."))
        elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in cv2_names:
            if not (node.attr in ALLOWED_EXACT or node.attr.startswith(ALLOWED_PREFIX)):
                bad.append((node.lineno, f"cv2.{node.attr}"))
    return bad


def files_to_scan():
    out = [ROOT / "main.py"] if (ROOT / "main.py").exists() else []
    for d in ("src", "tools", "tests"):
        for p in sorted((ROOT / d).rglob("*.py")):
            if "crosscheck" in p.parts:
                continue
            out.append(p)
    return out


def main():
    total = 0
    files = files_to_scan()
    for f in files:
        for line, what in scan_file(f):
            print(f"{f.relative_to(ROOT)}:{line}: not allowed in the pipeline: {what}")
            total += 1
    print(f"checked {len(files)} files: {'OK - only I/O, colour conversion and drawing from OpenCV' if total == 0 else f'{total} violation(s)'}")
    return 1 if total else 0


if __name__ == "__main__":
    sys.exit(main())
