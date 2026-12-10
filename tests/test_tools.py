"""Annotation session, check-point utilities, capture check, forbidden-API scan, results helpers."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tests.helpers import ROOT, random_homography
from src.annotation import AnnotationSession
from src import checkpoints as cpmod
from src.capture import check_summary
from src.homography import project
from src.reporting import jsonable, md_table


class TestAnnotationSession(unittest.TestCase):
    def make(self, mode="pairs"):
        return AnnotationSession(3, [(100, 80)] * 3, 5, mode)

    def test_click_pairs_and_json_format(self):
        s = self.make()
        s.click(0, 10.123, 20.0)
        s.click(1, 15.0, 22.5)
        s.click(1, 50, 40)                 # order right -> left also works
        s.click(0, 45, 38)
        self.assertEqual(s.to_json()["0-1"], [[10.12, 20.0, 15.0, 22.5], [45.0, 38.0, 50.0, 40.0]])
        self.assertEqual(s.to_json()["1-2"], [])
        self.assertFalse(s.complete())

    def test_outside_undo_delete_move(self):
        s = self.make()
        self.assertIn("outside", s.click(0, 150, 10))
        s.click(0, 1, 1)
        self.assertIn("pending", s.undo())
        s.click(0, 1, 1)
        s.click(1, 2, 2)
        s.click(0, 3, 3)
        s.click(1, 4, 4)
        self.assertTrue(s.move(0, 1, 9, 9))
        self.assertEqual(s.points["0-1"][0], [1.0, 1.0, 9.0, 9.0])
        self.assertEqual(s.nearest(0, 3.5, 3.0, 2.0), 1)
        s.delete(0)
        self.assertEqual(len(s.points["0-1"]), 1)
        s.undo()
        self.assertEqual(len(s.points["0-1"]), 0)

    def test_navigation_and_complete(self):
        s = self.make()
        for k in range(5):
            s.click(0, k * 10 + 1, 5)
            s.click(1, k * 10 + 2, 6)
        self.assertTrue(s.complete())
        s.go(1)
        self.assertEqual(s.key, "1-2")
        s.go(5)
        self.assertEqual(s.key, "1-2")

    def test_save_load_roundtrip_and_meta(self):
        s = self.make()
        s.click(0, 5, 5)
        s.click(1, 6, 6)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "cp.json"
            s.save(p, "frames")
            data = json.loads(p.read_text())
            self.assertEqual(set(data), {"0-1", "1-2"})          # pure assignment format
            self.assertTrue(p.with_suffix(".meta.json").exists())
            s2 = self.make()
            s2.load(data)
            self.assertEqual(s2.to_json(), s.to_json())
            loaded = cpmod.load(p)
            self.assertEqual(loaded["0-1"].shape, (1, 4))

    def test_nearfar_mode(self):
        s = self.make("nearfar")
        s.click(0, 5, 5)
        s.click(1, 6, 6)
        s.toggle_label()
        s.click(0, 50, 50)
        s.click(1, 40, 50)
        j = s.to_json()["0-1"]
        self.assertEqual(j["near"], [[5.0, 5.0, 6.0, 6.0]])
        self.assertEqual(j["far"], [[50.0, 50.0, 40.0, 50.0]])
        self.assertTrue(s.complete())


class TestCheckpoints(unittest.TestCase):
    def test_validate(self):
        sizes = [(100, 80)] * 2
        good = {"0-1": np.array([[10, 10, 12, 10], [80, 10, 82, 10], [80, 70, 82, 70], [10, 70, 12, 70], [45, 40, 47, 40]], float)}
        self.assertEqual(cpmod.validate(good, sizes, ["0-1"]), [])
        bad = {"0-1": np.array([[10, 10, 12, 10], [200, 10, 82, 10]], float)}
        iss = cpmod.validate(bad, sizes, ["0-1"])
        self.assertTrue(any("2 points" in i for i in iss))
        self.assertTrue(any("outside" in i for i in iss))
        self.assertTrue(any("missing" in i for i in cpmod.validate({}, sizes, ["0-1"])))

    def test_errors_and_manual_homography(self):
        rng = np.random.default_rng(0)
        H = random_homography(rng, strength=0.02)
        p = rng.uniform(50, 500, (5, 2))
        pts = np.c_[p, project(H, p)]
        np.testing.assert_allclose(cpmod.errors(H, pts), 0, atol=1e-8)
        Hm, info = cpmod.manual_homography(pts)
        self.assertLess(info["fit_residual_max_px"], 1e-6)
        self.assertLess(info["loo_median_px"], 1e-4)
        pts_noisy = pts.copy()
        pts_noisy[2, 2] += 15                                    # a mis-clicked point
        _, info2 = cpmod.manual_homography(pts_noisy)
        self.assertGreater(info2["fit_residual_max_px"], 1.0)

    def test_outlier_point_warning(self):
        rng = np.random.default_rng(3)
        H = random_homography(rng, strength=0.02)
        p = rng.uniform(50, 600, (10, 2))
        pts = np.c_[p, project(H, p) + rng.normal(0, 1.5, (10, 2))]       # realistic click noise
        self.assertEqual(cpmod.warnings({"0-1": pts}, ["0-1"]), [])         # no false alarm
        bad = pts.copy()
        bad[4, 2] += 40                                                    # one point on another spot
        w = cpmod.warnings({"0-1": bad}, ["0-1"])
        self.assertTrue(any("point 5" in x for x in w), w)

    def test_collinear_warning(self):
        line = np.array([[0, 0, 0, 0], [50, 50, 50, 50], [100, 100, 100, 100], [0, 100, 0, 100], [100, 0, 100, 0]], float)
        self.assertTrue(cpmod.warnings({"0-1": line}, ["0-1"]))
        spread = np.array([[0, 0, 0, 0], [100, 10, 100, 10], [90, 100, 90, 100], [5, 80, 5, 80], [60, 35, 60, 35]], float)
        self.assertEqual(cpmod.warnings({"0-1": spread}, ["0-1"]), [])


class TestCaptureCheck(unittest.TestCase):
    def summary(self, sweep, p90=6.0, res=(1920, 1080)):
        return {"set": 1, "fps": 30.0, "frames": 300, "resolution": list(res), "hfov_deg_assumed": 70,
                "sweep_deg_estimate": sweep, "pan_speed_deg_per_s": {"median": 5, "p90": p90, "max": 9},
                "sharp_frames": 290, "saved": [{}] * 8, "warnings": []}

    def test_sweep_window_60_80(self):
        self.assertEqual(check_summary(self.summary(70))["overall"], "ok")
        for sweep in (50, 85):     # extract_frames.py does NOT warn for these (it uses 40-90)
            rep = check_summary(self.summary(sweep))
            st = {i["check"]: i["status"] for i in rep["items"]}
            self.assertEqual(st["sweep (estimate)"], "warn")
        rep = check_summary(self.summary(70, p90=12))
        self.assertEqual({i["check"]: i["status"] for i in rep["items"]}["pan speed p90 (estimate)"], "warn")
        rep = check_summary(self.summary(70, res=(1080, 1920)))
        self.assertEqual(rep["overall"], "fail")                 # portrait
        self.assertTrue(rep["manual_checklist"])


class TestForbiddenAPI(unittest.TestCase):
    def test_scanner_flags_forbidden_calls(self):
        sys.path.insert(0, str(ROOT / "tools"))
        import check_forbidden_api as cf
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.py"
            p.write_text("import cv2\nimport scipy.ndimage\nH,_ = cv2.findHomography(a, b)\n"
                         "img = cv2.imread('a')\ng = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)\n"
                         "w = cv2.warpPerspective(img, H, (1, 1))\nfrom cv2 import SIFT_create\n")
            bad = [w for _, w in cf.scan_file(p)]
        self.assertIn("cv2.findHomography", bad)
        self.assertIn("cv2.warpPerspective", bad)
        self.assertIn("import scipy.ndimage", bad)
        self.assertIn("from cv2 import SIFT_create", bad)
        self.assertNotIn("cv2.imread", bad)
        self.assertNotIn("cv2.cvtColor", bad)

    def test_project_is_clean(self):
        r = subprocess.run([sys.executable, str(ROOT / "tools" / "check_forbidden_api.py")], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout)


class TestReporting(unittest.TestCase):
    def test_jsonable(self):
        o = jsonable({"a": np.float32(1.5), "b": float("nan"), "c": float("inf"), "d": np.arange(2), "e": np.bool_(True)})
        self.assertEqual(o, {"a": 1.5, "b": None, "c": "inf", "d": [0, 1], "e": True})
        json.dumps(o)
        t = md_table([{"x": 1, "y": None}], ["x", "y"])
        self.assertIn("| 1 | - |", t)


if __name__ == "__main__":
    unittest.main()


class TestAnnotatorGUI(unittest.TestCase):
    """Drive the matplotlib GUI with synthetic events on the Agg backend (no window)."""

    def test_clicks_keys_and_save(self):
        import matplotlib
        matplotlib.use("Agg")
        import cv2
        from types import SimpleNamespace
        sys.path.insert(0, str(ROOT / "tools"))
        import annotate_checkpoints as ann
        from src.pipeline import FrameSet
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            rng = np.random.default_rng(0)
            for i in range(3):
                cv2.imwrite(str(d / f"frame_{i:03d}.jpg"), rng.integers(0, 255, (60, 80, 3), dtype=np.uint8))
            fs = FrameSet(d)
            out = d / "cp.json"
            s = ann.make_session(fs, "pairs", 5, out)
            gui = ann.AnnotatorGUI(fs, s, out)
            import matplotlib.pyplot as plt
            self.assertNotIn("p", plt.rcParams["keymap.pan"])      # no clash with matplotlib shortcuts
            self.assertNotIn("s", plt.rcParams["keymap.save"])
            self.assertEqual(len(gui.buttons), 5)
            ev = lambda side, x, y, b=1: SimpleNamespace(inaxes=gui.axes[side], xdata=x, ydata=y, button=b)
            for k in range(5):
                gui.on_press(ev(0, 10 + 12 * k, 20 + 5 * k))
                gui.on_press(ev(1, 12 + 12 * k, 21 + 5 * k))
            self.assertEqual(len(s.points["0-1"]), 5)
            self.assertTrue(s.complete())
            # drag point 1 in the right frame
            gui.on_press(ev(1, 12, 21))
            gui.on_motion(ev(1, 14.5, 23.5))
            gui.on_release(ev(1, 14.5, 23.5))
            self.assertEqual(s.points["0-1"][0][2:], [14.5, 23.5])
            gui.on_press(ev(0, 22, 25, b=3))                      # right click deletes point 2
            self.assertEqual(len(s.points["0-1"]), 4)
            gui.on_key(SimpleNamespace(key="u"))
            self.assertEqual(len(s.points["0-1"]), 3)
            gui.on_key(SimpleNamespace(key="n"))
            self.assertEqual(s.key, "1-2")
            gui.on_key(SimpleNamespace(key="p"))
            self.assertEqual(s.key, "0-1")
            gui.buttons[1].eventson = True
            gui.buttons[1]._observers.process("clicked", None)       # the 'next pair' button
            self.assertEqual(s.key, "1-2")
            gui.on_key(SimpleNamespace(key="s"))
            data = json.loads(out.read_text())
            self.assertEqual(len(data["0-1"]), 3)
            self.assertEqual(data["1-2"], [])
            gui.plt.close(gui.fig)
            # headless alternative
            ann.export_sheets(fs, out, d / "sheets")
            self.assertEqual(len(list((d / "sheets").glob("pair_*.png"))), 2)
            self.assertTrue((d / "cp.template.json").exists())
            self.assertFalse(ann.validate(fs, out))                 # 3 points < 5 -> not valid


class TestFreezeDescriptor(unittest.TestCase):
    def test_freeze_writes_config_with_backup_and_refuses_synthetic(self):
        import main
        from src.config import Workspace
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "results" / "E1b").mkdir(parents=True)
            (d / "results" / "E1b" / "recommended_sift.json").write_text(json.dumps({"improvements": ["clip"]}))
            cfg = d / "pipeline.json"
            cfg.write_text((ROOT / "config" / "pipeline.json").read_text())
            self.assertEqual(main.freeze_descriptor(Workspace(d), cfg), 0)
            new = json.loads(cfg.read_text())
            self.assertEqual(new["sift"]["improvements"], ["clip"])
            self.assertTrue(new["descriptor_frozen"]["date"])
            self.assertEqual(len(list(d.glob("pipeline.backup-*.json"))), 1)
            (d / "SYNTHETIC_WORKSPACE.json").write_text("{}")
            before = (ROOT / "config" / "pipeline.json").read_text()
            self.assertEqual(main.freeze_descriptor(Workspace(d)), 1)          # refused
            self.assertEqual((ROOT / "config" / "pipeline.json").read_text(), before)
