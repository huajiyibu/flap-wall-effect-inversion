import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from fwei.board import Plane  # noqa: E402
from fwei.discovery import find_flights  # noqa: E402
from fwei.fill import fill_missing  # noqa: E402
from fwei.height import compute_height, lowest_markers  # noqa: E402
from fwei.io.trc import TrcData  # noqa: E402


def make_trc(xyz: np.ndarray) -> TrcData:
    n = len(xyz)
    return TrcData(Path("x.trc"), 120, "mm", np.arange(1, n + 1), np.arange(n) / 120,
                   1000 + np.arange(n) * 8, ["Marker1"] * 4, xyz, None)


class BoardTest(unittest.TestCase):
    def test_fit_horizontal_plane(self):
        pts = np.array([[0, 0, 47], [800, 0, 47], [800, 450, 47], [0, 450, 47], [400, 225, 47.]])
        p = Plane.fit(pts)
        np.testing.assert_allclose(p.normal, [0, 0, 1], atol=1e-9)
        self.assertLess(p.rms_mm, 1e-9)
        np.testing.assert_allclose(p.distance([[100, 50, 200]]), [153])

    def test_fit_tilted_plane(self):
        # z = 40 + 0.1 x 的平面
        rng = np.random.default_rng(0)
        xy = rng.uniform(0, 800, (6, 2))
        pts = np.column_stack([xy, 40 + 0.1 * xy[:, 0]])
        p = Plane.fit(pts)
        self.assertLess(p.rms_mm, 1e-9)
        probe = np.array([[100, 0, 40 + 0.1 * 100 + 5 * np.sqrt(1.01)]])
        np.testing.assert_allclose(p.distance(probe), [5], atol=1e-9)

    def test_rejects_too_few_points(self):
        with self.assertRaises(ValueError):
            Plane.fit(np.zeros((2, 3)))


class HeightTest(unittest.TestCase):
    def setUp(self):
        self.plane = Plane.fit(np.array([[0, 0, 47], [800, 0, 47], [800, 450, 47], [0, 450, 47.]]))

    def test_height_uses_low_markers_and_offset(self):
        xyz = np.zeros((3, 4, 3))
        xyz[:, :, 2] = [60, 90, 72, 120]            # Marker3、Marker1 最低
        res = compute_height(make_trc(xyz), self.plane, [0, 2], 10.5)
        np.testing.assert_allclose(res.center, [(72 - 47 + 60 - 47) / 2] * 3)
        np.testing.assert_allclose(res.h, res.center - 10.5)
        self.assertEqual(res.n_used.tolist(), [2, 2, 2])
        self.assertEqual(lowest_markers(make_trc(xyz), self.plane), [0, 2, 1, 3])

    def test_missing_marker_falls_back_to_other(self):
        xyz = np.zeros((3, 4, 3))
        xyz[:, :, 2] = [60, 90, 72, 120]
        xyz[1, 0] = np.nan                               # 第二帧 Marker1 缺失
        xyz[2, 0] = np.nan
        xyz[2, 2] = np.nan                               # 第三帧两个都缺失
        res = compute_height(make_trc(xyz), self.plane, [0, 2], 10.5)
        np.testing.assert_allclose(res.center, [19, 25, np.nan])
        self.assertEqual(res.n_used.tolist(), [2, 1, 0])
        self.assertTrue(np.isnan(res.h[2]))


class DiscoveryTest(unittest.TestCase):
    def test_pairs_files_and_applies_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ["20261214-fly_8-bird2_1214.trc", "20261214-fly_8-plane_1214.trc",
                         "20261214-fly_9-bird2_1214.trc", "20261214-fly_9-plane_1214.trc",
                         "20261214-fly_10-bird2_1214_EXCLUDED.trc",
                         "20261214-fly_10-plane_1214_EXCLUDED.trc"]:
                (root / "mocap").mkdir(exist_ok=True)
                (root / "mocap" / name).touch()
            for name in ["1-8静止标定-2026.csv", "1-10动捕-2026.csv",
                         "1-10动捕-2026_EXCLUDED.csv", "0-1测试-2026.csv"]:
                (root / "fc").mkdir(exist_ok=True)
                (root / "fc" / name).touch()
            session = {"mocap_dir": "mocap", "fc_dir": "fc", "fc_flight_prefix": "1-",
                       "fc_overrides": {9: 8}}
            flights = find_flights(session, root)
        self.assertEqual([f.index for f in flights], [8, 9])
        self.assertEqual(flights[0].fc.name, "1-8静止标定-2026.csv")
        self.assertEqual(flights[1].fc.name, "1-8静止标定-2026.csv")
        self.assertEqual(flights[1].bird.name, "20261214-fly_9-bird2_1214.trc")


class FillTest(unittest.TestCase):
    def test_single_frame_uses_neighbor_mean(self):
        xyz = np.zeros((5, 1, 3))
        xyz[:, 0, 0] = [0, 10, 20, 30, 40]
        xyz[2, 0] = np.nan
        fill = fill_missing(xyz, np.arange(5) / 120.0)
        np.testing.assert_allclose(fill.xyz[:, 0, 0], [0, 10, 20, 30, 40])
        self.assertEqual(fill.filled_mask[:, 0].tolist(), [False, False, True, False, False])
        self.assertEqual([r.kind for r in fill.records], ["single"])

    def test_run_uses_linear_interpolation(self):
        xyz = np.zeros((6, 1, 3))
        xyz[:, 0, 0] = [0, 10, 20, 30, 40, 50]
        xyz[1:4, 0] = np.nan                  # 第 2–4 帧缺失
        fill = fill_missing(xyz, np.arange(6) / 120.0)
        np.testing.assert_allclose(fill.xyz[:, 0, 0], [0, 10, 20, 30, 40, 50])
        self.assertEqual(fill.filled_mask[:, 0].tolist(), [False, True, True, True, False, False])
        self.assertEqual(fill.records[0].kind, "run")
        self.assertEqual(fill.records[0].frames, 3)

    def test_boundary_uses_nearest_valid(self):
        xyz = np.zeros((5, 1, 3))
        xyz[:, 0, 2] = [10, 20, 30, 40, 50]
        xyz[3:, 0] = np.nan                   # 尾部两帧缺失
        fill = fill_missing(xyz, np.arange(5) / 120.0)
        np.testing.assert_allclose(fill.xyz[:, 0, 2], [10, 20, 30, 30, 30])
        self.assertEqual(fill.records[0].kind, "boundary")
        self.assertEqual(fill.records[0].frames, 2)


if __name__ == "__main__":
    unittest.main()
