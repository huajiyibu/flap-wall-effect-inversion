"""修复与对齐的单元测试。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fwei.align import estimate_offset  # noqa: E402
from fwei.repair import repair_markers  # noqa: E402
from fwei.rigid import kabsch  # noqa: E402


def _rot(axis, angle):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


class RepairTest(unittest.TestCase):
    def test_repair_one_missing_marker_exact(self):
        body = np.array([[0, 0, 0], [45, 0, 30], [75, 10, 5], [30, 60, 20]], float)
        R = _rot([0.2, 0.4, -0.7], 0.9)
        t = np.array([10.0, -20.0, 30.0])
        P = (body @ R.T + t)[None, :, :]
        P[0, 2] = np.nan
        out, filled = repair_markers(P, body)
        self.assertTrue(filled[0, 2])
        self.assertLess(np.linalg.norm(out[0, 2] - (body @ R.T + t)[2]), 1e-9)


class AlignTest(unittest.TestCase):
    def test_estimate_offset_sign_and_recovery(self):
        # 事件在飞控时间 t_f 发生，应匹配到动捕时间 t_m = t_f + 0.33
        rng = np.random.default_rng(0)
        t_f = np.arange(0, 10.0, 1 / 200)
        sig_f = np.zeros_like(t_f)
        for c in (2.1, 4.7, 6.3):
            sig_f += np.exp(-0.5 * ((t_f - c) / 0.08) ** 2)
        offset_true = 0.33
        t_m = np.arange(0, 10.0, 1 / 120)
        sig_m = np.interp(t_m - offset_true, t_f, sig_f)
        off, corr = estimate_offset(t_m, sig_m, t_f, sig_f, lo=-1.0, hi=1.0, dt=0.005)
        self.assertAlmostEqual(off, offset_true, delta=0.01)
        self.assertGreater(corr, 0.95)


if __name__ == "__main__":
    unittest.main()
