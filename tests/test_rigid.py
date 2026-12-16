"""刚体标定与反算的单元测试。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fwei.rigid import (  # noqa: E402
    fit_body,
    kabsch,
    leave_one_out_errors,
    reconstruct,
)


def _rot(axis, angle):
    axis = np.asarray(axis, float)
    axis = axis / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


class RigidTest(unittest.TestCase):
    def setUp(self):
        self.body = np.array(
            [[0.0, 0.0, 0.0], [45.0, 0.0, 30.0], [75.0, 10.0, 5.0], [30.0, 60.0, 20.0]]
        )

    def test_fit_body_recovers_geometry_from_moving_frames(self):
        rng = np.random.default_rng(0)
        P = np.array([self.body @ _rot(rng.normal(size=3), rng.uniform(0, np.pi)).T + rng.normal(size=3) * 500
                      for _ in range(30)])
        est = fit_body(P)
        R, t = kabsch(est, self.body)
        self.assertLess(np.abs(est @ R.T + t - self.body).max(), 1e-8)

    def test_reconstruct_missing_marker_exact(self):
        R0 = _rot([0.3, -0.5, 0.8], 1.1)
        t0 = np.array([100.0, 200.0, 300.0])
        obs = self.body @ R0.T + t0
        obs[2] = np.nan
        pred = reconstruct(self.body, obs, [0, 1, 3])
        self.assertLess(np.linalg.norm(pred[2] - (self.body @ R0.T + t0)[2]), 1e-9)

    def test_leave_one_out_zero_for_noise_free_motion(self):
        rng = np.random.default_rng(1)
        P = np.array([self.body @ _rot(rng.normal(size=3), rng.uniform(0, np.pi)).T for _ in range(10)])
        E = leave_one_out_errors(P, self.body)
        self.assertLess(np.abs(E).max(), 1e-8)

    def test_kabsch_returns_proper_rotation(self):
        # 用镜像目标时 det 仍须为 +1（刚体不允许镜像）
        Q = self.body.copy()
        Q[:, 2] *= -1
        R, _ = kabsch(self.body, Q)
        self.assertAlmostEqual(np.linalg.det(R), 1.0, places=9)


if __name__ == "__main__":
    unittest.main()
