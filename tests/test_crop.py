"""裁剪判据单元测试：起飞看油门，结束看“落地 或 油门关”。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fwei.crop import find_flight_segment  # noqa: E402


class CropRuleTest(unittest.TestCase):
    def setUp(self):
        self.n = 100
        self.thr = np.zeros(self.n)
        self.thr[10:90] = 1500.0  # 电机在 10 开、90 关
        self.h = np.full(self.n, 1000.0)
        self.h[80:] = 5.0  # 80 落地并保持

    def test_landing_triggers_first(self):
        r = find_flight_segment(self.h, self.thr)
        self.assertTrue(r["ok"])
        self.assertEqual(r["i0"], 10)
        self.assertEqual(r["i1"], 79)
        self.assertEqual(r["reason"], "landing")

    def test_motor_off_triggers_first(self):
        self.h[:] = 1000.0  # 不落地（或一直悬停）
        r = find_flight_segment(self.h, self.thr)
        self.assertEqual(r["i1"], 89)
        self.assertEqual(r["reason"], "motor_off")

    def test_brief_dip_is_not_landing(self):
        h = self.h.copy()
        h[:] = 1000.0
        h[30:40] = 50.0  # 空中短暂贴近板面又拉起，不算落地
        r = find_flight_segment(h, self.thr)
        self.assertEqual(r["reason"], "motor_off")
        self.assertEqual(r["i1"], 89)

    def test_neither_ends_at_recording_end(self):
        h = self.h.copy()
        h[:] = 1000.0
        thr = self.thr.copy()
        thr[:] = 0.0
        thr[10:] = 1500.0  # 电机一直开到记录结束，也没落地
        r = find_flight_segment(h, thr)
        self.assertEqual(r["reason"], "recording_end")
        self.assertEqual(r["i1"], self.n - 1)

    def test_no_motor_on(self):
        r = find_flight_segment(self.h, np.zeros(self.n))
        self.assertFalse(r["ok"])


if __name__ == "__main__":
    unittest.main()
