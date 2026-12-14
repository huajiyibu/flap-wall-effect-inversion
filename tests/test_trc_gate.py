import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from fwei.gate import evaluate_gate  # noqa: E402
from fwei.io.trc import missing_runs, read_trc  # noqa: E402

GATES = {
    "max_missing_frame_ratio": 0.10,
    "max_run_missing_ratio": 0.03,
    "max_missing_run_frames": 100,
    "max_timestamp_gap_s": 1.0,
}


def write_trc(rows: list[str], rb: bool = False) -> Path:
    names = "Frame#\tTime\tTimestamp\tMarker1\t\t\tMarker2\t\t\t"
    if rb:
        names += "RCalc::Marker1\t\t\tRCalc::Marker2\t\t\t"
    header = [
        "PathFileType\t4\t(X/Y/Z)\ttest.trc",
        "DataRate\tCameraRate\tNumFrames\tNumMarkers\tUnits\tOrigDataRate\tOrigDataStartFrame\tOrigNumFrames\tuseTimeStamp",
        f"120\t120\t{len(rows)}\t2\tmm\t120\t1\t{len(rows)}\t1",
        names,
        "\t\t\tX1\tY1\tZ1\tX2\tY2\tZ2\t",
    ]
    f = tempfile.NamedTemporaryFile("w", suffix=".trc", delete=False, encoding="utf-8")
    f.write("\n".join(header + rows) + "\n")
    f.close()
    return Path(f.name)


def clean_row(i: int) -> str:
    return f"{i}\t{i * 0.008:.3f}\t{1000 + 8 * i}\t1\t2\t3\t4\t5\t6\t"


class TrcTest(unittest.TestCase):
    def test_reads_values_and_missing(self):
        rows = [
            "1\t0.000\t1000\t1\t2\t3\t4\t5\t6\t",
            "2\t0.008\t1008\t\t\t\t4\t5\t7",         # Marker1 缺失；末尾空列被省略
            "3\t0.016\t1016\t1.5\t2.5\t3.5\t\t\t\t",  # Marker2 缺失
        ]
        trc = read_trc(write_trc(rows))
        self.assertEqual(trc.units, "mm")
        self.assertIsNone(trc.rb_xyz)
        self.assertEqual(trc.frame.tolist(), [1, 2, 3])
        self.assertEqual(trc.xyz[0].tolist(), [[1, 2, 3], [4, 5, 6]])
        self.assertEqual(trc.xyz[1, 1].tolist(), [4, 5, 7])
        self.assertTrue(np.isnan(trc.xyz[1, 0]).all())
        self.assertTrue(np.isnan(trc.xyz[2, 1]).all())
        self.assertEqual(missing_runs(trc), [2])

    def test_reads_rb_calc_block(self):
        rows = ["1\t0.000\t1000\t1\t2\t3\t\t\t\t9\t9\t9\t8\t8\t8\t"]
        trc = read_trc(write_trc(rows, rb=True))
        self.assertTrue(np.isnan(trc.xyz[0, 1]).all())
        self.assertEqual(trc.rb_xyz[0].tolist(), [[9, 9, 9], [8, 8, 8]])

    def test_all_markers_missing_row(self):
        rows = ["1\t0.000\t1000\t1\t2\t3\t4\t5\t6\t", "2\t0.008\t1008"]
        trc = read_trc(write_trc(rows))
        self.assertTrue(np.isnan(trc.xyz[1]).all())
        self.assertEqual(missing_runs(trc), [1])

    def test_clean_file_passes_gate(self):
        g = evaluate_gate(read_trc(write_trc([clean_row(i) for i in range(1, 101)])), GATES)
        self.assertTrue(g.passed)
        self.assertEqual(g.longest_run, 0)

    def test_long_missing_run_fails_gate(self):
        rows = [clean_row(i) for i in range(1, 101)]
        for i in range(10, 20):
            p = rows[i - 1].split("\t")
            p[3:6] = ["", "", ""]
            rows[i - 1] = "\t".join(p)
        g = evaluate_gate(read_trc(write_trc(rows)), GATES)
        self.assertFalse(g.passed)
        self.assertEqual(g.longest_run, 10)
        self.assertTrue(any("连续多帧" in r for r in g.reasons))


if __name__ == "__main__":
    unittest.main()
