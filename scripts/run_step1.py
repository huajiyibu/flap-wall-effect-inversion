"""第 1 步：计算每个架次的高度 h。

对通过门控的每个架次：
  1. 用该架次 *-plane-*.trc 里的 5 个静止点拟合板面
  2. 取机身上位置最低的两个小球，求其中心到板面距离的平均
  3. 减去小球中心的离板高度，得到 h

输出：
  data/interim/step1_height/fly_<k>.csv   每帧的高度与各小球到板面的距离
  reports/step1_height/fly_<k>.png        检查图
  reports/step1_height/summary.csv        各架次汇总

运行：py -3.13 scripts/run_step1.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fwei.board import Plane  # noqa: E402
from fwei.config import load_config  # noqa: E402
from fwei.discovery import find_flights  # noqa: E402
from fwei.gate import evaluate_gate  # noqa: E402
from fwei.height import compute_height, lowest_markers  # noqa: E402
from fwei.io.trc import read_trc  # noqa: E402

OUT_DIR = ROOT / "data" / "interim" / "step1_height"
REPORT_DIR = ROOT / "reports" / "step1_height"


def fit_board(plane_path: Path) -> tuple[Plane, np.ndarray]:
    plane_trc = read_trc(plane_path)
    points = np.nanmean(plane_trc.xyz, axis=0)      # 静止点：对时间取平均
    return Plane.fit(points), points


def plot_flight(k: int, res, plane: Plane, path: Path) -> None:
    t = res.time
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)
    ax1.plot(t, res.h, lw=0.8, color="tab:blue")
    ax1.set_ylabel("h (mm)")
    ax1.set_title(f"fly_{k}: height above board   "
                  f"(markers {', '.join(str(m + 1) for m in res.low_markers)}, "
                  f"offset subtracted)")
    ax1.grid(alpha=0.3)
    for j in range(res.marker_dist.shape[1]):
        ax2.plot(t, res.marker_dist[:, j], lw=0.8, label=f"Marker{j + 1}")
    ax2.set_ylabel("marker center to board (mm)")
    ax2.set_xlabel("time (s)")
    ax2.legend(ncol=4, fontsize=8)
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> int:
    cfg = load_config()
    height_cfg = cfg["height"]
    offset = height_cfg["marker_center_offset_mm"]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    for session in cfg["sessions"]:
        for f in find_flights(session, ROOT):
            trc = read_trc(f.bird)
            gate = evaluate_gate(trc, cfg["gates"])
            if not gate.passed:
                print(f"fly_{f.index:<2d} 跳过（门控未通过）：{'；'.join(gate.reasons)}")
                continue

            airframe_id = height_cfg["airframe_by_flight"].get(f.index, height_cfg["default_airframe"])
            airframe = height_cfg["airframes"][airframe_id]
            low = [m - 1 for m in airframe["low_markers"]]

            plane, points = fit_board(f.plane)
            res = compute_height(trc, plane, low, offset)

            # 核对：按本架次高度排序，最低的两个应与配置一致
            ranked = lowest_markers(trc, plane)
            match = sorted(ranked[:len(low)]) == sorted(low)

            df = pd.DataFrame({
                "frame": res.frame.astype(int),
                "time_s": res.time,
                "timestamp_ms": res.timestamp.astype("int64"),
                "h_mm": res.h,
                "center_dist_mm": res.center,
                "n_markers_used": res.n_used.astype(int),
                **{f"d_marker{j + 1}_mm": res.marker_dist[:, j] for j in range(4)},
            })
            df.to_csv(OUT_DIR / f"fly_{f.index}.csv", index=False)
            plot_flight(f.index, res, plane, REPORT_DIR / f"fly_{f.index}.png")

            h = res.h[~np.isnan(res.h)]
            tilt = np.degrees(np.arccos(plane.normal[2]))
            rows.append({
                "flight": f.index, "airframe": airframe["name"],
                "frames": len(df), "duration_s": round(res.time[-1], 1),
                "low_markers": "+".join(str(m + 1) for m in low),
                "order_matches_data": match,
                "board_rms_mm": round(plane.rms_mm, 2),
                "board_tilt_deg": round(tilt, 2),
                "h_min_mm": round(float(h.min()), 1),
                "h_median_mm": round(float(np.median(h)), 1),
                "h_max_mm": round(float(h.max()), 1),
                "frames_one_marker": int((res.n_used == 1).sum()),
                "frames_no_marker": int((res.n_used == 0).sum()),
            })
            print(f"fly_{f.index:<2d} 已完成  h 中位 {np.median(h):7.1f} mm  "
                  f"范围 {h.min():7.1f} ~ {h.max():7.1f} mm  "
                  f"最低两球排序{'一致' if match else '不一致（数据为 ' + ','.join(str(m + 1) for m in ranked[:2]) + '）'}")

    summary = pd.DataFrame(rows)
    summary.to_csv(REPORT_DIR / "summary.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 200)
    print()
    print(summary.drop(columns=["flight"]).to_string(index=False))
    print(f"\n结果目录：{OUT_DIR}\n检查图：{REPORT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
