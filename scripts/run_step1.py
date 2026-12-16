"""第 1 步：补全缺失坐标并计算每个架次的高度 h。

对通过门控（且文件名未带 _EXCLUDED 备注）的每个架次：
  1. 缺失的小球坐标：孤立单帧取前后两帧平均，连续多帧按前后两帧线性插值
  2. 用该架次 *-plane-*.trc 里的 5 个静止点拟合板面
  3. 取机身上位置最低的两个小球，求其中心到板面距离的平均
  4. 减去小球中心的离板高度，得到 h

输出：
  data/interim/step1_height/fly_<k>.csv   每帧的高度与各小球到板面的距离
  reports/step1_height/fly_<k>.png        检查图
  reports/step1_height/summary.csv        各架次汇总
  reports/step1_height/fill_summary.csv   各架次各小球的补全统计，及与 Nokov RCalc 的对照
  reports/step1_height/fill_records.csv   每一段补全的起止时间

运行：py -3.13 scripts/run_step1.py
"""

from __future__ import annotations

import sys
from dataclasses import replace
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
from fwei.fill import fill_missing  # noqa: E402
from fwei.gate import evaluate_gate  # noqa: E402
from fwei.height import compute_height, lowest_markers  # noqa: E402
from fwei.io.trc import read_trc  # noqa: E402

OUT_DIR = ROOT / "data" / "interim" / "step1_height"
REPORT_DIR = ROOT / "reports" / "step1_height"


def fit_board(plane_path: Path) -> tuple[Plane, np.ndarray]:
    plane_trc = read_trc(plane_path)
    points = np.nanmean(plane_trc.xyz, axis=0)      # 静止点：对时间取平均
    return Plane.fit(points), points


def plot_flight(k: int, res, plane: Plane, path: Path, n_filled: int) -> None:
    t = res.time
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)
    ax1.plot(t, res.h, lw=0.8, color="tab:blue")
    ax1.set_ylabel("h (mm)")
    ax1.set_title(f"fly_{k}: height above board   "
                  f"(markers {', '.join(str(m + 1) for m in res.low_markers)}, "
                  f"offset subtracted, {n_filled} missing frames filled)")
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
    gap_cfg = cfg["gap_fill"]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    fill_rows = []
    record_rows = []
    for session in cfg["sessions"]:
        for f in find_flights(session, ROOT):
            trc = read_trc(f.bird)
            gate = evaluate_gate(trc, cfg["gates"])
            if not gate.passed:
                print(f"fly_{f.index:<2d} 跳过（门控未通过）：{'；'.join(gate.reasons)}")
                continue

            # 1) 缺失补全：在算高度之前完成
            fill = fill_missing(trc.xyz, trc.time, gap_cfg["isolated"], gap_cfg["run"])
            if fill.records:
                trc = replace(trc, xyz=fill.xyz)
            n_filled = int(fill.filled_mask.any(axis=1).sum())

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
                "n_markers_filled": fill.filled_mask.sum(axis=1).astype(int),
            })
            df.to_csv(OUT_DIR / f"fly_{f.index}.csv", index=False)
            plot_flight(f.index, res, plane, REPORT_DIR / f"fly_{f.index}.png", n_filled)

            h = res.h[~np.isnan(res.h)]
            tilt = np.degrees(np.arccos(plane.normal[2]))
            recs = fill.records
            longest = max((r.frames for r in recs), default=0)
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
                "filled_frames": n_filled,
                "filled_single_frames": sum(r.frames for r in recs if r.kind == "single"),
                "filled_run_frames": sum(r.frames for r in recs if r.kind == "run"),
                "filled_longest_run": longest,
            })

            # 补全统计：每个小球一行；与 Nokov RCalc（刚体拟合补全）在补全帧上对照
            rb = trc.rb_xyz
            for j in range(trc.xyz.shape[1]):
                jrecs = [r for r in recs if r.marker == j]
                fmask = fill.filled_mask[:, j]
                if rb is not None and fmask.any():
                    ok = ~np.isnan(rb[:, j, :]).any(axis=1)
                    both = fmask & ok
                    if both.any():
                        diff = np.abs(fill.xyz[both, j, :] - rb[both, j, :])
                        max_diff = round(float(diff.max()), 2)
                        med_diff = round(float(np.median(diff)), 2)
                    else:
                        max_diff = med_diff = float("nan")
                else:
                    max_diff = med_diff = float("nan")
                fill_rows.append({
                    "flight": f.index, "marker": j + 1,
                    "filled_frames": int(fmask.sum()),
                    "single_runs": sum(1 for r in jrecs if r.kind == "single"),
                    "multi_runs": sum(1 for r in jrecs if r.kind == "run"),
                    "boundary_runs": sum(1 for r in jrecs if r.kind == "boundary"),
                    "empty_runs": sum(1 for r in jrecs if r.kind == "empty"),
                    "longest_run_frames": max((r.frames for r in jrecs), default=0),
                    "vs_rcalc_median_mm": med_diff,
                    "vs_rcalc_max_mm": max_diff,
                })
            for r in recs:
                record_rows.append({
                    "flight": f.index, "marker": r.marker + 1, "kind": r.kind,
                    "start_frame": int(trc.frame[r.start]), "end_frame": int(trc.frame[r.end]),
                    "frames": r.frames,
                    "t_start_s": round(r.t_start, 3), "t_end_s": round(r.t_end, 3),
                })

            print(f"fly_{f.index:<2d} 已完成  h 中位 {np.median(h):7.1f} mm  "
                  f"范围 {h.min():7.1f} ~ {h.max():7.1f} mm  "
                  f"补全 {n_filled} 帧（最长连续 {longest} 帧）  "
                  f"最低两球排序{'一致' if match else '不一致（数据为 ' + ','.join(str(m + 1) for m in ranked[:2]) + '）'}")

    summary = pd.DataFrame(rows)
    summary.to_csv(REPORT_DIR / "summary.csv", index=False, encoding="utf-8-sig")
    fill_summary = pd.DataFrame(fill_rows)
    fill_summary.to_csv(REPORT_DIR / "fill_summary.csv", index=False, encoding="utf-8-sig")
    records = pd.DataFrame(record_rows)
    records.to_csv(REPORT_DIR / "fill_records.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 220)
    print()
    print(summary.drop(columns=["flight"]).to_string(index=False))
    print("\n补全统计（仅有补全的行）：")
    fs = fill_summary[fill_summary.filled_frames > 0]
    print(fs.to_string(index=False))
    print(f"\n结果目录：{OUT_DIR}\n检查图：{REPORT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
