"""阶段 3（裁剪）：只保留实际飞行段。

裁剪规则（暂定，参数在 config/flights.yaml 的 crop 段，可改）：
- 起飞：飞控电机输出油门启动（CTRLOUT_THR > 100）的第一帧。
  手拿在手里的时候高度也在 1.2 m 左右，所以不能只看高度；也不用 RCTHR（那是遥控输入，早 0.1 s）。
- 落地：起飞之后高度 h 掉到落地阈值（100 mm）以下并保持（不弹回空中）的第一刻；
  取最后一个 h > 100 mm 的帧作为飞行终点。
输出（版本化）：
  data/processed/20261214/03_crop/fly_<k>_cropped_v<N>.csv
  reports/crop/fly_<k>_crop_report_v<N>.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fwei.board import Plane  # noqa: E402
from fwei.config import load_config  # noqa: E402
from fwei.io.trc import read_trc  # noqa: E402

STAGE_DIR = ROOT / "data" / "processed" / "20261214" / "03_crop"
REPORT_DIR = ROOT / "reports" / "crop"
HEIGHT_LAND_MM = 100.0


def next_version(directory: Path, pattern: str) -> int:
    directory.mkdir(parents=True, exist_ok=True)
    rx = re.compile(pattern.replace("{v}", r"(\d+)"))
    vs = [int(m.group(1)) for p in directory.glob(pattern.replace("{v}", "*")) if (m := rx.fullmatch(p.name))]
    return max(vs or [0]) + 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--flight", type=int, default=13)
    ap.add_argument("--align-version", type=int, default=None)
    ap.add_argument("--land-mm", type=float, default=None)
    args = ap.parse_args()
    k = args.flight
    cfg = load_config()
    ccfg = cfg.get("crop", {})
    if args.land_mm is None:
        args.land_mm = float(ccfg.get("land_height_mm", HEIGHT_LAND_MM))
    motor_thr = float(ccfg.get("motor_on_throttle", 100))
    hcfg = cfg["height"]
    airframe_id = hcfg["airframe_by_flight"].get(k, hcfg["default_airframe"])
    low = [m - 1 for m in hcfg["airframes"][airframe_id]["low_markers"]]
    offset_mm = hcfg["marker_center_offset_mm"]

    d2 = ROOT / "data" / "processed" / "20261214" / "02_align"
    va = args.align_version or max(
        int(re.match(r".*_v(\d+)\.csv", p.name).group(1)) for p in d2.glob(f"fly_{k}_aligned_v*.csv")
    )
    al = pd.read_csv(d2 / f"fly_{k}_aligned_v{va}.csv")
    t = al["time_s"].to_numpy()

    # 高度 h
    pl = read_trc(ROOT / "data/raw/20261214/mocap" / f"20261214-fly_{k}-plane_1214.trc")
    plane = Plane.fit(np.nanmean(pl.xyz, axis=0))
    P = al[[f"{ax}{j}" for j in range(1, 5) for ax in "xyz"]].to_numpy().reshape(-1, 4, 3)
    dist = plane.distance(P)
    h = np.mean(dist[:, low], axis=1) - offset_mm

    # 起飞：电机输出油门首次超过阈值（RCTHR 是遥控输入，会早约 0.1 s，不用它）
    thr = al["CTRLOUT_THR"].to_numpy()
    motor = np.abs(thr) > motor_thr
    idx_on = np.where(motor)[0]
    if len(idx_on) == 0:
        raise SystemExit("没有检测到电机启动")
    i0 = int(idx_on[0])

    # 落地：起飞之后 h 掉到阈值以下且不再回到空中
    below = (h < args.land_mm) & (np.arange(len(t)) > i0)
    idx_below = np.where(below)[0]
    # 找最后一次从 h>=threshold 进入 h<threshold 的时刻（“最后一次下降穿过”）
    crossing = None
    for i in idx_below:
        # 之后是否持续在阈值以下（允许到数据结束）
        if np.all(h[i:] < args.land_mm):
            crossing = i
            break
    if crossing is None:
        raise SystemExit("没有检测到落地")
    i1 = crossing - 1  # 最后一个还在空中的帧

    seg = al.iloc[i0:i1 + 1].copy()
    seg.insert(2, "h_mm", h[i0:i1 + 1])
    v = next_version(STAGE_DIR, f"fly_{k}_cropped_v{{v}}.csv")
    out_csv = STAGE_DIR / f"fly_{k}_cropped_v{v}.csv"
    seg.to_csv(out_csv, index=False, encoding="utf-8-sig")

    report = dict(
        flight=k,
        aligned_input=f"fly_{k}_aligned_v{va}.csv",
        start_time_s=float(t[i0]),
        end_time_s=float(t[i1]),
        duration_s=float(t[i1] - t[i0]),
        start_frame=int(al["frame"].iloc[i0]),
        end_frame=int(al["frame"].iloc[i1]),
        n_frames=int(len(seg)),
        motor_on_rule=f"CTRLOUT_THR>{motor_thr:g}",
        landing_rule=f"last frame above h={args.land_mm} mm before staying below",
        h_min_mm=float(np.nanmin(h[i0:i1 + 1])),
        h_max_mm=float(np.nanmax(h[i0:i1 + 1])),
        h_median_mm=float(np.nanmedian(h[i0:i1 + 1])),
        dropped_before_start_frames=int(i0),
        dropped_after_end_frames=int(len(t) - i1 - 1),
    )
    vr = next_version(REPORT_DIR, f"fly_{k}_crop_report_v{{v}}.json")
    rep_path = REPORT_DIR / f"fly_{k}_crop_report_v{vr}.json"
    rep_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("写出:", out_csv.relative_to(ROOT))
    print("写出:", rep_path.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
