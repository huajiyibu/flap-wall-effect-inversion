"""阶段 3（裁剪）：只保留实际飞行段。

裁剪规则（参数在 config/flights.yaml 的 crop 段，可改）：
- 起飞：飞控电机输出油门首次超过阈值（CTRLOUT_THR > motor_on_throttle）。
  手拿在手里的时候高度也在 1.2 m 左右，所以不能只看高度；也不用 RCTHR（那是遥控输入，早 0.1 s）。
- 结束：以下任一条件先满足即结束（“或”的关系）：
    (1) 落地：高度 h 掉到 land_height_mm 以下并且不再回到阈值以上；取最后一个仍在空中的帧作为终点。
    (2) 油门关：CTRLOUT_THR 掉到 motor_off_throttle（默认与起飞同阈值 100）以下；取它前一帧作为终点。
  两个都没触发（记录在飞行途中结束）时保留到数据末尾，end_reason 记为 recording_end。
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
from fwei.crop import find_flight_segment  # noqa: E402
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
    motor_on = float(ccfg.get("motor_on_throttle", 100))
    motor_off = float(ccfg.get("motor_off_throttle", motor_on))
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

    # 高度 h：最低两球中心到板面距离的平均 − 10.5 mm
    pl = read_trc(ROOT / "data/raw/20261214/mocap" / f"20261214-fly_{k}-plane_1214.trc")
    plane = Plane.fit(np.nanmean(pl.xyz, axis=0))
    P = al[[f"{ax}{j}" for j in range(1, 5) for ax in "xyz"]].to_numpy().reshape(-1, 4, 3)
    dist = plane.distance(P)
    h = np.mean(dist[:, low], axis=1) - offset_mm
    thr = al["CTRLOUT_THR"].to_numpy()

    seg_info = find_flight_segment(
        h, thr, land_mm=args.land_mm, motor_on=motor_on, motor_off=motor_off
    )
    if not seg_info["ok"]:
        print(json.dumps(dict(flight=k, ok=False, reason=seg_info["reason"]), ensure_ascii=False))
        return 2
    i0, i1 = seg_info["i0"], seg_info["i1"]
    # 只有起飞、没有任何结束触发（一启动就结束或判定为空）的保护
    if i1 <= i0:
        raise SystemExit("飞行段为空：起飞与结束落在同一帧或相邻帧，请检查阈值")

    seg = al.iloc[i0:i1 + 1].copy()
    seg.insert(2, "h_mm", h[i0:i1 + 1])
    v = next_version(STAGE_DIR, f"fly_{k}_cropped_v{{v}}.csv")
    out_csv = STAGE_DIR / f"fly_{k}_cropped_v{v}.csv"
    seg.to_csv(out_csv, index=False, encoding="utf-8-sig")

    def _t(idx):
        return None if idx is None else float(t[idx])

    report = dict(
        flight=k,
        aligned_input=f"fly_{k}_aligned_v{va}.csv",
        start_time_s=float(t[i0]),
        end_time_s=float(t[i1]),
        duration_s=float(t[i1] - t[i0]),
        start_frame=int(al["frame"].iloc[i0]),
        end_frame=int(al["frame"].iloc[i1]),
        n_frames=int(len(seg)),
        start_reason=f"CTRLOUT_THR>{motor_on:g}",
        end_reason=seg_info["reason"],
        landing_time_s=_t(seg_info["land_excl"]),
        motor_off_time_s=_t(seg_info["motor_off_excl"]),
        landing_rule=f"h stays below {args.land_mm:g} mm after landing (last frame with h>={args.land_mm:g} mm is the end)",
        motor_off_rule=f"|CTRLOUT_THR|<={motor_off:g}",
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
