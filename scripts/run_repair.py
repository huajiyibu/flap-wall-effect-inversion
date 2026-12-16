"""阶段 1（修复）：用刚体反算补全缺失的小球坐标。

输出（不覆盖旧版本，重跑自动升到 _v2/_v3…）：
  data/processed/20261214/01_repair/fly_<k>_markers_repaired_v<N>.csv
  reports/repair/fly_<k>_repair_log_v<N>.csv
列：frame, time_s, timestamp_ms, x1,y1,z1 ... x4,y4,z4.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fwei.config import load_config  # noqa: E402
from fwei.io.trc import read_trc  # noqa: E402
from fwei.repair import build_template, repair_markers  # noqa: E402
from fwei.rigid import kabsch  # noqa: E402

STAGE_DIR = ROOT / "data" / "processed" / "20261214" / "01_repair"
REPORT_DIR = ROOT / "reports" / "repair"


def next_version(directory: Path, pattern: str) -> int:
    """pattern 用 {v} 表示版本号，例如 fly_13_markers_repaired_v{v}.csv。"""
    directory.mkdir(parents=True, exist_ok=True)
    rx = re.compile(pattern.replace("{v}", r"(\d+)"))
    versions = [int(m.group(1)) for p in directory.glob(pattern.replace("{v}", "*")) if (m := rx.fullmatch(p.name))]
    return max(versions or [0]) + 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--flight", type=int, default=13)
    args = ap.parse_args()
    k = args.flight
    cfg = load_config()
    mocap_dir = ROOT / cfg["sessions"][0]["mocap_dir"]
    path = mocap_dir / f"20261214-fly_{k}-bird2_1214.trc"
    trc = read_trc(path)
    P = trc.xyz
    n = len(P)

    # 模板只用其它可用架次（不用本架次），避免“自己证明自己”
    peers = {}
    for kk in (7, 9, 10, 11, 13):
        if kk == k:
            continue
        p = mocap_dir / f"20261214-fly_{kk}-bird2_1214.trc"
        if p.exists():
            peers[kk] = read_trc(p)
    template = build_template(peers, exclude=k)

    repaired, filled = repair_markers(P, template)
    # 修复后与 RCalc 对照
    diff = np.full((n, 4), np.nan)
    if trc.rb_xyz is not None:
        diff = np.linalg.norm(repaired - trc.rb_xyz, axis=2)

    v = next_version(STAGE_DIR, "fly_%d_markers_repaired_v{v}.csv" % k)
    out_csv = STAGE_DIR / f"fly_{k}_markers_repaired_v{v}.csv"
    cols = {"frame": trc.frame.astype(int), "time_s": trc.time, "timestamp_ms": trc.timestamp.astype(np.int64)}
    for j in range(4):
        for a, ax in enumerate("xyz"):
            cols[f"{ax}{j+1}"] = repaired[:, j, a]
    df = pd.DataFrame(cols)
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    # 修复日志：只列补过的帧
    log_rows = []
    for i in np.where(filled.any(axis=1))[0]:
        for j in np.where(filled[i])[0]:
            log_rows.append(
                dict(
                    frame=int(trc.frame[i]),
                    time_s=float(trc.time[i]),
                    marker=j + 1,
                    x=float(repaired[i, j, 0]),
                    y=float(repaired[i, j, 1]),
                    z=float(repaired[i, j, 2]),
                    rcalc_diff_mm=float(diff[i, j]),
                )
            )
    log = pd.DataFrame(log_rows)
    vl = next_version(REPORT_DIR, f"fly_{k}_repair_log_v{{v}}.csv")
    log_csv = REPORT_DIR / f"fly_{k}_repair_log_v{vl}.csv"
    log.to_csv(log_csv, index=False, encoding="utf-8-sig")

    print(f"fly_{k}: 总帧 {n}，补全帧 {int(filled.any(axis=1).sum())}，补格 {int(filled.sum())}")
    print("每个 marker 补的帧数:", filled.sum(axis=0).tolist())
    print("与 RCalc 差值 (mm): 中位 %.2f  p95 %.2f  最大 %.2f" % (
        np.nanmedian(diff[filled]),
        np.nanpercentile(diff[filled], 95),
        np.nanmax(diff[filled]),
    ))
    print(log.round(2).to_string(index=False))
    print("写出:", out_csv.relative_to(ROOT))
    print("写出:", log_csv.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
