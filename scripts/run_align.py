"""阶段 2（对齐）：估计飞控与动捕的时间偏移，把飞控数据重采样到动捕时间轴。

偏移不靠电脑时钟硬认：用起飞前的“手晃”段做互相关
    动捕角速度模长  <->  飞控陀螺仪模长
硬解一步得到 offset（飞控时刻 + offset = 动捕时刻），再用电脑时钟的秒级差验证。

输出（版本化，不覆盖）：
  data/processed/20261214/02_align/fly_<k>_aligned_v<N>.csv
  reports/align/fly_<k>_align_report_v<N>.json
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fwei.align import angular_speed, estimate_offset  # noqa: E402
from fwei.config import load_config  # noqa: E402
from fwei.io.trc import read_trc  # noqa: E402
from fwei.repair import build_template  # noqa: E402

STAGE_DIR = ROOT / "data" / "processed" / "20261214" / "02_align"
REPORT_DIR = ROOT / "reports" / "align"


def next_version(directory: Path, pattern: str) -> int:
    directory.mkdir(parents=True, exist_ok=True)
    rx = re.compile(pattern.replace("{v}", r"(\d+)"))
    vs = [int(m.group(1)) for p in directory.glob(pattern.replace("{v}", "*")) if (m := rx.fullmatch(p.name))]
    return max(vs or [0]) + 1


def read_fc(path: Path):
    """读飞控 CSV，去掉重复 Time_Stamp 行，返回表头、PC 时刻、计数器和数据矩阵。"""
    rows = [r for r in csv.reader(open(path, encoding="utf-8", errors="replace")) if len(r) > 10]
    header = rows[0][:21]
    data = rows[1:]
    pc_ms = np.array([((int(h) * 60 + int(m)) * 60 + int(s)) * 1000 + int(ms)
                      for h, m, s, ms in (r[0].strip().split(":") for r in data)], dtype=float)
    ts = np.array([int(float(r[1])) for r in data], dtype=float)
    x = np.array([[float(v) if v.strip() else np.nan for v in r[2:21]] for r in data])
    keep = np.concatenate([[True], ts[1:] != ts[:-1]])
    return header, pc_ms[keep], ts[keep], x[keep]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--flight", type=int, default=13)
    ap.add_argument("--repair-version", type=int, default=None)
    ap.add_argument("--window", type=float, nargs=2, default=None,
                    help="用动捕时间里哪一段（起飞前手晃）估计偏移；默认取 config/flights.yaml 的 align.window_s")
    args = ap.parse_args()
    k = args.flight
    cfg = load_config()
    acfg = cfg.get("align", {})
    if args.window is None:
        args.window = tuple(acfg.get("window_s", [0.0, 10.0]))
    halfwidth = float(acfg.get("search_halfwidth_s", 1.5))

    # 修复后的动捕小球
    d1 = ROOT / "data" / "processed" / "20261214" / "01_repair"
    pat = f"fly_{k}_markers_repaired_v{{v}}.csv"
    vfile = args.repair_version or max(
        int(re.match(r".*_v(\d+)\.csv", p.name).group(1)) for p in d1.glob(f"fly_{k}_markers_repaired_v*.csv")
    )
    rep_csv = d1 / f"fly_{k}_markers_repaired_v{vfile}.csv"
    rep = pd.read_csv(rep_csv)
    P = rep[[f"{ax}{j}" for j in range(1, 5) for ax in "xyz"]].to_numpy().reshape(-1, 4, 3)
    trc = read_trc(ROOT / "data/raw/20261214/mocap" / f"20261214-fly_{k}-bird2_1214.trc")
    sod = dt.datetime.fromtimestamp(trc.timestamp[0] / 1000.0)
    sod_s = sod.hour * 3600 + sod.minute * 60 + sod.second + sod.microsecond / 1e6
    # 动捕时间轴用 TRC Timestamp（真实采集时刻）。TRC 的 Time 列是帧号/120，
    # 动捕丢帧时（fly_7/fly_10）它会压缩时间、丢掉间隙；时间戳才包含真实间隔。
    t_m_rel = (trc.timestamp - trc.timestamp[0]) / 1000.0
    t_m_abs = sod_s + t_m_rel

    # 飞控（配对关系：fly_9 -> 1-8，其余同号）
    fc_k = 8 if k == 9 else k
    fc_files = [p for p in (ROOT / "data/raw/20261214/flight_controller").glob(f"1-{fc_k}*.csv")
                if re.match(rf"^1-{fc_k}(?!\d)", p.name)]
    fc_path = fc_files[0]
    header, pc_ms, ts, x = read_fc(fc_path)
    # 飞控时间轴：优先用 Time_Stamp 计数器（200 Hz 左右）拟合电脑时钟，去抖、校正走速。
    # 若计数器异常（fly_7 的 1-7 文件计数器不单调/卡死、拟合出 876 Hz），退回电脑时钟 Time 列，
    # 并去掉同一毫秒的重复行（电脑时钟分辨率 1 ms）。
    rate_hz = float("nan")
    timebase = "counter"
    if len(ts) > 2 and np.all(np.diff(ts) > 0):
        b, a = np.polyfit(ts, pc_ms, 1)
        rate_hz = 1000.0 / b
        if not (100.0 < rate_hz < 400.0):
            rate_hz = float("nan")
            timebase = "pc_clock"
    else:
        timebase = "pc_clock"
    if timebase == "counter":
        t_fc_abs = (a + b * ts) / 1000.0
    else:
        keep = np.r_[True, np.diff(pc_ms) > 0]
        pc_ms, x = pc_ms[keep], x[keep]
        t_fc_abs = pc_ms / 1000.0
    # 电脑时钟原始值（未拟合）用来给粗偏移
    clock_offset = float(pc_ms[0] / 1000.0 - t_m_abs[0])

    # 手晃段互相关
    body = build_template({kk: read_trc(ROOT / "data/raw/20261214/mocap" / f"20261214-fly_{kk}-bird2_1214.trc")
                           for kk in (7, 9, 10, 11) if kk != k})
    omega = angular_speed(P, body, t_m_rel)
    gmag = np.sqrt((x[:, 2:5] ** 2).sum(axis=1))
    # 轻度高斯平滑（约 25 ms），压掉逐帧差分/陀螺噪声，让相关峰更稳；偏移精度不受影响
    from scipy.ndimage import gaussian_filter1d
    omega_s = gaussian_filter1d(omega, 3)
    gmag_s = gaussian_filter1d(gmag, 3)
    w0, w1 = args.window
    sel = (t_m_rel >= w0) & (t_m_rel <= w1)
    # 互相关在动捕时间轴上做：飞控信号按 (t_m_abs - offset) 取值
    offset, corr = estimate_offset(t_m_abs[sel], omega_s[sel], t_fc_abs, gmag_s, lo=-halfwidth, hi=halfwidth, dt=0.001)

    # 重采样飞控到动捕时间轴：飞控在动捕时间中的位置
    t_fc_mapped = t_fc_abs + offset - sod_s   # 变成“动捕文件起点后的秒数”
    fc_cols = [c for c in header[2:21]]
    aligned = pd.DataFrame({"frame": rep["frame"], "time_s": t_m_rel, "timestamp_ms": rep["timestamp_ms"]})
    for j in range(4):
        for ax_i, ax in enumerate("xyz"):
            aligned[f"{ax}{j+1}"] = P[:, j, ax_i]
    for ci, name in enumerate(fc_cols):
        aligned[name] = np.interp(t_m_rel, t_fc_mapped, x[:, ci], left=np.nan, right=np.nan)

    v = next_version(STAGE_DIR, f"fly_{k}_aligned_v{{v}}.csv")
    out_csv = STAGE_DIR / f"fly_{k}_aligned_v{v}.csv"
    aligned.to_csv(out_csv, index=False, encoding="utf-8-sig")

    report = dict(
        flight=k,
        repaired_input=rep_csv.name,
        fc_file=fc_path.name,
        fc_clock_offset_s=clock_offset,
        offset_corr_s=float(offset),
        corr_at_best=float(corr),
        corr_at_clock_only=float(estimate_offset(t_m_abs[sel], omega_s[sel], t_fc_abs, gmag_s, lo=0.0, hi=0.0, dt=0.001)[1]),
        window_s=[w0, w1],
        fc_counter_rate_hz=float(rate_hz) if np.isfinite(rate_hz) else None,
        fc_timebase=timebase,
        fc_span_mapped_s=[float(t_fc_mapped[0]), float(t_fc_mapped[-1])],
        mocap_span_s=[float(t_m_rel[0]), float(t_m_rel[-1])],
        n_rows=int(len(aligned)),
        n_fc_columns=len(fc_cols),
    )
    vr = next_version(REPORT_DIR, f"fly_{k}_align_report_v{{v}}.json")
    rep_path = REPORT_DIR / f"fly_{k}_align_report_v{vr}.json"
    rep_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("写出:", out_csv.relative_to(ROOT))
    print("写出:", rep_path.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
