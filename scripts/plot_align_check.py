"""阶段 2（对齐）出图：每个架次一张，上：手晃段 动捕角速度 vs 飞控陀螺仪（校正前/后），下：相关系数-偏移曲线。

输出：reports/align/fly_<k>_align_check.png
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from fwei.align import angular_speed  # noqa: E402
from fwei.config import load_config  # noqa: E402
from fwei.io.trc import read_trc  # noqa: E402
from fwei.repair import build_template  # noqa: E402
from run_align import read_fc  # noqa: E402

import datetime as dt
import pandas as pd

REPORT_DIR = ROOT / "reports" / "align"


def latest_report(k: int):
    fs = sorted(REPORT_DIR.glob(f"fly_{k}_align_report_v*.json"),
                key=lambda p: int(re.search(r"_v(\d+)\.json", p.name).group(1)))
    return json.loads(fs[-1].read_text(encoding="utf-8"))


def prepared(k: int):
    cfg = load_config()
    acfg = cfg.get("align", {})
    w0, w1 = acfg.get("window_s", [0.0, 10.0])
    vy = sorted(REPORT_DIR.glob(f"fly_{k}_align_report_v*.json"),
                key=lambda p: int(re.search(r"_v(\d+)\.json", p.name).group(1)))[-1]
    rep = json.loads(vy.read_text(encoding="utf-8"))
    kk = re.search(r"fly_(\d+)_", rep["repaired_input"]).group(1)
    rep_csv = ROOT / "data/processed/20261214/01_repair" / rep["repaired_input"]
    P = pd.read_csv(rep_csv)[[f"{ax}{j}" for j in range(1, 5) for ax in "xyz"]].to_numpy().reshape(-1, 4, 3)
    trc = read_trc(ROOT / f"data/raw/20261214/mocap/20261214-fly_{k}-bird2_1214.trc")
    sod = dt.datetime.fromtimestamp(trc.timestamp[0] / 1000.0)
    sod_s = sod.hour * 3600 + sod.minute * 60 + sod.second + sod.microsecond / 1e6
    t_rel = (trc.timestamp - trc.timestamp[0]) / 1000.0
    t_abs = sod_s + t_rel
    fc_path = ROOT / "data/raw/20261214/flight_controller" / rep["fc_file"]
    _, pc_ms, ts, x = read_fc(fc_path)
    if rep.get("fc_timebase") == "counter":
        b, a = np.polyfit(ts, pc_ms, 1)
        t_fc = (a + b * ts) / 1000.0
    else:
        keep = np.r_[True, np.diff(pc_ms) > 0]
        t_fc = pc_ms[keep] / 1000.0
        x = x[keep]
    body = build_template({q: read_trc(ROOT / f"data/raw/20261214/mocap/20261214-fly_{q}-bird2_1214.trc")
                           for q in (7, 9, 10, 11, 13) if q != k})
    omega = gaussian_filter1d(angular_speed(P, body, t_rel), 3)
    gmag = gaussian_filter1d(np.sqrt((x[:, 2:5] ** 2).sum(axis=1)), 3)
    return rep, t_rel, t_abs, t_fc, omega, gmag, w0, w1, float(acfg.get("search_halfwidth_s", 1.5))


def corr_curve(t_m, sig_m, t_f, sig_f, lo, hi, step=0.002):
    offs = np.arange(lo, hi + 1e-12, step)
    cs = []
    a = sig_m - sig_m.mean()
    for off in offs:
        y = np.interp(t_m - off, t_f, sig_f, left=np.nan, right=np.nan)
        ok = np.isfinite(y)
        if ok.sum() < 0.5 * len(t_m):
            cs.append(np.nan)
            continue
        b = y[ok] - y[ok].mean()
        aa = a[ok]
        cs.append(float(aa @ b / np.sqrt(np.sum(aa ** 2) * np.sum(b ** 2))))
    return offs, np.array(cs)


def draw(k: int):
    rep, t_rel, t_abs, t_fc, omega, gmag, w0, w1, hw = prepared(k)
    offset = float(rep["offset_corr_s"])
    sel = (t_rel >= w0) & (t_rel <= w1)
    tm, om = t_abs[sel], omega[sel]
    g_al = np.interp(tm - offset, t_fc, gmag)
    g_ck = np.interp(tm, t_fc, gmag)
    offs, cs = corr_curve(tm, om, t_fc, gmag, -hw, hw)
    x = t_rel[sel]
    nm = np.nanmax(om)
    ng = np.nanmax(np.r_[g_al, g_ck])

    fig, axs = plt.subplots(2, 1, figsize=(12, 6.2), gridspec_kw={"height_ratios": [2.2, 1]})
    ax = axs[0]
    ax.plot(x, g_ck / ng, color="0.65", lw=1.0, ls="--", label="飞控陀螺 |g|（未校正，仅电脑时钟）")
    ax.plot(x, g_al / ng, color="#d95f02", lw=1.2, label="飞控陀螺 |g|（按 offset 校正后）")
    ax.plot(x, om / nm, color="#1f5fbf", lw=1.2, label="动捕角速度 ω（刚体差分）")
    ax.set_ylabel("归一化幅值")
    ax.set_xlim(w0, w1)
    ax.set_title(f"fly_{k}   offset = {offset:+.3f} s   corr = {rep['corr_at_best']:.3f}   (仅时钟 corr = {rep['corr_at_clock_only']:.3f})")
    ax.legend(loc="upper right", fontsize=8, ncol=1, framealpha=.9)
    ax.grid(alpha=.3)

    ax = axs[1]
    ax.plot(offs, cs, color="#333", lw=1.2)
    best = rep["corr_at_best"]
    m = cs >= 0.9 * best
    ax.axvspan(offs[m].min(), offs[m].max(), color="#1f5fbf", alpha=.12)
    ax.axvline(offset, color="#d95f02", lw=1.2)
    ax.axvline(0, color="0.6", lw=.8, ls=":")
    ax.set_xlim(-hw, hw)
    ax.set_xlabel("offset / s  （飞控时刻 + offset = 动捕时刻）")
    ax.set_ylabel("相关系数")
    ax.set_ylim(min(0, np.nanmin(cs) - 0.05), 1.02)
    ax.grid(alpha=.3)
    ax.text(offset, best, f"  {offset:+.3f}", color="#d95f02", va="bottom", fontsize=9)
    plt.tight_layout()
    out = REPORT_DIR / f"fly_{k}_align_check.png"
    plt.savefig(out, dpi=110)
    plt.close(fig)
    print("写出:", out.relative_to(ROOT))


if __name__ == "__main__":
    for k in (7, 10, 11, 13):
        draw(k)
