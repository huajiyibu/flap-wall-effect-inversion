"""刚体标定与反算的盲测（交叉验证）脚本。

输出到 reports/rigid_check/：
  geometry_by_flight.csv   各架次自己的刚体几何（球间距）与逐帧刚体残差
  cross_flight.csv         各架次几何与基准架次/全员平均模板的差异
  conditioning.csv         抠掉某个球时，其余三球的几何条件
  leave_one_out.csv        盲测：抠掉一个已知球，用其余三个球反算，与实测比较
  fly_08_gap.csv           fly_8 缺失帧：刚体反算 vs 软件补全 RCalc
  fly_08_gap.png           fly_8 缺口附近的 Marker1 轨迹对比
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fwei.io.trc import read_trc  # noqa: E402
from fwei.rigid import (  # noqa: E402
    fit_body,
    kabsch,
    leave_one_out_errors,
    reconstruct,
    rigid_frame_residual,
)

PAIRS = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
FLIGHTS = [7, 8, 9, 10, 11, 13]
REF = 10
OUT = ROOT / "reports" / "rigid_check"


def load(k: int):
    trc = read_trc(ROOT / "data/raw/20261214/mocap" / f"20261214-fly_{k}-bird2_1214.trc")
    P = trc.xyz
    ok = ~np.isnan(P).any(axis=(1, 2))
    return trc, P, ok


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    trcs, data, bodies = {}, {}, {}
    for k in FLIGHTS:
        trc, P, ok = load(k)
        trcs[k] = trc
        data[k] = (P, ok)
        bodies[k] = fit_body(P[ok])

    # ---------- 1. 每个架次自己的刚体几何 ----------
    geo_rows, coord_rows = [], []
    for k in FLIGHTS:
        P, ok = data[k]
        body = bodies[k]
        res = rigid_frame_residual(P[ok], body)
        d = {f"d{a+1}{c+1}": float(np.linalg.norm(body[a] - body[c])) for a, c in PAIRS}
        geo_rows.append(
            dict(
                flight=f"fly_{k}",
                complete_frames=int(ok.sum()),
                total_frames=len(P),
                rigid_rms_median=float(np.median(np.sqrt((res**2).mean(axis=1)))),
                rigid_rms_p95=float(np.percentile(np.sqrt((res**2).mean(axis=1)), 95)),
                rigid_rms_max=float(np.max(np.sqrt((res**2).mean(axis=1)))),
                **d,
            )
        )
        for j in range(4):
            coord_rows.append(dict(flight=f"fly_{k}", marker=j + 1, x=body[j, 0], y=body[j, 1], z=body[j, 2]))
    geo = pd.DataFrame(geo_rows)
    geo.to_csv(OUT / "geometry_by_flight.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(coord_rows).to_csv(OUT / "body_coords_raw.csv", index=False, encoding="utf-8-sig")

    # ---------- 2. 跨架次一致性 ----------
    ref = bodies[REF]
    cross_rows = []
    acc = np.zeros((4, 3))
    for k in FLIGHTS:
        R, t = kabsch(bodies[k], ref)
        acc += bodies[k] @ R.T + t
        err = bodies[k] @ R.T + t - ref
        cross_rows.append(
            dict(
                flight=f"fly_{k}",
                rms_vs_ref_mm=float(np.sqrt((err**2).mean())),
                max_vs_ref_mm=float(np.abs(err).max()),
            )
        )
    pooled = acc / len(FLIGHTS)
    print("=== 1. 各架次刚体几何（球间距 mm）与逐帧拟合残差 ===")
    cols = ["flight", "complete_frames", "rigid_rms_median", "rigid_rms_p95", "rigid_rms_max"] + [
        f"d{a+1}{c+1}" for a, c in PAIRS
    ]
    print(geo[cols].round(2).to_string(index=False))
    # 跨架次球间距离散度
    print("\n球间距跨架次离散度 (std, mm):", {f"d{a+1}{c+1}": round(float(geo[f"d{a+1}{c+1}"].std()), 2) for a, c in PAIRS})
    print("\n=== 2. 各架次几何相对 fly_10 的差异 ===")
    pd.DataFrame(cross_rows).to_csv(OUT / "cross_flight.csv", index=False, encoding="utf-8-sig")
    print(pd.DataFrame(cross_rows).round(2).to_string(index=False))

    # ---------- 3. 条件诊断 ----------
    cond_rows = []
    for j in range(4):
        vis = [q for q in range(4) if q != j]
        tri = pooled[vis]
        nrm = np.cross(tri[1] - tri[0], tri[2] - tri[0])
        area = 0.5 * np.linalg.norm(nrm)
        nrm = nrm / np.linalg.norm(nrm)
        sides = [np.linalg.norm(tri[a] - tri[b]) for a, b in [(0, 1), (0, 2), (1, 2)]]
        hmin = 2 * area / max(sides)
        off = abs(float(np.dot(pooled[j] - tri[0], nrm)))
        cond_rows.append(
            dict(
                held_out_marker=j + 1,
                other_triangle_area_mm2=area,
                other_triangle_min_altitude_mm=hmin,
                held_out_offset_from_plane_mm=off,
                offset_over_min_altitude=off / hmin,
            )
        )
    cond = pd.DataFrame(cond_rows)
    cond.to_csv(OUT / "conditioning.csv", index=False, encoding="utf-8-sig")
    print("\n=== 3. 抠掉某个球时其余三球的条件（越扁/越近共线越不利） ===")
    print(cond.round(2).to_string(index=False))

    # ---------- 4. 盲测：留一球 ----------
    rows = []
    for k in FLIGHTS:
        P, ok = data[k]
        # 模板 A：本架次自己的几何；模板 B：其它 5 个架次平均（完全没看过本架次）
        acc_o = np.zeros((4, 3))
        for q in FLIGHTS:
            if q == k:
                continue
            R, t = kabsch(bodies[q], ref)
            acc_o += bodies[q] @ R.T + t
        tpl_other = acc_o / (len(FLIGHTS) - 1)
        for tname, tpl in (("own", bodies[k]), ("others", tpl_other)):
            E = leave_one_out_errors(P, tpl, ok)
            for j in range(4):
                e = E[:, j]
                e = e[np.isfinite(e)]
                rows.append(
                    dict(
                        flight=f"fly_{k}",
                        held_out_marker=j + 1,
                        template=tname,
                        n=int(len(e)),
                        median_mm=float(np.median(e)),
                        p95_mm=float(np.percentile(e, 95)),
                        p99_mm=float(np.percentile(e, 99)),
                        max_mm=float(e.max()),
                        over_5mm=int((e > 5).sum()),
                        over_15mm=int((e > 15).sum()),
                    )
                )
    loo = pd.DataFrame(rows)
    loo.to_csv(OUT / "leave_one_out.csv", index=False, encoding="utf-8-sig")
    print("\n=== 4. 盲测：抠掉已知球，用其余 3 球反算的 3D 位置误差 (mm) ===")
    show = loo[loo.template == "others"].drop(columns=["template"])
    print(show.round(2).to_string(index=False))
    print("\n模板用本架次自身几何的全架次中位数:")
    print(
        loo[loo.template == "own"]
        .groupby("held_out_marker")[["median_mm", "p95_mm"]]
        .median()
        .round(2)
        .to_string()
    )

    # ---------- 5. fly_8 缺口专项 ----------
    trc = trcs[8]
    P, ok = data[8]
    rb = trc.rb_xyz
    k = 8
    acc_o = np.zeros((4, 3))
    for q in FLIGHTS:
        if q == k:
            continue
        R, t = kabsch(bodies[q], ref)
        acc_o += bodies[q] @ R.T + t
    tpl8 = acc_o / (len(FLIGHTS) - 1)
    miss_idx = np.where(~ok)[0]
    gap_rows = []
    for i in miss_idx:
        present = [q for q in range(4) if not np.isnan(P[i, q]).any()]
        if len(present) < 3:
            continue
        pred = reconstruct(tpl8, P[i], present)
        for j in range(4):
            if j in present:
                continue
            gap_rows.append(
                dict(
                    flight="fly_8",
                    frame=int(trc.frame[i]),
                    index=int(i),
                    time_s=float(trc.time[i]),
                    missing_marker=j + 1,
                    predict_x=pred[j, 0],
                    predict_y=pred[j, 1],
                    predict_z=pred[j, 2],
                    rcalc_x=rb[i, j, 0],
                    rcalc_y=rb[i, j, 1],
                    rcalc_z=rb[i, j, 2],
                    diff_vs_rcalc_mm=float(np.linalg.norm(pred[j] - rb[i, j])),
                    visible_residual_max_mm=float(
                        max(np.linalg.norm(pred[q] - P[i, q]) for q in present)
                    ),
                )
            )
    gap = pd.DataFrame(gap_rows)
    gap.to_csv(OUT / "fly_08_gap.csv", index=False, encoding="utf-8-sig")
    print("\n=== 5. fly_8 缺失帧：刚体反算（不含 fly_8 的模板） vs Nokov RCalc ===")
    print(
        gap[
            ["frame", "time_s", "missing_marker", "predict_x", "predict_y", "predict_z",
             "rcalc_x", "rcalc_y", "rcalc_z", "diff_vs_rcalc_mm", "visible_residual_max_mm"]
        ]
        .round(2)
        .to_string(index=False)
    )

    # 图：fly_8 缺口附近 Marker1 三分量
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        sel = np.arange(55, 86)
        t = trc.time[sel]
        pred1 = np.full((len(sel), 3), np.nan)
        for r, i in enumerate(sel):
            present = [q for q in range(4) if not np.isnan(P[i, q]).any()]
            if len(present) == 4:
                R, tv = kabsch(tpl8, P[i])
                pred1[r] = P[i, 0]
            elif len(present) == 3:
                pred1[r] = reconstruct(tpl8, P[i], present)[0]
            else:
                pred1[r] = reconstruct(tpl8, P[i], present)[0]
        fig, axs = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
        for ax, jn, comp in zip(axs, range(3), "xyz"):
            ax.plot(t, rb[sel, 0, jn], "k-", lw=1.4, label="Nokov RCalc")
            ax.plot(t, P[sel, 0, jn], "o", ms=4, color="tab:blue", label="measured")
            miss = np.isnan(P[sel, 0, jn])
            ax.plot(t[miss], pred1[miss, jn], "x", ms=9, mew=2, color="tab:red", label="rigid 3-point")
            ax.set_ylabel(f"{comp} (mm)")
            ax.grid(alpha=0.3)
        axs[0].legend(loc="best", fontsize=8)
        axs[-1].set_xlabel("time from file start (s)")
        axs[0].set_title("fly_8 Marker1 around the 3-frame gap (frames 69-71)")
        fig.tight_layout()
        fig.savefig(OUT / "fly_08_gap.png", dpi=110)
        plt.close(fig)
    except Exception as e:  # pragma: no cover
        print("figure skipped:", e)

    # 控制在其他架次缺失时的预期误差：可见球速度
    print("\n输出目录:", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
