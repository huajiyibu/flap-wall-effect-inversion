"""动捕与飞控的时间对齐工具（只做时间对齐和重采样，硬解，不训练）。"""

from __future__ import annotations

import numpy as np

from .rigid import kabsch


def angular_speed(P: np.ndarray, template: np.ndarray, time: np.ndarray) -> np.ndarray:
    """由逐帧 4 球坐标（已补齐）和刚体模板算角速度模长，rad/s。P: (n, 4, 3)。"""
    n = len(P)
    R = np.empty((n, 3, 3))
    t = np.empty((n, 3))
    for i in range(n):
        R[i], t[i] = kabsch(template, P[i])
    # 逐帧用真实时间差（动捕丢帧时相邻帧间隔会大于 1/120 s，不能用中位数当定步长）
    dt = np.diff(time)
    w = np.zeros(n)
    for i in range(1, n):
        dR = R[i] @ R[i - 1].T
        c = np.clip((np.trace(dR) - 1) / 2, -1.0, 1.0)
        w[i] = np.arccos(c) / dt[i - 1] if dt[i - 1] > 0 else 0.0
    w[0] = w[1]
    return w


def estimate_offset(
    t_m: np.ndarray, sig_m: np.ndarray,
    t_f: np.ndarray, sig_f: np.ndarray,
    lo: float = -1.0, hi: float = 1.0, dt: float = 0.001,
) -> tuple[float, float]:
    """求时间偏移 offset，使 t_f + offset 与动捕时间 t_m 对齐（即事件在飞控里的时刻加 offset 等于动捕时刻）。

    两条信号（标量时间序列）在 t_f + offset = t_m 处应最相似：把飞控信号重采样到
    (t_m - offset) 上再与动捕信号求归一化相关，找相关峰。
    返回 (offset_s, corr)。
    """
    offsets = np.arange(lo, hi + 1e-12, dt)
    a = sig_m - np.nanmean(sig_m)
    den_a = np.sqrt(np.nansum(a * a))
    best_off, best_c = float("nan"), -2.0
    for off in offsets:
        y = np.interp(t_m - off, t_f, sig_f, left=np.nan, right=np.nan)
        ok = np.isfinite(y)
        if ok.sum() < 0.5 * len(t_m):
            continue
        b = y[ok] - y[ok].mean()
        aa = a[ok]
        den = np.sqrt(np.sum(aa * aa) * np.sum(b * b))
        c = float(aa @ b / den) if den > 0 else -2.0
        if c > best_c:
            best_c, best_off = c, float(off)
    return best_off, best_c
