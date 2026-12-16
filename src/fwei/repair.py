"""用 4 球刚体模板补全缺失的小球坐标（不再使用线性插值/相邻平均）。"""

from __future__ import annotations

import numpy as np

from .rigid import fit_body, kabsch, reconstruct


def build_template(trcs: dict[int, object], exclude: int | None = None) -> np.ndarray:
    """用若干架次的完整帧标定同一个刚体模板（所有架次视为同一架飞机）。"""
    bodies = {}
    for k, trc in trcs.items():
        if k == exclude:
            continue
        P = trc.xyz
        ok = ~np.isnan(P).any(axis=(1, 2))
        bodies[k] = fit_body(P[ok])
    ref = bodies[next(iter(bodies))]
    acc = np.zeros((4, 3))
    for body in bodies.values():
        R, t = kabsch(body, ref)
        acc += body @ R.T + t
    return acc / len(bodies)


def repair_markers(P: np.ndarray, template: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """返回 (修复后的坐标, filled) ；filled (n, 4) 记录哪些球是补出来的。

    每帧用可见球（>=3 个）拟合姿态并重算缺失球。若可见球不足 3 个则报错，
    由上层决定补帧还是丢弃。
    """
    out = P.copy()
    filled = np.zeros(P.shape[:2], dtype=bool)
    for i in range(len(P)):
        present = [j for j in range(P.shape[1]) if not np.isnan(P[i, j]).any()]
        missing = [j for j in range(P.shape[1]) if j not in present]
        if not missing:
            continue
        if len(present) < 3:
            raise ValueError(f"frame {i}: only {len(present)} markers visible, cannot solve rigid pose")
        pred = reconstruct(template, P[i], present)
        for j in missing:
            out[i, j] = pred[j]
            filled[i, j] = True
    return out, filled
