"""刚体（4 个小球）几何标定与缺失小球的反算。

硬解，不用机器学习：
- 刚体几何：广义 Procrustes。把各帧的 4 个球对齐到同一个模板，迭代取平均。
- 反算缺失球：已知 k>=3 个球时，用 Kabsch 求唯一的最优旋转 R（det=+1）和平移 t，
  再由模板推出其余球的位置。
"""

from __future__ import annotations

import numpy as np


def kabsch(P: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """求旋转 R、平移 t，使 P @ R.T + t 最接近 Q（P、Q 均为 (k, 3)）。

    R 取 det=+1（纯旋转，不允许镜像），这是刚体姿态的唯一解。
    """
    pc = P.mean(axis=0)
    qc = Q.mean(axis=0)
    H = (P - pc).T @ (Q - qc)
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T)) or 1.0
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    t = qc - R @ pc
    return R, t


def fit_body(P: np.ndarray, iters: int = 10) -> np.ndarray:
    """由若干完整帧 P (n, m, 3) 估计刚体模板 body (m, 3)（任意参考坐标系）。"""
    body = np.asarray(P[0], dtype=float).copy()
    for _ in range(iters):
        acc = np.zeros_like(body)
        for frame in P:
            R, t = kabsch(body, frame)
            acc += (frame - t) @ R
        body = acc / len(P)
    return body


def reconstruct(body: np.ndarray, observed: np.ndarray, present: list[int]) -> np.ndarray:
    """用 present 里可见的小球观测 observed (k,3)，反算全部 m 个球的位置。"""
    R, t = kabsch(body[present], observed[present])
    return body @ R.T + t


def leave_one_out_errors(
    P: np.ndarray, body: np.ndarray, mask: np.ndarray | None = None
) -> np.ndarray:
    """逐帧抠掉一个球、用其余球反算，返回 (n, m) 误差（mm）；无法评估的为 NaN。

    P: (n, m, 3) 原始坐标；mask: (bool, n) 只评估 True 的帧。
    """
    n, m, _ = P.shape
    out = np.full((n, m), np.nan)
    for i in range(n):
        if mask is not None and not mask[i]:
            continue
        if np.isnan(P[i]).any():
            continue
        for j in range(m):
            present = [q for q in range(m) if q != j]
            pred = reconstruct(body, P[i], present)
            out[i, j] = np.linalg.norm(pred[j] - P[i, j])
    return out


def rigid_frame_residual(P: np.ndarray, body: np.ndarray) -> np.ndarray:
    """逐帧对完整帧做 4 点刚体拟合，返回 (n, m) 每个球偏离模板的距离，mm。"""
    n, m, _ = P.shape
    out = np.full((n, m), np.nan)
    for i in range(n):
        if np.isnan(P[i]).any():
            continue
        R, t = kabsch(body, P[i])
        out[i] = np.linalg.norm(body @ R.T + t - P[i], axis=1)
    return out
