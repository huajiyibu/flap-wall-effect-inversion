"""板面：由动捕打在板面上的静止点拟合平面，并计算机体到板面的有向距离。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Plane:
    origin: np.ndarray    # (3,) 板面上的一点（参与拟合的点的中心）
    normal: np.ndarray    # (3,) 单位法向量，朝上（与动捕 +Z 同向）
    rms_mm: float         # 拟合残差的均方根，mm

    @classmethod
    def fit(cls, points: np.ndarray) -> "Plane":
        """points: (k, 3)，至少 3 个不共线的点。"""
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or points.shape[1] != 3 or len(points) < 3:
            raise ValueError(f"拟合平面至少需要 3 个三维点，收到形状 {points.shape}")
        origin = points.mean(axis=0)
        _, _, vt = np.linalg.svd(points - origin)
        normal = vt[-1]
        if normal[2] < 0:
            normal = -normal
        plane = cls(origin, normal, 0.0)
        plane.rms_mm = float(np.sqrt(np.mean(plane.distance(points) ** 2)))
        return plane

    def distance(self, pts: np.ndarray) -> np.ndarray:
        """pts: (..., 3) -> (...,) 各点到板面的有向距离，mm；板面上方为正。缺失点为 NaN。"""
        pts = np.asarray(pts, dtype=float)
        d = pts - self.origin
        return d @ self.normal
