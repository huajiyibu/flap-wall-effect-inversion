"""高度 h：位置最低的小球中心到板面的距离，减去机体放在板面上时小球中心的离板高度。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fwei.board import Plane
from fwei.io.trc import TrcData


@dataclass
class HeightResult:
    frame: np.ndarray        # (n,) 帧号
    time: np.ndarray         # (n,) 文件内相对时间，s
    timestamp: np.ndarray    # (n,) 动捕电脑时间戳，epoch ms
    marker_dist: np.ndarray  # (n, 4) 每个小球中心到板面的距离，mm
    low_markers: list[int]   # 用来量高度的小球编号（从 0 开始）
    center: np.ndarray       # (n,) 这些小球中心到板面的平均距离，mm
    h: np.ndarray            # (n,) 高度，mm；所用小球全部缺失时为 NaN
    n_used: np.ndarray       # (n,) 该帧实际用到的小球数


def compute_height(trc: TrcData, plane: Plane, low_markers: list[int],
                   offset_mm: float) -> HeightResult:
    dist = plane.distance(trc.xyz)
    low = sorted(low_markers)
    sub = dist[:, low]
    n_used = (~np.isnan(sub)).sum(axis=1)
    center = np.full(len(dist), np.nan)
    ok = n_used > 0
    center[ok] = np.nansum(sub[ok], axis=1) / n_used[ok]
    return HeightResult(trc.frame, trc.time, trc.timestamp, dist, low, center,
                        center - offset_mm, n_used)


def lowest_markers(trc: TrcData, plane: Plane) -> list[int]:
    """按整段飞行的中位高度，由低到高排出小球编号。用于核对配置里的小球布局。"""
    median = np.nanmedian(plane.distance(trc.xyz), axis=0)
    return np.argsort(median).tolist()
