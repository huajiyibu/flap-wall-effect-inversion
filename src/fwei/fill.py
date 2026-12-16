"""缺失小球坐标补全。

规则（来自 config/flights.yaml 的 gap_fill）：
  - 孤立单帧缺失：取前后相邻两帧坐标的平均
  - 连续多帧缺失：按前后两帧坐标线性插值
  - 缺失段在文件首尾（没有一侧邻居）：用另一侧最近的有效帧填充，并标记为 boundary
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class FillRecord:
    marker: int        # 小球编号，从 0 开始
    start: int         # 缺失段起始帧下标
    end: int           # 缺失段结束帧下标（含）
    kind: str          # single / run / boundary / empty
    t_start: float     # 缺失段起始时间，s
    t_end: float       # 缺失段结束时间，s

    @property
    def frames(self) -> int:
        return self.end - self.start + 1


@dataclass
class FillResult:
    xyz: np.ndarray        # (n, m, 3) 补全后的坐标
    filled_mask: np.ndarray  # (n, m) 该帧该球是否由补全得到
    records: list[FillRecord]


def fill_missing(xyz: np.ndarray, time: np.ndarray,
                 isolated: str = "neighbor_mean", run: str = "linear") -> FillResult:
    """按缺失段长度补全。xyz 缺失为 NaN；不会改动传入数组。"""
    if isolated != "neighbor_mean":
        raise ValueError(f"不支持的孤立帧补全方式：{isolated}")
    if run != "linear":
        raise ValueError(f"不支持的连续帧补全方式：{run}")

    out = np.array(xyz, dtype=float, copy=True)
    n, m, _ = out.shape
    filled = np.zeros((n, m), dtype=bool)
    records: list[FillRecord] = []

    for j in range(m):
        miss = np.isnan(out[:, j, :]).any(axis=1)
        i = 0
        while i < n:
            if not miss[i]:
                i += 1
                continue
            s = i
            while i + 1 < n and miss[i + 1]:
                i += 1
            e = i
            length = e - s + 1
            left = s - 1 if s > 0 else None
            right = e + 1 if e + 1 < n else None

            if left is None and right is None:
                kind = "empty"          # 整段全缺，无法补
            elif left is None or right is None:
                kind = "boundary"
                vals = out[left if left is not None else right, j]
                out[s:e + 1, j] = vals
                filled[s:e + 1, j] = True
            elif length == 1:
                kind = "single"
                out[s, j] = (out[left, j] + out[right, j]) / 2.0
                filled[s, j] = True
            else:
                kind = "run"
                idx = np.arange(s - left, e - left + 1, dtype=float)
                frac = idx / (right - left)
                out[s:e + 1, j] = (1 - frac)[:, None] * out[left, j] + frac[:, None] * out[right, j]
                filled[s:e + 1, j] = True

            records.append(FillRecord(j, s, e, kind, float(time[s]), float(time[e])))
            i += 1

    return FillResult(out, filled, records)
