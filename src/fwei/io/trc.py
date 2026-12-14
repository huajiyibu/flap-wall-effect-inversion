"""读取 Nokov 动捕导出的 .trc 文件。

文件结构（制表符分隔，各架次一致）：
  第 1 行  PathFileType ...
  第 2 行  DataRate CameraRate NumFrames NumMarkers Units ...      （字段名）
  第 3 行  120 120 <帧数> <小球数> mm ...                           （字段值）
  第 4 行  Frame# Time Timestamp Marker1 ... Marker4 [RCalc::Marker1 ... RCalc::Marker4]
  第 5 行  (空)(空)(空) X1 Y1 Z1 X2 Y2 Z2 ...
  第 6 行起  数据；缺失的小球坐标留空；末尾的空列可能被省略

fly_1 只有 4 个原始小球；fly_2 起每行还带 4 个 RCalc::Marker，
即 Nokov 软件按刚体拟合后的小球坐标（已由软件补全缺失）。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class TrcData:
    path: Path
    data_rate: float
    units: str
    frame: np.ndarray        # (n,) 帧号
    time: np.ndarray         # (n,) 文件内相对时间，s
    timestamp: np.ndarray    # (n,) 动捕电脑时间戳，epoch ms
    markers: list[str]       # (m,) 小球名称
    xyz: np.ndarray          # (n, m, 3) 原始坐标，mm；缺失为 NaN
    rb_xyz: np.ndarray | None  # (n, m, 3) Nokov 刚体拟合坐标；文件中没有则为 None


def _to_float(v: str) -> float:
    v = v.strip()
    return float(v) if v else np.nan


def _block(rows: list[list[str]], start: int, n_markers: int) -> np.ndarray:
    out = np.full((len(rows), n_markers, 3), np.nan)
    need = start + 3 * n_markers
    for i, r in enumerate(rows):
        if len(r) >= need:
            out[i] = [[_to_float(c) for c in r[start + 3 * j:start + 3 * j + 3]]
                      for j in range(n_markers)]
    return out


def read_trc(path: str | Path) -> TrcData:
    path = Path(path)
    with open(path, encoding="utf-8", errors="replace") as f:
        lines = f.read().splitlines()

    values = lines[2].split("\t")
    data_rate = float(values[0])
    n_markers = int(values[3])
    units = values[4].strip()
    names = [c.strip() for c in lines[3].split("\t")[3:]]
    markers = [n for n in names if n and not n.startswith("RCalc::")][:n_markers]
    has_rb = any(n.startswith("RCalc::") for n in names)

    rows = [ln.split("\t") for ln in lines[5:] if ln.strip()]
    n = len(rows)
    frame = np.array([float(r[0]) for r in rows])
    time = np.array([float(r[1]) for r in rows])
    timestamp = np.array([float(r[2]) for r in rows])
    xyz = _block(rows, 3, n_markers)
    rb_xyz = _block(rows, 3 + 3 * n_markers, n_markers) if has_rb else None
    return TrcData(path, data_rate, units, frame, time, timestamp, markers, xyz, rb_xyz)


def missing_by_frame(trc: TrcData) -> np.ndarray:
    """每个帧是否有任意一个小球缺失，返回布尔数组 (n,)。"""
    return np.isnan(trc.xyz).any(axis=(1, 2))


def missing_runs(trc: TrcData) -> list[int]:
    """连续缺失段的长度列表（单位：帧）。"""
    miss = missing_by_frame(trc)
    runs: list[int] = []
    length = 0
    for m in miss:
        if m:
            length += 1
        elif length:
            runs.append(length)
            length = 0
    if length:
        runs.append(length)
    return runs


def timestamp_gaps(trc: TrcData) -> np.ndarray:
    """相邻帧时间戳间隔，s。"""
    return np.diff(trc.timestamp) / 1000.0
