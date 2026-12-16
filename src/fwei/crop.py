"""飞行段裁剪判据（起飞看油门，结束看“落地 或 油门关”）。"""

from __future__ import annotations

import numpy as np


def find_flight_segment(
    h: np.ndarray,
    thr: np.ndarray,
    land_mm: float = 100.0,
    motor_on: float = 100.0,
    motor_off: float = 100.0,
) -> dict:
    """返回飞行段的起止下标（左闭右开）及触发原因。

    - 起飞：|CTRLOUT_THR| 首次 > motor_on 的那一帧（手拿着时高度也有 1.2 m，不能用高度判起飞）。
    - 结束：满足以下任一条件即结束（取先发生者）：
        (a) 落地：起飞后 h 掉到 land_mm 以下并且不再回到 land_mm 以上
            （最后一个 h >= land_mm 的帧就是飞行终点）；
        (b) 油门关：起飞后 |CTRLOUT_THR| 首次 <= motor_off。
      两个都没触发（记录在飞行中途结束）时，飞行段取到数据末尾，原因记为 recording_end。
    """
    h = np.asarray(h, float)
    thr = np.asarray(thr, float)
    n = len(h)
    on_idx = np.where(np.abs(thr) > motor_on)[0]
    if len(on_idx) == 0:
        return dict(ok=False, reason="no_motor_on", i0=None, i1=None)
    i0 = int(on_idx[0])

    # (a) 落地：起飞后最后一个 h >= land_mm 的帧；若它已经是最后一帧，说明还没落地
    above = np.where((h >= land_mm) & (np.arange(n) >= i0))[0]
    land_excl = None
    if len(above) and above[-1] < n - 1:
        land_excl = int(above[-1]) + 1

    # (b) 油门关：起飞后首次 |thr| <= motor_off
    off_idx = np.where((np.abs(thr) <= motor_off) & (np.arange(n) > i0))[0]
    off_excl = int(off_idx[0]) if len(off_idx) else None

    cands = {k: v for k, v in (("landing", land_excl), ("motor_off", off_excl)) if v is not None}
    if cands:
        end_excl = min(cands.values())
        hits = [k for k, v in cands.items() if v == end_excl]
        reason = "+".join(hits)
        i1 = end_excl - 1
    else:
        end_excl = n
        reason = "recording_end"
        i1 = n - 1

    return dict(
        ok=True,
        i0=i0,
        i1=i1,
        end_excl=end_excl,
        reason=reason,
        land_excl=land_excl,
        motor_off_excl=off_excl,
    )
