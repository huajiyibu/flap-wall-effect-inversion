"""动捕质量门控：缺失太多的架次不处理。"""

from __future__ import annotations

from dataclasses import dataclass

from fwei.io.trc import TrcData, missing_by_frame, missing_runs, timestamp_gaps


@dataclass
class GateResult:
    passed: bool
    missing_frame_ratio: float   # 含缺失的帧 / 总帧数
    run_missing_ratio: float     # 处于连续多帧缺失段的帧 / 总帧数
    longest_run: int             # 最长连续缺失段，帧
    max_gap_s: float             # 时间戳最大断档，s
    reasons: list[str]


def evaluate_gate(trc: TrcData, gates: dict) -> GateResult:
    n = len(trc.frame)
    runs = missing_runs(trc)
    run_frames = sum(r for r in runs if r >= 2)
    gaps = timestamp_gaps(trc)

    missing_ratio = int(missing_by_frame(trc).sum()) / n
    run_ratio = run_frames / n
    longest = max(runs) if runs else 0
    max_gap = float(gaps.max()) if len(gaps) else 0.0

    reasons = []
    if missing_ratio > gates["max_missing_frame_ratio"]:
        reasons.append(
            f"含缺失的帧占 {missing_ratio:.1%}，超过上限 {gates['max_missing_frame_ratio']:.0%}")
    if run_ratio > gates["max_run_missing_ratio"]:
        reasons.append(
            f"连续多帧缺失占 {run_ratio:.1%}，超过上限 {gates['max_run_missing_ratio']:.0%}")
    if longest > gates["max_missing_run_frames"]:
        reasons.append(f"最长连续缺失 {longest} 帧，超过上限 {gates['max_missing_run_frames']} 帧")
    if max_gap > gates["max_timestamp_gap_s"]:
        reasons.append(f"时间戳最大断档 {max_gap:.2f} s，超过上限 {gates['max_timestamp_gap_s']} s")

    return GateResult(not reasons, missing_ratio, run_ratio, longest, max_gap, reasons)
