"""找出一个场次里的全部架次，并配对动捕 bird / plane 与飞控文件。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re


@dataclass
class FlightFiles:
    index: int                  # 架次号 k
    bird: Path                  # 动捕 *fly_k-bird*.trc
    plane: Path                 # 动捕 *fly_k-plane*.trc
    fc: Path | None             # 飞控 csv；没有则为 None


def _single(paths: list[Path]) -> Path:
    if len(paths) != 1:
        raise FileNotFoundError(f"期望恰好一个文件，实际找到 {len(paths)} 个：{[p.name for p in paths]}")
    return paths[0]


EXCLUDED_TAG = "_EXCLUDED"   # 文件名带此标记的架次已排除，不进入流水线


def find_flights(session: dict, root: Path) -> list[FlightFiles]:
    mocap_dir = root / session["mocap_dir"]
    fc_dir = root / session["fc_dir"]
    prefix = session["fc_flight_prefix"]
    overrides = session.get("fc_overrides", {})

    birds = sorted(p for p in mocap_dir.glob("*fly_*-bird*.trc")
                   if EXCLUDED_TAG not in p.name)
    out: list[FlightFiles] = []
    for bird in birds:
        k = int(bird.name.split("fly_")[1].split("-")[0])
        plane = _single(list(mocap_dir.glob(f"*fly_{k}-plane*.trc")))
        # 飞控文件名形如 "1-6悬停2号机-2026...csv"：前缀 + 架次号 + 非数字字符
        fc_k = overrides.get(k, k)
        fc = [p for p in fc_dir.glob("*.csv")
              if re.match(rf"^{re.escape(prefix)}{fc_k}(?!\d)", p.name)
              and EXCLUDED_TAG not in p.name]
        out.append(FlightFiles(k, bird, plane, fc[0] if fc else None))
    return sorted(out, key=lambda f: f.index)
