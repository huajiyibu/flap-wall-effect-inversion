"""环境与数据自检：依赖是否可导入、架次是否配对、门控结果如何。

运行：py -3.13 scripts/check_env.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fwei.gate import evaluate_gate          # noqa: E402
from fwei.io.trc import read_trc              # noqa: E402


def main() -> int:
    print(f"Python {sys.version.split()[0]}  ({sys.executable})")
    import matplotlib
    import numpy
    import pandas
    import scipy

    print("numpy", numpy.__version__, "| pandas", pandas.__version__, "| scipy", scipy.__version__,
          "| matplotlib", matplotlib.__version__)

    cfg = yaml.safe_load((ROOT / "config" / "flights.yaml").read_text(encoding="utf-8"))
    any_failed = False
    for session in cfg["sessions"]:
        mocap_dir = ROOT / session["mocap_dir"]
        fc_dir = ROOT / session["fc_dir"]
        prefix = session["fc_flight_prefix"]
        print(f"\n== 场次 {session['name']} ==")

        flights = sorted({int(p.name.split("fly_")[1].split("-")[0])
                          for p in mocap_dir.glob("*fly_*-bird*.trc")}, key=int)
        print(f"{'架次':>4s} {'动捕bird':>8s} {'动捕plane':>9s} {'飞控':>4s} {'帧数':>6s} "
              f"{'时长s':>6s} {'缺失帧':>6s} {'多帧段':>6s} {'最长段':>6s} {'最大断档':>8s}  门控")
        for k in flights:
            bird = list(mocap_dir.glob(f"*fly_{k}-bird*.trc"))
            plane = list(mocap_dir.glob(f"*fly_{k}-plane*.trc"))
            # 飞控文件名形如 "1-6悬停2号机-2026...csv"：前缀 + 架次号 + 非数字字符
            fc_k = session.get("fc_overrides", {}).get(k, k)
            fc = [p for p in fc_dir.glob("*.csv")
                  if re.match(rf"^{re.escape(prefix)}{fc_k}(?!\d)", p.name)]
            has = lambda xs: "有" if xs else "无"  # noqa: E731
            if not bird:
                print(f"{k:4d} {has(bird):>8s} {has(plane):>9s} {has(fc):>4s}  缺动捕 bird 文件，跳过")
                continue
            trc = read_trc(bird[0])
            g = evaluate_gate(trc, cfg["gates"])
            verdict = "通过" if g.passed else "不通过：" + "；".join(g.reasons)
            any_failed |= not g.passed
            print(f"{k:4d} {has(bird):>8s} {has(plane):>9s} {has(fc):>4s} {len(trc.frame):6d} "
                  f"{trc.time[-1]:6.1f} {g.missing_frame_ratio:6.1%} {g.run_missing_ratio:6.1%} "
                  f"{g.longest_run:6d} {g.max_gap_s:8.2f}  {verdict}")

    print("\n门控未通过的架次会在流水线中整条排除。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
