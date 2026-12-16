"""环境与数据自检：依赖是否可导入、架次是否配对、门控结果如何。

运行：py -3.13 scripts/check_env.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fwei.config import load_config       # noqa: E402
from fwei.discovery import EXCLUDED_TAG, find_flights  # noqa: E402
from fwei.gate import evaluate_gate       # noqa: E402
from fwei.io.trc import read_trc          # noqa: E402


def yesno(flag) -> str:
    return "有" if flag else "无"


def main() -> int:
    print(f"Python {sys.version.split()[0]}  ({sys.executable})")
    import matplotlib
    import numpy
    import pandas
    import scipy

    print("numpy", numpy.__version__, "| pandas", pandas.__version__, "| scipy", scipy.__version__,
          "| matplotlib", matplotlib.__version__)

    cfg = load_config()
    for session in cfg["sessions"]:
        print(f"\n== 场次 {session['name']} ==")
        print(f"{'架次':>4s} {'动捕bird':>8s} {'动捕plane':>9s} {'飞控':>4s} {'帧数':>6s} "
              f"{'时长s':>6s} {'缺失帧':>6s} {'多帧段':>6s} {'最长段':>6s} {'最大断档':>8s}  门控")
        for f in find_flights(session, ROOT):
            trc = read_trc(f.bird)
            g = evaluate_gate(trc, cfg["gates"])
            verdict = "通过" if g.passed else "不通过：" + "；".join(g.reasons)
            print(f"{f.index:4d} {yesno(f.bird):>8s} {yesno(f.plane):>9s} {yesno(f.fc):>4s} "
                  f"{len(trc.frame):6d} {trc.time[-1]:6.1f} {g.missing_frame_ratio:6.1%} "
                  f"{g.run_missing_ratio:6.1%} {g.longest_run:6d} {g.max_gap_s:8.2f}  {verdict}")

        excluded = sorted(
            [p.name for p in (ROOT / session["mocap_dir"]).glob(f"*{EXCLUDED_TAG}*")]
            + [p.name for p in (ROOT / session["fc_dir"]).glob(f"*{EXCLUDED_TAG}*")])
        if excluded:
            print(f"\n已用文件名备注排除（含 {EXCLUDED_TAG}，不进入流水线）：{len(excluded)} 个文件")
            for name in excluded:
                print(f"    {name}")

    print("\n门控未通过的架次会在流水线中整条排除；已排除的架次改名为带 _EXCLUDED 后缀。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
