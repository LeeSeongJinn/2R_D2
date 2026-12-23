"""공중 리허설 — 명령을 받아 실제 경로를 그대로 따라가되 높이를 올리고 그리퍼·접촉은 하지 않는다.
  python tools/air_rehearsal.py --dz 100                 # 실제 로봇 (사람이 비상정지 옆에서)
  python tools/air_rehearsal.py --dry-run --dz 100 --cmd "빨간 컵 A에 놔"
로봇이 움직인다. 실행 전에 set_tool_tcp.py → preflight.py.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import load, parser  # noqa: E402

from leash_arm.pipeline import Pipeline  # noqa: E402
from leash_arm.rehearsal import install_air_rehearsal  # noqa: E402


def main(argv=None) -> int:
    ap = parser(__doc__)
    ap.add_argument("--dz", type=float, default=100.0, help="올릴 높이 (mm)")
    ap.add_argument("--cmd", help="명령 하나만 실행하고 끝내기")
    a = ap.parse_args(argv)
    cfg = load(a)
    p = Pipeline.mock(cfg, say=print) if a.dry_run else Pipeline(cfg, say=print)
    install_air_rehearsal(p, a.dz)
    print(f"공중 리허설: 모든 높이 +{a.dz:.0f}mm, 그리퍼·바닥 접촉 없음. 작업 공간에 사람이 없는지 확인하세요.")
    cmds = [a.cmd] if a.cmd else iter(lambda: input("🗣 ").strip(), "q")
    rc = 0
    for c in cmds:
        if not c:
            continue
        ep = p.handle(c)
        print(f"  ▶ {ep.decision.value} / 성공 {ep.success} / {ep.message}")
        rc = rc or (0 if ep.success is not False else 1)
    return rc


if __name__ == "__main__":
    sys.exit(main())
