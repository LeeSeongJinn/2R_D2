"""리허설 타이머 — 대본 구간마다 Enter로 끊어 시간을 재고, 데모 성공 여부와 실패 원인을 기록한다.
로봇에 명령을 보내지 않는다 (사람이 따로 데모를 진행하고, 이 창은 시계와 기록만 맡음).

  python tools/rehearsal.py                 # 리허설 1회 기록 → logs/rehearsals.jsonl
  python tools/rehearsal.py --skip D6       # 카메라 없이 (D6 빼고) — '완전 통과'로는 안 셈
  python tools/rehearsal.py --status        # 지금까지 기록과 연속 통과 횟수
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from leash_arm.config import ROOT
from leash_arm.hw.io import ConsoleIO
from leash_arm.rehearsal_log import (
    DEMO_IDS,
    append_run,
    load_runs,
    load_script,
    run_interactive,
    summary_line,
)

LOG = ROOT / "logs" / "rehearsals.jsonl"


def print_status(runs: list) -> None:
    for i, r in enumerate(runs, 1):
        mark = "✅" if r.get("passed") else "❌"
        extra = []
        if r.get("failed"):
            extra.append("실패 " + ",".join(r["failed"]))
        if r.get("skipped"):
            extra.append("뺌 " + ",".join(r["skipped"]))
        if r.get("substitutions"):
            extra.append("대체 " + ",".join(f"{a}→{b}" for a, b in r["substitutions"].items()))
        if not r.get("in_time"):
            extra.append("시간 초과")
        print(f"{i:2d}. {r.get('when', '?')} {mark} {r.get('total_s', 0):.0f}초  {' / '.join(extra)}")
    print(summary_line(runs))


def main(argv=None, io=None, log_path=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip", nargs="*", default=[], help="이번에 뺄 데모 (예: D6)")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--script", help="대본 파일 (기본 config/demo_script.yaml)")
    a = ap.parse_args(argv)
    log = log_path or LOG
    if a.status:
        print_status(load_runs(log))
        return 0
    bad = [d for d in a.skip if d.upper() not in DEMO_IDS]
    if bad:
        print(f"모르는 데모: {bad}")
        return 2
    script = load_script(a.script)
    run = run_interactive(script, io or ConsoleIO(), skip=tuple(d.upper() for d in a.skip))
    append_run(log, run)
    print(f"\n전체 {run['total_s']:.0f}초 (대본 {script['total_budget_s']}초) — "
          + ("완전 통과" if run["passed"] else "통과 아님"))
    print_status(load_runs(log))
    return 0 if run["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
