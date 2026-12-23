#!/usr/bin/env python3
"""실물 평가 진행: 자리를 알려 주고, 시간을 재고, 사람이 입력한 결과를 적는다.

이 프로그램은 로봇을 움직이지 않는다. 로봇 동작은 사람이 따로 실행한다.
  python3 tools/eval_run.py --method rule       # 평가 (중간에 q, 다시 켜면 이어서)
  python3 tools/eval_run.py --report            # 결과만 보기
"""
import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ros2_ws" / "src" / "bedside_core"))

from bedside_core.config import load_config  # noqa: E402
from bedside_core.evaluation.trials import FAILURES, Trial, append, load, plan, summary  # noqa: E402


def report(trials: list) -> None:
    if not trials:
        print("기록이 없습니다.")
        return
    for method, s in summary(trials).items():
        lo, hi = s["range"]
        sec = f"{s['seconds']:.1f}초" if s["seconds"] is not None else "-"
        print(f"\n[{method}] 성공 {s['ok']}/{s['n']}  (95% 범위 {lo:.0%}~{hi:.0%})")
        print(f"  녹화에 없던 자리 {s['new_ok']}/{s['new_n']}, 위험 정지 {s['unsafe']}번, 성공 평균 {sec}")
        if s["failures"]:
            print("  실패:", ", ".join(f"{k} {v}" for k, v in s["failures"].items()))


def ask_result():
    """(성공, 실패 종류). 다시 하려면 None."""
    menu = "  ".join(f"{i}={name}" for i, name in enumerate(FAILURES, 1))
    while True:
        a = input(f"결과: o=성공  {menu}  r=다시 > ").strip().lower()
        if a == "o":
            return True, ""
        if a == "r":
            return None
        if a.isdigit() and 1 <= int(a) <= len(FAILURES):
            return False, FAILURES[int(a) - 1]
        print("다시 입력해 주세요.")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", help="rule, act-v1 처럼 비교할 이름")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--out", help="CSV 경로 (기본: tools/config/eval.yaml)")
    args = ap.parse_args(argv)
    cfg = load_config(ROOT / "tools" / "config" / "eval.yaml")["eval"]
    out = Path(args.out) if args.out else ROOT / cfg["out"]
    if args.report:
        report(load(out))
        return 0
    if not args.method:
        ap.error("--method가 필요합니다")
    todo = plan(cfg["positions"], cfg["repeat"], load(out), args.method)
    print(f"{args.method}: 남은 {len(todo)}번. 사람은 팔 범위 밖에서 비상정지를 잡고 있습니다.")
    try:
        i = 0
        while i < len(todo):
            pos = todo[i]
            if input(f"\n[{i + 1}/{len(todo)}] 자리 {pos}에 놓고 Enter, 로봇 실행 (q=끝) > ").strip() == "q":
                break
            start = time.monotonic()
            input("동작이 끝나면 Enter > ")
            seconds = round(time.monotonic() - start, 1)
            result = ask_result()
            if result is None:
                continue
            ok, failure = result
            if ok and seconds > cfg["limit_s"]:
                ok, failure = False, "시간초과"
                print(f"{seconds}초 → {cfg['limit_s']}초를 넘어 시간초과로 적습니다.")
            note = input("메모 (없으면 Enter) > ").strip()
            append(out, Trial(datetime.now().isoformat(timespec="seconds"), args.method, pos,
                              pos in cfg["new_positions"], ok, failure, seconds, note))
            i += 1
    except (EOFError, KeyboardInterrupt):
        print("\n중단했습니다. 적은 것은 남아 있습니다.")
    report(load(out))
    print(f"\n저장: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
