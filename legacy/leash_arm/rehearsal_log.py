"""리허설 기록 — 대본(config/demo_script.yaml) 구간마다 시간을 재고, D1~D7 성공 여부를 남긴다.

완료 기준(DEV_PLAN S9): 리허설 3회 연속, 대본 시간 안에 D1~D7 성공. 실패하면 원인과 수정을 기록.
순수 계산(evaluate·streak)과 입출력(run_interactive)을 나눠 둔다.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import yaml

from .config import ROOT

DEMO_IDS = ("D1", "D2", "D3", "D4", "D5", "D6", "D7")


def load_script(path: str | None = None) -> dict:
    with open(path or ROOT / "config" / "demo_script.yaml", encoding="utf-8") as f:
        s = yaml.safe_load(f)
    total = sum(seg["budget_s"] for seg in s["segments"])
    if total != s["total_budget_s"]:
        raise ValueError(f"구간 시간 합 {total}초가 total_budget_s {s['total_budget_s']}초와 다릅니다")
    for seg in s["segments"]:
        bad = [d for d in seg.get("demos", []) + ([seg["spare"]] if seg.get("spare") else []) if d not in DEMO_IDS]
        if bad:
            raise ValueError(f"{seg['id']}: 모르는 데모 {bad}")
    return s


def planned_demos(script: dict, skip: tuple = ()) -> list:
    return [d for seg in script["segments"] for d in seg.get("demos", []) if d not in skip]


def evaluate(script: dict, seconds: dict, results: dict, skip: tuple = (), substitutions: dict | None = None) -> dict:
    """seconds: 구간 id → 걸린 초. results: 데모 id → True/False.
    skip: 이번 리허설에서 일부러 뺀 데모 (예: 카메라 없어 D6). substitutions: {원래: 대신 한 것}."""
    subs = substitutions or {}
    segs = []
    for seg in script["segments"]:
        t = float(seconds.get(seg["id"], 0.0))
        segs.append({"id": seg["id"], "budget_s": seg["budget_s"], "actual_s": round(t, 1),
                     "over_s": round(max(0.0, t - seg["budget_s"]), 1)})
    total = round(sum(s["actual_s"] for s in segs), 1)
    need = planned_demos(script, skip)
    missing = [d for d in need if subs.get(d, d) not in results]
    failed = [d for d in need if results.get(subs.get(d, d)) is False]
    in_time = total <= script["total_budget_s"] + script["tolerance_s"]
    return {"segments": segs, "total_s": total, "in_time": in_time, "failed": failed, "missing": missing,
            "skipped": list(skip), "substitutions": subs,
            "passed": in_time and not failed and not missing and not skip and not subs}


def streak(runs: list) -> int:
    """가장 최근부터 연속으로 '완전 통과'한 횟수. 뺀 데모·대체가 있으면 완전 통과가 아니다."""
    n = 0
    for r in reversed(runs):
        if not r.get("passed"):
            break
        n += 1
    return n


def load_runs(path) -> list:
    p = Path(path)
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


def append_run(path, run: dict) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps(run, ensure_ascii=False) + "\n")


def run_interactive(script: dict, io, clock=time.monotonic, skip: tuple = ()) -> dict:
    """구간마다 Enter로 끊고, 끝나면 데모마다 성공 여부·실패 원인을 묻는다."""
    io.say(f"대본 {script['total_budget_s']}초, 구간 {len(script['segments'])}개. 발표자가 말을 시작할 때 Enter.")
    io.ask("시작하면 Enter")
    seconds, t0 = {}, clock()
    for seg in script["segments"]:
        demos = [d for d in seg.get("demos", []) if d not in skip]
        io.say(f"[{seg['start']}] {seg['id']} ({seg['budget_s']}초) {' → '.join(demos)}")
        io.ask("  이 구간이 끝나면 Enter")
        t1 = clock()
        seconds[seg["id"]] = t1 - t0
        over = seconds[seg["id"]] - seg["budget_s"]
        io.say(f"    {seconds[seg['id']]:.1f}초" + (f"  ⚠ {over:.0f}초 초과" if over > 0 else ""))
        t0 = t1
    results, notes, subs = {}, {}, {}
    for seg in script["segments"]:
        for d in seg.get("demos", []):
            if d in skip:
                continue
            ans = io.ask(f"{d} 성공? (y / n / 대체한 데모 이름 예: D5)").strip()
            if ans.upper() in DEMO_IDS and ans.upper() != d:
                subs[d] = ans.upper()
                ok = io.ask(f"  {ans.upper()} 성공? (y/n)").strip().lower() in ("y", "yes", "네", "ㅇ")
                results[ans.upper()] = ok
            else:
                ok = ans.lower() in ("y", "yes", "네", "ㅇ")
                results[d] = ok
            if not ok or d in subs:
                notes[d] = {"원인": io.ask(f"  {d} 실패·대체 원인"), "수정": io.ask(f"  {d} 고친 것 (아직이면 Enter)")}
    run = evaluate(script, seconds, results, skip, subs)
    run.update({"when": time.strftime("%Y-%m-%d %H:%M"), "results": results, "notes": notes,
                "memo": io.ask("메모 (Enter로 생략)")})
    return run


def summary_line(runs: list, need: int = 3) -> str:
    s = streak(runs)
    if s >= need:
        return f"✅ {s}회 연속 완전 통과 — S9 완료 기준 충족"
    return f"연속 완전 통과 {s}/{need}회 (총 {len(runs)}회 기록)"
