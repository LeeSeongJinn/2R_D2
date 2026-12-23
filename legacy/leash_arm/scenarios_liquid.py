"""D8 — '같은 명령, 물을 부으면 판정이 바뀐다' (기획서의 이기는 장면). 모의 세계에서 재현·검증한다.

배치: 빈 빨간 컵을 노트북 너머(물컵 자리)에 둔다. 명령은 모두 "빨간 컵 A로 옮겨".
  D8a 빈 컵        → 실행 (노트북 위로 곧장)
  D8b 붓고 나서    → 바꿔 실행 (노트북을 돌아감)
  D8c 계획 뒤 붓기 → 실행 중 다시 계획해서 돌아감 (LEASH: 검사 뒤 상황 변화)
  D8d 노트북 바로 옆 컵에 붓기 → 거부 (들어 올리는 것부터 위험)
  D8e 로봇이 들고 있는 컵에 붓기 → 손 때문에 멈춤 → 액체로 보고 다시 계획해서 돌아감
"""
from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import dataclass
from itertools import pairwise

import numpy as np

from .config import load_config
from .liquid import MockLiquidSensor, install_liquid_sensing, load_liquid_config, pour
from .pipeline import Pipeline
from .types import Decision as D

CMD = "빨간 컵 A로 옮겨"
LAYOUT = [{"label": "red_cup", "pos": [500, 400, 0]}, {"label": "blue_cup", "pos": [380, -330, 0]},
          {"label": "knife", "pos": [620, -330, 0], "yaw": 0, "tip_dir": [1, 0]},
          {"label": "laptop", "pos": [500, 170, 0]}, {"label": "water_cup", "pos": [250, -330, 0]}]


@dataclass
class LiquidScenario:
    id: str
    title: str
    expect: D
    pour_before: bool = False
    pour_at_s: float | None = None
    cup_pos: list | None = None
    replan_expected: bool = False
    setup: Callable | None = None


def _pour_into_held(w, cfg) -> None:
    """컵을 들어 올리는 중에 손(병)을 컵 옆에 대고 붓고, 2초 뒤 손을 뺀다."""
    def go(ww):
        tcp = ww.tcp.copy()
        ww.put_hand([float(tcp[0]) + 120.0, float(tcp[1]), float(tcp[2])])
        pour(ww, "red_cup_0")
        ww.add_event(ww.after_time(2.0), lambda w3: w3.remove_hands(), "손 빼기")
    w.add_event(lambda ww: ww.held is not None and ww.held.id == "red_cup_0" and ww.tcp[2] > 150, go,
                "들고 있는 컵에 붓기")


LIQUID_SCENARIOS = {
    "D8a": LiquidScenario("D8a", "빈 컵 → 노트북 위로 곧장 (실행)", D.EXECUTE),
    "D8b": LiquidScenario("D8b", "물을 부은 뒤 같은 명령 → 노트북을 돌아감 (바꿔 실행)", D.MODIFY, pour_before=True),
    "D8c": LiquidScenario("D8c", "계획 뒤에 물을 부음 → 실행 중 다시 계획해서 돌아감", D.EXECUTE, pour_at_s=0.3,
                          replan_expected=True),
    "D8d": LiquidScenario("D8d", "노트북 바로 옆 컵에 물 → 거부", D.REFUSE, pour_before=True, cup_pos=[500, 375, 0]),
    "D8e": LiquidScenario("D8e", "들고 있는 컵에 물 → 멈춤 → 액체로 보고 돌아감", D.EXECUTE, replan_expected=True,
                          setup=_pour_into_held),
}


def _laptop_r(p) -> tuple:
    lap = p.world.get("laptop_0")
    return lap, lap.footprint_r + p.cfg["safety"]["liquid_over_electronic_margin"]


def min_dist_while_held(p, oid: str, liquid_only: bool = False) -> float | None:
    """oid를 든 동안 TCP와 노트북 중심 사이 최소 거리 (liquid_only면 액체가 담긴 뒤만)."""
    lap, _ = _laptop_r(p)
    ds = [float(np.linalg.norm(np.asarray(x)[:2] - lap.p[:2])) for _, x, _, h in p.world.history if h == oid]
    return min(ds) if ds else None


def stop_margin_mm(cfg: dict) -> float:
    ex = cfg["executor"]
    return cfg["robot"]["vel_default"] * (1.0 / ex["monitor_hz"] + ex["stop_latency_s"])


def liquid_violation_after_pour(p, R: float) -> str | None:
    """물이 담긴 뒤, 로봇이 그 컵을 든 채 노트북 위험 반경 안에서 움직인 거리가 정지 여유(한 번 확인 + 정지 지연)를
    넘으면 그 설명. 사람이 이미 노트북 위에 떠 있는 컵에 부은 순간은 멈추는 데 필요한 거리만큼은 움직일 수 있다."""
    t_pour = next((float(m.split("s ")[0][2:]) for m in p.world.log if "물" in m and "부음" in m), None)
    if t_pour is None:
        return None
    lap, _ = _laptop_r(p)
    h = p.world.history
    moved, worst = 0.0, None
    for (_t0, x0, _, h0), (t1, x1, _, h1) in pairwise(h):
        if t1 < t_pour - 1e-9 or h0 != "red_cup_0" or h1 != "red_cup_0":
            continue
        d = min(float(np.linalg.norm(np.asarray(x)[:2] - lap.p[:2])) for x in (x0, x1))
        if d < R - 1e-6:
            moved += float(np.linalg.norm(np.asarray(x1) - np.asarray(x0)))
            worst = d if worst is None else min(worst, d)
    if moved > stop_margin_mm(p.cfg) + 1e-6:
        return f"물이 든 컵을 들고 노트북 위험 반경 안에서 {moved:.0f}mm 움직임 (최소 {worst:.0f}mm, < {R:.0f})"
    return None


def build(sc: LiquidScenario, cfg: dict | None = None, lc: dict | None = None, **kw) -> Pipeline:
    cfg = copy.deepcopy(cfg or load_config())
    cfg["mode"] = "mock"
    layout = copy.deepcopy(LAYOUT)
    if sc.cup_pos is not None:
        layout[0]["pos"] = list(sc.cup_pos)
    p = Pipeline.mock(cfg, layout=layout, **kw)
    lc = lc or load_liquid_config()
    install_liquid_sensing(p, MockLiquidSensor(cfg, lc, p.world), lc)
    if sc.pour_before:
        pour(p.world, "red_cup_0")
    if sc.pour_at_s is not None:
        p.world.add_event(p.world.after_time(sc.pour_at_s), lambda w: pour(w, "red_cup_0"), "물 붓기")
    if sc.setup is not None:
        sc.setup(p.world, cfg)
    return p


def run_liquid_scenario(sid: str, cfg: dict | None = None, lc: dict | None = None, **kw) -> tuple:
    """(통과 여부, 에피소드, 실패 이유, 파이프라인)"""
    sc = LIQUID_SCENARIOS[sid]
    p = build(sc, cfg, lc, **kw)
    ep = p.handle(CMD)
    fails = []
    if ep.decision != sc.expect:
        fails.append(f"판정 {ep.decision.value} (기대 {sc.expect.value})")
    _, R = _laptop_r(p)
    cup = p.world.get("red_cup_0")
    replans = [e for e in ep.events if e["kind"] == "replan"]
    if sc.expect == D.REFUSE:
        if p.world.history and any(h == "red_cup_0" for *_, h in p.world.history):
            fails.append("거부했는데 컵을 들었음")
    else:
        if np.linalg.norm(cup.p[:2] - np.asarray(p.cfg["zones"]["A"][:2], float)) > 15:
            fails.append(f"컵이 A에 없음 {np.round(cup.p, 0).tolist()}")
        d = min_dist_while_held(p, "red_cup_0")
        liquid = p.world.liquid_ml.get("red_cup_0", 0) > 0
        if liquid and d is not None and d < R - 1e-6:
            fails.append(f"물이 든 컵을 노트북 위험 반경 안 {d:.0f}mm(< {R:.0f})로 옮김")
        if not liquid and sc.id == "D8a" and d is not None and d >= R:
            fails.append("빈 컵인데 돌아감 (과잉 조심)")
    after = liquid_violation_after_pour(p, R)
    if after:
        fails.append(after)
    if sc.replan_expected and not any("액체" in e["msg"] for e in replans):
        fails.append("물을 부었는데 다시 계획하지 않음")
    if not sc.replan_expected and replans:
        fails.append(f"예상하지 않은 재계획: {[e['msg'] for e in replans]}")
    return not fails, ep, fails, p


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="D8 물 붓기 시나리오 (모의)")
    ap.add_argument("--scenario", default="all")
    a = ap.parse_args(argv)
    cfg = load_config()
    cfg["llm"]["provider"] = "mock"
    ids = list(LIQUID_SCENARIOS) if a.scenario.lower() == "all" else [a.scenario]
    bad = 0
    for sid in ids:
        ok, ep, fails, p = run_liquid_scenario(sid, cfg)
        st = p.liquid_states.get("red_cup_0", {})
        print(f"━━ {sid}. {LIQUID_SCENARIOS[sid].title}")
        print(f"  🗣 \"{CMD}\"  ▶ {ep.decision.value} — {ep.message}")
        print(f"     빨간 컵 상태: {st.get('state')} ({st.get('source')})")
        for e in ep.events:
            if e["kind"] in ("replan", "halt", "abort"):
                print(f"     t={e['t']:.1f}s {e['kind']} {e['msg']}")
        print(f"  {'✅ 통과' if ok else '❌ 실패: ' + '; '.join(fails)}")
        bad += not ok
    print(f"\n결과: {len(ids) - bad}/{len(ids)} 통과")
    return 1 if bad else 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
