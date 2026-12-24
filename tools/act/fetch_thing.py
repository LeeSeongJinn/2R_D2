"""병·컵·충전기·에어팟을 집어 건네는 순서(fetch)와 되돌리는 순서(put_back). 집기가 빈손이면 홈으로 돌아와 다시 재고 한 번 더 한다. 그래도 안 되면 직원에게 알린다.
fetch_server.py가 쓴다. 이 파일만으로는 아무것도 움직이지 않는다 (팔은 Station에 들어 있는 것).

다시 하는 것은 "아무것도 건드리지 않은 실패"(side_pick.Miss: 못 재었다, 빈손, 모델이 헤맸다)뿐이다. 부딪힘, 정지 명령, 놓쳐서 떨어뜨린 것은 다시 하지 않고 그 자리에 선다.
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import record_pick as rp  # noqa: E402
import spot as sp  # noqa: E402
from bedside_core.korean import josa  # noqa: E402
from bedside_robot import put_back as way, side_pick, top_pick  # noqa: E402
from bedside_robot.give import Straight, give, slow_cfg  # noqa: E402
from bedside_robot.side_give import Sideways  # noqa: E402

CALL = "직원을 불러 주세요"


def near_people(cfg: dict, act: dict) -> dict:
    """사람에게 건네는 일에 쓰는 설정. side.yaml의 낮은 곳 힘 한계 40N은 '근처에 사람이 없을 때만'이라는 결정이므로 act.yaml 값(8N)으로 되돌린다."""
    cfg["force"]["down"] = min(cfg["force"]["down"], act["force"]["down"])
    return cfg


def _measure(st, watch, looks: int) -> tuple:
    """((자리, 길), "") 또는 (None, 이유). 흔들려서 못 잰 것은 looks번까지 다시 본다."""
    why = ""
    for _ in range(looks):
        if watch():
            return None, watch()
        try:
            return st.measure(), ""
        except (sp.NotYet, side_pick.NoWay, RuntimeError) as e:
            why = str(e)
        time.sleep(st.cfg["loop"]["settle_s"])
    return None, why


def _grab(st, watch, say, state, tries: int, looks: int, ready, note) -> tuple:
    """재고, 갈 수 있는지 보고, 가서 집어 올린다. (든 채로 선 SideRun, None) 또는 (None, (결과, 글)).
    ready(자리, 길): 집은 다음 할 일까지 되는지. 안 되면 이유. note(자리, 테이블): 처음 움직이기 바로 전에 한 번."""
    name, why = st.thing["name"], ""
    for k in range(tries):
        got, why = _measure(st, watch, looks)
        if watch():
            return None, ("refused" if not k else "missed", watch())
        if not got:
            if k:
                break
            return None, ("refused", why)
        spot, plan = got
        bad = ready(spot, plan)
        if bad:
            return None, ("refused" if not k else "missed", bad)
        if not k:
            note(spot, st.scene)
        say(f"{josa(name, '을를')} 찾았어요. {'다시 ' if k else ''}가지러 가요")
        run = st.runner(spot, plan, watch=watch, say=say, before=lambda text: "")
        why = run.pick()
        if not why:
            return run, None
        if not isinstance(run.why, side_pick.Miss) or run.lost:
            return None, ("halted", f"집다가 멈춤: {why}. {CALL}")
        state("returning")
        back = run.leave()
        if back:
            return None, ("halted", f"{why}. 돌아오다가 멈춤: {back}. {CALL}")
        state("working")
        say(f"못 집었어요 ({why})" + (". 다시 재고 한 번 더 해 볼게요" if k + 1 < tries else ""))
    return None, ("missed", f"{josa(name, '을를')} {tries}번 시도했지만 집지 못했어요 ({why}). {CALL}")


def fetch(st: "rp.Station", watch, say, state, tries: int = 2, looks: int = 3, waiting=lambda: None, clear=lambda: "", note=lambda spot, scene: None) -> tuple:
    """(결과, 글). 결과: handed 건넴 / refused 출발 안 함 / missed 못 집고 홈에 있음 (직원 알림) / halted 그 자리에 섬 (직원 알림)."""
    hand = Straight() if st.kind is top_pick else Sideways()

    def ready(spot, plan) -> str:
        slow = slow_cfg(st.cfg)                    # 잴 때 함께 본 옆 물건들(cfg["others"])까지 들어 있다
        hand.held = side_pick.held_by(plan, spot, st.thing, st.links)
        bad = hand.ready(slow) or hand.lifted(plan, slow)
        return f"집어도 건네줄 수 없는 자리예요: {bad}" if bad else ""

    run, out = _grab(st, watch, say, state, tries, looks, ready, note)
    if out:
        return out
    hand.held = run.load
    state("handover")
    r = give(st.arm, st.cfg, watch, say, waiting, hand, clear)
    return ("handed", r.reason) if r.ok else ("halted", f"{r.reason} (단계: {r.stage}{', 놓음' if r.released else ''}). {CALL}")


def put_back(st: "rp.Station", goal: "side_pick.Spot", watch, say, state, tries: int = 2, looks: int = 3, note=lambda spot, scene: None) -> tuple:
    """물건이 지금 놓인 자리에서 집어 goal(건네기 전에 있던 자리)에 돌려놓는다. (결과, 글).
    결과: returned 돌려놓음 / already 이미 제자리 / refused 출발 안 함 / missed 집지 못했거나 옮길 길이 없어 집은 자리에 도로 두고 홈에 있음 / halted 그 자리에 섬."""
    name, near = st.thing["name"], st.cfg["fetch"]["undo"]["near"]
    here = []

    def ready(spot, plan) -> str:
        if np.hypot(spot.x - goal.x, spot.y - goal.y) < near:
            here.append(1)
            return f"{josa(name, '이가')} 이미 제자리에 있어요"
        block = way.blocked(goal, st.thing, st.cfg)
        if block:
            return f"원래 자리에 {josa(block, '이가')} 있어요"
        if st.beside(goal):
            return "원래 자리에 손이나 모르는 물건이 있어요. 비켜 주세요"
        try:
            way.plan(plan.legs["up"][-1], plan.tilt, goal, st.thing, slow_cfg(st.cfg), side_pick.held_by(plan, spot, st.thing, st.links))
        except side_pick.NoWay as e:
            return f"원래 자리로 옮길 길이 없어요: {e}"
        return ""

    run, out = _grab(st, watch, say, state, tries, looks, ready, note)
    if out:
        return ("already", out[1]) if here else out
    slow = slow_cfg(st.cfg)
    try:                                            # 가까이에서 다시 재어 잡은 자세로 길을 새로 만든다
        path, plan = way.plan(st.arm.joints(), run.p.tilt, goal, st.thing, slow, run.load)
    except side_pick.NoWay as e:
        state("returning")
        back = run.leave()
        return ("halted", f"{e}. 도로 내려놓다가 멈춤: {back}. {CALL}") if back else ("missed", f"원래 자리로 옮길 길이 없어 도로 내려놓았어요: {e}")
    state("returning")
    say(f"{josa(name, '을를')} 원래 자리로 옮겨요")
    run.c, run.force0 = slow, np.asarray(st.arm.force(), float)
    why = run.then(lambda: run._go(path, "원래 자리로 옮기기"))
    if why:
        return "halted", f"옮기다가 멈춤: {why}. {CALL}"
    run.c, run.p, run.spot, run.post = st.cfg, plan, goal, side_pick.post_of(goal, st.thing)
    why = run.leave()
    if why:
        return "halted", f"내려놓다가 멈춤: {why}. {CALL}"
    try:                                            # 끝난 뒤 다시 본다. 못 봐도 일은 끝났다
        s = st.look()
    except (sp.NotYet, RuntimeError) as e:
        return "returned", f"제자리에 돌려놓았어요 (자리는 확인하지 못함: {e})"
    off = float(np.hypot(s.x - goal.x, s.y - goal.y))
    if off > near:
        return "missed", f"{josa(name, '이가')} 원래 자리에서 {off * 100:.0f}cm 떨어져 있어요. {CALL}"
    return "returned", f"제자리에 돌려놓았어요 (차이 {off * 1000:.0f}mm)"
