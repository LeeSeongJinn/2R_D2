"""병·컵·충전기을 집어 건네는 순서(fetch), 되돌리는 순서(put_back), 휴지 상자를 밀어 옮기는 순서(slide), 충전기 어댑터를 꽂는 순서(plug_in). 집기가 빈손이면 홈으로 돌아와 다시 재고 한 번 더 한다. 그래도 안 되면 직원에게 알린다.
fetch_server.py가 쓴다. 이 파일만으로는 아무것도 움직이지 않는다 (팔은 Station에 들어 있는 것).

다시 하는 것은 "아무것도 건드리지 않은 실패"(side_pick.Miss: 못 재었다, 빈손, 모델이 헤맸다)뿐이다. 부딪힘, 정지 명령, 놓쳐서 떨어뜨린 것은 다시 하지 않고 그 자리에 선다.
"""
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import record_pick as rp  # noqa: E402
import spot as sp  # noqa: E402
from bedside_core.config import config_path, load_config  # noqa: E402
from bedside_core.korean import josa  # noqa: E402
from bedside_robot import plug, push, put_back as way, side_pick, top_pick  # noqa: E402
from bedside_robot.act_run import Touch  # noqa: E402
from bedside_robot.give import Straight, give, slow_cfg  # noqa: E402
from bedside_robot.side_give import Sideways  # noqa: E402

CALL = "직원을 불러 주세요"
LIFT_MAX = 0.01                  # 내려놓을 높이를 작업 영역 위로 올리는 것은 여기까지. 더 낮으면 그대로 두어 robot 노드가 거부한다


def inside(goal, floor: float):
    """옆에서 잡은 물건을 내려놓을 높이가 작업 영역 아래 끝(floor)보다 조금 낮으면 그 위 2mm로 올린다. 그만큼 위에서 놓는다.
    잡는 높이는 바꾸지 않는다: 6mm만 올려도 컵을 건넬 길이 없어진다. 실물 2026-12-28: 목표 67mm, 아래 끝 70mm로 컵을 쥔 채 멈췄다."""
    z = floor + 0.002
    return replace(goal, z=z) if z - LIFT_MAX <= goal.z < z else goal


def near_people(cfg: dict, act: dict) -> dict:
    """사람에게 건네는 일에 쓰는 설정. side.yaml의 낮은 곳 힘 한계 40N은 '근처에 사람이 없을 때만'이라는 결정이므로 act.yaml 값(8N)으로 되돌린다.
    물건에 force.near가 있으면 그 값까지 (컵과 병, 2026-12-26 사용자 결정)."""
    cfg["force"]["down"] = min(cfg["force"]["down"], cfg["force"].get("near", act["force"]["down"]))
    return cfg


def _measure(st, watch, looks: int, first, ok) -> tuple:
    """((자리, 길), "") 또는 (None, 이유). 흔들려서 못 잰 것은 looks번까지 다시 본다. 안 보이거나 화면 끝에 걸리면 좌우로 돌아본다 (도는 중에 멈추면 Stuck)."""
    why, last = "", None
    for _ in range(looks):
        if watch():
            return None, watch()
        try:
            return st.measure(first, ok), ""
        except side_pick.NoUse as e:                 # 다시 재도 같다
            return None, str(e)
        except (rp.Stuck, sp.Turned):
            raise
        except (sp.NotYet, side_pick.NoWay, RuntimeError) as e:
            why, last = str(e), e
        time.sleep(st.cfg["loop"]["settle_s"])
    if isinstance(last, sp.Unseen) and st.cfg["side"].get("glance") and not watch():
        try:
            return st.measure(first, ok, st.glance(watch)), ""
        except (rp.Stuck, sp.Turned):
            raise
        except (sp.NotYet, side_pick.NoWay, RuntimeError) as e:
            why = str(e)
    return None, why


def _halted(st, watch, path: list, force0, touched: bool) -> None:
    """그 자리에 멈춘 뒤. 닿아서 멈췄으면 온 길을 남기고(사람이 확인하면 그 길로 돌아온다) 부딪힌 자리를 기억한다.
    "멈춰"로 선 것이면 온 길을 남기지 않는다: 건네주던 중이면 손가락 사이에 물건과 받는 손이 있어서, 옆으로 온 길을 거꾸로 가면 끌고 간다 (물리 시뮬 2026-12-25)."""
    st.came = (path, force0, touched) if touched else None
    if touched and not watch():                      # 정지 명령이나 사람 때문에 선 자리는 다시 지나가도 된다
        st.avoid.bump(path, st.arm.joints(), st.cfg)


def _grab(st, watch, say, state, tries: int, looks: int, ready, note, first=lambda spot: "") -> tuple:
    """재고, 갈 수 있는지 보고, 가서 집어 올린다. (든 채로 선 SideRun, None) 또는 (None, (결과, 글)).
    first(자리): 길을 찾기 전에 볼 것. ready(자리, 길): 집은 다음 할 일까지 되는지. 안 되면 이유, 그러면 다른 관절 자세를 찾는다. note(자리, 테이블): 처음 집으러 가기 바로 전에 한 번.
    못 집었거나 부딪힌 자세는 st.avoid에 남는다. 다시 할 때는 그 자세를 지나지 않는 길부터 쓴다."""
    name, why = st.thing["name"], ""
    for k in range(tries):
        try:
            got, why = _measure(st, watch, looks, first, ready)
        except rp.Stuck as e:
            st.came = e.came                         # 빈손이고 손이 높이 있다. 왜 섰든 온 길로 돌아온다
            return None, ("halted", f"옆을 돌아보다가 멈춤: {e}. {CALL}")
        except sp.Turned as e:
            if not k:                                # 아직 아무것도 안 했다. 그 자세에 맞는 방법으로 바꿔 다시 부른다 (either)
                raise
            why = str(e)                             # 한 번 간 뒤에 넘어졌다. 이어서 하지 않는다
            break
        if watch():
            return None, ("refused" if not k else "missed", watch())
        if not got:
            if k:
                break
            return None, ("refused", why)
        spot, plan = got
        if not k:
            note(spot, st.scene)
        say(f"{josa(name, '을를')} 찾았어요. {'다시 ' if k else ''}가지러 가요")
        run = st.runner(spot, plan, watch=watch, say=say, before=lambda text: "")
        run.ok, run.avoid = lambda p: ready(run.fresh, p), st.avoid
        why = run.pick()
        if not why:
            return run, None
        if not isinstance(run.why, side_pick.Miss) or run.lost:
            if run.leg:
                _halted(st, watch, run.gone(), run.force0, isinstance(run.why, Touch))
            return None, ("halted", f"집다가 멈춤: {why}. {CALL}")
        st.avoid.add(run.p.legs["near"][-1])
        state("returning")
        back = run.leave()
        if back:
            return None, ("halted", f"{why}. 돌아오다가 멈춤: {back}. {CALL}")
        state("working")
        say(f"못 집었어요 ({why})" + (". 다시 재고 한 번 더 해 볼게요" if k + 1 < tries else ""))
    return None, ("missed", f"{josa(name, '을를')} {tries}번 시도했지만 집지 못했어요 ({why}). {CALL}")


def either(make, label: str, todo) -> tuple:
    """label로 해 보고, 선 줄 알았는데 누워 있으면(또는 그 반대) 그 자세를 잡는 방법으로 바꿔 한다. (결과, 글).
    make(이름) → (Station, "") 또는 (None, 이유). 바꿀 방법이 없거나 승인되지 않았으면 사람에게 어떻게 놓을지 말하고 출발하지 않는다."""
    said = ""
    for _ in range(3):                               # 바꾸는 사이에 누가 세우거나 눕히면 다시 바꾼다
        st, why = make(label)
        if why:
            return "refused", said or why
        try:
            return todo(st)
        except sp.Turned as e:
            label, said = e.other, str(e)
        if not label:
            break
    return "refused", said


def as_it_was(label: str, goal, things: dict) -> str:
    """되돌릴 자리(Spot)에 있던 자세를 잡는 설정의 이름. 병은 선 것(19.5cm)과 누운 것(6cm)의 높이로 가린다."""
    names = [n for n in (label, things.get(label, {}).get("other")) if n]
    return min(names, key=lambda n: abs(things[n]["height"] - (goal.top - goal.table))) if len(names) > 1 else label


def fetch(st: "rp.Station", watch, say, state, tries: int = 2, looks: int = 3, waiting=lambda: None, clear=lambda: "", note=lambda spot, scene: None) -> tuple:
    """(결과, 글). 결과: handed 건넴 / refused 출발 안 함 / missed 못 집고 홈에 있음 (직원 알림) / halted 그 자리에 섬 (직원 알림)."""
    hand = Straight() if st.kind is top_pick else Sideways()

    def ready(spot, plan) -> str:
        slow = slow_cfg(st.cfg)                    # 잴 때 함께 본 옆 물건들(cfg["others"])까지 들어 있다
        hand.held = side_pick.held_by(plan, spot, st.thing, st.links)
        bad = hand.ready(slow) or hand.lifted(plan, slow)
        return f"집어도 건네줄 수 없는 자리예요: {bad}" if bad else ""

    def along(plan) -> list:
        way = hand.there(plan.legs["up"][-1], slow_cfg(st.cfg))
        return [] if isinstance(way, str) else way

    st.avoid.along = along
    run, out = _grab(st, watch, say, state, tries, looks, ready, note)
    if out:
        return out
    hand.held = run.load
    state("handover")
    r = give(st.arm, st.cfg, watch, say, waiting, hand, clear)
    if not r.ok and r.stage in ("carry", "wait", "open"):
        _halted(st, watch, [run.p.legs["up"][-1], *along(run.p)], run.force0, r.stage == "carry" and "닿은 것" in r.reason)
    return ("handed", r.reason) if r.ok else ("gone" if r.released else "halted", f"{r.reason} (단계: {r.stage}{', 놓음' if r.released else ''}). {CALL}")


def put_back(st: "rp.Station", goal: "side_pick.Spot", watch, say, state, tries: int = 2, looks: int = 3, note=lambda spot, scene: None) -> tuple:
    """물건이 지금 놓인 자리에서 집어 goal(건네기 전에 있던 자리)에 돌려놓는다. (결과, 글).
    결과: returned 돌려놓음 / already 이미 제자리 / refused 출발 안 함 / missed 집지 못했거나 옮길 길이 없어 집은 자리에 도로 두고 홈에 있음 / halted 그 자리에 섬."""
    name, near = st.thing["name"], st.cfg["fetch"]["undo"]["near"]
    here = []
    if st.kind is not top_pick:                          # 위에서 잡는 것은 원래 낮다. 높이 올리면 떨어뜨린다
        goal = inside(goal, load_config(config_path(rp.ROOT, "common.yaml"))["workspace"]["min"][2])

    def first(spot) -> str:
        if np.hypot(spot.x - goal.x, spot.y - goal.y) < near:
            here.append(1)
            return f"{josa(name, '이가')} 이미 제자리에 있어요"
        if not st.sees(goal):                            # 원래 자리가 화면 밖이면, 비어 있는지 모르는 채로 가져가지 않는다
            st.glance(watch, goal)
        block = way.blocked(goal, st.thing, st.cfg)
        if block:
            return f"원래 자리에 {josa(block, '이가')} 있어요"
        if st.beside(goal):
            return "원래 자리에 손이나 모르는 물건이 있어요. 비켜 주세요"
        return ""

    def ready(spot, plan) -> str:
        try:
            way.plan(plan.legs["up"][-1], plan.tilt, goal, st.thing, slow_cfg(st.cfg), side_pick.held_by(plan, spot, st.thing, st.links))
        except side_pick.NoWay as e:
            return f"원래 자리로 옮길 길이 없어요: {e}"
        return ""

    if st.kind is not top_pick:
        st.cfg["side"]["tilt"] = way.leans(goal, st.thing, st.cfg)      # 이 작업에만 쓰는 설정이다 (Station마다 새로 읽는다)
    run, out = _grab(st, watch, say, state, tries, looks, ready, note, first)
    if out:
        return ("already", out[1]) if here else out
    slow, now = slow_cfg(st.cfg), []
    why = run.then(lambda: now.append(st.arm.joints()))      # 든 채로 로봇 값을 읽지 못하면 세우고 직원을 부른다
    if why:
        return "halted", f"옮기기 전에 멈춤: {why}. {CALL}"
    try:                                            # 가까이에서 다시 재어 잡은 자세로 길을 새로 만든다
        path, plan = way.plan(now[0], run.p.tilt, goal, st.thing, slow, run.load)
    except side_pick.NoWay as e:
        state("returning")
        back = run.leave()
        return ("halted", f"{e}. 도로 내려놓다가 멈춤: {back}. {CALL}") if back else ("missed", f"원래 자리로 옮길 길이 없어 도로 내려놓았어요: {e}")
    state("returning")
    say(f"{josa(name, '을를')} 원래 자리로 옮겨요")
    run.c, free = slow, run.force0

    def carry() -> None:
        run.force0 = np.asarray(st.arm.force(), float)
        run._go(path, "원래 자리로 옮기기")
    why = run.then(carry)
    if why:
        _halted(st, watch, [now[0], *path], free, isinstance(run.why, Touch))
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


def around(goal, near: float) -> list:
    """되돌릴 자리(Spot)를 slide의 목표 구역으로. near보다 조금 작게 주면 slide가 봐주는 거리(push.near)를 더해 near 안에 든다."""
    return [[goal.x - near, goal.x + near], [goal.y - near, goal.y + near]]


def slide(st: "rp.Station", goal, watch, say, state, looks: int = 3, note=lambda spot, scene: None, done=("handed", "환자 쪽으로 옮겼어요")) -> tuple:
    """상자를 goal 구역([[x0, x1], [y0, y1]])까지 민다. 한 번 밀 때마다 홈에서 다시 잰다. (결과, 글). 결과는 fetch와 같다."""
    name, p, cfg = st.thing["name"], st.thing["push"], None
    old, plan, why = None, None, ""
    for k in range(p["tries"] + 1):
        spot = None
        for _ in range(looks):
            if watch():
                return ("missed" if k else "refused"), watch()
            try:
                spot = st.look()
                break
            except (sp.NotYet, RuntimeError) as e:
                why = str(e)
            time.sleep(st.cfg["loop"]["settle_s"])
        if spot is None:
            return ("missed", f"{why}. {CALL}") if k else ("refused", why)
        left = push.off((spot.x, spot.y), goal)
        if left <= p["near"]:
            return done if k else ("already", f"{josa(name, '이가')} 이미 그 자리에 있어요")
        if old and np.hypot(spot.x - plan.end[0], spot.y - plan.end[1]) > p["astray"]:
            return "missed", f"{josa(name, '이가')} 생각과 다르게 움직였어요 ({np.hypot(spot.x - plan.end[0], spot.y - plan.end[1]) * 100:.0f}cm). {CALL}"
        if k == p["tries"]:
            break
        cfg = push.slow(st.cfg, st.thing)                # 옆 물건들(cfg["others"])은 잴 때마다 새로 들어온다
        try:
            plan = push.route(spot, goal, st.thing, cfg, p["tries"] - k)[0]
        except side_pick.NoWay as e:
            return ("missed", f"{e}. {CALL}") if k else ("refused", str(e))
        if st.beside(side_pick.Spot(*plan.end, spot.z, spot.yaw, spot.top, spot.table)):
            return ("missed" if k else "refused"), f"{josa(name, '이가')} 갈 자리에 손이나 모르는 물건이 있어요. 비켜 주세요"
        if not old:
            note(spot, st.scene)
        old = spot
        say(f"{josa(name, '을를')} 밀게요 ({np.hypot(*(plan.end - [spot.x, spot.y])) * 100:.0f}cm)")
        bad = push.PushRun(cfg, st.arm, plan, spot, st.thing, watch, say).go()
        if bad:
            return "halted", f"밀다가 멈춤: {bad}. {CALL}"
        state("working")
    return "missed", f"{josa(name, '을를')} {p['tries']}번 밀었지만 다 가지 못했어요. {CALL}"


def plug_in(st: "rp.Station", watch, say, state) -> tuple:
    """거치대의 어댑터를 멀티탭에 꽂는다. (결과, 글). 결과: plugged / already / refused 출발 안 함 / missed 못 꽂고 거치대에 도로 둠 / halted 그 자리에 섬."""
    name, p = st.thing["name"], st.thing["plug"]
    why = plug.missing(st.thing)
    if why:
        return "refused", why
    here, there = (plug.spot_of(st.thing, k) for k in (plug.HOLDER, plug.SOCKET))
    a, b = st.tall(here.x, here.y), st.tall(there.x, there.y)
    if a is None or b is None:
        return "refused", "거치대나 멀티탭이 카메라에 안 보여요"
    if abs(b - there.top) < p["same"]:
        return "already", f"{josa(name, '이가')} 이미 꽂혀 있어요"
    if b > there.top - p["proud"] + p["same"]:
        return "refused", "멀티탭 위에 무엇이 있어요. 비켜 주세요"
    if abs(a - here.top) >= p["same"]:
        return "refused", f"거치대에 {josa(name, '이가')} 없어요"
    try:
        routes = plug.plan(st.thing, slow_cfg(st.cfg))
    except side_pick.NoWay as e:
        return "refused", str(e)
    if watch():
        return "refused", watch()
    say(f"{josa(name, '을를')} 먼저 꽂을게요")
    run = plug.PlugRun(slow_cfg(st.cfg), st.arm, routes, st.thing, watch, say)
    why = run.pick()
    if why:
        if not isinstance(run.why, side_pick.Miss) or run.lost:
            return "halted", f"집다가 멈춤: {why}. {CALL}"
        back = run.leave()
        return ("halted", f"돌아오다가 멈춤: {back}. {CALL}") if back else ("missed", f"{josa(name, '을를')} 집지 못했어요 ({why}). {CALL}")
    why = run.plug()
    if why:
        if not isinstance(run.why, side_pick.Miss):
            return "halted", f"꽂다가 멈춤: {why}. {CALL}"
        state("returning")
        back = run.back()
        return ("halted", f"{why}. 돌아오다가 멈춤: {back}. {CALL}") if back else ("missed", f"{why}. 거치대에 도로 두었어요. {CALL}")
    b = st.tall(there.x, there.y)
    if b is None or abs(b - there.top) >= p["same"]:
        return "missed", f"꽂힌 것이 확인되지 않아요. {CALL}"
    return "plugged", f"{josa(name, '을를')} 꽂았어요"

