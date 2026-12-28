"""병을 잡아 컵에 붓고 제자리에 내려놓는다 (물리 시뮬). 실제 로봇에 연결하지 않는다.

  MUJOCO_GL=egl venvs/sim/bin/python tools/sim/pour_run.py --bottle 0.60 0.00 --cup 0.60 0.20 --video logs/sim/pour.mp4

실제 팔에서 쓰는 코드(record_pick.Station, side_pick, bedside_robot/pour.py)를 고치지 않고 그대로 태운다. 가짜인 것은 팔, 그리퍼, 카메라뿐이다 (tools/sim/run.py와 같다).
병은 테이프를 감은 빈 병이라 가볍게 둔다. 노트북 받침대는 책상 왼쪽 먼 곳에 대략 놓은 상자다 (자로 재지 않음, 2026-12-28 사용자: "대충 책상이랑 높이만").
여기서 되는 것은 실물에서 된다는 증거가 아니다.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run as sim  # noqa: E402  (경로와 시뮬 도구를 그대로 쓴다)

from bedside_robot import pour  # noqa: E402

BOTTLE_TOP, CUP_TOP = 0.195, 0.095     # tools/act/fake_scene.py의 병 높이, 컵 높이
MOUTH_OK = 0.010                 # 입구 가운데가 겨눈 곳(컵 가운데에서 side.pour.pull 당긴 곳)에서 이 안이면 맞은 것 (임시값: 컵 입구 반지름 3.9cm, 병 입구 반지름 약 1.2cm)
EMPTY_BOTTLE_KG = 0.05          # 테이프 감은 빈 병 (재지 않음. 2026-12-27 사용자: 빈 병)
LAPTOP = {"name": "노트북 받침대", "min": [0.80, -0.30, -0.60], "max": [0.95, 0.30, 0.25]}      # 베이스 x 방향 책상 끝, 가운데, 폭 60cm (2026-12-28 사용자). 받침대 윗면 = 책상, 그 위 노트북 25cm (대략, 실측 아님)
GIVE_ABOVE = 0.40               # 건넬 때 컵 바닥이 책상에서 이만큼 위 (2026-12-28 사용자: 40cm, 컵 바닥 기준)
GIVE_X = np.arange(0.76, 0.499, -0.02)      # 건네는 손끝 x. 로봇 정면(y=0)에서 먼 것부터, 받침대·관절 검사를 지나는 첫 자리 (사용자: 닿는 만큼 멀리)
GIVE_HOLD_S = 3.0               # 시뮬에는 받는 사람이 없어 건네는 자세로 이만큼 들고 있다가 끝 (사용자)


def once(bottle_xy, cup_xy, yaw: float = 0.3, seed: int = 0, video: str = "", say=None, laptop: bool = True, want=None, plan_only: bool = False) -> dict:
    """한 번. want: (기울이는 쪽, 손 돌린 각도 도)를 주면 그 길로 부을 수 있게 잡는 자세를 고르고 그 길로만 간다 (어떤 자세로도 안 되면 출발하지 않고 refused).
    plan_only: 홈에서 재고 길만 계산해, 부을 수 있는 길들(keys)을 내고 끝낸다 (팔을 움직이지 않아 빠르다)."""
    say = say or (lambda s: None)
    c = sim.load_config(sim.ROOT / "tools/config/sim.yaml")
    cfg = sim.srv.thing_config("bottle", moves=False)
    rng = np.random.default_rng(seed)
    b, k = sim.fe.MAKE["bottle"](*bottle_xy, yaw), sim.fe.MAKE["cup"](*cup_xy, 0.0)
    cam = c["camera"]
    dice = {"mass": EMPTY_BOTTLE_KG, "mu": float(rng.uniform(*c["things"]["bottle"]["friction"])), "round": 0.0, "pad": float(rng.uniform(*c["gripper"]["pad_friction"])),
            "table": 0.4, "advance": float(rng.uniform(*c["gripper"]["advance"])), "spike": float(rng.uniform(*c["robot"]["spike_n"])),
            "yaw_error": float(rng.normal(0, cam["yaw"] / 2)), "eye": [float(rng.uniform(-cam["xy"], cam["xy"])) for _ in range(2)] + [float(rng.uniform(-cam["z"], cam["z"]))],
            "force": cfg["side"]["pour"]["force_n"], "by_point": seed % 2}          # 붓기에서 병을 쥐는 힘 (side.pour.force_n 30N)
    walls = [LAPTOP] if laptop else []
    cfg["limits"]["forbidden_boxes"] = [*cfg["limits"]["forbidden_boxes"], *walls]
    links, parts = cfg["limits"]["links"], cfg["body"]
    film = sim.Film(video) if video else None
    home = np.asarray(cfg["start_joints"], float)
    arm = sim.w.SimArm(home + rng.uniform(-0.9, 0.9, 6) * cfg["loop"]["start_tol"], links, parts, [b, k], c, dice, film, every=1 / 12, walls=walls)
    look = sim.ft.rp.eye_of(links)

    def pose(q):
        t = look(q).copy()
        t[:3, 3] += dice["eye"]
        return t
    out = {"bottle": [round(b.x, 3), round(b.y, 3), round(yaw, 2)], "cup": [round(k.x, 3), round(k.y, 3)], "seed": seed, "result": "", "why": ""}
    with sim.w.Clock(arm.advance), tempfile.TemporaryDirectory() as tmp:
        arm.advance(0.3)
        start = arm.at()[0]
        camera, eyes = sim.w.SimCamera(arm, pose, cam["depth"], rng), sim.fs.FakeEyes(arm, pose, arm.scene)
        ccfg = sim.srv.thing_config("cup", moves=False)
        ccfg["limits"]["forbidden_boxes"] = [*ccfg["limits"]["forbidden_boxes"], *walls]
        sc = sim.ft.rp.Station(arm, camera, eyes, ccfg, "cup", None, Path(tmp), "fetch")      # 컵은 처음에 홈에서 한 번 재어 둔다 (병을 내려놓을 자리를 고를 때 쓴다)
        try:
            cup_spot = sc.look()
        except sim.ft.rp.sp.NotYet as e:
            out.update(result="refused", why="컵: " + str(e))
            return finish(out, arm, film, start)
        st = sim.ft.rp.Station(arm, camera, eyes, cfg, "bottle", None, Path(tmp), "fetch")
        cups = []

        def can_pour(spot, plan) -> str:
            """집은 다음 부을 수 있는 자세인지 (fetch의 ready와 같은 자리에서 본다). 안 되면 _grab이 다른 관절 자세를 찾는다."""
            cups[:] = [o for o in st.cfg.get("others", ()) if o.name == st.names.get("cup", "컵")]
            if not cups:
                return "컵이 안 보여요"
            held = sim.ft.side_pick.held_by(plan, spot, st.thing, links)
            try:
                ws = pour.plan(plan.legs["up"][-1], held, pour.mouth_in_hand(spot, plan.legs["up"][0], links), cups[0], st.cfg, every=True)
            except pour.NoWay as e:
                return f"집어도 부을 수 없는 자리예요: {e}"
            keys = [key(w) for w, *_ in ws]
            if want is not None and tuple(want) not in keys:
                return f"그 길 {tuple(want)}로는 부을 수 없는 자세예요"
            out["keys"] = [list(k) for k in keys]
            return ""
        if plan_only:
            try:
                st.measure(lambda s: "", can_pour)
            except (sim.ft.rp.sp.NotYet, sim.ft.side_pick.NoWay, sim.ft.side_pick.NoUse, RuntimeError) as e:
                out.update(result="refused", why="병: " + str(e))
            else:
                out["result"] = "planned"
            return finish(out, arm, film, start)
        run, fail = sim.ft._grab(st, lambda: "", say, lambda s: None, 2, 3, can_pour, lambda spot, scene: None)      # 검증된 집기 그대로 (fetch_thing.fetch와 같은 함수)
        if fail:
            out.update(result=fail[0], why="병: " + fail[1])
            return finish(out, arm, film, start)
        try:
            ways = pour.plan(arm.joints(), run.load, pour.mouth_in_hand(run.spot, run.p.legs["up"][0], links), cups[0], st.cfg, every=True)
        except pour.NoWay as e:
            out.update(result="refused", why="붓기: " + str(e))
            run.leave()
            return finish(out, arm, film, start)
        best = ways[0][0]
        if want is not None:
            best = next((w for w, *_ in ways if key(w) == tuple(want)), None)
            if best is None:
                out.update(result="refused", why=f"그 길이 통과하지 못함 {tuple(want)}")
                run.leave()
                return finish(out, arm, film, start)
        out["way"] = list(key(best))
        out["ways"] = [{"turn": round(math.degrees(w.turn)), "side": w.side, "room_mm": round(r * 1000, 1), "joint_deg": round(math.degrees(t))} for w, r, t in ways]
        say(f"붓는 길 {len(ways)}개 통과. 고른 것: 손 {math.degrees(best.turn):.0f}도, 여유 {ways[0][1] * 1000:.0f}mm, 관절 {math.degrees(ways[0][2]):.0f}도")
        seen = {}

        class Mark:
            def event(self, name, **kw):
                if name == "pour_upright":                  # 기울인 채 멈춘 끝. 이때 병 입구가 실제로 어디 있는지 (시뮬의 참값)
                    o, r = arm.d.body("o0").xpos, arm.d.body("o0").xmat.reshape(3, 3)
                    mouth, cup = o + r @ [0, 0, BOTTLE_TOP], arm.d.body("o1").xpos
                    seen["mouth"], seen["cup"] = mouth.copy(), cup.copy()
        poured = pour.Pouring(run, best, st.cfg["side"]["pour"]["hold_s"], Mark())
        tilted = {}
        real = arm.start_path

        def mark(points, seconds):
            if np.allclose(points[-1], best.tilt[-1], atol=1e-6):
                tilted["at"] = arm.d.time + seconds
            return real(points, seconds)
        arm.start_path = mark
        before = in_hand(arm)
        why = poured.pour()
        arm.start_path = real
        out["slip_mm"] = round(float(np.linalg.norm(in_hand(arm) - before)) * 1000, 1)
        if why:
            out.update(result="halted", why="붓기: " + why)
            return finish(out, arm, film, start)
        far = run._back
        run._back = lambda name: [] if name == "far" else far(name)      # 병을 놓고 물러난 뒤 홈으로 가지 않는다: 그 자리에서 컵으로 곧장 (2026-12-28 사용자: 최단 동작)
        why = set_down(run, st, sc, cup_spot, out, say)
        run._back = far
        if why:
            out.update(result="halted", why="내려놓기: " + why)
            return finish(out, arm, film, start)
        out["result"] = "poured"
        hand = sim.ft.Straight() if sc.kind is sim.ft.top_pick else sim.ft.Sideways()
        give = sc.cfg["side"]["give"]

        def can_give(spot, plan) -> str:                         # fetch_thing.fetch의 ready 그대로. 건네는 곳만 정면에서 닿는 가장 먼 곳으로 고른다
            hand.held = sim.ft.side_pick.held_by(plan, spot, sc.thing, sc.links)
            bad = ""
            for x in GIVE_X:
                give["xyz"] = [float(x), 0.0, float(plan.grasp[2]) + GIVE_ABOVE]     # 손끝은 컵 바닥(책상)에서 잡은 높이만큼 위이므로, 컵 바닥이 책상에서 40cm
                slow = sim.ft.slow_cfg(sc.cfg)
                bad = hand.ready(slow) or hand.lifted(plan, slow)
                if not bad:
                    return ""
            return f"집어도 건네줄 수 없는 자리예요: {bad}"

        def along(plan) -> list:
            way = hand.there(plan.legs["up"][-1], sim.ft.slow_cfg(sc.cfg))
            return [] if isinstance(way, str) else way
        sc.avoid.along = along
        sc.cfg["others"] = [o for o in sc.cfg.get("others", ()) if o.name != st.thing["name"]] + [sim.ft.side_pick.post_of(run.spot, st.thing)]     # 처음에 잰 옆 물건에서 병만 내려놓은 자리로
        measure, runner = sc.measure, sc.runner
        direct = {}

        def from_here(first=lambda s: "", ok=None, spot=None):
            """홈에서 다시 재지 않고, 처음에 홈에서 잰 컵 자리로 길을 만든 다음 첫 구간(홈 → 컵 쪽)을 지금 자세에서 곧장 가는 길로 바꾼다.
            컵 앞에서 다시 재는 것(_again, _in_hand)은 그대로라 컵이 조금 밀렸어도 맞춘다. 곧장 가는 길이 막히면 홈을 거친다 (원래 길)."""
            s, p = measure(first, ok, spot or cup_spot)
            now = np.asarray(arm.joints(), float)
            if np.abs(now - home).max() <= sc.cfg["loop"]["start_tol"]:
                return s, p
            pts = list(sim.ft.side_pick.joint_path.split(now, [p.legs["far"][-1]], 0.05))
            bad = sim.ft.side_pick.joint_path.check(now, pts[1:], sc.cfg["limits"]) or sim.ft.side_pick.guard(now, pts[1:], sc.cfg, sim.ft.side_pick.post_of(s, sc.thing))
            direct["bad"] = bad
            if bad:
                say(f"컵으로 곧장 갈 수 없어 홈을 거쳐요: {bad}")
                why = run.then(lambda: run._go(far("far"), "홈으로"))
                if why:
                    raise RuntimeError("홈으로 가다가 멈춤: " + why)
                return s, p
            p.legs["far"] = pts
            return s, p

        def runner2(spot, plan, **kw):
            r = runner(spot, plan, **kw)
            r.c = {**r.c, "start_joints": list(plan.legs["far"][0])}     # 이 SideRun의 출발 자세 확인만 지금 자세로 (홈 확인 대신)
            return r
        sc.measure, sc.runner = from_here, runner2
        arm.dice["force"] = sc.thing.get("force_n", 20)          # 시뮬 그리퍼는 dice의 힘으로 쥔다. 컵은 side.yaml의 컵 힘(10N)으로 (실물 그리퍼도 물건마다 바꾼다)
        out["cup_from"] = len(arm.log)
        run2, fail = sim.ft._grab(sc, lambda: "", say, lambda s: None, 2, 3, can_give, lambda spot, scene: None)     # 컵 집기는 검증된 fetch의 것 그대로 (첫 구간만 곧장)
        out["cup_direct"] = "bad" in direct and not direct["bad"]
        if fail:
            out.update(result="cup_" + fail[0], why="컵: " + fail[1])
            return finish(out, arm, film, start)
        out["cup_lifted"] = True
        hand.held = run2.load
        slow = sim.ft.slow_cfg(sc.cfg)
        way = hand.there(arm.joints(), slow)
        out["give_xyz"] = np.round(np.array(give["xyz"]) * 1000).tolist()
        if isinstance(way, str):
            out.update(result="cup_refused", why="건네기: " + way)
            return finish(out, arm, film, start)
        cup_before = in_hand(arm, "o1")
        run2.c = slow

        def reach() -> None:
            run2.force0 = np.asarray(arm.force(), float)
            run2._go(way, "건네주기")
            say(f"건네는 자리에서 {GIVE_HOLD_S:.0f}초 들고 있어요")
            run2._event("give_hold")
            arm.advance(GIVE_HOLD_S)
            run2._stop_if()
        why = run2.then(reach)
        o1 = arm.d.body("o1").xpos
        out["cup_slip_mm"] = round(float(np.linalg.norm(in_hand(arm, "o1") - cup_before)) * 1000, 1)
        out["give_cup_bottom_mm"] = round(float(o1[2] - cup_spot.table) * 1000, 1)       # 컵 바닥이 책상(잰 높이)에서 얼마나 위인지
        out["give_cup_xy_mm"] = np.round(o1[:2] * 1000).tolist()
        out.update(result="handed" if not why else "give_halted", why=why and "건네기: " + why)
        out["mouth"] = np.round(best.mouth * 1000).tolist()
        if seen:
            out["mouth_true"] = np.round(seen["mouth"] * 1000).tolist()
            aim = seen["cup"][:2] + (best.mouth[:2] - [cups[0].x, cups[0].y])        # 겨눈 곳: 컵 가운데에서 side.pour.pull만큼 당긴 곳 (참값 컵 기준)
            out["mouth_off_mm"] = round(float(np.hypot(*(seen["mouth"][:2] - aim))) * 1000, 1)        # 입구 가운데와 겨눈 곳의 옆 거리
            out["mouth_cup_mm"] = round(float(np.hypot(*(seen["mouth"] - seen["cup"])[:2])) * 1000, 1)       # 입구 가운데와 컵 가운데의 옆 거리
            out["mouth_above_mm"] = round(float(seen["mouth"][2] - (seen["cup"][2] + CUP_TOP)) * 1000, 1)
        out["cup_top_mm"] = round(cups[0].top * 1000)
    return finish(out, arm, film, start)


def set_down(run, st, sc, cup_spot, out: dict, say) -> str:
    """든 병을 내려놓는다. 제자리에 두면 컵을 집는 길이 막히면, 컵을 집을 수 있는 가장 가까운 다른 자리로 옮겨 놓는다 (실물: 컵 옆 물건 때문에 컵을 못 집음, 2026-12-28 사용자)."""
    from dataclasses import replace
    from bedside_core.safety import body
    from bedside_robot import put_back, side_pick
    name, links = st.thing["name"], st.links
    side = sc.cfg["side"]

    def cup_ok(g) -> str:
        others = [o for o in sc.cfg.get("others", ()) if o.name != name] + [side_pick.post_of(g, st.thing)]
        try:
            sc.kind.plan(cup_spot, sc.thing, {**sc.cfg, "others": others, "side": {**side, "space": side["space"] + side["spare"]}})
        except side_pick.NoWay as e:
            return str(e)
        return ""
    here = run.spot
    why = cup_ok(here)
    out["cup_blocked_at_home_spot"] = why
    if not why:
        return run.leave()
    say(f"제자리에 놓으면 컵을 못 집어요: {why}")
    area = st.cfg["side"]["area"]
    grid = [(x, y) for x in np.arange(0.45, 0.78, 0.05) for y in np.arange(-0.25, 0.26, 0.05)
            if area["r"][0] <= math.hypot(x, y) <= area["r"][1] and math.hypot(x - cup_spot.x, y - cup_spot.y) >= 0.12]
    grid.sort(key=lambda xy: math.hypot(xy[0] - here.x, xy[1] - here.y))
    grid = grid[:25]                                 # 가까운 곳부터 25곳까지만 본다 (한 곳마다 컵 길과 옮기는 길을 계산해 느리다)
    now, slow = st.arm.joints(), sim.ft.rp.slow_cfg(st.cfg)
    for x, y in grid:
        g = replace(here, x=float(x), y=float(y))
        if put_back.blocked(g, st.thing, st.cfg) or cup_ok(g):
            continue
        try:
            path, plan = put_back.plan(now, run.p.tilt, g, st.thing, slow, run.load)
        except side_pick.NoWay:
            continue
        say(f"컵을 집을 수 있게 병을 ({x * 100:.0f}, {y * 100:.0f})cm에 놓아요")
        out["bottle_put"] = [round(float(x), 3), round(float(y), 3)]

        def carry() -> None:
            run.force0 = np.asarray(st.arm.force(), float)
            run._go(path, "다른 자리로 옮기기")
        why = run.then(carry)
        if why:
            return why
        run.p, run.spot, run.post = plan, g, side_pick.post_of(g, st.thing)
        return run.leave()
    out["bottle_put"] = "제자리 (컵을 집을 수 있는 다른 자리가 없음)"
    return run.leave()


def key(w) -> tuple:
    return (int(w.side), int(round(math.degrees(w.turn))))


def in_hand(arm, body: str = "o0") -> np.ndarray:
    """손끝 좌표계에서 본 물건(o0 병, o1 컵) 가운데. 옮기는 동안 손 안에서 미끄러졌는지 본다."""
    tip, r = arm.d.site("tip").xpos, arm.d.site("tip").xmat.reshape(3, 3)
    return r.T @ (arm.d.body(body).xpos - tip)


def ok(r: dict) -> bool:
    """성공: 붓고 내려놓은 뒤 컵을 집어 건네는 자리에서 들고 있음 (컵이 손 안에서 1cm 안), 닿은 것 없음, 병이 손 안에서 1cm 안, 내려놓은 병이 놓으려던 자리 3cm 안, 기울였을 때 입구가 컵 가운데에서 MOUTH_OK 안."""
    return (r["result"] == "handed" and r.get("cup_slip_mm", 99) <= 10 and not r["bad"] and r.get("slip_mm", 99) <= 10 and r["bottle_moved_mm"] <= 30
            and r.get("mouth_off_mm", 99) <= MOUTH_OK * 1000)


def finish(out: dict, arm, film, start) -> dict:
    time.sleep(0.3)
    out["seconds"] = round(arm.d.time, 1)
    mine, cup = "물건" + str(arm.first), "물건" + str(arm.first + 1)      # 병, 컵 (SimArm에 넣은 차례)
    held = {mine} | ({cup} if out.pop("cup_from", None) is not None else set())       # 손가락 판이 잡는 물건에 닿는 것은 정상
    out["touch"] = sorted(([kk[0], kk[1], *v] for kk, v in arm.log.items() if kk[0] != "판" or kk[1] not in held), key=lambda v: -v[2])[:6]
    out["bad"] = [f"{a}가 {'병' if b == mine else '컵' if b == cup else b}에 {n:.0f}N ({t}초)" for a, b, n, t, _ in out["touch"] if n > (15.0 if b in held else 0.5)]
    end, goal = arm.at()[0], np.array([*out["bottle_put"], 0.0]) if isinstance(out.get("bottle_put"), list) else start
    out["bottle_moved_mm"] = round(float(np.hypot(*(end - goal)[:2])) * 1000, 1)        # 내려놓으려던 자리(제자리 또는 옮긴 자리)에서 벗어난 거리
    if film:
        film.close()
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bottle", type=float, nargs=2, default=[0.60, 0.00], metavar=("X", "Y"))
    ap.add_argument("--cup", type=float, nargs=2, default=[0.60, 0.20], metavar=("X", "Y"))
    ap.add_argument("--yaw", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--video", default="")
    ap.add_argument("--no-laptop", action="store_true")
    ap.add_argument("--way", type=int, nargs=2, metavar=("SIDE", "TURN"), help="이 길로만 (기울이는 쪽 1/-1, 손 돌린 각도 도)")
    ap.add_argument("--rank", type=int, default=0, metavar="N", help="통과한 길마다 N번씩 돌려 성공률로 줄 세우고 앞의 3개를 낸다")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--survey", type=int, default=0, metavar="N", help="PLACES 모든 자리를 합쳐 길마다 약 N번")
    ap.add_argument("--best", type=int, default=0, help="--survey 뒤 가장 잘 된 길만 이만큼까지 더 돌린다")
    ap.add_argument("--out", default="", help="시도마다 이어 적을 jsonl")
    ap.add_argument("--scan", type=int, default=0, metavar="N", help="무작위 N자리에서 길만 계산해 1~3등 길을 고르고, 1등 길로 --best번 물리 시험")
    a = ap.parse_args()
    if a.scan:
        return top_way(a)
    if a.survey:
        return survey(a, a.survey)
    if a.rank:
        return rank(a, a.rank)
    r = once(a.bottle, a.cup, a.yaw, a.seed, a.video, say=lambda s: print("  " + s, flush=True), laptop=not a.no_laptop, want=a.way)
    print(json.dumps(r, ensure_ascii=False, indent=1))
    return 0 if ok(r) else 1


BOTTLE_X, BOTTLE_Y = (0.50, 0.70), (-0.17, 0.20)     # 병 놓는 곳: side.yaml record.auto와 같은 범위 (녹화할 때 병을 내려놓는 곳)
CUP_X, CUP_Y, CUP_GAP = (0.48, 0.72), (-0.22, 0.22), (0.14, 0.26)      # 컵: 병에서 14~26cm, 책상 안쪽


def draw(seed: int) -> tuple:
    """seed마다 다른 (병 x, y), 병 각도, (컵 x, y). 병은 네모라 각도는 0~90도 (2026-12-28 사용자: 병 위치와 각도를 옮겨 가며)."""
    rng = np.random.default_rng(10_000 + seed)
    b = (float(rng.uniform(*BOTTLE_X)), float(rng.uniform(*BOTTLE_Y)))
    yaw = float(rng.uniform(0, math.pi / 2))
    while True:
        a, d = rng.uniform(0, 2 * math.pi), rng.uniform(*CUP_GAP)
        c = (b[0] + d * math.cos(a), b[1] + d * math.sin(a))
        if CUP_X[0] <= c[0] <= CUP_X[1] and CUP_Y[0] <= c[1] <= CUP_Y[1]:
            return b, yaw, (round(c[0], 3), round(c[1], 3))


PLACES = [                       # (병 x, y, 컵 x, y) m. 컵이 병 옆, 앞, 뒤, 가까이(병을 제자리에 두면 컵이 막히는 곳)
    (0.60, 0.00, 0.60, 0.20), (0.60, 0.00, 0.60, -0.18), (0.55, 0.10, 0.70, 0.10),
    (0.65, -0.10, 0.52, -0.05), (0.62, 0.00, 0.62, 0.12)]


def top_way(a) -> int:
    """병·컵 자리와 병 각도를 seed마다 무작위로(draw) 바꾼다 (2026-12-28 사용자).
    1) a.scan자리에서 길만 계산해(plan_only, 팔 안 움직임) 길(기울이는 쪽, 손 돌림)마다 통과한 자리 수를 센다. 많이 통과한 길 3개가 1~3등.
    2) 1등 길로 부을 수 있는 자리들에서 a.best번 물리 시험 (2026-12-28 사용자: 1등 길만 200번)."""
    from concurrent.futures import ProcessPoolExecutor
    from collections import Counter
    seeds = list(range(a.seed, a.seed + a.scan))
    places = [draw(k) for k in seeds]

    def save(path, r):
        if path:
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    scan = a.out.replace(".jsonl", "_scan.jsonl") if a.out else ""
    print(f"{len(seeds)}자리 길 계산", flush=True)
    planned = []
    with ProcessPoolExecutor(a.workers) as ex:
        for k, r in zip(seeds, ex.map(once, *zip(*[(b, c, yaw, n, "", None, not a.no_laptop, None, True) for n, (b, yaw, c) in zip(seeds, places)]))):
            save(scan, r)
            planned.append(r)
    count = Counter(tuple(w) for r in planned for w in r.get("keys", ()))
    ok_places = sum(r["result"] == "planned" for r in planned)
    print(f"부을 수 있는 자리 {ok_places}/{len(planned)}", flush=True)
    why = Counter(r["why"].split(":")[0] + ":" + r["why"].split(":")[1][:40] if ":" in r["why"] else r["why"] for r in planned if r["result"] != "planned")
    for w, n in why.most_common(5):
        print(f"  안 되는 이유 {n}번: {w}", flush=True)
    rank3 = count.most_common(3)
    for i, (k, n) in enumerate(rank3):
        print(f"{i + 1}등 길 (기울이는 쪽 {k[0]}, 손 {k[1]}도): {n}자리에서 통과", flush=True)
    top = rank3[0][0]
    jobs = [(b, c, yaw, k, "", None, not a.no_laptop, top) for k, (b, yaw, c), r in zip(seeds, places, planned) if [*top] in r.get("keys", [])][:a.best]
    print(f"1등 길로 {len(jobs)}번 돌립니다", flush=True)
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for j, r in zip(jobs, ex.map(once, *zip(*jobs))):
            r["want"] = list(top)
            rows.append(r)
            save(a.out, r)
            if len(rows) % 10 == 0:
                print(f"  {len(rows)}번: 성공 {sum(ok(x) for x in rows)}", flush=True)
    good = [r for r in rows if ok(r)]
    offs = [r["mouth_off_mm"] for r in rows if "mouth_off_mm" in r]
    give = [r["give_cup_bottom_mm"] for r in rows if "give_cup_bottom_mm" in r]
    fails = Counter((r["result"], r["why"][:60]) for r in rows if not ok(r))
    summary = {"way": list(top), "success": len(good), "tries": len(rows), "rank3": [{"way": list(k), "places": n} for k, n in rank3], "scanned": len(planned), "pourable_places": ok_places,
               "off_mm_mean": round(float(np.mean(offs)), 1) if offs else None, "off_mm_max": max(offs) if offs else None,
               "give_bottom_mm": [min(give), max(give)] if give else None, "direct": sum(bool(r.get("cup_direct")) for r in rows),
               "moved_bottle": sum(isinstance(r.get("bottle_put"), list) for r in rows), "fails": [[*k, n] for k, n in fails.most_common(8)]}
    print(json.dumps({"top": summary}, ensure_ascii=False), flush=True)
    return 0


def survey(a, total: int) -> int:
    """PLACES마다 통과한 길을 찾고, 길(기울이는 쪽, 손 돌림)마다 약 total번 (그 길이 통과한 자리들에 고르게, seed를 바꿔 가며). 길(기울이는 쪽, 손 돌림)별로 모든 자리의 성공을 합쳐 줄 세우고 앞의 3개를 낸다."""
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(a.workers) as ex:
        firsts = list(ex.map(once, *zip(*[((p[0], p[1]), (p[2], p[3]), a.yaw, a.seed) for p in PLACES])))
    jobs, where = [], {}
    for p, f in zip(PLACES, firsts):
        print(f"자리 {p}: {'길 ' + str(len(f['ways'])) + '개 ' + str([(w['side'], w['turn']) for w in f['ways']]) if 'ways' in f else '길 없음 ' + f['why']}", flush=True)
        for w in f.get("ways", []):
            where.setdefault((w["side"], w["turn"]), []).append(p)
    def jobs_for(k, total, skip=0):                  # 그 길로 total번: 통과한 자리들에 고르게 나눈다. skip: 이미 돌린 seed 수 (자리마다)
        ps = where[k]
        n = math.ceil(total / len(ps))
        return [((p[0], p[1]), (p[2], p[3]), a.yaw, a.seed + 1 + i, "", None, not a.no_laptop, k) for p in ps for i in range(skip, skip + n)]

    rows = []

    def go(jobs):
        print(f"{len(jobs)}번 돌립니다", flush=True)
        with ProcessPoolExecutor(a.workers) as ex:
            for j, r in zip(jobs, ex.map(once, *zip(*jobs))):
                r["want"], r["place"] = list(j[-1]), [*j[0], *j[1]]
                rows.append(r)
                if a.out:
                    with open(a.out, "a", encoding="utf-8") as f:
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")
    go([j for k in where for j in jobs_for(k, total)])
    if a.best > total:                               # 가장 잘 된 길만 best번까지 더 (2026-12-28 사용자: 가장 높은 것 200번, 나머지 50번)
        rate = {k: np.mean([ok(r) for r in rows if tuple(r["want"]) == k]) for k in where}
        top = max(where, key=lambda k: (rate[k], len(where[k])))
        print(f"가장 잘 된 길 {top} ({rate[top] * 100:.0f}%)을 {a.best}번까지", flush=True)
        done = math.ceil(total / len(where[top]))
        go(jobs_for(top, a.best - total, skip=done))
    keys = sorted({tuple(r["want"]) for r in rows})
    table = []
    for k in keys:
        rs = [r for r in rows if tuple(r["want"]) == k]
        offs = [r["mouth_off_mm"] for r in rs if "mouth_off_mm" in r]
        table.append({"way": list(k), "success": sum(ok(r) for r in rs), "tries": len(rs), "places": len({tuple(r["place"]) for r in rs}),
                      "off_mm_mean": round(float(np.mean(offs)), 1) if offs else None, "off_mm_max": max(offs) if offs else None,
                      "moved_bottle": sum(isinstance(r.get("bottle_put"), list) for r in rs),
                      "fails": sorted({r["why"] or "; ".join(r["bad"]) or f"입구 {r.get('mouth_off_mm')}mm / 미끄러짐 {r.get('slip_mm')}mm" for r in rs if not ok(r)})[:3]})
    table.sort(key=lambda t: (-t["success"] / t["tries"], -t["places"], t["off_mm_mean"] or 99))
    print("| 순위 | 길 (기울이는 쪽, 손 돌림) | 성공 | 자리 수 | 입구 어긋남 평균/최대 | 병을 옮겨 놓은 횟수 | 실패 이유 |")
    print("|---|---|---|---|---|---|---|")
    for i, t in enumerate(table):
        print(f"| {i + 1}{' ★' if i < 3 else ''} | {t['way'][0]:+d}, {t['way'][1]}도 | {t['success']}/{t['tries']} | {t['places']} | {t['off_mm_mean']}/{t['off_mm_max']}mm | {t['moved_bottle']} | {', '.join(t['fails'])} |")
    for p in PLACES:
        rs = [r for r in rows if tuple(r["place"]) == p]
        print(f"자리 {p}: 성공 {sum(ok(r) for r in rs)}/{len(rs)}")
    print(json.dumps({"best3": table[:3]}, ensure_ascii=False))
    return 0


def rank(a, n: int) -> int:
    """후보 길마다 seed를 바꿔 n번 (무게·마찰·카메라 오차·손끝이 나가는 거리가 매번 다르다). 성공률, 여유, 관절 순으로 줄 세운다."""
    from concurrent.futures import ProcessPoolExecutor
    first = once(a.bottle, a.cup, a.yaw, a.seed, laptop=not a.no_laptop)
    if "ways" not in first:
        print("길이 없음:", first["why"])
        return 1
    cands = [(w["side"], w["turn"]) for w in first["ways"]]
    plan_of = {(w["side"], w["turn"]): w for w in first["ways"]}
    jobs = [(a.bottle, a.cup, a.yaw, a.seed + 1 + i, "", None, not a.no_laptop, k) for k in cands for i in range(n)]
    rows = {k: [] for k in cands}
    with ProcessPoolExecutor(a.workers) as ex:
        for k, r in zip([j[-1] for j in jobs], ex.map(once, *zip(*jobs))):
            rows[k].append(r)
    table = []
    for k in cands:
        rs = rows[k]
        good = sum(ok(r) for r in rs)
        slips = [r["slip_mm"] for r in rs if "slip_mm" in r]
        offs = [r["mouth_off_mm"] for r in rs if "mouth_off_mm" in r]
        table.append({"way": list(k), "success": good, "tries": len(rs), "room_mm": plan_of[k]["room_mm"], "joint_deg": plan_of[k]["joint_deg"],
                      "slip_mm_max": max(slips) if slips else None, "off_mm_mean": round(float(np.mean(offs)), 1) if offs else None, "off_mm_max": max(offs) if offs else None,
                      "fails": sorted({r["why"] or "; ".join(r["bad"]) or (f"입구가 {r.get('mouth_off_mm')}mm 어긋남" if r.get("mouth_off_mm", 0) > MOUTH_OK * 1000 else f"미끄러짐 {r.get('slip_mm')}mm") for r in rs if not ok(r)})[:3]})
    table.sort(key=lambda t: (-t["success"] / t["tries"], -t["room_mm"], t["joint_deg"]))
    print("| 순위 | 길 (기울이는 쪽, 손 돌림) | 성공 | 입구 어긋남 평균/최대 | 여유 | 관절 | 손 안 미끄러짐 최대 | 실패 이유 |")
    print("|---|---|---|---|---|---|---|---|")
    for i, t in enumerate(table):
        print(f"| {i + 1}{' ★' if i < 3 else ''} | {t['way'][0]:+d}, {t['way'][1]}도 | {t['success']}/{t['tries']} | {t['off_mm_mean']}/{t['off_mm_max']}mm | {t['room_mm']}mm | {t['joint_deg']}도 | {t['slip_mm_max']}mm | {', '.join(t['fails'])} |")
    print(json.dumps({"best3": table[:3]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
