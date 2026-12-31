"""충전기 어댑터를 거치대에서 집어 멀티탭에 꽂기. ROS 없음, 길이 m, 각도 rad.

거치대와 멀티탭은 테이블에 고정하고, 자리는 사람이 팔을 손으로 끌어 한 번 잰다 (tools/probe/plug_points.py). 검출기는 세운 어댑터를 잘 못 찾는다.
꽂기: 구멍 위에서 천천히 내려가다 닿으면 멈춘다. 핀 길이만큼 못 내려갔으면 구멍을 빗나간 것이라 조금 들고 옆으로 옮겨 다시 내려간다.
핀이 들어갔으면 정한 힘까지만 눌러 끝까지 넣는다. 힘 제어 모드는 쓰지 않는다: 천천히 가는 이동을 힘으로 끊는다.
"""
from __future__ import annotations

import copy
import time

import numpy as np

from bedside_core.safety import body, joint_path

from . import put_back, top_pick
from .act_run import Halt, Touch
from .give import home_paths
from .side_pick import Miss, NoWay, Spot, guard, held_by, post_of
from .top_pick import TopRun


class Kept(Miss):
    """거치대에 도로 넣지 못해 쥔 채 홈으로 왔다."""


HOLDER, SOCKET, STRIP = "holder", "socket", "strip"


def spot_of(thing: dict, where: str) -> Spot:
    """재어 둔 자리 [x, y, z, 손가락이 벌어지는 방향] → Spot. z는 잡고 있을 때(꽂혔을 때)의 손끝 높이."""
    x, y, z, across = thing["plug"][where]
    top = z + thing["bite"]
    return Spot(x, y, z, across - np.pi / 2, top, top - thing["height"])


def missing(thing: dict) -> str:
    bad = [name for k, name in ((HOLDER, "거치대"), (SOCKET, "멀티탭 구멍"), (STRIP, "멀티탭")) if not thing["plug"].get(k)]
    return f"{', '.join(bad)} 자리를 아직 재지 않았어요 (tools/probe/plug_points.py)" if bad else ""


def fixed(thing: dict) -> list:
    """꽂기를 쓸 때 테이블에 늘 있는 것들 (body.Post): 멀티탭, 거치대와 멀티탭의 어댑터. 다른 물건을 재거나 옮길 때 피해 간다."""
    p = thing["plug"]
    if not p["use"] or missing(thing):
        return []
    x, y, half, half2, yaw = p[STRIP]
    here, there = spot_of(thing, HOLDER), spot_of(thing, SOCKET)
    return [body.Post("멀티탭", x, y, half, yaw, there.top - p["proud"], half2), post_of(there, thing), post_of(here, thing)]


def slow(cfg: dict, thing: dict, tip: str = "tip") -> dict:
    """내려가고 찾고 누르는 동안의 속도. tip="carry"면 멀티탭 위로 옮기는 동안의 속도."""
    c = copy.deepcopy(cfg)
    for s in (c["speed"], c["speed"]["low"]):
        s["tip"] = min(s["tip"], thing["plug"][tip])
    c["loop"]["max_s"] = thing["plug"]["max_s"]
    return c


def spiral(step: float, most: float) -> list:
    """가운데부터 바깥으로, 빗나갔을 때 옮겨 볼 자리들."""
    n = int(most / step + 1e-9)
    grid = [(i * step, j * step) for i in range(-n, n + 1) for j in range(-n, n + 1)]
    return sorted((g for g in grid if np.hypot(*g) <= most + 1e-9), key=lambda g: (round(np.hypot(*g), 6), np.arctan2(g[1], g[0])))


def plan(thing: dict, cfg: dict) -> tuple:
    """(거치대에서 집는 길, 든 채로 옮기는 길, 멀티탭에 놓는 길). 없으면 NoWay.
    거치대에서 빠질 만큼(plug.rise)만 들고 그 높이 그대로 옮긴다 (2026-12-31 사용자). 그럴 길이 없으면 전처럼 side.lift까지 든다."""
    try:
        return _level(thing, cfg)
    except NoWay:
        pass
    start, goal = spot_of(thing, HOLDER), spot_of(thing, SOCKET)
    pick = top_pick.plan(start, thing, cfg, turns=(0.0,))
    held = held_by(pick, start, thing, cfg["limits"]["links"])
    over, put = put_back.plan(pick.legs["up"][-1], pick.tilt, goal, thing, cfg, held)
    return pick, over, put


def _level(thing: dict, cfg: dict) -> tuple:
    start, goal, rise, links = spot_of(thing, HOLDER), spot_of(thing, SOCKET), thing["plug"]["rise"], cfg["limits"]["links"]
    low, whys = {**cfg, "side": {**cfg["side"], "lift": rise}}, []
    pick = top_pick.plan(start, thing, low, turns=(0.0,))
    held, now = held_by(pick, start, thing, links), pick.legs["up"][-1]
    for put in put_back._places(goal, pick.tilt, thing, low, whys):
        top = joint_path.line(put.legs["up"][-1], [goal.x, goal.y, start.z + rise], links)
        over = top and put_back.sweep(now, top[-1], links)
        why = "팔이 닿지 않아요" if not over else joint_path.check(now, over, cfg["limits"]) or guard(now, over, cfg, None, held)
        if not why:
            return pick, over, put
        whys.append(why)
    raise NoWay(whys[0] if whys else "옆으로 옮길 길이 없어요")


class PlugRun(TopRun):
    """pick() → plug(). plug가 구멍을 못 찾으면 Miss이고 어댑터는 손에 있다: back()으로 거치대에 도로 둔다."""
    above = None                                                       # 손끝 높이. 있으면 덜 들어가고 막혀도 rest만큼 들어갔으면 놓고, 홈으로 가지 않고 이 높이에 선다 (위에서 마저 누르는 것은 부른 쪽이 한다)
    left = 0.0                                                         # 놓을 때 덜 들어간 깊이
    deep = 0.0                                                         # 놓을 만큼은 아니지만 가장 깊이 들어간 것

    across = False                                                     # 든 채 멀티탭 위에 와 있다

    def __init__(self, cfg: dict, arm, routes: tuple, thing: dict, watch=lambda: "", say=lambda s: None):
        self.over, self.put = routes[1], routes[2]
        super().__init__(cfg, arm, routes[0], spot_of(thing, HOLDER), thing, watch, say)
        self.tries, self.seek_s = 0, 0.0                               # 눌러 본 자리 수, 찾아서 넣는 데 든 시간

    def _rests(self, deep: float) -> bool:
        """덮개에 막혔지만, 놓아도 서 있을 만큼 들어갔다."""
        return self.above is not None and deep >= self.thing["plug"]["rest"]

    def _go(self, points, text: str) -> None:
        """이미 그 자리면 움직이지 않는다. 전에는 제자리에서 0.5초씩 움직이는 명령을 냈다 (실물 2026-12-31, 한 번에 2번)."""
        if points:
            now = np.asarray(self.arm.joints(), float)
            if np.abs(np.asarray(points, float) - now).max() < 0.001 and np.linalg.norm(self._tip(points[-1])[0] - self._tip(now)[0]) < 0.0003:
                return
        super()._go(points, text)

    def _carry_slow(self) -> dict:
        """들고 옮기는 동안의 설정."""
        c = slow(self.c, self.thing, "carry")
        c["force"]["down"] = c["force"]["travel"]                      # 이 구간만 8N을 쓰지 않고 다른 이동과 같은 15N (2026-12-29 사용자 결정: 닿은 것이 없는데 출발하자마자 8.4N으로 읽혀 멈췄다)
        return c

    def _pick(self) -> None:
        """잡은 뒤 멈추지 않고, 거치대에서 빼서 그대로 멀티탭 위까지 (2026-12-31 사용자)."""
        self._reach()
        self._shut()
        old, self.c, self.leg, self.across = self.c, self._carry_slow(), "up", True
        try:
            self._go([*self.p.legs["up"][1:], *self.over], "빼서 멀티탭 위로 옮기기")
        finally:
            self.c = old
        self._rest()
        try:
            self._check_held("lift_done", "옮기다가 놓쳤어요")
        except Miss:
            self.lost = True
            raise

    def _return(self) -> None:
        self._go([*self.over[-2::-1], self.p.legs["up"][-1]], "거치대로 돌아가기")
        self.across = False

    def _leave(self) -> None:
        if self.held and self.across and not self.lost:                # 거치대 위로 돌아간 다음 내려놓는다. 여기서 곧장 내려가면 거치대에 부딪힌다
            self._return()
        super()._leave()

    def plug(self) -> str:
        return self._safely(self._plug)

    def back(self) -> str:
        def todo():
            self._return()
            self.leg = "up"
            self._leave()
        return self._safely(todo)

    def _down(self, xy, z: float, force: float, text: str) -> bool:
        """곧게 내려간다. z까지 갔으면 True, 힘 force에 닿아 멈췄으면 False."""
        old, links = self.c, self.c["limits"]["links"]
        self.c = {**slow(old, self.thing), "force": dict.fromkeys(old["force"], force)}
        try:
            self._go(joint_path.line(self.arm.joints(), [*xy, z], links, 0.002), text)
            return True
        except Touch:
            self.arm.stop()
            return False
        finally:
            self.c = old

    def _slide(self, xy, z: float, text: str) -> None:
        self._go(joint_path.line(self.arm.joints(), [*xy, z], self.c["limits"]["links"], 0.002), text)

    def _seek(self, goal: Spot, full: float, face: float, clear: float) -> tuple:
        """구멍을 찾아 끝까지 넣는다. 넣은 자리 (x, y). 높이는 손끝: full 끝까지 꽂혔을 때, face 핀 끝이 구멍 면에 닿을 때, clear 들고 옮길 때."""
        g = self.thing["plug"]
        for dx, dy in spiral(g["step"], g["search"]):
            self.tries += 1
            at = (goal.x + dx, goal.y + dy)
            self._slide(at, clear, f"{self.tries}번째 자리")
            self.force0 = np.asarray(self.arm.force(), float)      # 어댑터와 선의 무게는 뺀다. 눌러 넣는 힘도 여기서부터 센다
            done = self._down(at, full, g["touch_n"], "내려가 보기")
            z = float(self._tip(self.arm.joints())[0][2])
            if done or face - z > g["catch"]:                      # 핀이 구멍에 들어갔다
                if done or self._down(at, full, g["push_n"], "눌러 넣기"):
                    self.left = 0.0
                    return at
                z = float(self._tip(self.arm.joints())[0][2])
                self.left = max(0.0, z - full)
                if z - full <= g["short"] or self._rests(face - z):
                    return at
                if self.above is None:
                    raise Halt(f"{self.thing['name']}가 {(z - full) * 1000:.0f}mm 덜 들어가고 막혔어요")
                self.deep = max(self.deep, face - z)               # 얕게 걸린 것이다. 들어서 옆자리를 눌러 본다 (실물 2026-12-31 09:41: 5mm에서 막혔는데 한 자리만 보고 그만뒀다)
                self.say(f"핀이 {(face - z) * 1000:.0f}mm만 들어가고 막혔어요. 옆자리를 눌러 봅니다")
            self._lift(at, clear)
            self._check_held("search", "어댑터를 놓쳤어요")
        self._give_up(goal)

    def _lift(self, xy, z: float) -> None:
        """누르다 선 자리에서 든다. 눌린 힘이 남아 있어(시뮬에서 18N까지) 평소 한계(15N)로 보면 들지도 못하고 선다. 힘이 줄어드는지를 보며 든다 (ActRun._ease).
        서는 동안 커진 힘이 다 읽힌 뒤에 든다. 늦게 온 힘을 드는 동안 더 눌린 것으로 보지 않게."""
        self._settle()
        self.pressed = True
        self._slide(xy, z, "들기")

    def _near(self, goal: Spot, z: float) -> None:
        """구멍 조금 위까지는 보통 속도로 (전에는 13cm를 다 천천히 내려가 32초: 실물 2026-12-29). 힘 한계는 내려갈 때의 8N 그대로."""
        if z < float(self._tip(self.arm.joints())[0][2]):
            self._slide((goal.x, goal.y), z, "구멍 위로 내려가기")

    def _settle(self) -> None:
        self._stop_if()
        time.sleep(self.thing["plug"]["settle_s"])

    def _give_up(self, goal: Spot) -> None:
        """못 꽂았다. 멀티탭 위로 올라가 Miss: back()으로 거치대에 도로 둘 수 있다."""
        self._up_over(goal)
        raise Miss(f"{self.tries}곳을 눌러 봤지만 구멍을 못 찾았어요" + (f" (가장 깊이 들어간 것 {self.deep * 1000:.0f}mm, 놓으려면 {self.thing['plug']['rest'] * 1000:.0f}mm)" if self.deep else ""))

    def _set_down(self) -> None:
        """거치대에 도로 넣는다. 가까이서는 천천히, push_n까지만. 닿으면 들어서 조금 옆으로 다시 넣고, 끝내 안 되면 쥔 채 홈으로 가서 Kept.
        전에는 35mm/s로 내려가다 닿으면 거기 섰다 (실물 2026-12-31 09:41, 18.9N). 이보다 높은 곳에서 닿으면 전처럼 선다."""
        g, s, old = self.thing["plug"], self.c["side"], self.c
        x, y, z = (float(v) for v in self.p.grasp)
        low, high = z + s["drop"], z + s["drop"] + g["near"]
        self.end += g["max_s"]
        self._slide((x, y), high, "거치대 위로 내려가기")
        try:
            self.c = slow(old, self.thing)
            for dx, dy in spiral(g["step"], g["back"]):
                at = (x + dx, y + dy)
                self._slide(at, high, "거치대에 맞추기")
                self._settle()
                self.force0 = np.asarray(self.arm.force(), float)
                if self._down(at, low, g["push_n"], "거치대에 내려놓기") or float(self._tip(self.arm.joints())[0][2]) <= z + s["slip"]:
                    self.post = None                                   # 조금 옆에 놓였을 수 있다. 올라갈 때의 틈은 보지 않는다 (꽂은 뒤와 같다)
                    self.leg = "near"
                    return
                self._lift(at, high)
                self._check_held("put_back", "어댑터를 놓쳤어요")
        finally:
            self.c = old
        self._go([self.p.legs["up"][-1]], "거치대 위로 올라가기")
        ups = home_paths(np.asarray(self.arm.joints(), float), self.c)
        if isinstance(ups, str):
            raise Halt(ups)
        for path in ups:
            self._go(path, "쥔 채 홈으로")
        self.leg = ""
        raise Kept("거치대에 도로 넣지 못해 쥔 채 홈으로 왔어요")

    def _up_over(self, goal: Spot) -> None:
        self._slide((goal.x, goal.y), float(joint_path.pose(self.over[-1], self.c["limits"]["links"])[0][2]), "올라가기")
        self._go([self.over[-1]], "멀티탭 위")

    def _plug(self) -> None:
        g, goal = self.thing["plug"], spot_of(self.thing, SOCKET)
        self.end += g["max_s"]
        full, face, clear = goal.z, goal.z + g["pin"], goal.z + g["pin"] + g["clear"]
        old, self.c = self.c, self._carry_slow()
        try:
            if not self.across:
                self._go(self.over, "멀티탭 위로 옮기기")
            self.c = {**old, "loop": self.c["loop"]}
            self._near(goal, clear + g["near"])
            self.c = slow(old, self.thing)
            self._slide((goal.x, goal.y), clear, "구멍 바로 위로")
            t0 = time.monotonic()
            try:
                at = self._seek(goal, full, face, clear)
            finally:
                self.seek_s = time.monotonic() - t0
        finally:
            self.c = old
        self._stop_if()
        self._event("open")
        self.arm.open_gripper()
        if self.arm.width() < self.c["gripper"]["open_min"]:
            raise Halt("그리퍼가 다 열리지 않았어요")
        self.held, self.load = False, None
        self.post = None                                               # 핀을 넣은 자리가 잰 자리와 조금 다르다. 올라갈 때의 틈은 보지 않는다
        if self.above is not None:
            self._slide(at, self.above, "충전기 위로 올라가기")
            self.leg = ""
            return
        self._slide(at, float(joint_path.pose(self.put.legs["near"][0], self.c["limits"]["links"])[0][2]), "올라가기")
        ups = home_paths(np.asarray(self.arm.joints(), float), self.c)
        if isinstance(ups, str):
            raise Halt(ups)
        for path in ups:
            self._go(path, "홈으로")
        self.leg = ""
