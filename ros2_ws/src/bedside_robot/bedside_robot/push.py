"""곽티슈 상자를 밀어서 옮기기. 폭이 12cm라 그리퍼(10cm)로 잡을 수 없다. ROS 없음, 길이 m, 각도 rad.

손가락을 닫고 수직으로 세워, 상자의 옆면 뒤로 내려가 그 면에 똑바로 민다. 비스듬히 밀면 상자가 돌기 때문이다.
그래서 한 번에 갈 수 있는 방향은 네 옆면의 방향뿐이고, 목표가 비스듬하면 두 번에 나눠 민다 (부른 쪽이 홈에서 다시 재고 또 부른다).
Spot.z는 손끝을 내릴 높이다 (top_pick.grasp_z): 손가락만 닿고 손바닥은 상자 위에 있게 높이 잡는다.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from bedside_core.safety import body, joint_path

from .act_run import Halt
from .give import home_paths, slow_cfg
from .side_pick import SideRun, Spot, guard, no_way, post_of
from .top_pick import _above

LEGS = ("far", "near", "touch", "push", "off", "up")       # 상자 뒤 위로, 내려가기, 상자에 닿기까지, 밀기, 떨어지기, 올라가기


@dataclass
class Push:
    legs: dict             # LEGS마다 관절 점들. 첫 점은 그 구간을 시작하는 자리
    end: np.ndarray        # 다 밀었을 때 상자 가운데 (x, y)
    front: list            # 그때 상자의 맨 앞 (x, y, 손끝 높이). 사람과의 거리를 볼 때 손끝 앞의 상자까지 넣는다
    load: np.ndarray       # 닿은 뒤 손과 함께 움직이는 상자의 점들
    left: float            # 다 민 뒤 목표까지 남는 거리


def slow(cfg: dict, thing: dict) -> dict:
    """환자 쪽으로 가는 일이라 건네기의 속도와 힘을 쓰고, 미는 속도와 힘은 더 낮춘다."""
    c, p = slow_cfg(cfg), thing["push"]
    c["speed"]["low"]["tip"] = min(c["speed"]["low"]["tip"], p["tip"])
    return c


def off(at, goal) -> float:
    """목표 구역(goal: [[x0, x1], [y0, y1]])까지 남은 거리. 안이면 0."""
    (x0, x1), (y0, y1) = goal
    return float(np.hypot(max(x0 - at[0], 0, at[0] - x1), max(y0 - at[1], 0, at[1] - y1)))


def ways(spot: Spot, goal, thing: dict, reach=(0.0, 9.0)) -> list:
    """[(남는 거리, 미는 방향, 미는 거리, 그쪽 절반 폭)], 목표에 가까이 가는 것부터. 더 갈 필요가 없으면 [].
    reach: 로봇에서 이 거리 안에 두어야 다음에 또 밀 수 있다."""
    p, at, out = thing["push"], np.array([spot.x, spot.y]), []
    before = off(at, goal)
    for k in range(4):
        a = spot.yaw + k * np.pi / 2
        d = np.array([np.cos(a), np.sin(a)])
        ends = [(round(off(at + s * d, goal), 4), float(s)) for s in np.linspace(p["least"], p["most"], 25)]
        ends = [(left, s) for left, s in ends if left <= p["near"] or reach[0] <= np.hypot(*(at + s * d)) <= reach[1]]
        if ends:
            left, s = min(ends)                                              # 같은 만큼 남으면 덜 미는 쪽
            if before - left >= p["least"] / 2:
                out.append((left, d, s, thing["half"] if k % 2 == 0 else thing["half2"]))
    return sorted(out, key=lambda w: (w[0], w[2]))


def _why_not(legs: dict, load, spot: Spot, thing: dict, cfg: dict) -> str:
    post = post_of(spot, thing)
    for name in LEGS:
        now, pts = legs[name][0], legs[name][1:]
        near = post if name in ("far", "near") else None
        why = joint_path.check(now, pts, cfg["limits"]) or guard(now, pts, cfg, near, load if name == "push" else None)
        if why:
            return why
    back = home_paths(legs["up"][-1], cfg)
    return back if isinstance(back, str) else ""


def _pushes(spot: Spot, goal, thing: dict, cfg: dict, whys: list):
    """검사를 모두 통과한 한 번 밀기들, 목표에 가까이 가는 것부터. 안 되는 까닭은 whys에 쌓는다."""
    p, links, home = thing["push"], cfg["limits"]["links"], np.asarray(cfg["start_joints"], float)
    r = joint_path.frame(home, links)[1]
    yaw = float(np.arctan2(r[1, 0], r[0, 0]))
    for left, d, s, half in ways(spot, goal, thing, cfg["side"]["area"]["r"]):
        at = np.array([spot.x, spot.y])
        face = at - d * (half + p["finger"])                                 # 손끝이 이 자리면 손가락이 상자에 닿는다
        start, end = face - d * p["stand"], face + d * s
        across = float(np.arctan2(d[1], d[0])) + np.pi / 2                   # 손가락이 벌어지는 쪽을 미는 방향과 직각으로 (넓게 닿게)
        near = (across - yaw + np.pi / 2) % np.pi - np.pi / 2
        ok = None
        for turn in [t + k for k in p["skew"] for t in (near, near - np.sign(near or 1.0) * np.pi)]:
            for h in cfg["side"]["hover"]:
                q = _above(home, Spot(*start, spot.z, 0.0, spot.top), h, yaw + turn, links, cfg["aim"]["turn_step"])
                legs, now = None, q
                if q is not None:
                    legs = {"far": [home, *joint_path.split(home, [q], 0.05)[1:]]}
                    back = end - d * p["stand"]
                    for name, to in (("near", (*start, spot.z)), ("touch", (*face, spot.z)), ("push", (*end, spot.z)), ("off", (*back, spot.z)), ("up", (*back, h))):
                        pts = joint_path.line(now, np.array(to), links)
                        if not pts:
                            legs = None
                            break
                        legs[name], now = [now, *pts], pts[-1]
                if not legs:
                    whys.append("팔이 닿지 않아요")
                    continue
                load = body.in_hand(body.shell(post_of(spot, thing), spot.table), legs["push"][0], links)
                why = _why_not(legs, load, spot, thing, cfg)
                if not why:
                    c = at + d * s
                    ok = Push(legs, c, [*(c + d * half).tolist(), spot.z], load, left)
                    break
                whys.append(why)
            if ok:
                break
        if ok:
            yield ok


def route(spot: Spot, goal, thing: dict, cfg: dict, tries: int) -> list:
    """목표까지 tries번 안에 가는 밀기들. 중간에 두고 오지 않게, 끝까지 가는 길이 없으면 출발하지 않는다 (NoWay). cfg는 slow()를 거친 것.
    상자가 그 사이 돌거나 미끄러질 수 있으므로 부른 쪽은 첫 번째만 쓰고 다시 재서 부른다."""
    whys, dead = [], set()

    def go(s: Spot, n: int):
        for p in _pushes(s, goal, thing, cfg, whys):
            if p.left <= thing["push"]["near"]:
                return [p]
            key = (n, *(round(v, 2) for v in p.end))
            if n > 1 and key not in dead:
                rest = go(replace(s, x=float(p.end[0]), y=float(p.end[1])), n - 1)
                if rest:
                    return [p, *rest]
                dead.add(key)
        return None
    got = go(spot, tries)
    if not got:
        raise no_way(whys or ["밀 방향이 없어요"], thing["name"])
    return got


class PushRun(SideRun):
    """Push 하나를 따라 밀고 홈으로 돌아온다. 문제가 있으면 멈춘 뒤 이유를, 잘 되면 ""를 돌려준다. go()만 부른다."""

    def __init__(self, cfg: dict, arm, p: Push, spot: Spot, thing: dict, watch=lambda: "", say=lambda s: None):
        super().__init__(cfg, arm, p, spot, thing, watch, say)

    def go(self) -> str:
        return self._safely(self._push)

    def _leg(self, name: str, text: str, force: float = 0.0) -> None:
        old, self.leg = self.c["force"], name
        self.held = name not in ("far", "near")              # 닿은 뒤에는 상자와의 틈을 보지 않는다
        self.load = self.p.load if name == "push" else None
        if force:
            self.c = {**self.c, "force": {k: min(v, force) for k, v in old.items()}}
        try:
            self._go(self.p.legs[name][1:], text)
        finally:
            self.c = {**self.c, "force": old}

    def _push(self) -> None:
        name, n = self.thing["name"], self.thing["push"]["force_n"]
        if np.abs(np.asarray(self.arm.joints()) - self.c["start_joints"]).max() > self.c["loop"]["start_tol"]:
            raise Halt("홈 자세가 아니에요")
        self.force0 = np.asarray(self.arm.force(), float)
        self._stop_if()
        self.arm.close_gripper()
        w = self.arm.width()
        if w > self.thing["push"]["closed"]:
            raise Halt(f"그리퍼가 닫히지 않았어요 ({w * 1000:.0f}mm)")
        self.arm.holding = False                 # 빈 손가락으로 민다
        self._leg("far", f"{name} 뒤로 가기")
        self._leg("near", "내려가기")
        self._leg("touch", f"{name}에 다가가기", n)
        self.arm.front = self.p.front                        # 이제부터 상자도 함께 간다
        try:
            self._leg("push", "밀기", n)
        finally:
            self.arm.front = None
        self._leg("off", "떨어지기")
        self._leg("up", "올라가기")
        paths = home_paths(np.asarray(self.arm.joints(), float), self.c)
        if isinstance(paths, str):
            raise Halt(paths)
        for path in paths:
            self._go(path, "홈으로")
        self.arm.open_gripper()
        if self.arm.width() < self.c["gripper"]["open_min"]:
            raise Halt("그리퍼가 다 열리지 않았어요")
