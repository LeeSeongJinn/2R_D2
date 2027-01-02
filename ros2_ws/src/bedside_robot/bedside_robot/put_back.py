"""쥔 물건을 테이블의 다른 자리로 옮겨 내려놓는 길 (되돌리기). ROS 없음, 길이 m, 각도 rad.

내려놓기는 "그 자리에 이미 있는 물건을 잡는 길"을 거꾸로 간다: 잡는 길의 up을 거꾸로 내려가 놓고, near·front·far를 거꾸로 물러난다.
그래서 관절 범위, 높이, 바닥, 옆 물건 검사가 집을 때와 똑같이 걸린다. 옮기는 동안 손의 기울기는 바꾸지 않는다 (물건이 기울지 않게).
"""
from __future__ import annotations

import math

import numpy as np

from bedside_core.safety import body, joint_path

from . import side_pick, top_pick
from .side_pick import NoWay, Plan, Spot, guard, no_way


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def blocked(goal: Spot, thing: dict, cfg: dict) -> str:
    """원래 자리에 다른 물건이 있으면 그 이유."""
    mine = body.shell(side_pick.post_of(goal, thing), goal.table)
    for o in cfg.get("others", ()):
        if float(body.distance(mine, o).min()) < cfg["side"]["space"]:
            return o.name
    return ""


def sweep(now, end, links, step: float = 0.02):
    """손끝을 로봇 둘레로 돌려 end의 자리로 옮기는 관절 점들. 높이·거리·손 방향은 고르게 바뀌고 기울기는 그대로다. 닿지 않거나 기울기가 다르면 None."""
    (p0, r0), (p1, r1) = joint_path.frame(now, links), joint_path.frame(end, links)
    spin = r1 @ r0.T
    if spin[2, 2] < 0.9999:                                           # 0.8도 넘게 다르면 물건이 기운다
        return None
    turn, a0 = math.atan2(spin[1, 0], spin[0, 0]), math.atan2(p0[1], p0[0])
    az, d0, d1 = _wrap(math.atan2(p1[1], p1[0]) - a0), math.hypot(*p0[:2]), math.hypot(*p1[:2])
    far = max(abs(az) * max(d0, d1), abs(d1 - d0), abs(p1[2] - p0[2]), abs(turn) * 0.15)
    n, q, out = max(1, math.ceil(far / step)), np.asarray(now, float), []
    for i in range(1, n + 1):
        s = i / n
        a, d, t = a0 + az * s, d0 + (d1 - d0) * s, turn * s
        c, k = math.cos(t), math.sin(t)
        q = joint_path.reach(q, np.array([d * math.cos(a), d * math.sin(a), p0[2] + (p1[2] - p0[2]) * s]), np.array([[c, -k, 0], [k, c, 0], [0, 0, 1]]) @ r0, links)
        if q is None:
            return None
        out.append(q)
    if np.abs(out[-1] - end).max() > 0.02:                             # 손목이 반대로 감긴 채 도착했다. 거꾸로 갈 길과 이어지지 않는다
        return None
    return [*out, np.asarray(end, float)]


def _carry(now, end, cfg: dict, held):
    """쥔 채로 now에서 end까지. 막히면 더 든 다음 옮긴다. (길, "") 또는 (None, 이유)."""
    links, c, first = cfg["limits"]["links"], cfg["limits"], ""
    p, e = joint_path.frame(now, links)[0], joint_path.frame(end, links)[0]
    for z in (None, *cfg["side"]["give"]["over"]):
        if z is None:
            pts = sweep(now, end, links)
        elif z <= max(p[2], e[2]) + 0.005:
            continue
        else:
            up, down = joint_path.line(now, [p[0], p[1], z], links), joint_path.line(end, [e[0], e[1], z], links)
            mid = sweep(up[-1], down[-1], links) if up and down else None
            pts = [*up, *mid, *down[-2::-1], np.asarray(end, float)] if mid else None
        why = "팔이 닿지 않아요" if not pts else joint_path.check(now, pts, c) or guard(now, pts, cfg, None, held)
        if not why:
            return pts, ""
        first = first if first and not why.startswith("가는 길에") else why
    return None, first


def plan(now, tilt: float, goal: Spot, thing: dict, cfg: dict, held) -> tuple:
    """(옮기는 길, goal에 내려놓을 때 거꾸로 갈 Plan). now: 물건을 쥐고 들어 올린 관절, tilt: 잡을 때의 기울기, held: 쥔 물건의 점들. 없으면 NoWay."""
    return side_pick.roomiest(cfg, lambda c: _plan(now, tilt, goal, thing, c, held))


def _plan(now, tilt: float, goal: Spot, thing: dict, cfg: dict, held) -> tuple:
    whys = []
    for p in _places(goal, tilt, thing, cfg, whys):
        path, why = _carry(np.asarray(now, float), p.legs["up"][-1], cfg, held)
        if path:
            return path, p
        whys.append(why)
    raise no_way(whys, thing["name"])


def leans(goal: Spot, thing: dict, cfg: dict) -> list:
    """goal에 내려놓을 수 있는 기울기들 (side.tilt 가운데). 옆에서 잡는 물건은 집을 때의 기울기로만 내려놓으므로 이 안에서 골라 집는다. 하나도 없으면 원래 값 그대로."""
    out = [t for t in cfg["side"]["tilt"] if next(_places(goal, t, thing, cfg, []), None)]
    return out or list(cfg["side"]["tilt"])


def _places(goal: Spot, tilt: float, thing: dict, cfg: dict, whys: list):
    """goal에 있는 물건을 같은 기울기로 잡는 길들, 좋은 것부터."""
    if top_pick.from_top(thing):
        for flip in (False, True):
            try:
                yield top_pick.plan(goal, thing, cfg, flip=flip, turns=(0.0,))          # 쥔 물건은 이미 손가락에 맞춰져 있다
            except NoWay as e:
                whys.append(str(e))
        return
    for turn, lean in side_pick.ways(goal, cfg["side"], None, thing.get("round", False)):
        if abs(lean - tilt) > 1e-6:
            continue
        p: Plan | None = side_pick._paths(goal, turn, lean, cfg)
        why = side_pick._why_not(p, side_pick.post_of(goal, thing), cfg) if p else "팔이 닿지 않아요"
        if why:
            whys.append(why)
        else:
            yield p
