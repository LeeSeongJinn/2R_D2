"""옆에서 잡기: 카메라로 물건을 계속 보며 다가가 → 가까이에서 다시 재고 → 앞에 서고 → 곧게 다가가 멈추고 → 닫고 → 올린다. ROS 없음, 길이 m, 각도 rad.

티슈와 같은 방법이다: 멈춰서 본다 → 남은 길을 다시 만들어 전부 검사한다 → 움직인다. 홈에서 잰 자리만 믿고 갔다가, 그 사이 옮겨진 병을 4.6cm 비껴 빈손으로 닫았다 (2026-12-24 19:35).
팔꿈치는 위, 팔뚝은 아래로, 물건을 보는 방향보다 왼쪽으로 조금(side.turn) 비껴 들어간다. 손은 수평에서 조금(side.tilt) 아래를 본다.
로봇의 왼쪽으로 크게 돌아 들어가는 길은 버렸다: 실물에서 다가가다가 46N으로 멈췄고, 사용자가 그렇게 관절을 돌리지 말라고 했다.
1·2·3번 관절은 홈에서 고르게 돌고, 손목(4·5·6번)은 가는 내내 카메라가 물건을 보게 맞춘다 (시연 사진에 물건이 계속 남는다).
물건 자리는 부를 때마다 카메라로 잰 값이다. 길은 움직이기 전에 전부 만들어 검사하고, 이동과 감시(힘, 속도, 도착, 멈춤)는 ActRun 것을 그대로 쓴다.
"""
from __future__ import annotations

import copy
import itertools
import math
import time
from dataclasses import dataclass, replace

import numpy as np

from bedside_core.korean import josa
from bedside_core.safety import body, joint_path

from .act_run import ActRun, Halt, Touch

LEGS = ("far", "front", "near", "up")          # 멀리서 오기, 앞에 서기, 다가가기, 들어 올리기. 돌아올 때는 거꾸로


class NoWay(RuntimeError):
    """이 자리의 물건은 옆에서 잡을 수 없다. 이유."""


class NoUse(NoWay):
    """잡을 수는 있는데 그다음 할 일(건네기, 내려놓기)까지 되는 길이 하나도 없다. 다시 재도 같다."""


class Miss(Halt):
    """길은 다 갔는데 물건을 잡지 못했다."""


@dataclass
class Spot:
    """카메라로 잰 물건. z는 가운데 높이, yaw는 옆면이 베이스 x축에서 돌아간 각도, top은 꼭대기 높이."""
    x: float
    y: float
    z: float
    yaw: float
    top: float
    table: float = -0.005     # 물건 자리의 테이블 높이


@dataclass
class Plan:
    turn: float           # 로봇에서 물건을 보는 방향에서 비껴 들어가는 각도
    tilt: float           # 손이 수평에서 아래로 기운 각도
    grasp: np.ndarray     # 멈춰서 닫을 때의 손끝 자리
    legs: dict            # LEGS마다 관절 점들. 첫 점은 그 구간을 시작하는 자리
    down: np.ndarray      # 내려놓는 자리의 관절
    table: float = -0.005


def merge(act: dict, side: dict) -> dict:
    """act.yaml 위에 side.yaml을 겹친 설정. act는 고치지 않는다."""
    c = copy.deepcopy(act)
    for k, v in side.items():
        if isinstance(v, dict) and isinstance(c.get(k), dict):
            c[k].update(v)                     # limits, force: side.yaml에 적은 것만 바꾼다
        else:
            c[k] = v
    return c


def for_thing(cfg: dict, thing: dict) -> dict:
    """물건 하나에만 쓰는 값(things.<물건>.only)을 겹친 설정. 다른 물건의 값은 바뀌지 않는다."""
    c = copy.deepcopy(cfg)
    for part, v in thing.get("only", {}).items():
        for k, x in v.items():
            c[part][k] = {**c[part][k], **x} if isinstance(x, dict) else x
    return c


def grip_z(table: float, top: float, thing: dict) -> float:
    """옆에서 잡을 손끝 높이: 물건에 정해 둔 높이(grip, 테이블에서). 없으면 가운데.
    lowest가 있으면 테이블이 낮게 재져도 그보다 낮게 가지 않는다. 다만 몸통(body_z) 위로는 올리지 않는다."""
    if "grip" not in thing:
        return (table + top) / 2
    return max(table + thing["grip"], min(thing.get("lowest", -1.0), table + thing["body_z"][1]))


def facing(az: float, tilt: float) -> np.ndarray:
    """손끝 방향 (3x3): az 쪽으로, 수평에서 tilt만큼 아래로 본다. 카메라가 위, 손가락은 좌우로 벌어진다."""
    z = np.array([math.cos(az) * math.cos(tilt), math.sin(az) * math.cos(tilt), -math.sin(tilt)])
    x = np.array([-math.sin(az), math.cos(az), 0.0])
    return np.column_stack([x, np.cross(z, x), z])


def _spin(v) -> np.ndarray:
    a = float(np.linalg.norm(v))
    if a < 1e-12:
        return np.eye(3)
    x, y, z = np.asarray(v) / a
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + math.sin(a) * k + (1 - math.cos(a)) * k @ k


def _between(a, b) -> np.ndarray:
    """방향 a를 b로 옮기는 가장 작은 회전."""
    v, c = np.cross(a, b), float(np.dot(a, b))
    s = float(np.linalg.norm(v))
    return np.eye(3) if s < 1e-12 else _spin(v / s * math.atan2(s, c))


def _angles(m) -> np.ndarray:
    """회전 (3x3) → 회전 벡터 (180도보다 작을 때)."""
    v = np.array([m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1]]) / 2
    s = float(np.linalg.norm(v))
    return np.zeros(3) if s < 1e-12 else v / s * math.atan2(s, (np.trace(m) - 1) / 2)


def _shoulder(p, r, links):
    """손끝이 p, 방향이 r일 때의 1·2·3번 관절 (팔꿈치는 위). 닿지 않으면 None."""
    up, a, b, tip = links[0][2] + links[1][2], links[2][2], links[3][2] + links[4][2], links[5][2] + links[6][2]
    w = p - r[:, 2] * tip
    far, h = math.hypot(w[0], w[1]), w[2] - up
    c = (far * far + h * h - a * a - b * b) / (2 * a * b)
    if abs(c) > 1:
        return None
    q3 = math.acos(c)
    return np.array([math.atan2(w[1], w[0]), math.atan2(far, h) - math.atan2(b * math.sin(q3), a + b * math.cos(q3)), q3])


def _wrist(q, r, near) -> np.ndarray:
    """앞의 세 관절이 q일 때 손끝 방향이 r이 되는 4·5·6번 관절. 앞 값(near)과 이어지는 쪽."""
    a, b = q[0], q[1] + q[2]
    m = (np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
         @ np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])).T @ r
    out = []
    for s in (1, -1):
        w = np.array([math.atan2(s * m[1, 2], s * m[0, 2]), s * math.acos(max(-1.0, min(1.0, m[2, 2]))), math.atan2(s * m[2, 1], -s * m[2, 0])])
        out.append(near + (w - near + math.pi) % (2 * math.pi) - math.pi)
    return min(out, key=lambda w: np.abs(w - near).max())


def swing(home, p1, r1, look, links, n: int = 80):
    """home에서 손끝 자리 p1, 방향 r1까지 돌아 들어가는 관절 점 n개. 가는 내내 look(물건 가운데)이 사진에서 고르게 움직인다. 닿지 않으면 None."""
    home, tip = np.asarray(home, float), links[5][2] + links[6][2]
    end = _shoulder(p1, r1, links)
    if end is None:
        return None
    p0, r0 = joint_path.frame(home, links)
    see0, see1 = (r.T @ (look - (p - r[:, 2] * tip)) for p, r in ((p0, r0), (p1, r1)))      # 손목에서 본 물건 방향 (손끝 좌표계)
    see0, see1, w = see0 / np.linalg.norm(see0), see1 / np.linalg.norm(see1), _angles(r0.T @ r1)
    out, near = [], home[3:]
    for i in range(1, n + 1):
        s = i / n
        q = home[:3] + (end - home[:3]) * s
        p, r = joint_path.frame(np.r_[q, home[3:]], links)
        to = look - (p - r[:, 2] * tip)                                                     # 손목 가운데는 앞의 세 관절이 정한다
        r = r0 @ _spin(w * s)
        r = _between(r @ (see0 + (see1 - see0) * s) / np.linalg.norm(see0 + (see1 - see0) * s), to / np.linalg.norm(to)) @ r
        near = _wrist(q, r, near)
        out.append(np.r_[q, near])
    last = joint_path.reach(out[-1], p1, r1, links)                                         # 관절 사이의 몇 mm 어긋남까지 맞춘다
    if last is None or np.abs(last - out[-1]).max() > 0.07:
        return None
    return [*out[:-1], last]


def _paths(spot: Spot, turn: float, tilt: float, cfg: dict, far=None):
    """홈에서 가서 잡아 올리는 길 전부. far(이미 지나온 관절 점들)가 있으면 그 끝에서 이어 간다. 닿지 않는 곳이 있으면 None."""
    s, links, home = cfg["side"], cfg["limits"]["links"], np.array(cfg["start_joints"] if far is None else far[-1], float)
    r1, mid = facing(math.atan2(spot.y, spot.x) + turn, tilt), np.array([spot.x, spot.y, spot.z])
    grasp = mid - r1[:, 2] * s["back"]
    start = grasp + [0, 0, s["above"]] if s.get("above") else grasp - r1[:, 2] * s["stand"]      # 컵은 바로 위에서 똑바로 내려온다 (tools/grasp/cup_side.py와 같게)
    come = swing(home, start, r1, mid, links)
    near = come and joint_path.line(come[-1], grasp, links)
    up = near and joint_path.line(near[-1], grasp + [0, 0, s["lift"]], links)
    down = near and joint_path.reach(near[-1], grasp + [0, 0, s["drop"]], r1, links)
    if not up or down is None:
        return None
    come, rest = [home, *come], {"near": [come[-1], *near], "up": [near[-1], *up]}
    if far is not None:
        return Plan(turn, tilt, grasp, {"far": list(far), "front": come, **rest}, down, spot.table)
    tips = [joint_path.pose(q, links)[0] for q in come]
    low = [i for i, p in enumerate(tips) if p[2] < s["split_z"] or np.linalg.norm(p - mid) < s["look"]]
    cut = low[0] - 1 if low else len(come) - 2                                              # come[cut]에서 멈춰 다시 잰다. 거기까지는 높은 길
    if cut < 1:
        return None
    return Plan(turn, tilt, grasp, {"far": come[:cut + 1], "front": come[cut:], **rest}, down, spot.table)


def post_of(spot: Spot, thing: dict) -> body.Post:
    return body.Post(thing["name"], spot.x, spot.y, thing.get("widest", thing["half"]), spot.yaw, spot.top, thing.get("half2", 0.0), thing.get("round", False))


def guard(now, points, cfg: dict, post=None, held=None) -> str:
    """그리퍼·카메라·손목이 테이블, 잡을 물건, 옆의 다른 물건(cfg["others"]), 금지 구역에 닿는지. held: 쥔 물건의 점들 (body.in_hand)."""
    s = cfg["side"]
    return body.check(now, points, cfg["limits"]["links"], cfg["body"], s["floor"], post, s["gap"], cfg.get("others", ()), s["space"], held, cfg["limits"]["forbidden_boxes"], s.get("least"), cfg["limits"].get("arm_radius", 0.0))


def held_by(p: Plan, spot: Spot, thing: dict, links) -> np.ndarray:
    """닫은 뒤 손과 함께 움직이는 물건의 점들. 목이 좁은 병(thing.neck)은 몸통 상자 위에 둥근 목을 얹는다."""
    post, neck = post_of(spot, thing), thing.get("neck")
    if not neck:
        pts = body.shell(post, spot.table)
    else:
        from_z = spot.table + neck["from"]
        pts = np.concatenate([body.shell(replace(post, top=from_z), spot.table), body.shell(replace(post, half=neck["half"], half2=0.0, round=True), from_z)])
    return body.in_hand(pts, p.legs["up"][0], links)


def _why_not(p: Plan, post: body.Post, cfg: dict, legs=LEGS) -> str:
    """앞으로 갈 길(legs) 전부의 검사. 들어 올리는 동안은 물건과의 틈을 보지 않는다. 돌아올 때는 같은 길이라 따로 보지 않는다."""
    c, held = cfg["limits"], None
    for name in legs:
        now, points = p.legs[name][0], p.legs[name][1:]
        if name == "up":
            held = body.in_hand(body.shell(post, p.table), now, c["links"])
        why = joint_path.check(now, points, c) or guard(now, points, cfg, None if name == "up" else post, held)
        if why:
            return why
    return ""


def ways(spot: Spot, s: dict, near=None, free: bool = False) -> list:
    """들어갈 (방향, 기울기)들, 좋은 것부터: 네모난 물건의 옆면에 똑바른 것, side.tilt에서 앞에 적은 것, near(없으면 side.turn)에 가까운 것.
    방향은 side.turn에서 작은 쪽으로 spread, 큰 쪽으로 past 안만 쓰고, 옆면과는 skew까지 비뚤어도 된다. free: 둥근 물건이라 옆면이 없다."""
    quarter, step, near = math.pi / 2, math.radians(5), s["turn"] if near is None else near
    if free:
        n, m = int(s["spread"] / step + 1e-9), int(s["past"] / step + 1e-9)
        return [w[-2:] for w in sorted((k, round(abs(s["turn"] + i * step - near), 6), s["turn"] + i * step, tilt) for i in range(-n, m + 1) for k, tilt in enumerate(s["tilt"]))]
    side = spot.yaw - math.atan2(spot.y, spot.x) - s["turn"]
    first, n = (side + quarter / 2) % quarter - quarter / 2, round(s["skew"] / step)         # side.turn에서 가장 가까운 옆면까지의 각도 (-45~45도)
    out = {(abs(i), k, round(abs(s["turn"] + face + i * step - near), 6), s["turn"] + face + i * step, tilt)
           for face in (first - quarter, first, first + quarter) for i in range(-n, n + 1) if -s["spread"] - 1e-9 <= face + i * step <= s["past"] + 1e-9
           for k, tilt in enumerate(s["tilt"])}
    return [w[-2:] for w in sorted(out)]


def roomiest(cfg: dict, find):
    """옆 물건과의 틈을 넓은 것부터 좁혀 가며 find(설정)를 해 본다 (side.spaces, 되돌리기만 쓴다). 없으면 side.space 하나로. 끝까지 없으면 가장 좁은 틈의 NoWay."""
    side = cfg["side"]
    *more, last = side.get("spaces") or [side["space"]]
    for space in more:
        try:
            return find({**cfg, "side": {**side, "space": space}})
        except NoWay:
            pass
    return find({**cfg, "side": {**side, "space": last}})


def plan(spot: Spot, thing: dict, cfg: dict, old: Plan | None = None, ok=None, avoid=()) -> Plan:
    """검사를 모두 통과한 길. old가 있으면 그 far의 끝(지금 선 자리)에서 이어 가는 길. 없으면 NoWay(처음 고른 방향의 이유). ok, avoid: choose 참고."""
    return roomiest(cfg, lambda c: _plan(spot, thing, c, old, ok, avoid))


def _plan(spot: Spot, thing: dict, cfg: dict, old, ok, avoid) -> Plan:
    whys, far = [], []

    def found():
        for turn, tilt in ways(spot, cfg["side"], old and old.turn, thing.get("round", False)):
            p = _paths(spot, turn, tilt, cfg, old and old.legs["far"])
            why = _why_not(p, post_of(spot, thing), cfg, LEGS[1:] if old else LEGS) if p else "팔이 닿지 않아요"
            if why:
                whys.append(why)
                far.append(p)
            else:
                yield p
        if not old and not short:
            yield from by_detour(far, post_of(spot, thing), cfg)
    short = cfg["side"].get("shortest", False)
    ready = by_length(found(), [] if old else far, spot, thing, cfg) if short else found()
    return choose(ready, whys, thing["name"], cfg, ok, avoid, None if old else lambda p: _why_not(p, post_of(spot, thing), cfg, LEGS[:1]))


def length(p: Plan) -> float:
    """홈에서 잡는 자리까지 관절이 도는 양 (rad): 점마다 가장 많이 도는 관절을 더한 것."""
    q = np.concatenate([np.array(p.legs[n], float) for n in ("far", "front", "near")])
    return float(np.abs(np.diff(q, axis=0)).max(1).sum())


def by_length(found, blocked: list, spot: Spot, thing: dict, cfg: dict):
    """되는 길을 짧은 것부터 (side.shortest, 녹화에서 켠다). blocked: found를 다 보는 동안 채워지는 막힌 길들.
    네모난 물건은 똑바로 잡는 것이 먼저다: 길이만 보면 2~5% 줄자고 병을 25도 비뚤게 잡았다 (계산 2026-12-30). 둥근 컵은 21% 줄었다."""
    post, quarter = post_of(spot, thing), math.pi / 2

    def key(p) -> tuple:
        off = (spot.yaw - math.atan2(spot.y, spot.x) - p.turn + quarter / 2) % quarter - quarter / 2
        return 0 if thing.get("round") else round(abs(off) / math.radians(5)), length(p)
    ready = sorted(found, key=key)
    blocked = sorted((p for p in blocked if p), key=key)
    if ready and thing.get("round"):                             # 돌아가도 더 짧을 수 있는 것만 돌아가 본다
        best = length(ready[0])
        ready = sorted([*ready, *by_detour([p for p in blocked if length(p) < best], post, cfg, best)], key=key)
    yield from ready
    if not ready:
        yield from sorted(by_detour(blocked, post, cfg), key=key)


class Avoid(list):
    """다음에 피할 것. 목록에는 못 집은 관절 자세들, bumps에는 부딪힌 것이 있을 만한 점들. 새것만 몇 개 남긴다.
    along(길): 집은 다음에 지나갈 관절 자세들 (건네러 가는 길도 보려고)."""
    along = None

    def __init__(self):
        super().__init__()
        self.bumps: list = []

    def add(self, q, most: int = 5) -> None:
        self.append(np.asarray(q, float))
        del self[:-most]

    def bump(self, path, q, cfg: dict, most: int = 5) -> None:
        """path를 가다가 q에서 부딪혔다. 닿은 곳은 모르지만, 거기까지 손이 지나온 자리는 비어 있던 곳이다. 그래서 q에서 처음 들어간 자리의 점들만 남긴다."""
        links, boxes = cfg["limits"]["links"], [b for bs in cfg["body"].values() for b in bs]
        p, r = joint_path.frame(q, links)
        pts = np.concatenate([body.skin(b, 0.015) for b in boxes]) @ r.T + p
        path = np.asarray(path, float)
        if np.linalg.norm(p - joint_path.pose(path[0], links)[0]) < cfg["side"]["moved"]:
            return
        path = joint_path.split(path[0], path[1:int(np.abs(path - q).max(1).argmin()) + 1], 0.02) if len(path) > 1 else path
        fresh = np.ones(len(pts), bool)
        for x in path:
            p2, r2 = joint_path.frame(x, links)
            if np.abs((p + r @ [0, 0, -0.2]) - (p2 + r2 @ [0, 0, -0.2])).max() > 0.02:             # 멈추기 전 2cm에서 이미 닿았을 수 있다
                fresh &= ~_inside(pts, p2, r2, boxes, 0.0)
        self.bumps.append(pts[fresh] if fresh.any() else pts)
        del self.bumps[:-most]

    def risk(self, poses, cfg: dict, most: float = float("inf")) -> float:
        """이 관절 자세들을 지날 때, 부딪힌 것이 있을 만한 점들 가운데 손이 다시 지나는 비율 (부딪힌 일마다 0~1, 더한 값). most를 넘으면 더 세지 않는다."""
        links, boxes = cfg["limits"]["links"], [b for bs in cfg["body"].values() for b in bs]
        fr = [joint_path.frame(q, links) for q in poses]
        out, home = 0.0, joint_path.frame(cfg["start_joints"], links)
        for pts in self.bumps:
            pts = pts[~_inside(pts, *home, boxes, cfg["side"]["shy"])]                      # 홈에 서 있을 때도 손에 붙어 있는 자리는 어느 길로 가도 같다
            if not len(pts):
                continue
            hit = np.zeros(len(pts), bool)
            for p, r in fr:
                hit |= _inside(pts, p, r, boxes, cfg["side"]["shy"])
                if out + hit.mean() > most:
                    return float("inf")
            out += float(hit.mean())
        return out


def _inside(pts, p, r, boxes, near: float) -> np.ndarray:
    at, out = (pts - p) @ r, np.zeros(len(pts), bool)
    for lo, hi in boxes:
        out |= ((at > np.asarray(lo) - near) & (at < np.asarray(hi) + near)).all(1)
    return out


def detours(p: Plan, cfg: dict):
    """홈에서 다가가는 구간만 다르게 가는 길들, 짧은 것부터: 다른 관절 자세 하나를 거쳐 간다. 같은 물음에는 늘 같은 길들이다."""
    home, end, m, s = np.asarray(p.legs["far"][0], float), np.asarray(p.legs["far"][-1], float), cfg["limits"], cfg["side"]
    lo = np.maximum(np.minimum(home, end) - s["around"], np.array(m["joint_min"]) + 0.02)
    hi = np.maximum(np.minimum(np.maximum(home, end) + s["around"], np.array(m["joint_max"]) - 0.02), lo)
    vias = [np.r_[end[0], home[1:]], np.r_[home[0], end[1:]], *np.random.default_rng(0).uniform(lo, hi, (s["detours"], 6))]
    for via in sorted(vias, key=lambda v: np.abs(v - home).max() + np.abs(end - v).max()):
        q = copy.copy(p)
        q.legs = {**p.legs, "far": [home, *joint_path.split(home, [via, end], 0.05)[1:]]}
        yield q


def by_detour(plans, post, cfg: dict, most: float = math.inf):
    """홈에서 다가가는 구간만 막힌 길들(plans)을, 다른 관절 자세를 거쳐 돌아가서 되는 길로 바꾼 것들. most보다 긴 길은 보지 않는다."""
    tried = []
    for p in plans:
        end = p and np.asarray(p.legs["near"][-1], float)
        if p is None or any(np.abs(end - x).max() < cfg["side"]["other"] for x in tried) or _why_not(p, post, cfg, LEGS[1:]):
            continue
        tried.append(end)
        good = next((d for d in itertools.takewhile(lambda d: length(d) < most, detours(p, cfg)) if not _why_not(d, post, cfg, LEGS[:1])), None)
        if good:
            yield good


def choose(found, whys: list, name: str, cfg: dict, ok=None, avoid=(), look=None) -> Plan:
    """길들(found, 좋은 것부터) 가운데 처음으로 되는 것. 하나가 안 되면 다른 관절 자세로 넘어간다.
    ok(길): 집은 다음 할 일까지 되는지, 안 되면 이유. avoid(Avoid): 전에 못 집은 자세를 지나는 길은 다른 길이 없을 때만 쓰고, 부딪힌 적이 있으면 그 자리를 가장 덜 지나는 길부터 쓴다.
    look(길): 돌아가는 길(detours)이 검사를 통과하는지. 없으면(이미 출발했으면) 돌아가는 길을 보지 않는다."""
    near, later, bad, first = cfg["side"]["other"], [], [], ""

    def grasp(p):
        return np.asarray(p.legs["near"][-1], float)

    def whole(p, legs=LEGS) -> np.ndarray:
        more = avoid.along(p) if getattr(avoid, "along", None) else []
        return np.concatenate([np.array(p.legs[n], float) for n in legs] + ([joint_path.split(p.legs["up"][-1], more, 0.05)] if len(more) else []))

    def good(p) -> bool:
        nonlocal first
        why = ok(p) if ok else ""
        if why:
            first = first or why
            bad.append(grasp(p))
        return not why
    if getattr(avoid, "bumps", None):
        some = []
        for p in found:
            if not any(np.abs(grasp(p) - grasp(x)).max() < near for x in some):             # 거의 같은 자세는 하나만
                some.append(p)
        most, found = cfg["side"]["again"], []
        for p in some:
            left = most - avoid.risk(whole(p, LEGS[1:]), cfg)                                # 물건 앞부터 건네주기까지는 자세가 정한다
            if left >= 0:
                found += [d for d in itertools.islice((d for d in itertools.chain([p], detours(p, cfg) if look else ()) if avoid.risk(d.legs["far"], cfg, left) <= left and (d is p or not look(d))), 1)]
        if some and not found:
            raise NoUse(f"전에 부딪힌 자리를 피해 갈 길이 없어요. {josa(name, '을를')} 옮기거나 로봇이 가는 길을 치워 주세요")
    for p in found:
        if len(avoid) and any(np.abs(whole(p) - x).max(1).min() < near for x in avoid):
            later.append(p)
        elif not any(np.abs(grasp(p) - x).max() < near for x in bad) and good(p):            # 방금 안 된 자세와 거의 같은 것은 건너뛴다
            return p
    for p in later:
        if good(p):
            return p
    if first:
        raise NoUse(first)
    raise no_way(whys or ["팔이 닿지 않아요"], name)


def no_way(whys: list, name: str) -> NoWay:
    """못 가는 이유들에서 사람이 풀 수 있는 것을 먼저 말한다: 다른 물건이 막으면 그 물건, 아니면 처음 고른 방향의 이유."""
    block = next((w for w in whys if w.startswith("가는 길에")), "")
    if block:
        return NoWay(f"{block}. 조금 떨어뜨려 주세요")
    return NoWay(f"{whys[0] if whys else '들어갈 방향이 없어요'}. {josa(name, '을를')} 조금 돌리거나 옮겨 주세요")


def turned(cfg: dict) -> dict:
    """홈 자세로 좌우를 돌아볼 때(side.glance) 쓰는 설정. 1번 관절의 범위만, 돌아보는 각도까지 넓힌다. act.yaml의 1번 관절 범위 안이다."""
    c = copy.deepcopy(cfg)
    m, at = c["limits"], [c["start_joints"][0] + g for g in c["side"].get("glance", ())] or [c["start_joints"][0]]
    m["joint_min"], m["joint_max"] = [min(m["joint_min"][0], min(at) - 0.02), *m["joint_min"][1:]], [max(m["joint_max"][0], max(at) + 0.02), *m["joint_max"][1:]]
    return c


def widen(cfg: dict, now) -> dict:
    """홈으로 돌아올 때만 쓰는 설정. 사람이 손으로 옮겨 둔 지금 자세의 관절이나 기울기가 범위를 조금(side.outside) 벗어나 있으면 거기까지만 넓힌다. 돌아보다 선 자세에서도 온다."""
    c, now, t = copy.deepcopy(cfg), np.asarray(now, float), turned(cfg)
    if not cfg["limits"]["joint_min"][0] <= now[0] <= cfg["limits"]["joint_max"][0] and t["limits"]["joint_min"][0] <= now[0] <= t["limits"]["joint_max"][0]:
        c = t
    m, tilt = c["limits"], joint_path.pose(now, cfg["limits"]["links"])[1]
    lo, hi, most = np.array(m["joint_min"], float), np.array(m["joint_max"], float), min(m["low"]["tilt"], m["high"]["tilt"])
    if max((lo - now).max(), (now - hi).max(), tilt - most) <= c["side"]["outside"]:
        m.update(joint_min=np.minimum(lo, now - 1e-3).tolist(), joint_max=np.maximum(hi, now + 1e-3).tolist())
        for zone in ("low", "high"):
            m[zone] = {**m[zone], "tilt": max(m[zone]["tilt"], tilt + 0.05)}
    return c


def way_home(now, cfg: dict):
    """온 길을 모를 때(프로그램을 다시 켰을 때) 홈까지의 길들 (검사 통과). 낮은 곳이면 먼저 손끝 반대쪽으로 물러난다. 없으면 이유(글)."""
    c, s, now = cfg["limits"], cfg["side"], np.asarray(now, float)
    p, r = joint_path.frame(now, c["links"])
    why = "홈까지 갈 길이 없어요"
    for back in ((s["stand"], s["stand"] / 2, 0.0) if p[2] < s["split_z"] else (0.0,)):
        first = joint_path.line(now, p - r[:, 2] * back, c["links"]) if back else []
        if first is None:
            continue
        legs, at, bad = [first] if first else [], now, ""
        legs.append(list(joint_path.split(first[-1] if first else now, [cfg["start_joints"]], 0.05)[1:]))
        for leg in legs:
            bad = bad or joint_path.check(at, leg, c) or guard(at, leg, cfg)
            at = leg[-1]
        if not bad:
            return legs
        why = bad
    return why


def retrace(arm, cfg: dict, came, watch) -> str:
    """멈춘 자리에서 온 길을 거꾸로 간다. 방금 지나온 길이라 비어 있는 것을 안다. came: (온 길의 관절 점들, 닿기 전의 힘, 닿아서 멈췄는지).
    길의 처음까지 가면 "", 사람이 팔을 옮겨 두어 온 길 위가 아니면 None, 문제면 이유."""
    path, force0, touched = came
    now = np.asarray(arm.joints(), float)
    q = joint_path.split(path[0], path[1:], 0.02)
    k = int(np.abs(q - now).max(1).argmin())
    if np.abs(q[k] - now).max() > cfg["side"]["strayed"]:
        return None
    if not k:
        return ""
    run = ActRun(widen(cfg, now), arm, None, None, watch)
    run.end, run.force0, run.pressed = time.monotonic() + cfg["loop"]["max_s"], np.asarray(force0, float), touched
    try:
        run._move(now, list(q[:k][::-1]))
    except Exception as e:                     # 무엇이 잘못되든 그 자리에 세운다
        arm.stop()
        return str(e)
    return ""


class SideRun(ActRun):
    """Plan 하나를 따라 간다: pick()으로 가서 잡아 올리고 leave()로 내려놓고 온 길로 돌아온다. 문제가 있으면 멈춘 뒤 이유를, 잘 되면 ""를 돌려준다."""

    FRONT, NEAR = "앞에 서기", "곧게 다가가기"

    def __init__(self, cfg: dict, arm, p: Plan, spot: Spot, thing: dict, watch=lambda: "", say=lambda s: None, before=lambda text: "", rec=None, aim=None, ahead=None):
        """rec: 녹화기 (event). aim(관절): 가까이 간 자리에서 다시 잰 Spot, 못 재면 RuntimeError. ahead(관절): 물건이 손가락 사이로 들어올 자리에 없으면 그 이유."""
        super().__init__(cfg, arm, None, None, watch, say, before, aim=aim)
        self.p, self.spot, self.post, self.thing, self.rec, self.ahead = p, spot, post_of(spot, thing), thing, rec, ahead
        self.fresh = spot                                                       # 가장 마지막에 잰 자리
        self.ok, self.avoid = None, ()                                          # 다시 재고 길을 새로 고를 때 쓰는 것 (choose 참고)
        self.load = None                                                        # 쥔 물건의 점들 (옆의 다른 물건과 부딪히는지 볼 때)
        self.leg, self.held, self.lost, self.why = "", False, False, None      # 지금 있는 구간, 쥐고 있는지, 올리다 놓쳤는지, 멈춘 이유

    # 가는 길에 다시 보기 (2026-12-30 사용자: 잰 뒤에 옮긴 물건도 따라가고 피해야 한다). 켜지 않으면 전과 똑같이 홈에서 잰 자리로 간다
    anew = None                                                # anew(관절, 옆 물건들, Spot) → (잡을 물건의 새 자리 또는 None, 옆 물건들, 알릴 글들). tools/act/again.py
    hops = 1                                                   # 물건 쪽으로 가는 길(far)을 이만큼에 나눠 가며, 멈출 때마다 다시 본다
    pause = None                                               # pause(run): 나눠 가다 멈췄을 때 부른다 (사람이 물건을 옮기는 녹화)
    shifted = False                                            # 출발한 뒤에 잡을 물건이 옮겨졌다

    short = False                                              # 놓고 나서 홈까지 가지 않고 높은 곳(far의 끝)에서 멈춘다. False로 바꿔 leave()를 다시 부르면 온 길로 홈까지 간다

    def pick(self) -> str:
        return self._safely(self._pick)

    def leave(self) -> str:
        return self._safely(self._leave)

    def gone(self) -> list:
        """홈에서 지금까지 온 길 (관절 점들)."""
        k = LEGS.index(self.leg) if self.leg else 0
        return [np.asarray(q, float) for n in LEGS[:k + 1] for q in self.p.legs[n]]

    def then(self, todo) -> str:
        """들고 있는 동안의 다른 움직임 하나를 같은 감시로."""
        return self._safely(todo)

    def _safely(self, todo) -> str:
        def loop():
            self.why = None
            try:
                todo()
            except Halt as e:
                self.pressed = isinstance(e, Touch)
                self.why = e                   # 왜 멈췄는지 (Miss인지) 부른 쪽이 안다
                raise
        self._loop, self.r.ok = loop, False
        self.run()                             # 멈춤과 오류 처리는 ActRun 그대로
        return "" if self.r.ok else self.r.reason

    def _event(self, name: str, **kw) -> None:
        if self.rec:
            self.rec.event(name, **kw)

    tilting = False                                            # 병을 기울이거나 세우는 중인지 (pour.py)

    def _move(self, now, points) -> None:
        c = self.c
        why = guard(now, points, c, None if self.held else self.post, self.load if self.held else None)
        if why:
            raise Halt(why)
        if self.held and "held_speed" in c:                   # 빈손, 든 채로 옮길 때, 기울일 때의 속도가 다른 프로그램 (붓기 녹화)
            self.c = {**c, "speed": c["tilt_speed" if self.tilting else "held_speed"]}
        try:
            for part in self._high_apart(now, points):
                super()._move(now, part)
                now = np.asarray(self.arm.joints(), float)
        finally:
            self.c = c

    def _high_apart(self, now, points) -> list:
        """side.high_first: 길의 앞이나 뒤가 낮은 곳(speed.low.below)보다 높으면 거기를 따로 떼어 제 속도로 간다. 지나는 자리는 같다. 쥐고 있거나 닿은 채면 나누지 않는다."""
        points, low = list(points), self.c["speed"]["low"]["below"] + 0.005
        if not self.c["side"].get("high_first") or self.held or self.pressed or len(points) < 2:
            return [points]
        tips = np.array([self._tip(q)[0] for q in [now, *points]])
        dip = np.flatnonzero(tips[:, 2] < low)
        cuts = [i for i in (dip[0] - 1, dip[-1] + 1) if 0 < i < len(points)] if len(dip) else []
        out, at = [], 0
        for i in [*cuts, len(points)]:
            if np.linalg.norm(np.diff(tips[at:i + 1], axis=0), axis=1).sum() > 0.05 and (i == len(points) or np.linalg.norm(np.diff(tips[i:], axis=0), axis=1).sum() > 0.05):
                out.append(points[at:i])                         # 5cm도 안 되는 토막은 떼지 않는다
                at = i
        return [*out, points[at:]] if at < len(points) else out

    def _to(self, name: str, text: str, look=None) -> None:
        """look: 움직이기 직전에 할 확인. 사람에게 묻는 동안에도 물건이 움직일 수 있어서, 묻고 나서 보고 바로 간다."""
        ask = self.before
        try:
            if look:
                why = ask(text)
                if why:
                    raise Halt(why)
                look()
                self._stop_if()
                self.before = lambda text: ""
            self.leg = name
            if name == "far" and self.anew and self.hops > 1:
                points, self.p = self.p.legs["far"], copy.copy(self.p)
                self.p.legs = {**self.p.legs, "far": [np.asarray(points[0], float)]}      # 온 길로 돌아갈 때 쓴다. 가다가 멈춰도 여기까지는 남는다
                return self._follow(points[1:], self.p.legs["far"], text)
            self._go(self.p.legs[name][1:], text)
        finally:
            self.before = ask

    def _plan(self, spot: Spot) -> Plan:
        """다시 잰 자리로, 지금까지 온 길에서 이어 가는 길."""
        return plan(spot, self.thing, self.c, self.p, self.ok, self.avoid)

    def _plan_from(self, spot: Spot, cfg: dict) -> Plan:
        """cfg의 start_joints에서 잡을 때까지의 길 전부."""
        return plan(spot, self.thing, cfg, None, self.ok, self.avoid)

    def _refresh(self) -> bool:
        """멈춰 선 자리에서 잡을 물건과 옆 물건을 다시 본다. 바뀐 것이 있으면 True. 쥔 뒤에는 쥔 것이 가려 보지 않는다."""
        if not self.anew or self.held:
            return False
        self._stop_if()
        try:
            spot, others, told = self.anew(self.arm.joints(), self.c.get("others", ()), self.spot)
        except RuntimeError as e:                                # 카메라가 끊겼다. 모르고 더 가지 않는다
            raise Halt(str(e)) from e
        self.c = {**self.c, "others": others}
        if spot is not None:
            self.spot = self.fresh = spot
            self.post, self.shifted = post_of(spot, self.thing), True
        for t in told:
            self.say(t)
        if told:
            self._event("moved", mine=spot is not None, told=told)
        return bool(told)

    def _reroute(self, gone: list) -> list:
        """지금 자리에서 잡을 때까지의 길을 새로 만든다. 다시 재는 자리까지 더 갈 점들을 준다. gone: 홈에서 지금까지 온 길. 길이 없으면 Miss (아직 아무것도 안 건드렸다)."""
        now, was = np.asarray(self.arm.joints(), float), self.p
        try:
            p = self._plan_from(self.spot, {**self.c, "start_joints": now})
            more = [np.asarray(q, float) for q in p.legs["far"][1:]]
        except NoWay as e:                                       # 이미 물건 가까이 와 있으면 여기서 바로 이어 간다
            self.p = copy.copy(was)
            self.p.legs = {**was.legs, "far": [*gone, now]}
            try:
                p, more = self._plan(self.spot), []
            except NoWay:
                raise Miss(f"가는 길이 막혀 돌아갈 길을 찾았지만 없어요: {e}") from e
            finally:
                self.p = was
        self.p = copy.copy(p)
        self.p.legs = {**p.legs, "far": gone}
        return more

    def _follow(self, points: list, gone: list, text: str) -> None:
        """다시 재는 자리까지 hops번에 나눠 간다. 멈출 때마다 다시 보고, 잡을 물건이 옮겨졌거나 남은 길이 막혔으면 길을 새로 찾는다. 지나갈 점은 gone에 쌓는다."""
        left, hops = [np.asarray(q, float) for q in points], max(1, self.hops)
        while left:
            k = max(1, math.ceil(len(left) / hops))
            part, left, hops = left[:k], left[k:], max(1, hops - 1)
            gone += part
            self._go(part, text)
            if not left:
                return
            if self.pause:
                self.pause(self)
            moved = self.spot
            if self._refresh() and (self.spot is not moved or guard(self.arm.joints(), left, self.c, self.post)):
                self.say("길을 새로 찾습니다")
                left = self._reroute(gone)

    def _again(self) -> None:
        """티슈처럼, 가까이 와서 다시 재고 남은 길을 새로 만든다."""
        self._refresh()
        if not self.aim:
            return
        try:
            spot = self.fresh = self.aim(self.arm.joints())
            p = self._plan(spot)
        except Halt:
            raise
        except NoWay as e:
            if not self.anew:
                raise Miss(str(e)) from e
            self.say(f"{e}. 다른 길을 찾습니다")               # 옆 물건이 옮겨져 막혔을 수 있다
            self.spot, self.post = spot, post_of(spot, self.thing)
            gone = list(self.p.legs["far"])
            more = self._reroute(gone)
            if more:
                gone += more
                self._go(more, f"{self.thing['name']} 쪽으로 돌아가기")
            p = self.p
        except RuntimeError as e:              # 못 쟀거나 길이 없다. 아직 아무것도 건드리지 않았으니 온 길로 돌아가면 된다
            raise Miss(str(e)) from e
        moved = math.hypot(spot.x - self.spot.x, spot.y - self.spot.y)
        self.p, self.spot, self.post = p, spot, post_of(spot, self.thing)
        self._event("look", xy=[round(spot.x * 1000, 1), round(spot.y * 1000, 1)], moved=round(moved * 1000, 1))
        self.say(f"가까이에서 다시 잼: ({spot.x * 1000:.0f}, {spot.y * 1000:.0f})mm, 홈에서 잰 자리에서 {moved * 1000:.0f}mm")

    def _in_hand(self) -> None:
        why = self.ahead(self.arm.joints()) if self.ahead else ""
        if why:
            raise Miss(why)

    def _rest(self) -> None:
        end = time.monotonic() + self.c["loop"]["settle_s"]
        while time.monotonic() < end:
            self._stop_if()
            time.sleep(self.c["loop"]["poll_s"])

    def _check_held(self, event: str, why: str) -> None:
        w, (lo, hi) = self.arm.width(), self.thing["hold"]
        self.r.widths.append(w)
        self._event(event, width=round(w * 1000, 1))
        if not lo <= w <= hi:
            raise Miss(f"{why if w < lo else '비뚤게 잡혔어요'} (그리퍼 폭 {w * 1000:.0f}mm)")

    def _pick(self) -> None:
        self._reach()
        self._shut()
        self._to("up", "들어 올리기")
        self._rest()
        try:
            self._check_held("lift_done", "올리다가 놓쳤어요")
        except Miss:
            self.lost = True
            raise

    def _reach(self) -> None:
        """홈에서 물건을 손가락 사이에 둘 때까지."""
        name = self.thing["name"]
        if np.abs(np.asarray(self.arm.joints()) - self.c["start_joints"]).max() > self.c["loop"]["start_tol"]:
            raise Halt("홈 자세가 아니에요")
        if self.arm.width() < self.c["gripper"]["open_min"]:
            raise Halt("그리퍼가 열려 있지 않아요")
        self.force0 = np.asarray(self.arm.force(), float)
        self._to("far", f"{name} 쪽으로 가기")
        self._finish()

    def _finish(self) -> None:
        """다시 재는 자리에서 잡아 올릴 때까지."""
        name = self.thing["name"]
        self._to("front", f"{name} {self.FRONT}", self._again)
        self._to("near", self.NEAR, self._in_hand)
        self._rest()

    def _shut(self) -> None:
        why = self.before("그리퍼 닫기")
        if why:
            raise Halt(why)
        self._stop_if()
        self.r.closed_at = self._tip(self.arm.joints())[0].tolist()
        self._event("close")
        self.held, self.load = True, held_by(self.p, self.spot, self.thing, self.c["limits"]["links"])
        self.arm.close_gripper()
        self._check_held("close_done", "빈손이에요")

    def _back(self, name: str) -> list:
        """그 구간을 시작한 곳까지 온 길을 거꾸로. 가다가 멈췄으면 온 만큼만."""
        leg, now = np.array(self.p.legs[name]), np.asarray(self.arm.joints(), float)
        k = int(np.abs(leg - now).max(1).argmin())
        return list(leg[:k][::-1]) or ([leg[0]] if np.abs(leg[0] - now).max() > self.c["loop"]["start_tol"] else [])

    def _leave(self) -> None:
        if self.lost:                          # 떨어진 물건이 어디 있는지 모른다
            raise Halt(f"놓친 {josa(self.thing['name'], '을를')} 먼저 치워 주세요")
        if self.held:
            if self.leg == "up":
                self._set_down()
            self._stop_if()
            self._event("open")
            self.arm.open_gripper()
            if self.arm.width() < self.c["gripper"]["open_min"]:
                raise Halt("그리퍼가 다 열리지 않았어요")
            self.held = False
            self._rest()
        text = {"near": "물러나기", "front": "올라가기", "far": "홈으로"}
        for name in [n for n in reversed(LEGS[:3]) if self.leg and LEGS.index(n) <= LEGS.index(self.leg)]:
            if self.short and name == "far":
                self.leg = name
                return
            back = self._back(name)
            if back:
                self._go(back, text[name])
            self.leg = name
        self.leg = ""

    def _set_down(self) -> None:
        back = self._back("up")
        if back:
            try:
                self._go([*back[:-1], self.p.down], "제자리에 내려놓기")
            except Touch:                      # 손에서 조금 미끄러졌으면 바닥이 먼저 닿는다
                self.arm.stop()
                if self._tip(self.arm.joints())[0][2] > self.p.grasp[2] + self.c["side"]["slip"]:
                    raise
        self.leg = "near"
