"""서 있는 컵을 옆에서 수평으로 잡는 길과, 사진에서 컵 입구의 가운데를 재는 것. 로봇에 명령하지 않는다.

tools/grasp/pick.py와 cup_side.py(직접 실행)가 쓴다. 로봇 서버의 컵은 이 길이 아니라 side.yaml의 cup이다. 설정은 config/cup_side.yaml.
길이는 posx처럼 mm·도, 관절 점은 rad.
"""
from __future__ import annotations

import math

import numpy as np

from bedside_core.config import config_path, load_config
from bedside_core.safety import body, joint_path

HOME_J = [18.846, -48.111, 66.782, -21.549, 124.077, 91.205]   # 처음 자세 [도]. act.yaml start_joints와 같은 홈
STEP = 0.0175                  # 길을 나눠 보는 관절 간격 [rad]
HEIGHT, MOUTH = 94.0, 78.0     # 쓰는 컵의 높이와 입구 지름 [mm] (사용자가 잼 2026-12-24)


class CupError(RuntimeError):
    """이 컵은 이대로는 잡지 않는다. 글이 이유다."""


def zyz(abc) -> np.ndarray:
    a, b, c = (math.radians(v) for v in abc)
    rz = lambda t: np.array([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1]])
    ry = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    return rz(a) @ ry @ rz(c)


def turned(abc, deg: float) -> list:
    """posx 자세를 수직축으로만 돌린 것 (컵은 선 채다). ZYZ라서 첫 각도에 더하면 된다: 다른 각도는 그대로라 MoveLine이 곧게 돈다."""
    return [abc[0] + deg, abc[1], abc[2]]


def give_path(top, c: dict, links, steps: int = 40):
    """든 자리 → 건네는 곳(직선, 손은 수직축으로만) → 곧게 빠지기. 관절 점 두 묶음. 닿지 않으면 None."""
    g = c["give"]
    start, rot = joint_path.frame(top, links)
    goal, turn = np.array(g["xyz"]) / 1000.0, math.radians(g["turn"])
    q, carry = np.asarray(top, float), []
    for t in np.linspace(0, 1, steps + 1)[1:]:
        a = turn * t
        rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
        q = joint_path.reach(q, start + (goal - start) * t, rz @ rot, links)
        if q is None:
            return None
        carry.append(q)
    end = joint_path.frame(q, links)[1]
    back = joint_path.line(q, goal - g["back"] / 1000.0 * end[:, 2], links)
    return (carry, back) if back else None


def plan(root, xy=None, give: bool = False, zones: list = (), size: dict | None = None) -> tuple:
    """xy: 카메라로 잰 컵 가운데 [mm]. 없으면 설정의 고정 자리. 높이와 손목 자세는 늘 설정의 값이다.
    size: 컵이 아닌 것(텀블러)의 잰 값. {z, above, radius, height, hold, force_n} [mm, N]. 안전 기준(바닥, 틈, 관절 범위)은 못 바꾼다.
    돌려주는 것: (길, 컵 설정, 팔 모형). 길은 구간 이름 → 관절 점들 [rad]. 첫 구간은 홈에서 출발한다."""
    c = load_config(config_path(root, "cup_side.yaml"))
    side = load_config(config_path(root, "side.yaml"))
    limits = {**load_config(config_path(root, "act.yaml"))["limits"], **side["limits"]}
    limits["arm_radius"] = c["arm_radius"]
    limits["forbidden_boxes"] = limits["forbidden_boxes"] + [b for b in zones if b not in limits["forbidden_boxes"]]   # 환자 몸, 줄, 기기 (common.yaml)
    limits["joint_min"] = [math.radians(v) for v in c["joint_min"]]
    limits["joint_max"] = [math.radians(v) for v in c["joint_max"]]
    tilt = math.radians(c["tilt"])
    limits["low"] = {**limits["low"], "min": [*limits["low"]["min"][:2], c["tip_min"] / 1000.0], "tilt": tilt}
    limits["high"] = {**limits["high"], "tilt": tilt}
    m = {"links": limits["links"], "body": side["body"], "limits": limits}
    if xy is not None:
        c["pose"] = [float(xy[0]), float(xy[1]), *c["pose"][2:]]
    if size:
        c["pose"] = [*c["pose"][:2], float(size["z"]), *c["pose"][3:]]
        c.update(above=float(size["above"]), hold=list(size["hold"]), force_n=size["force_n"],
                 cup={"radius": float(size["radius"]), "height": float(size["height"])})
    grasp, rot = np.array(c["pose"][:3]) / 1000.0, zyz(c["pose"][3:])
    q = joint_path.reach(np.radians(c["seed"]), grasp, rot, m["links"])
    up = None if q is None else joint_path.line(q, grasp + [0, 0, c["above"] / 1000.0], m["links"])
    if not up:
        raise CupError("컵 자리에 닿는 길이 없어요")
    above = up[-1]
    down = joint_path.line(above, grasp, m["links"])
    home = np.radians(HOME_J)
    if not give:
        return {"to_above": [above], "down": down, "lift": up, "set_down": down, "leave": up, "home": [home]}, c, m
    path = give_path(up[-1], c, m["links"])
    if not path:
        raise CupError("건네는 곳에 닿는 길이 없어요")
    return {"to_above": [above], "down": down, "lift": up, "carry": path[0], "back": path[1], "home": [home]}, c, m


def why_not(legs: dict, c: dict, m: dict) -> str:
    """안전하면 "", 아니면 이유. 컵을 든 구간(lift, set_down)은 컵을 장애물로 보지 않는다."""
    now = np.radians(HOME_J)
    grasp, table = np.array(c["pose"][:3]) / 1000.0, c["table"] / 1000.0
    holder = body.Post("받침", grasp[0], grasp[1], c["holder"]["width"] / 2000.0, 0.0, table + c["holder"]["height"] / 1000.0)
    skins = {k: np.concatenate([body.skin(b) for b in boxes]) for k, boxes in m["body"].items()}
    top = table + (c["holder"]["cup_bottom"] + c["cup"]["height"]) / 1000.0
    for name, points in legs.items():
        path = joint_path.split(now, points, STEP)
        why = joint_path.check(now, path[1:], m["limits"])     # 관절 범위, 손끝 작업 영역, 기울기, 금지 구역
        if why:
            return f"{name}: {why}"
        for q in path:
            p, r = joint_path.frame(q, m["links"])
            for part, pts in skins.items():
                w = p + pts @ r.T
                if w[:, 2].min() * 1000.0 < c["floor"]:
                    return f"{name}: 책상에 너무 가까워요 ({part}, z {w[:, 2].min() * 1000:.0f}mm)"
                near = body.distance(w, holder).min()
                if name not in ("lift", "set_down", "carry"):                  # 컵은 둥글다
                    round_ = np.hypot(w[:, 0] - grasp[0], w[:, 1] - grasp[1]) - c["cup"]["radius"] / 1000.0
                    above = w[:, 2] - top
                    cup = np.hypot(np.maximum(round_, 0), np.maximum(above, 0)) + np.minimum(np.maximum(round_, above), 0)
                    near = min(near, cup.min())
                if near * 1000.0 < c["gap"]:
                    return f"{name}: 컵이나 받침에 너무 가까워요 ({part}, 틈 {near * 1000:.0f}mm)"
        now = np.asarray(points[-1])
    return ""


def rim_center(view: dict, mask: np.ndarray, table: float) -> np.ndarray:
    """서 있는 컵 입구의 가운데 [mm]. 색 사진 윤곽의 먼 쪽 호는 테두리다: 그 시선을 컵 높이 평면에 내려 지름을 아는 원을 맞춘다.
    깊이 점으로 맞추면 테두리가 듬성듬성해 흔들린다 (2026-12-26 실물: 3번 중 2번 실패). 맞지 않으면 끝낸다."""
    import cv2
    edge = max(cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)[:, 0]
    eye = view["T"][:3, 3]
    rays = np.c_[edge, np.ones(len(edge))] @ np.linalg.inv(view["K"]).T @ view["T"][:3, :3].T
    pts = (eye + rays * ((table + HEIGHT - eye[2]) / rays[:, 2])[:, None])[:, :2]
    away = pts.mean(0) - eye[:2]
    away /= np.linalg.norm(away)
    r = MOUTH / 2
    c = pts[np.argmax(pts @ away)] - away * r
    for _ in range(30):
        rel = pts - c
        dist = np.linalg.norm(rel, axis=1)
        far = rel @ away > 0.2 * r                                  # 먼 쪽 호만. 가까운 쪽은 몸통 옆면이다
        use = far & (np.abs(dist - r) < 12.0)
        if use.sum() < 10:
            break
        step = np.linalg.lstsq(-rel[use] / dist[use, None], r - dist[use], rcond=None)[0]
        c = c + step
    off = np.median(np.abs(np.linalg.norm(pts[use] - c, axis=1) - r)) if use.sum() >= 10 else math.inf
    if off > 3.0 or use.sum() < 0.5 * far.sum():
        raise CupError("컵 테두리를 원으로 못 쟀어요. 손가락이 테두리를 누를 수 있어 움직이지 않아요")
    return c
