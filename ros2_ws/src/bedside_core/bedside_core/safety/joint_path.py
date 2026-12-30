"""학습한 모델이 제안한 관절 길의 검사. ROS 없음, 길이 m, 각도 rad.

모델의 답은 믿지 않는다. 한 구간을 움직이기 전에 구간 전체를 잘게 나눠 보고, 하나라도 어긋나면 고쳐 쓰지 않고 거부한다.
보는 것은 손끝, 그리퍼 기울기, 관절 범위, 그리고 팔 전체가 금지 구역이나 테이블에 닿는지다.
"""
from __future__ import annotations

import math

import numpy as np

from .path import seg_hits_box
from .path import zone as named

WRIST = 3                # bones의 뼈대 가운데 앞의 셋이 어깨~손목
AXES = "zyyzyz"          # M0609 관절이 도는 축 (모두 0도일 때)


def _joints(q, links) -> tuple:
    """(어깨부터 손끝까지 관절 자리들, 손끝 방향 3x3)."""
    r, p, out = np.eye(3), np.array(links[0], float), []
    for a, axis, link in zip(q, AXES, links[1:]):
        c, s = math.cos(a), math.sin(a)
        r = r @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]] if axis == "z" else [[c, 0, s], [0, 1, 0], [-s, 0, c]])
        p = p + r @ np.asarray(link, float)
        out.append(p)
    return out, r


def toward(q, at, links) -> np.ndarray:
    """손끝에서 at(x, y, z)까지 [m], 로봇 기준. 물건 자리를 아는 모델의 입력이다: 배울 때(convert.py)와 로봇에서(pour_trial.py Tasks) 같은 함수를 쓴다."""
    return np.asarray(at, float) - frame(np.asarray(q, float), links)[0]


def frame(q, links) -> tuple:
    """관절각 6개 → (손끝 위치, 손끝 방향 3x3). links는 바닥부터 이은 길이 벡터 7개 (7x3)."""
    at, r = _joints(q, links)
    return at[-1], r


def bones(q, links) -> np.ndarray:
    """관절각 → 어깨부터 손끝까지 팔의 뼈대를 잇는 점 6개 (6, 3). 어깨 아래의 기둥은 움직이지 않아 뺀다."""
    return np.array(_joints(q, links)[0])


def arm_hits(q, c: dict) -> str:
    """팔꿈치나 손목이 금지 구역이나 테이블에 닿으면 이유. 손목 아래(그리퍼)는 뼈대 선만 본다: 손끝과 body_check가 따로 본다."""
    b, thick = bones(q, c["links"]), c["arm_radius"]
    for i, (p, n) in enumerate(zip(b, b[1:])):
        grow = thick if i < WRIST else 0.0
        for x in c["forbidden_boxes"]:
            if seg_hits_box(p, n, [v - grow for v in x["min"]], [v + grow for v in x["max"]]):
                return f"팔이 금지 구역을 지나요{named(x)}"
        if grow and min(p[2], n[2]) < thick:
            return "팔꿈치가 테이블에 너무 가까워요"
    return ""


def camera(q, links, hand, tcp: float) -> np.ndarray:
    """관절각 → 손목 카메라의 자리와 방향 (4x4, 로봇 기준 m). hand: 플랜지 → 카메라 (mm), tcp: 플랜지 → 손끝."""
    p, r = frame(q, links)
    t = np.eye(4)
    t[:3, :3], t[:3, 3] = r @ hand[:3, :3], p - r[:, 2] * tcp + r @ hand[:3, 3] / 1000
    return t


def pose(q, links) -> tuple:
    """(손끝 위치, 그리퍼가 수직 아래에서 기운 각도)."""
    p, r = frame(q, links)
    return p, math.acos(max(-1.0, min(1.0, -float(r[2, 2]))))


def reach(q, goal, turn, links):
    """q 근처에서 손끝이 goal(m), 방향이 turn(3x3)이 되는 관절각. 닿지 않으면 None."""
    q = np.asarray(q, float)
    for _ in range(30):
        p, r = frame(q, links)
        e = np.r_[goal - p, 0.5 * sum(np.cross(r[:, k], turn[:, k]) for k in range(3))]
        if np.abs(e).max() < 1e-5:
            return q
        jac = np.zeros((6, 6))
        for k in range(6):
            d = q.copy()
            d[k] += 1e-6
            pd, rd = frame(d, links)
            w = (rd - r) @ r.T / 1e-6
            jac[:, k] = np.r_[(pd - p) / 1e-6, w[2, 1], w[0, 2], w[1, 0]]
        q = q + np.clip(jac.T @ np.linalg.solve(jac @ jac.T + 1e-8 * np.eye(6), e), -0.1, 0.1)
    return None


def line(q, target, links, step: float = 0.01, turn: float = 0.0):
    """손끝을 target까지 곧게 옮기는 관절 점들. 기울기는 그대로 두고, turn이 있으면 가면서 손목을 세로축 둘레로 그만큼 돌린다. 닿지 않으면 None."""
    p0, r0 = frame(q, links)
    out, target = [], np.asarray(target, float)
    n = max(1, math.ceil(float(np.linalg.norm(target - p0)) / step))
    for i in range(1, n + 1):
        q = reach(q, p0 + (target - p0) * i / n, _turn(np.array([0, 0, turn * i / n])) @ r0 if turn else r0, links)
        if q is None:
            return None
        out.append(q)
    return out


def _turn(v) -> np.ndarray:
    a = float(np.linalg.norm(v))
    if a < 1e-12:
        return np.eye(3)
    x, y, z = v / a
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + math.sin(a) * k + (1 - math.cos(a)) * k @ k


def split(now, points, step: float) -> np.ndarray:
    """now에서 points를 차례로 잇는 길을, 관절이 step보다 적게 도는 간격으로 나눈 점들. now 포함."""
    out = [np.asarray(now, float)]
    for b in points:
        a, b = out[-1], np.asarray(b, float)
        n = max(1, math.ceil(float(np.abs(b - a).max()) / step))
        out += [a + (b - a) * i / n for i in range(1, n + 1)]
    return np.array(out)


def check(now, points, c: dict) -> str:
    """안전하면 "", 아니면 거부 이유. c는 act.yaml의 limits."""
    try:
        now, pts = np.asarray(now, float), np.asarray(points, float)
    except (TypeError, ValueError):
        return "모델의 답을 읽을 수 없어요"
    if now.shape != (6,) or pts.ndim != 2 or pts.shape[1] != 6 or not len(pts):
        return "모델의 답이 관절 6개 모양이 아니에요"
    if not (np.isfinite(now).all() and np.isfinite(pts).all()):
        return "모델의 답에 숫자가 아닌 값이 있어요"
    if np.abs(pts[0] - now).max() > c["first_jump"]:
        return f"첫 움직임이 너무 커요 ({math.degrees(np.abs(pts[0] - now).max()):.0f}도)"
    if len(pts) > 1 and np.abs(np.diff(pts, axis=0)).max() > c["step_jump"]:
        return "움직임이 중간에 튀어요"
    lo, hi = np.asarray(c["joint_min"], float), np.asarray(c["joint_max"], float)
    for q in split(now, pts, c["check_step"]):
        if (q < lo).any() or (q > hi).any():
            k = int(np.argmax(np.maximum(lo - q, q - hi)))
            return f"{k + 1}번 관절이 배운 범위를 벗어나요 ({math.degrees(q[k]):.0f}도)"
        p, tilt = pose(q, c["links"])
        zone = c["low"] if p[2] < c["low"]["max"][2] else c["high"]
        if any(v < a or v > b for v, a, b in zip(p, zone["min"], zone["max"])):
            return f"손끝이 허용 범위를 벗어나요 ({', '.join(f'{v:.3f}' for v in p)})"
        if tilt > zone["tilt"]:
            return f"낮은 곳에서 그리퍼가 기울어요 ({math.degrees(tilt):.0f}도)"
        for x in c["forbidden_boxes"]:
            if all(a <= v <= b for v, a, b in zip(p, x["min"], x["max"])):
                return f"금지 구역을 지나요{named(x)}"
        why = arm_hits(q, c)
        if why:
            return why
    return ""


def speed_for(now, points, c: dict, speed: dict) -> dict:
    """이 구간에 쓸 속도. 조금이라도 낮은 곳을 지나면 구간 전체를 느린 값으로 간다."""
    low = speed["low"]
    z = min(pose(q, c["links"])[0][2] for q in split(now, points, c["check_step"]))
    return {**speed, **low} if z < low["below"] else speed


def even(now, points, c: dict, speed: dict, every: float = 0.1, most: int = 60) -> list:
    """같은 길을, 지나는 데 걸리는 시간이 고른 점들로 다시 나눈다. 끝점은 그대로.
    점 간격이 들쭉날쭉하면 로봇이 넓은 칸에서 빨라진다 (2026-12-24 실물: 26mm를 1.17초에 가는 구간에서 250mm/s로 추정).
    speed에 few가 있으면 관절이 한 칸에 few.step보다 덜 도는 가장 적은 점(few.least 이상)으로. 제어기는 점이 많을수록 느려진다 (2026-12-30 드라이버 로그)."""
    speed = speed_for(now, points, c, speed)
    q = split(now, points, c["check_step"])
    tips = np.array([pose(x, c["links"])[0] for x in q])
    t = np.maximum(np.abs(np.diff(q, axis=0)).max(1) / speed["joint"], np.linalg.norm(np.diff(tips, axis=0), axis=1) / speed["tip"])
    at = np.concatenate([[0.0], np.cumsum(t)])
    if at[-1] <= 0:
        return [np.asarray(points[-1], float)]
    n = min(max(1, math.ceil(at[-1] / every)), most)

    def spread(n: int) -> list:
        return [np.array([np.interp(w, at, q[:, k]) for k in range(q.shape[1])]) for w in at[-1] * np.arange(1, n + 1) / n]

    few = speed.get("few")
    if few:
        n = next((k for k in range(min(few["least"], n), n) if np.abs(np.diff([q[0], *spread(k)], axis=0)).max() <= few["step"]), n)
    out = spread(n)
    out[-1] = np.asarray(points[-1], float)
    return out


def duration(now, points, c: dict, speed: dict) -> float:
    """이 구간에 쓸 시간. 관절과 손끝이 모두 제한 속도를 넘지 않게 한다. 출발과 정지 때 느린 만큼 중간이 빨라지는 것은 margin으로 막는다.
    로봇이 점마다 같은 시간을 쓰는지, 관절이 도는 만큼 쓰는지는 확인하지 못했다. 뒤의 경우에도 손끝이 tip_max의 uneven배를 넘지 않게 늘린다."""
    speed = speed_for(now, points, c, speed)
    q = split(now, points, c["check_step"])
    tips = np.array([pose(x, c["links"])[0] for x in q])
    dq, dl = np.abs(np.diff(q, axis=0)).max(1), np.linalg.norm(np.diff(tips, axis=0), axis=1)
    t, turns = np.maximum(dq / speed["joint"], dl / speed["tip"]), dq > 1e-6
    by_joint = float((dl[turns] / dq[turns]).max() * dq.sum()) / (speed["tip_max"] * speed["uneven"]) if turns.any() and "uneven" in speed else 0.0
    return max(speed["min_s"], float(t.sum()) * speed["margin"], by_joint)
