"""학습한 모델이 제안한 관절 길의 검사. ROS 없음, 길이 m, 각도 rad.

모델의 답은 믿지 않는다. 한 구간을 움직이기 전에 구간 전체를 잘게 나눠 보고, 하나라도 어긋나면 고쳐 쓰지 않고 거부한다.
보는 것은 손끝, 그리퍼 기울기, 관절 범위다. 팔의 다른 부분은 관절 범위(녹화한 범위)로만 묶는다.
"""
from __future__ import annotations

import math

import numpy as np

AXES = "zyyzyz"          # M0609 관절이 도는 축 (모두 0도일 때)


def pose(q, links) -> tuple:
    """관절각 6개 → (손끝 위치, 그리퍼가 수직 아래에서 기운 각도). links는 바닥부터 이은 길이 벡터 7개 (7x3)."""
    r, p = np.eye(3), np.array(links[0], float)
    for a, axis, link in zip(q, AXES, links[1:]):
        c, s = math.cos(a), math.sin(a)
        r = r @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]] if axis == "z" else [[c, 0, s], [0, 1, 0], [-s, 0, c]])
        p = p + r @ np.asarray(link, float)
    return p, math.acos(max(-1.0, min(1.0, -float(r[2, 2]))))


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
        if any(all(a <= v <= b for v, a, b in zip(p, x["min"], x["max"])) for x in c["forbidden_boxes"]):
            return "금지 구역을 지나요"
    return ""


def duration(now, points, c: dict, speed: dict) -> float:
    """이 구간에 쓸 시간. 관절과 손끝이 모두 제한 속도를 넘지 않게 한다. 출발과 정지 때 느린 만큼 중간이 빨라지는 것은 margin으로 막는다."""
    q = split(now, points, c["check_step"])
    tips = np.array([pose(x, c["links"])[0] for x in q])
    t = np.maximum(np.abs(np.diff(q, axis=0)).max(1) / speed["joint"], np.linalg.norm(np.diff(tips, axis=0), axis=1) / speed["tip"])
    return max(speed["min_s"], float(t.sum()) * speed["margin"])
