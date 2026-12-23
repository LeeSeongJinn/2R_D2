"""기하 계산 — 게이트 2·3과 플래너가 함께 쓴다. LLM과 무관한 순수 계산."""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

EPS = 1e-9


def wrap180(a: float) -> float:
    """각도를 [-180, 180)으로."""
    return (float(a) + 180.0) % 360.0 - 180.0


def unit(v: Sequence[float]) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    n = float(np.linalg.norm(v))
    if n < EPS:
        raise ValueError("길이 0 벡터는 방향이 없다")
    return v / n


def rot2d(v: Sequence[float], deg: float) -> np.ndarray:
    """XY 벡터를 반시계로 deg만큼 회전."""
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    x, y = float(v[0]), float(v[1])
    return np.array([c * x - s * y, s * x + c * y])


def seg_closest_t(p, a, b) -> float:
    """선분 a→b 위에서 점 p와 가장 가까운 위치의 비율 t∈[0,1]."""
    p, a, b = (np.asarray(x, dtype=float) for x in (p, a, b))
    d = b - a
    dd = float(d @ d)
    if dd < EPS:
        return 0.0
    return float(np.clip((p - a) @ d / dd, 0.0, 1.0))


def seg_point_dist(p, a, b) -> float:
    """점 p와 선분 a→b의 최소 거리 (2D·3D 모두)."""
    p, a, b = (np.asarray(x, dtype=float) for x in (p, a, b))
    t = seg_closest_t(p, a, b)
    return float(np.linalg.norm(p - (a + t * (b - a))))


def in_box(p, box: Sequence[float]) -> bool:
    """box = [xmin, ymin, zmin, xmax, ymax, zmax] (경계 포함)."""
    p = np.asarray(p, dtype=float)
    lo, hi = np.asarray(box[:3], float), np.asarray(box[3:], float)
    return bool(np.all(p >= lo) and np.all(p <= hi))


def seg_hits_box(a, b, box: Sequence[float]) -> bool:
    """선분 a→b가 상자와 겹치는지 (slab 방법, 정확한 계산)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    lo, hi = np.asarray(box[:3], float), np.asarray(box[3:], float)
    d = b - a
    t0, t1 = 0.0, 1.0
    for i in range(3):
        if abs(d[i]) < EPS:
            if a[i] < lo[i] or a[i] > hi[i]:
                return False
            continue
        ta, tb = (lo[i] - a[i]) / d[i], (hi[i] - a[i]) / d[i]
        if ta > tb:
            ta, tb = tb, ta
        t0, t1 = max(t0, ta), min(t1, tb)
        if t0 > t1:
            return False
    return True


def grasp_depth(height: float, grasp_dz: float, max_ratio: float) -> float:
    """물체 윗면에서 얼마나 아래를 잡을지. 낮은 물체(가위 등)는 높이의 max_ratio까지만 → 손가락이 테이블에 닿지 않음."""
    return min(float(grasp_dz), float(height) * float(max_ratio))


# ── 두산 자세 표기 ──
# posx의 (A, B, C)는 ZYZ 오일러각: R = Rz(A)·Ry(B)·Rz(C)
# B = 180(그리퍼가 아래를 봄)이면 R = Rz(A − C)·Ry(180)이므로 손목 yaw = A − C.

def yaw_to_abc(yaw: float, tool_down_abc: Sequence[float]) -> list:
    """그리퍼가 아래를 보는 자세에서 손목 yaw(deg) → posx (A, B, C)."""
    a0, b0, c0 = map(float, tool_down_abc)
    if abs(abs(b0) - 180.0) > 1e-6:
        raise ValueError("tool_down_abc의 B는 ±180이어야 한다 (그리퍼가 아래를 보는 자세)")
    return [wrap180(yaw + c0), b0, c0]


def zyz_to_R(abc: Sequence[float]) -> np.ndarray:
    """두산 posx (A, B, C) ZYZ 오일러각 → 3x3 회전 행렬 R = Rz(A)·Ry(B)·Rz(C)."""
    a, b, c = (math.radians(float(v)) for v in abc)

    def rz(t):
        return np.array([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1]])
    ry = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    return rz(a) @ ry @ rz(c)


def abc_to_yaw(abc: Sequence[float]) -> float:
    """posx (A, B, C) → 손목 yaw. B=±180 또는 0일 때만 정의된다."""
    a, b, c = map(float, abc)
    if abs(abs(b) - 180.0) < 1e-6:
        return wrap180(a - c)
    if abs(b) < 1e-6:
        return wrap180(a + c)
    raise ValueError(f"B={b}: 그리퍼가 수직이 아니어서 yaw 하나로 표현할 수 없음")
