"""입을 잰 뒤 머리가 움직였는지. 고정 카메라의 사람 감시(HumanState.heads)로 본다. ROS 없음, 길이 m.

그 카메라는 멀고 가까움을 잘 몰라 머리 하나를 보는 방향으로 늘어놓은 점들로 준다 (bedside_gaze/people.py spread).
그래서 보는 방향과 직각인 쪽으로 움직인 양만 믿는다. 카메라는 과자가 다가가는 길을 옆에서 봐야 한다.
"""
from __future__ import annotations

import math

import numpy as np

JOIN = 0.16              # 이어진 두 점이 이보다 멀면 다른 사람 (people.py STEP 0.15보다 조금 크게)


def split(points) -> list:
    """점들을 사람마다 나눈 것 [(가운데, 보는 방향 또는 None)]."""
    p = np.asarray(points, float).reshape(-1, 3)
    if not len(p) or not np.isfinite(p).all():
        return []
    cut = np.flatnonzero(np.linalg.norm(np.diff(p, axis=0), axis=1) > JOIN) + 1
    out = []
    for run in np.split(p, cut):
        along = run[-1] - run[0]
        size = float(np.linalg.norm(along))
        out.append(((run[0] + run[-1]) / 2, along / size if size > 1e-6 else None))
    return out


def shift(a, b, along) -> float:
    """a에서 b까지. along(보는 방향)으로 움직인 것은 뺀다."""
    d = np.asarray(b, float) - a
    return float(np.linalg.norm(d - along * (d @ along)) if along is not None else np.linalg.norm(d))


class HeadWatch:
    def __init__(self, limit: float):
        self.limit, self.at = limit, None

    def start(self, heads, mouth) -> str:
        """입을 잰 순간의 머리를 기억한다. 입에서 가장 가까운 머리가 그 사람이다. 못 정하면 이유."""
        found = [(shift(m, mouth, u), m) for m, u in split(heads)]
        self.at = min(found, key=lambda f: f[0])[1] if found else None
        if self.at is None:
            return "고정 카메라에 머리가 안 보여요"
        if min(f[0] for f in found) > 0.25:          # 머리 가운데에서 입까지는 10cm쯤이다
            self.at = None
            return "두 카메라가 본 머리 자리가 달라요. 고정 카메라 자리를 다시 재 주세요"
        return ""

    def moved(self, heads) -> str:
        """움직였거나 모르면 이유. 가만히 있으면 ""."""
        if self.at is None:
            return "머리 자리를 몰라요"
        near = [shift(self.at, m, u) for m, u in split(heads)]
        d = min(near) if near else math.inf
        return "" if d <= self.limit else "머리가 움직였어요"
