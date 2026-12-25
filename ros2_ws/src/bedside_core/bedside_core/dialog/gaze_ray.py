"""시선 직선으로 "저거"를 고른다. 물건 이름을 모르는 때 쓴다. 로봇 좌표, 길이 m, 각도 rad."""
from __future__ import annotations

import math
from collections import deque


def angle(a, b) -> float:
    """두 방향 사이의 각도. 길이가 0이거나 숫자가 아니면 pi."""
    n = math.hypot(*a) * math.hypot(*b)
    if not math.isfinite(n) or n < 1e-9:
        return math.pi
    return math.acos(max(-1.0, min(1.0, sum(x * y for x, y in zip(a, b)) / n)))


def rank(ray, objects, limit: float, next_limit: float) -> list:
    """objects: [(id, (x, y, z))]. 시선 직선에 가까운 것부터 id. 가장 가까운 것도 limit 밖이면 빈 목록, 다음 후보는 next_limit 안까지."""
    origin, direction = ray
    far = sorted((angle(direction, [p - o for p, o in zip(at, origin)]), i) for i, at in objects)
    return [i for a, i in far if a <= next_limit] if far and far[0][0] <= limit else []


class RayHistory:
    """말하기 직전 몇 초의 시선 가운데 한곳을 오래 본 것을 고른다."""

    def __init__(self, window_s: float, min_dwell_s: float, ratio: float, max_gap_s: float, same: float):
        self.window_s, self.min_dwell_s, self.ratio, self.max_gap_s, self.same = window_s, min_dwell_s, ratio, max_gap_s, same
        self.seen: deque = deque()                       # (시각, 눈 자리, 방향)

    def add(self, origin, direction, now: float) -> None:
        if not all(map(math.isfinite, (*origin, *direction))) or math.hypot(*direction) < 1e-9:
            return
        self.seen.append((now, tuple(origin), tuple(direction)))
        while now - self.seen[0][0] > self.window_s + self.max_gap_s:
            self.seen.popleft()

    def pick(self, now: float):
        """(눈 자리, 방향). 한곳을 충분히 보지 않았으면 None."""
        rows, times = [], [r[0] for r in self.seen][1:] + [now]
        for (t, o, d), nxt in zip(self.seen, times):
            s = min(nxt, t + self.max_gap_s, now) - max(t, now - self.window_s)
            if s > 0:
                rows.append((s, o, d))

        def around(some):
            """가장 오래 본 방향과 그 둘레의 줄들."""
            groups = [[r for r in some if angle(r[2], c[2]) <= self.same] for c in some]
            return max(groups, key=lambda g: sum(r[0] for r in g), default=[])
        best = around(rows)
        rest = around([r for r in rows if r not in best])
        long, other = (sum(r[0] for r in g) for g in (best, rest))
        if long < self.min_dwell_s - 1e-6 or long < self.ratio * other:
            return None
        return tuple(tuple(sum(r[0] * r[k][i] for r in best) / long for i in range(3)) for k in (1, 2))
