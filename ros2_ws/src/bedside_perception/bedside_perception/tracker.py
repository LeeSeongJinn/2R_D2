"""프레임 사이에서 같은 물건에 같은 id를 준다. 같은 label이 match_m 안이면 같은 물건."""
from __future__ import annotations

import math


class Tracker:
    def __init__(self, match_m: float, forget_s: float):
        self.match_m, self.forget_s = match_m, forget_s
        self.seen: dict[str, tuple[str, float, float, float]] = {}      # id → (label, x, y, 마지막으로 본 시각)
        self.last_id = 0

    def assign(self, dets: list[tuple[str, float, float]], now: float) -> list[str]:
        """dets: (label, x, y). 같은 순서의 id를 돌려준다."""
        self.seen = {k: v for k, v in self.seen.items() if now - v[3] <= self.forget_s}
        pairs = sorted((math.hypot(x - sx, y - sy), i, k)
                       for i, (label, x, y) in enumerate(dets)
                       for k, (seen_label, sx, sy, _) in self.seen.items() if label == seen_label)
        ids: list = [None] * len(dets)
        for distance, i, k in pairs:                    # 가까운 짝부터, 한 id는 한 번만
            if distance <= self.match_m and ids[i] is None and k not in ids:
                ids[i] = k
        for i, (label, x, y) in enumerate(dets):
            if ids[i] is None:
                self.last_id += 1
                ids[i] = str(self.last_id)
            self.seen[ids[i]] = (label, x, y, now)
        return ids
