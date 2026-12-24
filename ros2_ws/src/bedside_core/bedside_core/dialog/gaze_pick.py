"""최근에 어느 물건을 얼마나 보았는지 모아, "저거"가 무엇인지 고른다. 시각은 받은 쪽 시계(초)만 쓴다."""
from __future__ import annotations

from collections import deque


class GazeHistory:
    def __init__(self, window_s: float, min_dwell_s: float, ratio: float, max_gap_s: float):
        self.window_s, self.min_dwell_s, self.ratio, self.max_gap_s = window_s, min_dwell_s, ratio, max_gap_s
        self.seen: deque = deque()                       # (시각, label). label이 ""이면 아무 물건도 안 봄

    def add(self, label: str, now: float) -> None:
        self.seen.append((now, label))
        while self.seen and now - self.seen[0][0] > self.window_s + self.max_gap_s:
            self.seen.popleft()

    def dwell(self, now: float) -> list:
        """[(본 시간, label)] 오래 본 것부터. 한 건은 다음 건이 올 때까지, 길어도 max_gap_s만 센다."""
        total: dict = {}
        times = [t for t, _ in self.seen][1:] + [now]
        for (t, label), nxt in zip(self.seen, times):
            begin, end = max(t, now - self.window_s), min(nxt, t + self.max_gap_s, now)
            if label and end > begin:
                total[label] = total.get(label, 0.0) + end - begin
        return sorted(((s, n) for n, s in total.items()), key=lambda x: (-x[0], x[1]))

    def pick(self, now: float) -> str:
        """확실히 하나를 보고 있었으면 그 label, 아니면 ""."""
        d = self.dwell(now)
        if not d or d[0][0] < self.min_dwell_s - 1e-6 or (len(d) > 1 and d[0][0] < self.ratio * d[1][0]):
            return ""
        return d[0][1]

    def rank(self, now: float) -> list:
        """"아니"라고 했을 때 물어볼 순서. 고를 수 없으면 빈 목록."""
        return [n for _, n in self.dwell(now)] if self.pick(now) else []
