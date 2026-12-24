"""사람 감시(HumanState)를 받아 두고, 팔이 지날 길과의 거리를 본다. robot 노드와 로봇 서버(tools/act/fetch_server.py)가 함께 쓴다. ROS 없음."""
from __future__ import annotations

from . import path

PARTS = (("heads", "head"), ("bodies", "body"), ("hands", "hand"))


class Crowd:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.people, self.frame, self.at, self.lag, self.valid = [], "", None, 0.0, False

    def take(self, m, now: float, wall: float) -> None:
        """m: HumanState 모양. now: 받은 시각(monotonic). wall: 지금의 ROS 시각(초). 시각을 안 채운 메시지는 지연을 모른다."""
        self.valid, self.at, self.frame = m.valid, now, m.header.frame_id
        self.people = [(kind, (p.x, p.y, p.z)) for field, kind in PARTS for p in getattr(m, field)]
        sec = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        self.lag = max(0.0, wall - sec) if sec else None

    def lost(self, now: float) -> bool:
        return self.at is None or not self.valid or now - self.at > self.cfg["timeouts"]["monitor_stale_s"]

    def near(self, points, now: float, arms=(), thick: float = 0.0) -> str:
        """points: 손끝이 지날 점들. None이면 팔 위치를 모름. arms: 그동안의 팔 뼈대들. 가까우면 이유."""
        if not self.people:
            return ""
        if self.frame != self.cfg["frames"]["base"]:
            return f"사람 좌표 기준이 달라요: {self.frame}"
        if self.lag is None:
            return "사람 감시 시각이 없어요"
        age = now - self.at + self.lag
        for line, extra in [(points, 0.0)] + [(a, thick) for a in arms]:
            why = path.check_people(line, self.people, self.cfg, age, extra)[1]
            if why:
                return why
        return ""
