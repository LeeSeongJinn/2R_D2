"""시뮬 속 손끝을 실제 팔과 같은 방식으로 움직인다: 늦게 출발하고, 천천히 가고, 힘을 0.02초마다 보고, 멈추라고 하면 조금 더 간 뒤 선다. 로봇을 움직이지 않는다."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for _p in ("ros2_ws/src/bedside_core", "ros2_ws/src/bedside_robot"):
    sys.path.insert(0, str(ROOT / _p))
sys.path.insert(0, str(HERE))
from world import World, draw  # noqa: E402

from bedside_core.config import config_path, load_config  # noqa: E402
from bedside_robot import side_pick, top_pick  # noqa: E402,F401


def settings() -> tuple:
    """(시뮬 설정, 로봇이 쓰는 설정)."""
    files = [load_config(config_path(ROOT, f)) for f in ("act.yaml", "side.yaml", "top.yaml")]
    return yaml.safe_load((HERE / "plug_sim.yaml").read_text(encoding="utf-8")), top_pick.setup(*files, "adapter", moves=False)


class Hand:
    def __init__(self, c: dict, robot: dict):
        self.c, self.robot, self.thing = c, robot, robot["things"]["adapter"]
        self.g = self.thing["plug"]
        self.w = World(c, self.g["pin"])
        self.poll = robot["loop"]["poll_s"]

    def reset(self, seed: int, dice=None) -> None:
        self.rng = np.random.default_rng(seed)
        self.w.reset(dice or draw(self.c, self.rng))
        self.tries = 0

    @property
    def t(self) -> float:
        return self.w.t

    def force(self) -> np.ndarray:
        return self.w.force(self.rng)

    def _run(self, seconds: float, where) -> None:
        """seconds 동안 where(지난 시간)대로 손끝을 옮기며 물리를 푼다."""
        n, i = max(1, round(seconds / self.c["step"])), 0
        while i < n:
            k = 1 if self.w.deep() > 0.002 else min(5, n - i)  # 면을 누르는 동안은 5ms씩. 손끝은 그동안 0.05mm도 안 움직인다
            i += k
            self.w.hand(*where(i * self.c["step"]))
            self.w.step(k)

    def move(self, to, limit: float = np.inf, first=None) -> bool:
        """to = (x, y, z, yaw)까지 곧게. 힘이 출발할 때나 first보다 limit 넘게 변하면 서고 False (ActRun._move와 같다). 속도와 걸리는 시간은 joint_path.duration과 같은 식."""
        w, s, a = self.w, self.robot["speed"], self.c["arm"]
        start, to = np.array(w.at), np.array(to, float)
        far = float(np.linalg.norm(to[:3] - start[:3]))
        seconds = max(s["min_s"], far / self.g["tip"] * s["margin"], abs(to[3] - start[3]) / s["joint"] * s["margin"])
        ease = lambda r: r * r * (3 - 2 * r)  # noqa: E731
        if w.clear() and min(start[2], to[2]) >= self.g["pin"] + 0.002:        # 내내 허공이다. 물리를 풀 것이 없다
            w.hand(*to)
            w.free()
            w.t += a["late"] + seconds
            return True
        path = lambda t: start + (to - start) * ease(min(1.0, t / seconds))  # noqa: E731
        base, t = self.force()[:3], 0.0
        if w.clear():                                          # 닿기 직전까지는 허공이라 물리를 풀지 않고 시간만 보낸다
            low = min(w.d.site_xpos[e][2] for e in w.ends) - start[2]
            while t < seconds - self.poll and low + path(t + self.poll)[2] > 0.0006:
                t += self.poll
            w.hand(*path(t))
            w.free()
            w.t += a["late"] + t
        else:
            self._run(a["late"], lambda _: start)
        while t < seconds - 1e-9:
            at = t
            self._run(self.poll, lambda u: path(at + u))
            t += self.poll
            if w.clear() and to[2] > w.at[2] and to[2] >= self.g["pin"] + 0.002:        # 다 빠져나왔다. 나머지는 허공
                w.t += seconds - t
                w.hand(*to)
                w.free()
                return True
            f = self.force()[:3]
            if np.linalg.norm(f - base) > limit or np.linalg.norm(f - (base if first is None else first)) > limit:
                v = (to - start) * 6 * min(1.0, t / seconds) * (1 - min(1.0, t / seconds)) / seconds
                stop = np.array(w.at)
                self._run(a["brake"], lambda u: stop + v * (u - u * u / (2 * a["brake"])))
                return False
        return True

    def in_hole(self) -> bool:
        """진짜로 꽂혔는지: 핀 두 개가 다 구멍 끝까지 들어갔다."""
        return self.w.deep() >= self.g["pin"] - self.g["short"] - 0.0005
