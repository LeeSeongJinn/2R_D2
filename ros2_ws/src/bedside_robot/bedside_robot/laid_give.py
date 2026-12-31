"""위에서 잡은 것(휴지, 충전기)을 컵과 같은 자리(act.yaml give.laid.xyz)로 건네는 길 (2026-12-31 사용자). ROS 없음, 길이 m, 각도 rad.

손이 아래를 본 채로는 앞 0.58까지만 닿는다. 그래서 뒤로 빠지지 않고 그 자리에서 올라가며 손을 앞으로 눕힌 다음 앞으로 간다.
손을 눕히려면 관절과 기울기의 범위가 넓어야 한다: 이 길에서만 give.laid의 값을 쓴다 (cfg_for). 손끝 구역과 금지 구역은 그대로다.
그렇게 갈 수 없으면 전처럼 손을 아래로 둔 채 give.xyz로 간다 (give.Straight). 실물 미확인.
"""
from __future__ import annotations

import math

import numpy as np

from bedside_core.safety import joint_path

from .feeding.path import hand
from .give import Straight
from .side_give import Sideways
from .side_pick import guard


def cfg_for(cfg: dict) -> dict:
    """건네는 동안만 쓰는 설정: 관절과 기울기 범위를 넓힌 것. 전 한계는 plain에 둔다."""
    if "plain" in cfg:
        return cfg
    m, lim = cfg["give"]["laid"], cfg["limits"]
    tilt = math.radians(m["tilt_deg"])
    wide = {**lim, "joint_min": np.minimum(lim["joint_min"], np.radians(m["joint_min_deg"])).tolist(), "joint_max": np.maximum(lim["joint_max"], np.radians(m["joint_max_deg"])).tolist(),
            "low": {**lim["low"], "tilt": tilt}, "high": {**lim["high"], "tilt": tilt}}
    return {**cfg, "limits": wide, "plain": lim}


def _plain(cfg: dict) -> dict:
    return {**cfg, "limits": cfg["plain"]} if "plain" in cfg else cfg


def _swing(q, goal, r1, links, step: float = 0.02):
    """손끝을 goal까지 곧게 옮기며 손을 r1 방향으로 고르게 돌리는 관절 점들. 닿지 않으면 None."""
    p, r0 = joint_path.frame(q, links)
    w = r1 @ r0.T
    a = math.acos(max(-1.0, min(1.0, (float(np.trace(w)) - 1) / 2)))
    axis = np.array([w[2, 1] - w[1, 2], w[0, 2] - w[2, 0], w[1, 0] - w[0, 1]])
    k = float(np.linalg.norm(axis))
    if k < 1e-6 and a > 0.01:                              # 정확히 반 바퀴: 도는 축을 정할 수 없다
        return None
    axis, out = axis / k if k > 1e-6 else axis, []
    n = max(1, math.ceil(max(float(np.linalg.norm(goal - p)) / step, a / math.radians(4))))
    for i in range(1, n + 1):
        q = joint_path.reach(q, p + (goal - p) * i / n, joint_path._turn(axis * a * i / n) @ r0, links)
        if q is None:
            return None
        out.append(q)
    return out


class Laid(Straight):
    def ready(self, cfg: dict) -> str:
        return ""                                          # 집은 자세를 알아야 정할 수 있다. 출발 전에는 lifted()로 본다

    def forward(self, now, cfg: dict):
        """그 자리에서 올라가며 손을 눕히고 앞으로 가는 길. 없으면 이유(글)."""
        c, m, now = cfg_for(cfg), cfg["give"]["laid"], np.asarray(now, float)
        links, why = c["limits"]["links"], "손을 눕혀 건넬 곳까지 닿지 않아요"
        p, goal = joint_path.frame(now, links)[0], np.array(m["xyz"], float)
        az = math.atan2(goal[1], goal[0])
        for lay, z in m["ways"]:                           # [눕히는 각도, 먼저 올라갈 높이]
            if z < p[2] - 0.005:
                continue
            for back, y in ((1.0, p[1]), (-1.0, p[1]), (1.0, 0.0), (1.0, -0.10)):       # 손목이 어느 쪽으로 감겨 있어도 (카메라가 위 또는 아래). 왼쪽에서는 손목이 걸려, 올라가며 옆으로 비킨다
                r1 = hand(az, lay / 90) @ np.diag([back, back, 1.0])
                up = _swing(now, np.array([p[0], y, z]), r1, links)
                rest = up and _swing(up[-1], goal, r1, links)
                if not rest:
                    continue
                pts = [*up, *rest]
                bad = joint_path.check(now, pts, c["limits"]) or guard(now, pts, c, None, self.held)
                home = "" if bad else self.home(pts[-1], c)
                if not bad and not isinstance(home, str):
                    return pts
                why = bad or home
        return why

    def there(self, now, cfg: dict):
        got = self.forward(now, cfg)
        return super().there(now, _plain(cfg)) if isinstance(got, str) else got

    def home(self, now, cfg: dict):
        c = cfg_for(cfg)
        if joint_path.pose(now, c["limits"]["links"])[1] > math.radians(30):
            return Sideways().home(now, c)                 # 누운 손: 온 방향으로 곧게 물러난 다음 홈으로
        return super().home(now, _plain(cfg))
