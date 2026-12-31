"""옆으로 잡은 물건(병, 컵)을 건네줄 곳까지 옮기고 돌아오는 길. give.py가 쓴다. ROS 없음, 길이 m, 각도 rad.

병을 세운 채로 옮긴다: 1번 관절로 돌고, 손의 기울기는 잡았을 때 그대로 둔다. 그대로는 건네준 뒤 물러날 수 없는 자세면, 가면서 손을 평소 방향(side.turn)으로 돌린다. 길은 관절 범위, 높이, 그리퍼·카메라의 바닥 검사를 모두 지난다.
사람이 받아 간 뒤에는 병이 아직 손가락 앞에 있으므로, 먼저 온 방향으로 곧게 물러난 다음 홈으로 간다.
"""
from __future__ import annotations

import math

import numpy as np

from bedside_core.safety import joint_path

from .put_back import sweep
from .side_pick import guard, way_home


def _ok(now, pts, cfg: dict, held=None) -> str:
    return joint_path.check(now, pts, cfg["limits"]) or guard(now, pts, cfg, None, held)


class Sideways:
    held = None                                            # 쥔 물건의 점들 (side_pick.held_by). 옆의 다른 물건에 부딪히는지 볼 때

    def ready(self, cfg: dict) -> str:
        return ""                                          # 잡은 자세를 알아야 정할 수 있다. 출발 전에는 lifted()로 본다

    def lifted(self, plan, cfg: dict) -> str:
        """잡으러 가기 전에: 들어 올린 자세에서 건네줄 곳까지, 거기서 홈까지 길이 있는지. 괜찮으면 ""."""
        now = np.asarray(plan.legs["up"][-1], float)
        pts = self.there(now, cfg)
        if isinstance(pts, str):
            return pts
        back = self.home(pts[-1], cfg)
        return back if isinstance(back, str) else ""

    def there(self, now, cfg: dict):
        """건네줄 곳까지의 길. 거기서 홈으로 돌아올 수도 있는 것. 잡은 방향 그대로 먼저 보고, 안 되면 손을 side.turn 쪽으로 돌리며 간다."""
        p, r = joint_path.frame(now, cfg["limits"]["links"])
        spin, out = cfg["side"]["turn"] - (math.atan2(r[1, 2], r[0, 2]) - math.atan2(p[1], p[0])), []
        for a in (0.0, (spin + math.pi) % (2 * math.pi) - math.pi):
            out.append(self._over(now, cfg, a))
            if not isinstance(out[-1], str) and not isinstance(self.home(out[-1][-1], cfg), str):
                return out[-1]
        whys = [o if isinstance(o, str) else self.home(o[-1], cfg) for o in out]
        why = next((w for w in whys if isinstance(w, str) and "닿지 않아요" not in w), None)      # 한 방향은 안 닿고 다른 방향은 옆 물건에 막혔으면 막힌 것을 알린다
        return why or out[0]

    def _over(self, now, cfg: dict, spin: float):
        """먼저 똑바로 든 다음 (side.give.over, 높은 것부터) 건네줄 곳으로 가는 길 (2026-12-31 사용자). 어느 높이로도 안 되면 곧바로 도는 길."""
        links = cfg["limits"]["links"]
        p = joint_path.frame(now, links)[0]
        for z in sorted(cfg["side"]["give"]["over"], reverse=True):
            up = joint_path.line(now, [p[0], p[1], z], links) if z > p[2] + 0.005 else None
            if up and not _ok(now, up, cfg, self.held):
                rest = self._turn(up[-1], cfg, spin)
                if not isinstance(rest, str):
                    return [*up, *rest]
        return self._turn(now, cfg, spin)

    def _turn(self, now, cfg: dict, spin: float = 0.0):
        now, links, goal = np.asarray(now, float), cfg["limits"]["links"], np.array(cfg["side"]["give"]["xyz"], float)
        p, r = joint_path.frame(now, links)
        turn = (math.atan2(goal[1], goal[0]) - math.atan2(p[1], p[0]) + math.pi) % (2 * math.pi) - math.pi
        c, s = math.cos(turn + spin), math.sin(turn + spin)
        q = joint_path.reach(now + [turn, 0, 0, 0, 0, 0], goal, np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ r, links)
        if q is None:
            return "건네줄 곳에 팔이 닿지 않아요 (side.give.xyz)"
        pts = sweep(now, q, links) if spin else list(joint_path.split(now, [q], 0.05)[1:])          # 손까지 돌리면 관절로 곧게 이은 길은 물건을 기울인다
        if pts is None:
            return "건네줄 곳까지 손을 돌리며 갈 수 없어요"
        why = _ok(now, pts, cfg, self.held)
        return f"건네줄 곳까지 갈 수 없어요: {why}" if why else pts

    def home(self, now, cfg: dict):
        now, links = np.asarray(now, float), cfg["limits"]["links"]
        p, r = joint_path.frame(now, links)
        back = joint_path.line(now, p - r[:, 2] * cfg["side"]["give"]["back"], links)
        if back is None:
            return "뒤로 물러날 수 없어요"
        why = _ok(now, back, cfg)
        if why:
            return f"뒤로 물러날 수 없어요: {why}"
        rest = way_home(back[-1], cfg)
        return rest if isinstance(rest, str) else [back, *rest]
