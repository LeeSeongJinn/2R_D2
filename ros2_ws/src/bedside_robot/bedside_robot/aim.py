"""손목 카메라가 테이블의 한 점을 보게 하는 관절각. 로봇에 명령하지 않는다. 길이 m, 각도 rad."""
from __future__ import annotations

import numpy as np

from bedside_core.safety import joint_path


class CannotAim(RuntimeError):
    pass


class Aim:
    def __init__(self, start, hand, tcp: float, limits: dict, step: float):
        """start: 테이블을 보는 자세(관절각 6개). 여기서 손목 방향은 그대로 두고 자리만 옮긴다. hand: 플랜지 → 카메라 (mm)."""
        self.q, self.hand, self.tcp, self.limits, self.step = np.asarray(start, float), hand, tcp, limits, step

    def center(self, q, z: float) -> np.ndarray:
        """그 자세에서 화면 한가운데가 닿는 높이 z의 점."""
        t = joint_path.camera(q, self.limits["links"], self.hand, self.tcp)
        o, d = t[:3, 3], t[:3, 2]
        if d[2] > -0.1:
            raise CannotAim("카메라가 테이블을 보고 있지 않아요")
        return o + d * (z - o[2]) / d[2]

    def joints(self, point) -> np.ndarray:
        """화면 한가운데가 point에 오는 관절각. 팔이 못 가면 갈 수 있는 데까지만 가고, 그래도 안 되면 CannotAim."""
        p, r = joint_path.frame(self.q, self.limits["links"])
        shift = np.r_[(np.asarray(point, float) - self.center(self.q, point[2]))[:2], 0.0]
        for part in (1.0, 0.75, 0.5, 0.25):              # 화면이 넓어 한가운데가 아니어도 보인다
            q = joint_path.reach(self.q, p + part * shift, r, self.limits["links"])
            if q is not None and not self.refuse(self.q, q):
                return q
        raise CannotAim("그쪽은 카메라로 볼 수 없어요")

    def refuse(self, now, q) -> str:
        """now에서 q까지 관절로 가는 길이 배운 범위 안인지. 아니면 이유."""
        return joint_path.check(now, joint_path.split(now, [q], self.step), self.limits)
