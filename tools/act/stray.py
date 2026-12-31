"""일부러 벗어났다가 돌아와 잡기 (record_pick.py --many의 컵과 병 녹화). ROS 없음, 길이 m, 각도 rad.

왜: 모델이 물건에서 3~4cm 벗어나면 못 돌아온다. 녹화가 모두 똑바로 간 것뿐이다 (실물 컵 2026-12-31 16:31, work_logs 1637).
가까이에서 다시 잰 뒤, 물건으로 가는 길의 한 곳에서 옆으로 side.yaml record.stray.far만큼 비켜서고, 거기서 물건 앞(위)으로 돌아와 집는다.
비켜서는 움직임은 배우면 안 된다: "strayed" 사건을 남기고, 학습용으로 바꿀 때 그 뒤만 쓴다 (convert.py parts).
길 검사, 힘·속도 감시, 물건과의 틈은 SideRun 그대로다.
"""
from __future__ import annotations

import copy
import math

import numpy as np

from bedside_core.safety import joint_path
from bedside_robot.side_pick import Miss, SideRun, guard

SIDES = 8            # 벗어나는 방향을 이만큼으로 나눠 돌아가며 쓴다


class BackRun(SideRun):
    turn, rng = 0, None          # turn: 몇 번째 녹화인지 (방향을 고르게), rng: numpy 난수

    def _clear(self, now, points) -> bool:
        return bool(len(points)) and not joint_path.check(now, points, self.c["limits"]) and not guard(now, points, self.c, self.post)

    def _stray(self):
        """(비켜설 때까지의 점들, 돌아오는 점들, 벗어난 만큼 [x, y] m). 움직이기 전에 둘 다 검사한다. 갈 수 있는 곳이 없으면 None."""
        b, links = self.c["record"]["stray"], self.c["limits"]["links"]
        front = [np.asarray(q, float) for q in self.p.legs["front"]]
        way = front + [np.asarray(q, float) for q in self.p.legs["near"][1:]]
        z = np.array([self._tip(q)[0][2] for q in way])
        rng = self.rng or np.random.default_rng()
        for k in range(b["tries"]):
            side = self.turn * 3 + k // 10                       # 한 방향에서 10번 해 보고 안 되면 옆 방향으로
            a = 2 * math.pi * (side + rng.uniform(-0.5, 0.5)) / SIDES
            off = rng.uniform(*b["far"]) * np.array([math.cos(a), math.sin(a)])
            i = int(np.abs(z - rng.uniform(*b["z"])).argmin())
            p = self._tip(way[i])[0]
            out = joint_path.line(way[i], [p[0] + off[0], p[1] + off[1], p[2]], links)
            if not out:
                continue
            go = [*way[1:i + 1], *out]
            back = list(joint_path.split(go[-1], [front[-1]], 0.05)[1:])
            if self._clear(way[0], go) and self._clear(go[-1], back):
                return go, back, off
        return None

    def _to(self, name: str, text: str, look=None) -> None:
        if name != "front":
            return super()._to(name, text, look)
        if look:
            look()                                               # 가까이에서 다시 재고 남은 길을 새로 만든다
            self._stop_if()
        got = self._stray()
        if got is None:
            raise Miss("여기서는 안전하게 벗어날 데가 없어요")
        go, back, off = got
        self.leg, whole = name, self.p.legs["front"]
        self.p = copy.copy(self.p)
        self.p.legs = {**self.p.legs, "front": [whole[0], *go, *back]}      # 도중에 멈추면 온 길로 돌아갈 때 쓴다
        self._go(go, f"일부러 {np.hypot(*off) * 100:.0f}cm 벗어나기")
        self._rest()
        self._event("strayed", off=[round(float(v) * 1000) for v in off], z=round(float(self._tip(self.arm.joints())[0][2]) * 1000))
        self._go(back, "돌아오기")
        self.p.legs = {**self.p.legs, "front": whole}            # 다 돌아왔으면 돌아갈 때는 곧은 길로
