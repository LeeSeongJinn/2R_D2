"""멀티탭에 꽂힌 충전기 어댑터를 뽑기. ROS 없음, 길이 m, 각도 rad.

홈 → 꽂힌 어댑터를 위에서 잡기(grab) → 정한 힘까지 곧게 당기기(pull, 힘은 부른 쪽이 하나씩 올린다) → 빠지면 위로(lift) → 든 채로 홈(home).
안 빠지면 놓고 온 길로 홈(leave). 힘은 잡기 직전, 닿기 전의 값에서부터 센다. 센 힘은 당기는 동안에만 쓴다: 다른 움직임의 한계는 그대로다.
"""
from __future__ import annotations

import time

import numpy as np

from bedside_core.safety import joint_path

from . import plug, top_pick
from .act_run import Halt, Touch
from .side_pick import Miss, NoWay
from .top_pick import TopRun

MOST_N = 30.0                                                          # 2026-12-29 사용자 결정. 설정이 이보다 크면 만들지 않는다
FREE_N = 5.0                                                           # 다 올라와 서서 잰 힘이 이보다 크면 아직 무엇이 잡고 있다 (어댑터와 선의 무게는 1~2N)


class PullRun(TopRun):
    out = False                                                        # 구멍에서 나왔다

    def __init__(self, cfg: dict, arm, thing: dict, watch=lambda: "", say=lambda s: None):
        """길을 모두 검사한다. 움직이지 않는다. 안 되면 NoWay."""
        if plug.missing(thing):
            raise NoWay(plug.missing(thing))
        if max(thing["plug"]["pull_n"]) > MOST_N:
            raise NoWay(f"뽑는 힘은 {MOST_N:.0f}N까지예요 (top.yaml plug.pull_n)")
        spot = plug.spot_of(thing, plug.SOCKET)
        super().__init__(cfg, arm, top_pick.plan(spot, thing, cfg, turns=(0.0,)), spot, thing, watch, say)
        g = thing["plug"]
        self.low = spot.z                                              # 잡았을 때의 손끝 높이
        self.high = spot.z + g["pin"] + g["clear"]                     # 여기까지 올라오면 핀이 다 나온 것이다
        self.pulls = []                                                # 당길 때마다 (멈추라고 한 힘, 선 뒤의 힘, 손끝이 올라온 mm)

    def grab(self) -> str:
        return self._safely(self._grab)

    def pull(self, n: float) -> str:
        """n까지 당긴다. 빠졌으면 out이 True. 안 빠지고 힘에 닿아 선 것도 잘 된 것이다 (힘은 바로 뺀다)."""
        return self._safely(lambda: self._pull(min(n, MOST_N)))

    def lift(self) -> str:
        """빠진 것을 들고 내려왔던 길로 올라가 선다."""
        return self._safely(lambda: self._carry(("near",)))

    def home(self) -> str:
        return self._safely(lambda: self._carry(("near", "front", "far")))

    def _grab(self) -> None:
        self._reach()
        self.force0 = np.mean([self._read() for _ in range(5)], axis=0)
        self._shut()
        n = self._still()
        self.say(f"잡음: 폭 {self.arm.width() * 1000:.1f}mm, 잡으면서 생긴 힘 {n:.1f}N")
        if n >= self.thing["plug"]["pull_n"][0]:
            raise Halt(f"잡기만 했는데 {n:.0f}N이 걸려요. 자리가 어긋났는지 보세요")

    def _read(self) -> np.ndarray:
        self._stop_if()
        time.sleep(self.c["loop"]["poll_s"])
        return np.asarray(self.arm.force(), float)

    def _still(self) -> float:
        """서서 잰, 잡기 전과의 힘 차이 (N). 움직이는 동안 튄 힘과 늦게 오는 힘이 지나간 뒤에 잰다."""
        time.sleep(self.thing["plug"]["settle_s"])
        return float(np.linalg.norm(np.mean([self._read() for _ in range(5)], axis=0) - self.force0))

    def _straight(self, z: float) -> list:
        """지금 자리에서 곧게 높이 z까지."""
        q, links = np.asarray(self.arm.joints(), float), self.c["limits"]["links"]
        return joint_path.line(q, [*self._tip(q)[0][:2], z], links, 0.002)

    def _pull(self, n: float) -> None:
        if not self.held or self.out:
            raise Halt("꽂힌 것을 잡고 있지 않아요")
        g, old, held = self.thing["plug"], self.c, False
        slow = plug.slow(old, self.thing, "pull")
        self.c = {**slow, "force": {**slow["force"], "down": n, "travel": n, "total": n}}
        try:
            self._go(self._straight(self.high), f"{n:.0f}N까지 당기기")
        except Touch:
            self.arm.stop()
            held = True
        finally:
            self.c = old
        left, z = self._still(), float(self._tip(self.arm.joints())[0][2])
        self.pulls.append((n, round(left, 1), round((z - self.low) * 1000, 1)))
        if left > FREE_N:                                              # 센 힘으로 당긴 채 서 있으면 로봇이 충돌로 보고 안전 정지할 수 있다 (누를 때 32N에서 3초: 2026-12-29)
            self.pressed = True
            self._go(self._straight(max(self.low, z - (left - FREE_N) / g["stiff"])), "힘 빼기")
        lo = self.thing["hold"][0]
        if self.arm.width() < lo:
            self.lost = True
        self._check_held("pull", "손에서 빠졌어요")
        if held:
            return
        if left > FREE_N:
            raise Halt(f"다 올라왔는데 {left:.0f}N이 남아 있어요. 손가락이 미끄러졌거나 아직 꽂혀 있어요")
        self.out = True

    def _carry(self, names: tuple) -> None:
        if not self.out:
            raise Halt("아직 뽑히지 않았어요")
        old = self.c
        self.c = plug.slow(old, self.thing, "carry")
        self.force0 = np.asarray(self.arm.force(), float)              # 이제 들고 있는 무게가 기준이다
        try:
            for name in names:
                back = self._back(name) if self.leg == name else []
                if back:
                    self._go(back, {"near": "곧게 올라가기", "front": "올라가기", "far": "든 채로 홈으로"}[name])
                    self._rest()
                if self.leg == name:
                    self.leg = {"near": "front", "front": "far", "far": ""}[name]
        finally:
            self.c = old
        try:
            self._check_held("lift_done", "올리다가 놓쳤어요")
        except Miss:
            self.lost = True
            raise
