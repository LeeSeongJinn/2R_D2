"""충전기 꽂기에서 다음에 어디를 누를지를 강화학습 모델이 고른다 (tools/rl/plug). ROS 없음, torch 없음, 길이 m, 각도 rad.

바뀌는 것은 구멍을 찾아 넣는 부분(_seek)뿐이다. 집기, 옮기기, 놓기, 멈추기는 plug.py 그대로다.
순서와 모델에 넣는 숫자는 시뮬의 task.py와 똑같아야 한다. tools/rl/plug/robot_check.py가 같은 시도에서 같은 결과가 나오는지 본다.
한계는 모두 모델 밖에 있다: 가운데에서 search 안만 누르고, touch_n·push_n에 닿으면 서고, 정한 횟수와 시간을 넘으면 그만둔다.
⚠ 실물 미확인. 두산이 주는 토크의 기준점과 부호를 확인하지 못해(실물 2026-12-29) top.yaml의 plug.torque가 false면 토크 자리에 0을 넣는다.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .act_run import Halt
from .plug import PlugRun
from .side_pick import Spot

EACH = 11                                                      # 한 번 누른 기록의 숫자 개수


class Brain:
    """tools/rl/plug/export.py가 만든 .npz. 신경망의 숫자와, 그것을 배울 때의 규칙 값이 같이 들어 있다."""

    def __init__(self, file):
        with np.load(Path(file), allow_pickle=False) as z:
            self.net = [(z[f"w{i}"], z[f"b{i}"]) for i in range(int(z["layers"]))]
            self.name, self.sha = str(z["name"]), str(z["sha256"])
            self.keep, self.most, self.fixes, self.shift = int(z["keep"]), int(z["most"]), int(z["fixes"]), float(z["shift"])
        if self.net[0][0].shape[1] != self.keep * EACH + 3 or self.net[-1][0].shape[0] != 2:
            raise ValueError(f"꽂기 모델의 모양이 달라요: {file}")

    def __call__(self, log: list, inside: bool, fixes: int) -> np.ndarray:
        """지금까지의 기록 → 다음에 누를 쪽 (멀티탭 방향으로, 길이 1 안)."""
        x = np.zeros(self.keep * EACH + 3, np.float32)
        for i, row in enumerate(log[::-1][:self.keep]):
            x[i * EACH:(i + 1) * EACH] = row
        x[-3:] = inside, len(log) / self.most, fixes / self.fixes
        for w, b in self.net[:-1]:
            x = np.tanh(w @ x + b)
        a = np.clip(np.asarray(self.net[-1][0] @ x + self.net[-1][1], float), -1, 1)
        if not np.isfinite(a).all():
            raise Halt("모델의 답이 숫자가 아니에요")
        return a / max(1.0, float(np.hypot(*a)))


class LearnedPlug(PlugRun):
    def __init__(self, brain: Brain, *a, **kw):
        super().__init__(*a, **kw)
        self.brain, self.log = brain, []

    def _wrench(self, seconds: float = 0.0) -> np.ndarray:
        """힘 3개와 토크 3개를 다섯 번 잰 평균 (베이스 방향). seconds 동안 나눠 잰다."""
        got = []
        for _ in range(5):
            self._stop_if()
            time.sleep(seconds / 5)
            got.append(self.arm.wrench())
        out = np.mean(np.asarray(got, float), 0)
        if out.shape != (6,) or not np.isfinite(out).all():
            raise Halt("힘 센서 값이 이상해요")
        if not self.thing["plug"]["torque"]:
            out[3:] = 0.0
        return out

    def _seek(self, goal: Spot, full: float, face: float, clear: float) -> tuple:
        g, b, t = self.thing["plug"], self.brain, goal.yaw + self.thing["plug"]["pins"]
        turn, mid = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]), np.array([goal.x, goal.y])      # turn: 멀티탭 방향(x가 핀 줄) → 베이스
        base = lambda v: tuple((mid + turn @ v).tolist())  # noqa: E731

        def here() -> tuple:
            p = self._tip(self.arm.joints())[0]
            return (np.asarray(p[:2], float) - mid) @ turn, float(p[2])

        self.log, xy, inside, fixes, best = [], np.zeros(2), False, 0, 0.0
        while self.tries < b.most:
            a = b(self.log, inside, fixes) if self.log else np.zeros(2)                  # 첫 번은 잰 자리
            self.tries += 1
            if inside:                                                                   # 들어가다 막혔다. 들지 않고 옆으로 조금 옮겨 다시 누른다
                to, (at, z) = xy + a * b.shift, here()
                to *= min(1.0, g["search"] / max(1e-9, float(np.hypot(*to))))
                if np.hypot(*(to - at)) > 1e-4:
                    self._down(base(to), z, g["push_n"], f"{self.tries}번째: 옆으로 옮기기")
                xy = here()[0]
                done = self._down(base(xy), full, g["push_n"], f"{self.tries}번째: 눌러 넣기")
            else:
                if self.log:
                    self._lift(base(here()[0]), clear)
                    self._check_held("search", "어댑터를 놓쳤어요")
                xy = a * g["search"]
                self._slide(base(xy), clear, f"{self.tries}번째 자리")
                air = self._wrench()
                self.force0 = air[:3]
                done = self._down(base(xy), full, g["touch_n"], f"{self.tries}번째: 내려가 보기")
            z, f, was = here()[1], self._wrench(0.1) - air, inside
            deep = face - z
            self.log.append(np.r_[xy / g["search"], deep / g["pin"], f[:2] @ turn / 10, f[2] / 10, f[3:5] @ turn / 0.3, f[5] / 0.3, float(was), 1.0])
            self.left = max(0.0, z - full)
            if done or z - full <= g["short"] or self._rests(deep):
                return base(xy)
            inside = deep > g["catch"]
            gain, best = max(0.0, deep - best) if inside else 0.0, max(best, deep)
            if inside:
                fixes = 0 if gain > 0.0005 or not was else fixes + 1
                if fixes >= b.fixes:                                                     # 이 자리로는 안 된다. 빼고 다시 찾는다
                    inside, fixes, best = False, 0, 0.0
        self._lift(base(here()[0]), clear)
        self._give_up(goal)
