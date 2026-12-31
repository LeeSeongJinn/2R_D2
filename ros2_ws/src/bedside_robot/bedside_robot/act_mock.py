"""모델 시험용 가짜 팔과 카메라. 로봇을 움직이지 않는다. 사진은 녹화에서 지금 자세와 가장 비슷한 장면을 보여 준다."""
from __future__ import annotations

import time

import numpy as np

from bedside_core.safety.joint_path import split


class MockJointArm:
    holding = False                      # 그리퍼를 닫은 뒤 아직 열지 않았다 (로봇 서버가 알린다)

    def __init__(self, start, held_width: float = 0.0012, fast: float = 1.0):
        self.q, self.w, self.held, self.fast = np.array(start, float), 0.1, held_width, fast
        self.path, self.t0, self.seconds, self.stops, self.push = None, 0.0, 1.0, 0, np.zeros(3)
        self.goal: list = []         # 마지막으로 지나가라고 한 관절 점들
        self.log: list = []          # 보낸 이동 명령 (시작 관절, 점들, 초)
        self.grips: list = []        # 보낸 그리퍼 명령 ("close" / "open")

    def _update(self) -> None:
        if self.path is not None:
            r = min(1.0, (time.monotonic() - self.t0) * self.fast / self.seconds)
            self.q = self.path[int(round(r * (len(self.path) - 1)))]
            if r >= 1.0:
                self.path = None

    def joints(self):
        self._update()
        return self.q.copy()

    def width(self) -> float:
        return self.w

    def force(self):
        return self.push

    def start_path(self, points, seconds: float) -> None:
        self.path, self.t0, self.seconds = split(self.joints(), points, 0.002), time.monotonic(), seconds
        self.goal = [np.array(p, float) for p in points]
        self.log.append((self.q.copy(), np.array(points), seconds))

    def moving(self) -> bool:
        self._update()
        return self.path is not None

    def stop(self) -> None:
        self._update()
        self.path, self.stops = None, self.stops + 1

    def close_gripper(self) -> None:
        self.w, self.holding = self.held, True
        self.grips.append("close")

    def open_gripper(self) -> None:
        self.w, self.holding = 0.1, False
        self.grips.append("open")


class ReplayCamera:
    """rows: [(관절 rad, 닫았는지, 그림 파일)]."""

    def __init__(self, arm, rows: list):
        self.arm, self.rows = arm, rows
        self.q, self.shut = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])

    def __call__(self):
        import cv2
        ok = np.flatnonzero(self.shut == (self.arm.width() < 0.05))
        i = ok[int(np.argmin(np.abs(self.q[ok] - self.arm.joints()).max(1)))]
        return cv2.imread(str(self.rows[i][2])), time.monotonic()
