"""학습한 모델 시험용 실제 팔 (M0609 + RG2). act_run.py가 부른다. 도·mm 변환은 이 파일에서만.

DSR 함수는 한 스레드에서만 부른다. 정지 응답을 받는 노드는 부르는 쪽이 따로 spin한다.
"""
from __future__ import annotations

import math
import time

import numpy as np

from .real_arm import RobotError


class ActArm:
    def __init__(self, arm, gripper, speed: dict):
        """arm: RealArm (정지와 멈춤 확인을 쓴다), gripper: Rg2."""
        self.arm, self.g, self.speed, self.dr, self.start_by = arm, gripper, speed, arm.dr, 0.0

    def joints(self):
        return np.radians(np.asarray(self.dr.get_current_posj(), float))

    def width(self) -> float:
        return self.g.width()

    def force(self):
        return np.asarray(self.dr.get_tool_force(), float)[:3]

    def ready(self) -> None:
        """충돌 감지 등으로 로봇이 스스로 멈춘 상태면 명령하지 않는다 (두산: 1 = 대기, 2 = 이동 중)."""
        st = self.dr.get_robot_state()
        if st not in (1, 2):
            raise RobotError(f"로봇이 스스로 멈춘 상태입니다 ({st}). 주변을 확인하고 펜던트에서 풀어 주세요")

    def start_path(self, points, seconds: float) -> None:
        """관절 점들을 seconds초에 지나가기 시작한다. 도착을 기다리지 않는다."""
        if not self.arm.stop_client.service_is_ready():
            raise RobotError("정지 서비스가 없어 출발하지 않습니다")
        self.ready()
        d, a = self.dr, self.arm.a
        pts = [d.posj(*[float(v) for v in np.degrees(p)]) for p in points]
        vel, acc = math.degrees(self.speed["joint"]), math.degrees(a["joint_acc"])
        self.start_by = time.monotonic() + a["start_wait_s"]
        if len(pts) == 1:
            ret = d.amovej(pts[0], vel=vel, acc=acc, time=float(seconds))
        else:
            ret = d.amovesj(pts, vel=vel, acc=acc, time=float(seconds))
        self.start_by = time.monotonic() + a["start_wait_s"]
        if ret != 0:
            raise RobotError("로봇이 이동 명령을 받지 않았습니다 (펜던트 오류, 자동 모드 확인)")

    def moving(self) -> bool:
        return self.dr.check_motion() != 0

    def stop(self) -> None:
        """정지를 보내고 멈춘 것을 확인한다. 확인하지 못하면 예외."""
        self.arm._halt_and_confirm(self.start_by)

    def close_gripper(self) -> None:
        self.ready()
        self.g.close()

    def open_gripper(self) -> None:
        self.g.open()
