"""학습한 모델 시험용 실제 팔 (M0609 + RG2). act_run.py가 부른다. 도·mm 변환은 이 파일에서만.

DSR 함수는 한 스레드에서만 부른다. 정지 응답을 받는 노드는 부르는 쪽이 따로 spin한다.
"""
from __future__ import annotations

import math
import time
from collections import deque

import numpy as np

from .real_arm import RobotError


class ActArm:
    holding = False                      # 그리퍼를 닫은 뒤 아직 열지 않았다 (로봇 서버가 알린다)
    acc = None                                 # 이번 구간의 가속도 (rad/s^2). None이면 real.yaml의 joint_acc

    def takes(self, now, points) -> float:
        """제어기가 이 길에 적어도 쓰는 시간 (초). 가속도를 지키려고 보낸 시간보다 늘린다 (드라이버 로그 finalTime).
        가속도를 50, 100도/s^2로 올려 보내도 시간은 그대로였다 (실물 휴지 2026-12-30, 같은 길 6.3초). 줄 것으로 보고 짧게 기다리다 세 번 멈췄다. 그래서 늘 joint_acc로 센다
        시간 = 점 수 * sqrt(계수 * 가장 큰 칸 / 가속도). 계수는 실물 77구간에서 0.31~0.55, 붓기 녹화 3구간에서 0.41~0.61로 어림해 0.65를 쓴다 (2026-12-30)."""
        step = np.abs(np.diff(np.array([now, *points], float), axis=0)).max()
        return len(points) * float(np.sqrt(0.65 * step / self.arm.a["joint_acc"]))

    def __init__(self, arm, gripper, speed: dict):
        """arm: RealArm (정지와 멈춤 확인을 쓴다), gripper: Rg2."""
        self.arm, self.g, self.speed, self.dr, self.start_by = arm, gripper, speed, arm.dr, 0.0
        self.goal: list = []                   # 마지막으로 지나가라고 한 관절 점들
        self.trace: list = []                  # 구간마다 잰 힘과 속도, 그 한계 (ActRun이 넣고, 일을 맡은 쪽이 비운다)
        self.heard = deque(maxlen=200)         # 토픽으로 받은 (잰 시각, 관절값) 2초쯤. 움직이며 찍은 사진의 카메라 자리를 구할 때 (feeding/follow.py)
        self._last = None                      # 토픽으로 받은 마지막 (잰 시각, 관절값)

    def joints(self):
        return np.radians(np.asarray(self.dr.get_current_posj(), float))

    def listen(self, node) -> None:
        """관절값 토픽을 받는다 (초당 100번, 잰 시각이 붙어 있다). get_current_posj는 0.1초마다만 새 값이라
        그것으로 속도를 재면 1초에 한 번꼴로 두 배로 나와 헛멈춤이 난다 (2026-12-24 기록으로 확인)."""
        from sensor_msgs.msg import JointState
        node.create_subscription(JointState, f"/{self.arm.a['id']}/joint_states", self._heard, 10)

    def _heard(self, m) -> None:
        p = dict(zip(m.name, m.position, strict=False))
        age = time.time() - (m.header.stamp.sec + m.header.stamp.nanosec * 1e-9)
        self._last = (time.monotonic() - age, np.array([p[f"joint_{i}"] for i in range(1, 7)], float))
        self.heard.append(self._last)

    def joints_at(self) -> tuple:
        """(잰 시각, 관절값). 토픽을 받지 않으면 지금 읽은 값."""
        if self._last is None:
            return time.monotonic(), self.joints()
        return self._last

    def width(self) -> float:
        return self.g.width()

    def force(self):
        return np.asarray(self.dr.get_tool_force(), float)[:3]

    def wrench(self):
        """힘 3개(N)와 토크 3개(N·m), 베이스 방향. ★확인: 토크의 부호와 기준점 (손끝이라고 본다). 꽂기 모델만 쓴다."""
        return np.asarray(self.dr.get_tool_force(), float)[:6]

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
        self.goal = [np.array(p, float) for p in points]
        d, a = self.dr, self.arm.a
        pts = [d.posj(*[float(v) for v in np.degrees(p)]) for p in points]
        vel, acc = math.degrees(self.speed["joint"]), math.degrees(self.acc or a["joint_acc"])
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
        self.holding = True              # 닫다가 실패해도 쥐었을 수 있다고 본다
        self.g.close()

    def open_gripper(self) -> None:
        self.g.open()
        self.holding = False
