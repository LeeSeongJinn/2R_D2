"""두산 M0609. 드라이버(DSR_ROBOT2)는 connect()에서만 import한다. 도·mm 변환은 이 파일에서만.

legacy/leash_arm/robot.py의 DsrRobot에서 옮김. 지금은 '바라보기'(관절 이동)만 하고 전달은 없다.
DSR 함수는 전용 노드를 spin하므로 이동 스레드에서만 부른다. 정지는 robot 노드의 클라이언트로 보낸다.
"""
from __future__ import annotations

import math
import threading
import time

from .aim import CannotAim

DR_QSTOP = 1        # legacy에서 확인함: 2026-12-15, 200mm/s에서 5회 모두 정지


class RobotError(RuntimeError):
    pass


def tool_problems(a: dict, tool, tcp, tcp_posx, flange_posx) -> list:
    """펜던트의 툴 무게·TCP가 설정과 같은지. posx는 두산 단위(mm). 문제 목록."""
    out = []
    if tool != a["tool_name"]:
        out.append(f"툴 무게가 '{tool or '없음'}'입니다 ('{a['tool_name']}'이어야 함)")
    if tcp != a["tcp_name"]:
        out.append(f"TCP가 '{tcp or '없음'}'입니다 ('{a['tcp_name']}'이어야 함)")
    d = math.dist(list(tcp_posx)[:3], list(flange_posx)[:3]) / 1000.0
    if abs(d - a["tcp_length"]) > a["tcp_length_tol"]:
        out.append(f"플랜지에서 손끝까지 {d:.4f}m로 읽힙니다 ({a['tcp_length']}m여야 함)")
    return out


class TimedRclpy:
    """DSR_ROBOT2 안의 rclpy 자리에 넣는다. 원래는 응답을 제한 시간 없이 기다려 드라이버가 멎으면 영원히 멈춘다."""

    def __init__(self, rclpy, timeout: float, poll: float):
        self._rclpy, self._timeout, self._poll = rclpy, timeout, poll

    def __getattr__(self, name):
        return getattr(self._rclpy, name)

    def spin_until_future_complete(self, node, future, timeout_sec=None):
        end = time.monotonic() + (self._timeout if timeout_sec is None else timeout_sec)
        while not future.done():
            if time.monotonic() > end:
                if timeout_sec is None:
                    raise RobotError(f"로봇 드라이버가 {self._timeout}초 동안 응답하지 않습니다")
                return
            self._rclpy.spin_until_future_complete(node, future, timeout_sec=self._poll)


def connect(a: dict):
    """드라이버를 연결하고 DSR_ROBOT2를 돌려준다. 움직이지 않는다."""
    import rclpy
    import DR_init
    node = rclpy.create_node("robot_dsr", namespace=a["id"])
    DR_init.__dsr__id, DR_init.__dsr__model, DR_init.__dsr__node = a["id"], a["model"], node
    import DSR_ROBOT2 as dr          # DR_init 설정 뒤에 import (doosan-robot2 규칙)
    dr.rclpy = TimedRclpy(rclpy, a["service_timeout_s"], a["poll_s"])
    return dr


class RealArm:
    can_deliver = False

    def __init__(self, a: dict, dr, stop_client, stop_request, aim=None):
        """stop_client: motion/move_stop 클라이언트, stop_request: 요청을 만드는 함수. aim: 시선이 닿는 곳을 볼 때 (aim.Aim)."""
        self.a, self.dr, self.aim = a, dr, aim
        self.stop_client, self.stop_request = stop_client, stop_request
        self._stop_reply = None
        self.fault = ""          # 비어 있지 않으면 멈춤을 믿을 수 없다. 노드를 다시 켤 때까지 남는다

    def position(self):
        return None             # 관절 이동 중 손끝 위치를 따라 읽지 않는다 → 사람이 보이면 robot이 움직이지 않는다

    def remaining(self) -> list:
        return []

    def can_look(self, place: str) -> bool:
        j = (self.a.get("look_joints") or {}).get(place)
        return j is not None and len(j) == 6

    def can_look_at(self, point) -> bool:
        if self.aim is None:
            return False
        try:
            self.aim.joints(point)
        except CannotAim:
            return False
        return True

    def look_at(self, point, halt: threading.Event) -> bool:
        """화면 한가운데가 point에 오게 한다. 지금 자세에서 가는 길이 배운 범위 밖이면 움직이지 않는다."""
        q = self.aim.joints(point)
        why = self.aim.refuse([math.radians(float(v)) for v in self.dr.get_current_posj()], q)
        if why:
            raise RobotError(why)
        return self._go([math.degrees(v) for v in q], halt)

    def stop(self) -> None:
        """정지 명령만 보낸다(기다리지 않는다). 멈춤 확인은 이동 스레드가 한다."""
        if not self.stop_client.service_is_ready():
            self.fault = "정지 서비스가 없음"
            return
        req = self.stop_request()
        req.stop_mode = DR_QSTOP
        self._stop_reply = self.stop_client.call_async(req)

    def _moving(self) -> bool:
        return self.dr.check_motion() != 0      # 0 = 정지. legacy에서 확인함: 2026-12-15

    def _halt_and_confirm(self, start_by: float) -> None:
        """정지를 보내고 멈춤을 확인한다. 출발 전에도 '정지'로 읽히므로 start_by까지 계속 서 있어야 한다.
        그 사이 움직이면 정지를 다시 보낸다."""
        self.stop()
        end = max(start_by, time.monotonic()) + self.a["stop_timeout_s"]
        while True:
            moving = self._moving()
            replied = self._stop_reply is not None and self._stop_reply.done()
            now = time.monotonic()
            if not moving and replied and now >= start_by:
                return
            if now > end:
                raise RobotError("정지가 확인되지 않습니다. 비상정지 버튼을 누르세요")
            if moving and replied:
                self.stop()
            time.sleep(self.a["poll_s"])

    def look(self, place: str, halt: threading.Event) -> bool:
        return self._go([math.degrees(v) for v in self.a["look_joints"][place]], halt)

    def _go(self, target: list, halt: threading.Event) -> bool:
        """관절각(도)으로 간다. 도착하면 True, 정지·취소면 False. 실패는 예외."""
        if halt.is_set():
            return False
        if not self.stop_client.service_is_ready():
            raise RobotError("정지 서비스가 없어 출발하지 않습니다")
        vel, acc = math.degrees(self.a["joint_vel"]), math.degrees(self.a["joint_acc"])
        start_by = time.monotonic() + self.a["start_wait_s"]
        try:
            ret = self.dr.amovej(self.dr.posj(*target), vel=vel, acc=acc)
            start_by = time.monotonic() + self.a["start_wait_s"]
            if ret != 0:
                raise RobotError("로봇이 이동 명령을 받지 않았습니다 (펜던트 오류, 자동 모드 확인)")
            while not halt.is_set() and not self._moving() and time.monotonic() < start_by:
                time.sleep(self.a["poll_s"])
            while not halt.is_set() and self._moving():
                time.sleep(self.a["poll_s"])
            if halt.is_set():
                self._halt_and_confirm(start_by)
                return False
            now = list(self.dr.get_current_posj())
            if max(abs(p - q) for p, q in zip(now, target)) > math.degrees(self.a["arrive_tol"]):
                raise RobotError("목표에 도착하지 못하고 멈췄습니다")
            return True
        except Exception as e:
            try:
                self._halt_and_confirm(start_by)
            except Exception:
                self.fault = f"정지 확인 실패 ({e})"
            raise


def check_startup(a: dict, dr, stop_client, count_services) -> None:
    """드라이버가 하나이고 응답하며 툴 설정이 맞는지. 아니면 시작하지 않는다."""
    if not stop_client.wait_for_service(timeout_sec=a["connect_timeout_s"]):
        raise RobotError("정지 서비스(motion/move_stop)가 없습니다. 멈출 수 없는 로봇은 움직이지 않습니다")
    time.sleep(a["discovery_settle_s"])
    n = count_services(stop_client.srv_name)
    if n != 1:
        raise RobotError(f"로봇 드라이버가 {n}개 켜져 있습니다. 하나만 켜야 합니다 (virtual 브링업 확인)")
    dr.check_motion()                           # 서비스가 보여도 응답은 안 할 수 있다
    pos, _ = dr.get_current_posx()
    bad = tool_problems(a, dr.get_tool(), dr.get_tcp(), pos, dr.get_current_tool_flange_posx())
    if bad:
        raise RobotError("펜던트의 툴·TCP 설정이 다릅니다: " + "; ".join(bad))
