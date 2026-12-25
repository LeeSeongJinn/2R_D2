"""간호사 화면 서버에서 ROS와 닿는 곳은 이 파일뿐이다. 호출과 로봇 상태를 받고, 정지 해제만 요청한다 (해제해도 로봇은 움직이지 않는다). 이동 명령은 보내지 않는다."""
from __future__ import annotations

import threading
import time

import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.signals import SignalHandlerOptions

from bedside_interfaces.msg import Emergency, Heartbeat, HumanState, NurseCall, RobotStatus
from bedside_interfaces.srv import ReleaseStop

STATES = {RobotStatus.IDLE: "기다리는 중", RobotStatus.MOVING: "움직이는 중", RobotStatus.STOPPED: "정지"}


class Bridge:
    def __init__(self, calls, stale_s: float):
        self.calls, self.stale_s = calls, stale_s
        self.seen: dict = {}                             # 신호 이름 → 마지막으로 온 시각
        self.status = None
        self.own = not rclpy.ok()
        if self.own:
            rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
        self.node = rclpy.create_node("backend")
        sub = self.node.create_subscription
        sub(NurseCall, "nurse_call", self._on_call, QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        sub(Emergency, "emergency", self._on_emergency, 10)          # manager가 죽어도 긴급은 뜬다
        sub(RobotStatus, "robot_status", self._on_status, 10)
        sub(Heartbeat, "heartbeat", lambda m: self._beat({"voice": "마이크", "gaze": "시선"}.get(m.source, m.source)), 10)
        sub(HumanState, "human_state", lambda m: self._beat("사람 감시") if m.valid else None, 10)
        self.release_client = self.node.create_client(ReleaseStop, "release_stop")
        self.exe = SingleThreadedExecutor()
        self.exe.add_node(self.node)
        self.thread = threading.Thread(target=self.exe.spin, daemon=True)
        self.thread.start()

    def _beat(self, name: str) -> None:
        self.seen[name] = time.monotonic()

    def _on_call(self, m) -> None:
        self.calls.add(m.reason, m.urgent, m.call_id, m.said)

    def _on_emergency(self, m) -> None:
        if m.kind == Emergency.EMERGENCY:
            self.calls.add("긴급 호출", True, m.event_id, m.text)

    def _on_status(self, m) -> None:
        self._beat("로봇")
        self.status = m

    def snapshot(self) -> dict:
        now, m = time.monotonic(), self.status
        links = {n: n in self.seen and now - self.seen[n] <= self.stale_s for n in ("로봇", "마이크", "시선", "사람 감시")}
        robot = {"state": STATES.get(m.state, "?"), "phase": m.phase, "reason": m.reason, "needs_release": m.needs_release,
                 "holding": m.holding_object_id} if m is not None and links["로봇"] else None
        return {"links": links, "robot": robot}

    def release(self, by: str, wait_s: float = 3.0) -> tuple:
        if not self.release_client.service_is_ready():
            return False, "로봇 프로그램이 꺼져 있어요"
        done = threading.Event()
        future = self.release_client.call_async(ReleaseStop.Request(released_by=by))
        future.add_done_callback(lambda _: done.set())
        if not done.wait(wait_s) or future.result() is None:
            return False, "로봇이 답하지 않아요"
        r = future.result()
        return r.success, r.reason

    def close(self) -> None:
        self.exe.shutdown(timeout_sec=1.0)
        self.thread.join(2.0)
        self.node.destroy_node()
        if self.own:
            rclpy.try_shutdown()
