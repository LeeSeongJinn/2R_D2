"""robot 노드. 로봇·그리퍼 명령은 여기서만 낸다. 지금은 arm:=mock만 있다.

"멈춰"·"아파"는 manager를 거치지 않고 여기서 직접 받는다. 이동은 별도 콜백 그룹이라 이동 중에도 정지를 받는다.
"""
from __future__ import annotations

import threading
import time
from datetime import datetime
from pathlib import Path

import rclpy
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node

from bedside_core.config import load_config
from bedside_core.safety import stop as safety
from bedside_core.safety.patient import check_delivery
from bedside_core.store.file_store import FileStore
from bedside_interfaces.action import Deliver, LookAt
from bedside_interfaces.msg import DetectedObjects, Emergency, Heartbeat, HumanState, RobotStatus
from bedside_interfaces.srv import ReleaseStop

from .mock_arm import MockArm

PHASES = ("접근", "잡기", "이동", "놓기")


class RobotNode(Node):
    def __init__(self, cfg: dict, store, arm):
        super().__init__("robot")
        self.cfg, self.store, self.arm = cfg, store, arm
        t = cfg["timeouts"]
        self.watch = safety.Watch(t["heartbeat_lost_s"], t["monitor_stale_s"])
        self.latch = safety.StopLatch()
        self.lock = threading.RLock()
        self.halt = threading.Event()         # 지금 동작을 끊는다
        self.armed = False                    # 신호가 한 번 다 들어온 뒤부터 끊김을 정지로 본다
        self.busy = False
        self.phase = self.request_id = self.holding = ""
        self.objects, self.frame, self.objects_at = {}, "", 0.0
        g = ReentrantCallbackGroup()
        self.pub_status = self.create_publisher(RobotStatus, "robot_status", 10)
        self.create_subscription(Emergency, "emergency", self._on_emergency, 10, callback_group=g)
        self.create_subscription(Heartbeat, "heartbeat", self._on_heartbeat, 10, callback_group=g)
        self.create_subscription(HumanState, "human_state", self._on_human, 10, callback_group=g)
        self.create_subscription(DetectedObjects, "detected_objects", self._on_objects, 10, callback_group=g)
        self.create_service(ReleaseStop, "release_stop", self._on_release, callback_group=g)
        self.create_timer(0.05, self._check, callback_group=g)
        self.create_timer(0.1, self._publish, callback_group=g)
        self.servers_ = [
            ActionServer(self, Deliver, "deliver", self._deliver, goal_callback=self._accept_deliver,
                         cancel_callback=self._on_cancel, callback_group=g),
            ActionServer(self, LookAt, "look_at", self._look, goal_callback=self._accept_look,
                         cancel_callback=self._on_cancel, callback_group=g)]

    # ── 입력 ──
    def _trip(self, cause: int, reason: str) -> None:
        with self.lock:
            self.latch.trip(cause, reason)
            self.halt.set()

    def _on_emergency(self, m) -> None:
        if m.kind == Emergency.EMERGENCY:
            self._trip(safety.EMERGENCY, "긴급 호출")
        else:
            self._trip(safety.VOICE_STOP, "음성 정지")
        self._publish()

    def _on_heartbeat(self, m) -> None:
        with self.lock:
            self.watch.beat(m.source, time.monotonic())

    def _on_human(self, m) -> None:
        with self.lock:
            self.watch.human(m.valid, time.monotonic())

    def _on_objects(self, m) -> None:
        with self.lock:
            self.objects = {o.id: (o.label, (o.position.x, o.position.y, o.position.z)) for o in m.objects}
            self.frame, self.objects_at = m.header.frame_id, time.monotonic()

    def ready(self) -> bool:
        with self.lock:
            return not self.watch.faults(time.monotonic()) and bool(self.objects)

    def _check(self) -> None:
        with self.lock:
            faults = self.watch.faults(time.monotonic())
            if not faults:
                self.armed = True
            elif self.armed and not self.latch.stopped:
                self._trip(safety.LOST, ", ".join(faults))

    def _on_release(self, request, response):
        with self.lock:
            response.success, response.reason = self.latch.release(self.watch.faults(time.monotonic()))
        self.get_logger().info(f"정지 해제 요청({request.released_by}): {response.success} {response.reason}")
        return response

    # ── 목표 받기 ──
    def _refusal(self) -> str:
        if self.latch.stopped:
            return "정지 중"
        faults = self.watch.faults(time.monotonic())
        if faults:
            return ", ".join(faults)
        if self.busy:
            return "다른 동작 중"
        if self.holding:
            return "물건을 쥐고 있음"
        return ""

    def _card_refusal(self, label: str) -> str:
        now = datetime.now()
        item = self.store.items().get(label)
        if item is None:
            return "모르는 물건"
        return check_delivery(self.store.card(), item, self.store.used_ml(now), now,
                              self.cfg["card_max_age_h"]).reason

    def _deliver_refusal(self, goal) -> str:
        fresh = time.monotonic() - self.objects_at <= self.cfg["objects_stale_s"]
        ok, why = safety.precheck(goal.object_id, goal.label, goal.destination,
                                  self.objects if fresh else {}, self.frame, self.cfg)
        return why if not ok else self._card_refusal(goal.label)

    def _take(self, why: str) -> GoalResponse:
        if why:
            self.get_logger().warn(f"목표 거부: {why}")
            return GoalResponse.REJECT
        self.busy = True
        self.halt.clear()
        return GoalResponse.ACCEPT

    def _accept_deliver(self, goal):
        with self.lock:
            return self._take(self._refusal() or self._deliver_refusal(goal))

    def _accept_look(self, goal):
        with self.lock:
            why = self._refusal()
            if not why and goal.target_type != LookAt.Goal.PLACE:
                why = "시선 바라보기는 아직 없음"
            if not why and (self.cfg.get("places") or {}).get(goal.place) is None:
                why = "모르는 자리"
            return self._take(why)

    def _on_cancel(self, handle):
        self.halt.set()
        return CancelResponse.ACCEPT

    # ── 동작 ──
    def _finish(self, handle, result, ok: bool):
        with self.lock:
            self.busy, self.phase = False, ""
            stopped, reason = self.latch.stopped, self.latch.reason
        result.success = ok
        result.reason = "" if ok else (reason if stopped else "취소")
        if ok:
            handle.succeed()
        elif handle.is_cancel_requested:
            handle.canceled()
        else:
            handle.abort()
        self._publish()
        return result

    def _step(self, handle, feedback, name: str) -> bool:
        with self.lock:
            if self.latch.stopped or self.halt.is_set():
                return False
            self.phase = name
        feedback.phase = name
        handle.publish_feedback(feedback)
        return self.arm.run_phase(name, self.halt)

    def _deliver(self, handle):
        goal, self.request_id = handle.request, handle.request.request_id
        with self.lock:                        # 출발 직전에 카드를 다시 확인
            why = self._card_refusal(goal.label)
        if why:
            r = self._finish(handle, Deliver.Result(), False)
            r.reason = why
            return r
        for name in PHASES:
            if not self._step(handle, Deliver.Feedback(), name):
                return self._finish(handle, Deliver.Result(), False)
            if name == "잡기":
                self.holding = goal.object_id
            elif name == "놓기":
                self.holding = ""
        return self._finish(handle, Deliver.Result(), True)

    def _look(self, handle):
        self.request_id = handle.request.request_id
        return self._finish(handle, LookAt.Result(), self._step(handle, LookAt.Feedback(), "바라보기"))

    def _publish(self) -> None:
        m = RobotStatus()
        m.header.stamp = self.get_clock().now().to_msg()
        with self.lock:
            m.state = (RobotStatus.STOPPED if self.latch.stopped
                       else RobotStatus.MOVING if self.busy else RobotStatus.IDLE)
            m.stop_cause, m.reason, m.needs_release = self.latch.cause, self.latch.reason, self.latch.stopped
            m.phase, m.request_id, m.holding_object_id = self.phase, self.request_id, self.holding
        self.pub_status.publish(m)


def main() -> None:
    rclpy.init()
    boot = rclpy.create_node("robot_params")
    arm = boot.declare_parameter("arm", "mock").value
    root = Path(boot.declare_parameter("root", ".").value)
    boot.destroy_node()
    if arm != "mock":
        raise SystemExit("arm은 mock만 지원합니다. 실제 로봇 연결은 아직 없습니다")
    cfg = load_config(root / "config" / "common.yaml", root / "config" / "mock.yaml")
    m = cfg["mock"]
    store = FileStore(root / m["card"], root / m["items"], root / m["intakes"])
    node = RobotNode(cfg, store, MockArm(m["phase_s"]))
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
