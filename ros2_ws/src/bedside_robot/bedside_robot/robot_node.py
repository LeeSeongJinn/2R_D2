"""robot 노드. 로봇·그리퍼 명령은 여기서만 낸다. arm:=mock | real (real은 바라보기만, 실물 미검증).

"멈춰"·"아파"는 manager를 거치지 않고 여기서 직접 받는다. 이동은 별도 콜백 그룹이라 이동 중에도 정지를 받는다.
"""
from __future__ import annotations

import signal
import threading
import time
from datetime import datetime
from pathlib import Path

import rclpy
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions

from bedside_core.config import config_path, load_config
from bedside_core.safety import path
from bedside_core.safety import stop as safety
from bedside_core.safety.patient import check_delivery
from bedside_core.store import make_store
from bedside_interfaces.action import Deliver, LookAt
from bedside_interfaces.msg import DetectedObjects, Emergency, Heartbeat, HumanState, RobotStatus
from bedside_interfaces.srv import ReleaseStop

from .mock_arm import MockArm

PARTS = (("heads", "head"), ("bodies", "body"), ("hands", "hand"))
NO_CANCEL = ("놓기", "되돌리기", "복귀")     # 건네는 중이거나 이미 돌려놓는 중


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
        self.cancelled = False                # 지금 동작에 취소가 들어왔다
        self.phase = self.request_id = self.holding = ""
        self.objects, self.frame, self.objects_at = {}, "", 0.0
        self.people, self.people_frame, self.people_at, self.people_lag = [], "", 0.0, 0.0
        self.grasp = None                     # (object_id, 잡을 점): 잡기 전까지 물체를 지켜본다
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
            self.arm.stop()

    def _on_emergency(self, m) -> None:
        if m.kind == Emergency.EMERGENCY:
            self._trip(safety.EMERGENCY, "긴급 호출")
        else:
            self._trip(safety.VOICE_STOP, "화면 정지" if m.source == "screen" else "음성 정지")
        self._publish()

    def _on_heartbeat(self, m) -> None:
        with self.lock:
            self.watch.beat(m.source, time.monotonic())

    def _on_human(self, m) -> None:
        with self.lock:
            self.watch.human(m.valid, time.monotonic())
            self.people = [(kind, (p.x, p.y, p.z)) for field, kind in PARTS for p in getattr(m, field)]
            self.people_frame, self.people_at = m.header.frame_id, time.monotonic()
            # 촬영부터 도착까지의 지연. 시각을 안 채운 메시지는 지연을 모른다(None)
            sec = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
            self.people_lag = max(0.0, self.get_clock().now().nanoseconds * 1e-9 - sec) if sec else None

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
            if self.busy and not self.latch.stopped:
                why = self._violation()
                if why:
                    self._trip(safety.SAFETY, why)

    # ── 감시 ──
    def _people_check(self, points) -> str:
        """points: 손끝이 지날 점들. None이면 팔 위치를 모름."""
        if self.people and self.people_frame != self.cfg["frames"]["base"]:
            return f"사람 좌표 기준이 달라요: {self.people_frame}"
        if self.people and self.people_lag is None:
            return "사람 감시 시각이 없어요"
        age = time.monotonic() - self.people_at + (self.people_lag or 0.0)
        return path.check_people(points, self.people, self.cfg, age)[1]

    def _violation(self, targets=None) -> str:
        """지금 위치에서 남은 목표까지의 길이 안전한지. 아니면 이유. lock을 잡고 부른다."""
        where = self.arm.position()
        if where is None:
            return self._people_check(None)
        position, stamp = where
        if time.monotonic() - stamp > self.cfg["safety"]["position_stale_s"]:
            return "팔 위치가 끊겼어요"
        points = [position, *(self.arm.remaining() if targets is None else targets)]
        ok, why = path.check_path(points, self.cfg)
        if not ok:
            return why
        if self.grasp:
            fresh = time.monotonic() - self.objects_at <= self.cfg["objects_stale_s"]
            ok, why = path.check_object(*self.grasp, self.objects if fresh else {}, self.cfg)
            if not ok:
                return why
        return self._people_check(points)

    def _on_release(self, request, response):
        with self.lock:
            faults = self.watch.faults(time.monotonic())
            if self.arm.fault:
                faults.append(self.arm.fault)
            if self.busy:
                faults.append("정지 확인 중")
            response.success, response.reason = self.latch.release(faults)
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
        if not self.arm.can_deliver:
            return "실제 팔의 전달은 아직 없음"
        fresh = time.monotonic() - self.objects_at <= self.cfg["objects_stale_s"]
        where = self.arm.position()
        objects = self.objects if fresh else {}
        ok, why = safety.precheck(goal.object_id, goal.label, goal.destination, objects, self.frame, self.cfg,
                                  None if where is None else where[0])
        if not ok:
            return why
        route = None if where is None else [where[0]]
        if route:
            for points in self._plan(goal).values():
                route += points
        return self._people_check(route) or self._card_refusal(goal.label)

    def _plan(self, goal) -> dict:
        return path.waypoints(self.objects[goal.object_id][1], self.cfg["places"][goal.destination],
                              self.cfg["motion"])

    def _take(self, why: str) -> GoalResponse:
        if why:
            self.get_logger().warn(f"목표 거부: {why}")
            return GoalResponse.REJECT
        self.busy, self.cancelled = True, False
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
            if not why and not self.arm.can_look(goal.place):
                why = "바라보기 자세가 없음"
            if not why:
                why = self._violation()
            return self._take(why)

    def _on_cancel(self, handle):
        with self.lock:
            if self.phase in NO_CANCEL:
                return CancelResponse.REJECT
            self.cancelled = True
            self.halt.set()
            self.arm.stop()
        return CancelResponse.ACCEPT

    # ── 동작 ──
    def _finish(self, handle, result, ok: bool):
        with self.lock:
            self.busy, self.phase, self.grasp = False, "", None
            stopped, reason = self.latch.stopped, self.latch.reason
        # 취소 수락이 목표 상태에 반영되기 전에 여기 올 수 있다
        end = time.monotonic() + 1.0
        while self.cancelled and not handle.is_cancel_requested and time.monotonic() < end:
            time.sleep(0.01)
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

    def _step(self, handle, feedback, name: str, move, targets=()) -> bool:
        with self.lock:
            if self.latch.stopped or self.halt.is_set():
                return False
            why = self._violation(list(targets))        # 출발 전에 이 단계의 길 전체를 다시 본다
            if why:
                self._trip(safety.SAFETY, why)
                return False
            self.phase = name
        feedback.phase = name
        handle.publish_feedback(feedback)
        try:
            return move(self.halt)
        except Exception as e:                  # 팔이 실패하면 정지 상태로 남긴다
            self.get_logger().error(f"동작 실패: {e}")
            self._trip(safety.SAFETY, str(e))
            return False

    def _deliver(self, handle):
        goal, self.request_id = handle.request, handle.request.request_id
        with self.lock:                        # 출발 직전에 카드와 길을 다시 확인
            why = self._deliver_refusal(goal)
            if not why:
                plan = self._plan(goal)
                origin = self.objects[goal.object_id][1]
                self.grasp = (goal.object_id, origin)
                where = self.arm.position()
                start = None if where is None else where[0]
        if why:
            r = self._finish(handle, Deliver.Result(), False)
            r.reason = why
            return r
        for name in path.PHASES:
            targets = plan[name]
            if name == "잡기":
                with self.lock:
                    self.grasp = None          # 내려가면 물체가 가려진다
            if not self._step(handle, Deliver.Feedback(), name,
                              lambda halt, n=name, t=targets: self._grip_phase(goal.object_id, n, halt, t), targets):
                self._return(handle, start, origin)
                return self._finish(handle, Deliver.Result(), False)
        return self._finish(handle, Deliver.Result(), True)

    def _grip_phase(self, object_id: str, name: str, halt, targets) -> bool:
        if name == "잡기":
            self.holding = object_id           # 닫는 도중에 멈추면 '쥐고 있을 수 있음'으로 남긴다
        ok = self.arm.run_phase(name, halt, targets)
        if ok and name == "놓기":
            self.holding = ""
        return ok

    def _return(self, handle, start, origin) -> None:
        """취소로 끊긴 전달을 되돌린다: 쥐고 있으면 원래 자리에 놓고, 출발 위치로. 정지가 걸렸으면 움직이지 않는다."""
        with self.lock:
            where = self.arm.position()
            if not self.cancelled or self.latch.stopped or start is None or where is None:
                if self.cancelled and self.holding and not self.latch.stopped:
                    self._trip(safety.SAFETY, "팔 위치를 몰라 되돌릴 수 없어요")
                return
            self.halt.clear()
            self.grasp = None
        x, y, z = where[0]
        lift = (x, y, max(z, self.cfg["motion"]["travel_z"]))
        steps = []
        if self.holding:
            above = (origin[0], origin[1], lift[2])
            steps = [("되돌리기", [lift, above]), ("놓기", [tuple(origin), above]), ("복귀", [start])]
        else:
            steps = [("복귀", [lift, start])]
        for name, targets in steps:
            if not self._step(handle, Deliver.Feedback(), name,
                              lambda halt, n=name, t=targets: self._grip_phase(self.holding, n, halt, t), targets):
                return

    def _look(self, handle):
        self.request_id = handle.request.request_id
        ok = self._step(handle, LookAt.Feedback(), "바라보기",
                        lambda halt: self.arm.look(handle.request.place, halt))
        return self._finish(handle, LookAt.Result(), ok)

    def _publish(self) -> None:
        m = RobotStatus()
        m.header.stamp = self.get_clock().now().to_msg()
        with self.lock:
            m.state = (RobotStatus.STOPPED if self.latch.stopped
                       else RobotStatus.MOVING if self.busy else RobotStatus.IDLE)
            m.stop_cause, m.reason, m.needs_release = self.latch.cause, self.latch.reason, self.latch.stopped
            m.phase, m.request_id, m.holding_object_id = self.phase, self.request_id, self.holding
        self.pub_status.publish(m)


def _real_arm(cfg: dict, node: Node):
    """드라이버를 연결하고 시작 검사를 한다. 움직이지 않는다."""
    from dsr_msgs2.srv import MoveStop

    from . import real_arm
    a = cfg["arm"]
    client = node.create_client(MoveStop, f"/{a['id']}/dsr_controller2/motion/move_stop",
                                callback_group=ReentrantCallbackGroup())
    dr = real_arm.connect(a)
    real_arm.check_startup(a, dr, client, node.count_services)
    return real_arm.RealArm(a, dr, client, MoveStop.Request)


def _shutdown(node: RobotNode, executor, timeout_s: float) -> None:
    """종료 전에 정지를 보내고 동작 스레드가 멈춤을 확인할 때까지 기다린다."""
    node._trip(safety.VOICE_STOP, "종료")
    end = time.monotonic() + timeout_s
    while node.busy and time.monotonic() < end:
        executor.spin_once(timeout_sec=0.05)
    if node.busy or node.arm.fault:
        node.get_logger().error("정지를 확인하지 못했습니다. 로봇을 눈으로 확인하고 비상정지를 누르세요")


def main() -> None:
    # rclpy 기본 신호 처리는 Ctrl+C 때 ROS를 먼저 꺼서 정지 명령을 못 보낸다 (legacy에서 확인)
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)

    signals = [signal.SIGINT, signal.SIGTERM]
    if signal.getsignal(signal.SIGHUP) is not signal.SIG_IGN:      # nohup으로 일부러 무시한 경우는 그대로
        signals.append(signal.SIGHUP)                              # 터미널 창 닫기

    def interrupt(signum, frame):
        for s in signals:                           # 정지하는 동안 다른 신호가 와도 끊기지 않게
            signal.signal(s, signal.SIG_IGN)
        raise KeyboardInterrupt

    for s in signals:
        signal.signal(s, interrupt)
    boot = rclpy.create_node("robot_params")
    kind = boot.declare_parameter("arm", "mock").value
    root = Path(boot.declare_parameter("root", ".").value)
    store_kind = boot.declare_parameter("store", "file").value
    patient_id = boot.declare_parameter("patient_id", "").value
    boot.destroy_node()
    if kind not in ("mock", "real"):
        raise SystemExit("arm은 mock 또는 real")
    cfg = load_config(config_path(root, "common.yaml"), config_path(root, f"{kind}.yaml"))
    if kind == "mock":
        node = RobotNode(cfg, make_store(cfg, root, store_kind, patient_id),
                         MockArm(cfg["mock"]["phase_s"], cfg["mock"]["start"]))
    else:
        store = None if store_kind == "file" else make_store(cfg, root, store_kind, patient_id)
        node = RobotNode(cfg, store, None)          # 팔은 노드의 정지 클라이언트가 있어야 만들 수 있다
        node.arm = _real_arm(cfg, node)
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        a = cfg.get("arm", {})
        _shutdown(node, executor, a.get("start_wait_s", 0.5) + a.get("stop_timeout_s", 1.0) + 1.0)
    finally:
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
