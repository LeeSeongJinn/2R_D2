"""robot 노드. 로봇·그리퍼 명령은 여기서만 낸다. arm:=mock | real (real은 바라보기만, 실물 미검증) | fetch | fetch_real.
fetch는 집어서 건네는 일을 로봇 서버(tools/act/fetch_server.py)에 맡긴다 (fetch_arm.py). fetch_real은 서버가 --real일 때만 받는다. 실물 미검증.

"멈춰"·"아파"는 manager를 거치지 않고 여기서 직접 받는다. 정지·감시 신호는 동작과 다른 노드(robot_ears)와 스레드에서 받는다:
한 실행기에 같이 두면 배달 중에 신호가 0.9~1.6초 늦게 와서 헛정지했다 (2026-12-24 work_logs, 40회 중 18회).
"""
from __future__ import annotations

import json
import threading
import time
from datetime import datetime
from pathlib import Path

import rclpy
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor, SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.signals import SignalHandlerOptions
from std_msgs.msg import String

from bedside_core import desk
from bedside_core.config import config_path, load_config
from bedside_core.dialog.fsm import STAYED
from bedside_core.safety import crowd, path
from bedside_core.safety import stop as safety
from bedside_core.safety.patient import check_delivery
from bedside_core.store import make_store
from bedside_interfaces.action import Deliver, LookAt
from bedside_interfaces.msg import DetectedObjects, Emergency, Heartbeat, HumanState, RobotStatus
from bedside_interfaces.srv import ReleaseStop

from .mock_arm import MockArm
from .signals import close_like_ctrl_c

NO_CANCEL = ("놓기", "되돌리기", "복귀")     # 건네는 중이거나 이미 돌려놓는 중


class RobotNode(Node):
    def __init__(self, cfg: dict, store, arm, watch_people: bool = True):
        """watch_people=False: 사람을 보지 않고 움직인다. 팔 근처에 아무도 없고 비상정지 옆에 사람이 있는 시험에서만 (2026-12-26 사용자 결정)."""
        super().__init__("robot")
        self.watch_people = watch_people
        if not watch_people:
            self.get_logger().warn("사람 감시 없이 움직입니다. 팔 근처를 비우고 비상정지 옆에 사람이 있어야 합니다")
        self.cfg, self.store, self.arm = cfg, store, arm
        t = cfg["timeouts"]
        self.watch = safety.Watch(t["heartbeat_lost_s"], t["monitor_stale_s"], watch_people)
        self.latch = safety.StopLatch()
        self.lock = threading.RLock()
        self.halt = threading.Event()         # 지금 동작을 끊는다
        self.armed = False                    # 신호가 한 번 다 들어온 뒤부터 끊김을 정지로 본다
        self.busy = self.deaf = False
        self.cancelled = False                # 지금 동작에 취소가 들어왔다
        self.phase = self.request_id = self.holding = self.refused = ""
        self.objects, self.frame, self.objects_at = {}, "", 0.0
        self.crowd = crowd.Crowd(cfg)
        self.gone = False                     # 이번 전달에서 물건이 환자에게 갔는지 (그 뒤에 멈췄더라도)
        self.grasp = None                     # (object_id, 잡을 점): 잡기 전까지 물체를 지켜본다
        g, self.ears = ReentrantCallbackGroup(), rclpy.create_node("robot_ears")
        self.pub_status = self.ears.create_publisher(RobotStatus, "robot_status", 10)
        self.pub_tables, self.sent_tables = self.ears.create_publisher(String, "saved_tables", QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)), ""      # 저장한 테이블들 (JSON). 바뀔 때만
        self.ears.create_subscription(Emergency, "emergency", self._on_emergency, 10)
        self.ears.create_subscription(Heartbeat, "heartbeat", self._on_heartbeat, 10)
        self.ears.create_subscription(HumanState, "human_state", self._on_human, 10)
        self.ears.create_subscription(DetectedObjects, "detected_objects", self._on_objects, 10)
        self.ears.create_service(ReleaseStop, "release_stop", self._on_release)
        self.ears.create_timer(0.05, self._check)
        self.ears.create_timer(0.1, self._publish)
        self.giving = ""                      # 환자에게 가져다주는 중인 물건 (되돌리기는 아님)
        self.create_timer(cfg["card_recheck_s"], self._recheck_card, callback_group=g)
        self.servers_ = [
            ActionServer(self, Deliver, "deliver", self._deliver, goal_callback=self._accept_deliver,
                         cancel_callback=self._on_cancel, callback_group=g),
            ActionServer(self, LookAt, "look_at", self._look, goal_callback=self._accept_look,
                         cancel_callback=self._on_cancel, callback_group=g)]
        self.listening = SingleThreadedExecutor()
        self.listening.add_node(self.ears)
        self.listener = threading.Thread(target=self._listen, daemon=True)

    def _listen(self) -> None:
        try:
            self.listening.spin()
        except ExternalShutdownException:
            pass
        except Exception as e:                # 듣지 못하면 움직이면 안 된다. 살아 있는 척하지 않고 정지로 남긴다
            if rclpy.ok():
                self.get_logger().fatal(f"정지·감시 신호를 받는 스레드가 죽었습니다: {e!r}")
                self._trip(safety.LOST, "정지 신호를 받을 수 없음")
                self.deaf = True

    def start(self) -> None:
        """신호를 받기 시작한다. 팔(arm)이 준비된 뒤에 부른다."""
        self.listener.start()

    def destroy_node(self) -> None:
        self.listening.shutdown(timeout_sec=1.0)
        if self.listener.is_alive():
            self.listener.join(2.0)
        self.ears.destroy_node()
        super().destroy_node()

    # ── 입력 ──
    def _trip(self, cause: int, reason: str) -> None:
        with self.lock:
            before = self.latch.reason
            self.latch.trip(cause, reason)
            self.halt.set()
            self._stop_arm(self.latch.reason)
            if self.latch.reason != before:       # 정지를 보낸 뒤에 적는다. 환자가 한 말은 넣지 않는다
                self.get_logger().warn(f"정지: {self.latch.reason}")

    def _stop_arm(self, why: str) -> None:
        """why: 로봇 서버가 화면과 터미널에 말할 이유. 서버에 맡기지 않는 팔은 쓰지 않는다."""
        if getattr(self.arm, "fetches", False):
            self.arm.stop(why)
        else:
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
            self.crowd.take(m, time.monotonic(), self.get_clock().now().nanoseconds * 1e-9)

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

    def _recheck_card(self) -> None:
        """가는 동안 간호사가 금식 등으로 바꾸면 정지. 카드를 못 읽은 것은 출발할 때 이미 확인했으므로 여기서는 멈추지 않는다."""
        label = self.giving
        if label and self.store.card() is not None:
            why = self._card_refusal(label)
            with self.lock:
                if why and self.giving == label and not self.latch.stopped:
                    self._trip(safety.SAFETY, f"환자 상태가 바뀌었어요: {why}")

    # ── 감시 ──
    def _people_check(self, points, still: bool = False) -> str:
        """points: 손끝이 지날 점들. None이면 팔 위치를 모름. still: 서 있다 (팔의 지금 자세만 본다)."""
        if not self.watch_people:
            return ""
        arms, thick = self.arm.bones() if hasattr(self.arm, "bones") else ((), 0.0)
        return self.crowd.near(points, time.monotonic(), arms[:1] if still else arms, thick)

    def _violation(self, targets=None) -> str:
        """지금 위치에서 남은 목표까지의 길이 안전한지. 아니면 이유. lock을 잡고 부른다."""
        where = self.arm.position()
        if where is None:
            return self._people_check(None)
        position, stamp = where
        if time.monotonic() - stamp > self.cfg["safety"]["position_stale_s"]:
            return "팔 위치가 끊겼어요"
        if getattr(self.arm, "still", False):      # 들고 서서 기다리는 중. 움직이지 않으므로 손이 와도 된다. 놓은 뒤에는 비켜날 때까지 물러나지 않는다
            self.arm.near = bool(self._people_check([position], True))
            return ""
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
            near = self._still_near()
            if near:
                faults.append(near)
            if self.deaf:
                faults.append("정지 신호를 받을 수 없음. robot 노드를 다시 켜세요")
            response.success, response.reason = self.latch.release(faults)
        if response.success and getattr(self.arm, "fetches", False):
            self.holding = ""                  # 서버는 그리퍼를 열고 홈에 돌아와야 다시 받는다 (fault가 비었다는 뜻)
        self.get_logger().info(f"정지 해제 요청({request.released_by}): {response.success} {response.reason}")
        return response

    def _still_near(self) -> str:
        """멈춘 자리에 아직 사람이 가까이 있으면 이유. 정지 원인이 남은 채로 풀지 않는다. lock을 잡고 부른다."""
        where = self.arm.position()
        return self._people_check(None if where is None else [where[0]], True)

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
            # 서버가 터미널에서 복구돼 그리퍼가 비었다고 분명히 알릴 때만 지운다
            if not (getattr(self.arm, "fetches", False) and not self.arm.fault and self.arm.state().get("holding") is False):
                return "물건을 쥐고 있음"
            self.holding = ""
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
        if getattr(self.arm, "fetches", False):
            return self._fetch_refusal(goal, objects, where)
        ok, why = safety.precheck(goal.object_id, goal.label, goal.destination, objects, self.frame, self.cfg,
                                  None if where is None else where[0])
        if not ok:
            return why
        route = None if where is None else [where[0]]
        if route:
            for points in self._plan(goal).values():
                route += points
        return self._people_check(route) or self._card_refusal(goal.label)

    def _fetch_refusal(self, goal, objects: dict, where) -> str:
        """길은 서버가 물건을 잰 뒤에 정하고 검사한다. 여기서는 무엇을 누구에게 주는지와 지금 자리를 본다. 가는 동안에는 _check가 남은 길을 본다."""
        link = self.cfg["fetch_link"]
        if goal.destination == link["origin"]:
            return self._undo_refusal(goal, where)
        if goal.destination in (link["save"], link["restore"]):
            return self._table_refusal(goal, where)
        fixed = not goal.object_id and goal.label in link["fixed"] and goal.destination == link["destination"]      # 정해진 자리에 있다. 카메라로 찾지 않는다
        if self.frame != self.cfg["frames"]["base"] and not fixed:
            return f"좌표 기준이 달라요: {self.frame}"
        alone = goal.label in link["direct"] and goal.object_id not in objects      # 서버가 스스로 찾는 물건은 그사이 화면에서 빠져도 된다
        if fixed:
            pass
        elif (alone or not goal.object_id and goal.label in link["search"]) and goal.destination == link["destination"]:
            if time.monotonic() - self.objects_at > self.cfg["objects_stale_s"]:          # 화면에 없는 것과 카메라가 끊긴 것은 다르다
                return "물체가 보이지 않아요"
        elif goal.object_id not in objects:
            return "물체가 보이지 않아요"
        elif objects[goal.object_id][0] != goal.label:
            return "물체와 이름이 달라요"
        why = self.arm.refuse(goal.label, goal.destination)
        if why:
            return why
        if where is None:
            return "팔 위치를 몰라요"
        return path.check_path([where[0]], self.cfg)[1] or self._people_check([where[0]]) or self._card_refusal(goal.label)

    def _undo_refusal(self, goal, where) -> str:
        """되돌리기. 환자에게 주는 것이 아니라서 환자 카드는 보지 않는다. 물건과 원래 자리는 서버가 재서 확인한다."""
        if self.arm.fault:
            return self.arm.fault
        if not goal.object_id or goal.object_id != self.arm.undo[0]:
            return "되돌릴 것이 없어요"
        if where is None:
            return "팔 위치를 몰라요"
        return path.check_path([where[0]], self.cfg)[1] or self._people_check([where[0]])

    def _table_refusal(self, goal, where) -> str:
        """테이블 저장·되돌리기. 환자에게 주는 것이 아니라서 환자 카드는 보지 않는다. 물건마다의 검사는 서버가 옮길 때마다 한다."""
        if self.arm.fault:
            return self.arm.fault
        if goal.destination == self.cfg["fetch_link"]["restore"] and goal.object_id not in [t["id"] for t in self.arm.tables]:
            return "저장한 테이블을 찾지 못했어요"
        if where is None:
            return "팔 위치를 몰라요"
        return path.check_path([where[0]], self.cfg)[1] or self._people_check([where[0]])

    def _plan(self, goal) -> dict:
        return path.waypoints(self.objects[goal.object_id][1], self.cfg["places"][goal.destination],
                              self.cfg["motion"])

    def _take(self, why: str) -> GoalResponse:
        self.refused = why                     # 액션의 거부에는 이유가 실리지 않아 상태로 알린다
        if why:
            self.get_logger().warn(f"목표 거부: {why}")
            return GoalResponse.REJECT
        self.busy, self.gone, self.cancelled = True, False, False
        self.halt.clear()
        return GoalResponse.ACCEPT

    def _accept_deliver(self, goal):
        with self.lock:
            return self._take(self._refusal() or self._deliver_refusal(goal))

    def _accept_look(self, goal):
        with self.lock:
            why = self._refusal()
            if not why:
                why = self._gaze_point(goal.ray)[1] if goal.target_type == LookAt.Goal.GAZE else self._place_refusal(goal)
            if not why:
                why = self._violation()
            return self._take(why)

    def _place_refusal(self, goal) -> str:
        known = (self.cfg.get("places") or {}).get(goal.place) is not None or getattr(self.arm, "fetches", False)   # 서버 팔은 자리 좌표를 쓰지 않는다
        if goal.target_type != LookAt.Goal.PLACE or not known:
            return "모르는 자리"
        return "" if self.arm.can_look(goal.place) else "바라보기 자세가 없음"

    def _gaze_point(self, ray) -> tuple:
        """(시선이 테이블에 닿는 점, 거부 이유)."""
        if ray.header.frame_id != self.cfg["frames"]["base"]:
            return None, "시선 좌표 기준이 달라요"
        p = desk.hit((ray.origin.x, ray.origin.y, ray.origin.z), (ray.direction.x, ray.direction.y, ray.direction.z),
                     self.cfg["look"]["table_z"])
        ws = self.cfg.get("workspace") or {}
        if ws.get("min") is None or ws.get("max") is None:
            return None, "설정값이 없어요"
        if p is None or any(v < a or v > b for v, a, b in zip(p[:2], ws["min"], ws["max"])):
            return None, "시선이 테이블을 벗어나요"
        return (p, "") if self.arm.can_look_at(p) else (None, "그쪽은 카메라로 볼 수 없어요")

    def _on_cancel(self, handle):
        with self.lock:
            if self.phase in NO_CANCEL and not getattr(self.arm, "fetches", False):   # 서버 팔은 취소가 곧 멈춤이라 언제나 받는다
                return CancelResponse.REJECT
            if getattr(self.arm, "feeding", False):            # 입 앞에 선 뒤의 취소는 "그만 먹을게요"다. 그 자리에 멈추지 않고 물러나 끝까지 한다
                self.arm.finish()
                return CancelResponse.REJECT
            self.cancelled = True
            self.halt.set()
            self._stop_arm("취소 요청")
        return CancelResponse.ACCEPT

    # ── 동작 ──
    def _finish(self, handle, result, ok: bool):
        with self.lock:
            self.busy, self.phase, self.grasp, self.giving = False, "", None, ""
            stopped, reason = self.latch.stopped, self.latch.reason
        # 취소 수락이 목표 상태에 반영되기 전에 여기 올 수 있다
        end = time.monotonic() + 1.0
        while self.cancelled and not handle.is_cancel_requested and time.monotonic() < end:
            time.sleep(0.01)
        result.success = ok
        result.reason = "" if ok else (reason if stopped else "취소")
        if isinstance(result, Deliver.Result):
            result.handed = self.gone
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
            fetches = getattr(self.arm, "fetches", False)
            if not why and not fetches:
                plan = self._plan(goal)
                origin = self.objects[goal.object_id][1]
                self.grasp = (goal.object_id, origin)
                where = self.arm.position()
                start = None if where is None else where[0]
        if why:
            r = self._finish(handle, Deliver.Result(), False)
            r.reason = why
            return r
        self.giving = "" if goal.destination in [self.cfg["fetch_link"][k] for k in ("origin", "save", "restore")] else goal.label
        if fetches:
            return self._fetch(handle, goal)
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

    def _fetch(self, handle, goal):
        def note(phase: str, holding: bool) -> None:
            with self.lock:
                self.phase = phase
                self.holding = (goal.object_id or goal.label) if holding else ""
            handle.publish_feedback(Deliver.Feedback(phase=phase))
        link = self.cfg["fetch_link"]
        name = {link["origin"]: "되돌리기", link["save"]: "테이블 보기", link["restore"]: "테이블 되돌리기"}.get(goal.destination, "가져오기")
        back = name != "가져오기"                    # 환자에게 건네는 일이 아니다
        do = {"되돌리기": lambda halt: self.arm.put_back(goal.object_id, halt, note), "테이블 보기": lambda halt: self.arm.save_table(goal.label, halt, note),
              "테이블 되돌리기": lambda halt: self.arm.restore(goal.object_id, halt, note)}.get(name) or (lambda halt: self.arm.deliver(goal.label, halt, note, goal.destination))
        ok = self._step(handle, Deliver.Feedback(), name, do)
        self.gone = self.arm.gone and not back
        with self.lock:
            stopped = self.latch.stopped or self.halt.is_set()
            if ok:
                self.holding = ""
        r = self._finish(handle, Deliver.Result(), ok)
        if not stopped and (not ok or name.startswith("테이블")):      # 테이블은 다 됐어도 무엇이 남았는지 말해 준다
            r.reason = self.arm.why
        elif not ok and self.cancelled and not self.latch.stopped:
            r.reason = STAYED              # 서버 팔은 취소해도 돌려놓지 못하고 그 자리에 선다
        return r

    def _grip_phase(self, object_id: str, name: str, halt, targets) -> bool:
        if name == "잡기":
            self.holding = object_id           # 닫는 도중에 멈추면 '쥐고 있을 수 있음'으로 남긴다
        ok = self.arm.run_phase(name, halt, targets)
        if ok and name == "놓기":
            self.holding, self.gone = "", self.gone or not self.cancelled      # 취소로 제자리에 놓은 것은 건넨 것이 아니다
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
        goal, self.request_id = handle.request, handle.request.request_id
        if goal.target_type == LookAt.Goal.GAZE:
            point, why = self._gaze_point(goal.ray)
            if why:
                r = self._finish(handle, LookAt.Result(), False)
                r.reason = why
                return r
            move = lambda halt: self.arm.look_at(point, halt)                 # noqa: E731
        else:
            move = lambda halt: self.arm.look(goal.place, halt)               # noqa: E731
        ok = self._step(handle, LookAt.Feedback(), "바라보기", move)
        return self._finish(handle, LookAt.Result(), ok)

    def _publish(self) -> None:
        m = RobotStatus()
        m.header.stamp = self.get_clock().now().to_msg()
        with self.lock:
            m.state = (RobotStatus.STOPPED if self.latch.stopped
                       else RobotStatus.MOVING if self.busy else RobotStatus.IDLE)
            m.stop_cause, m.reason, m.needs_release = self.latch.cause, self.latch.reason, self.latch.stopped
            m.phase, m.request_id, m.holding_object_id = self.phase, self.request_id, self.holding
            m.refused = self.refused
            m.undo_id, m.undo_name = getattr(self.arm, "undo", ("", ""))
        self.pub_status.publish(m)
        saved = json.dumps(getattr(self.arm, "tables", []), ensure_ascii=False)
        if saved != self.sent_tables:
            self.sent_tables = saved
            self.pub_tables.publish(String(data=saved))


def _real_arm(cfg: dict, node: Node, root: Path):
    """드라이버를 연결하고 시작 검사를 한다. 움직이지 않는다."""
    from dsr_msgs2.srv import MoveStop

    from . import real_arm
    a = cfg["arm"]
    client = node.ears.create_client(MoveStop, f"/{a['id']}/dsr_controller2/motion/move_stop")
    dr = real_arm.connect(a)
    real_arm.check_startup(a, dr, client, node.count_services)
    return real_arm.RealArm(a, dr, client, MoveStop.Request, _aim(a, root))


def _aim(a: dict, root: Path):
    """시선이 닿는 곳을 보는 계산. 테이블을 보는 자세를 아직 재지 않았으면 None (시선 바라보기를 거부한다)."""
    import numpy as np

    from .aim import Aim
    start = (a.get("look_joints") or {}).get("table")
    if start is None:
        return None
    hand = np.load(config_path(root, "perception.yaml").parent / "flange_to_cam.npy")
    return Aim(start, hand, a["tcp_length"], load_config(config_path(root, "act.yaml"))["limits"], a["aim_step"])


def _shutdown(node: RobotNode, executor, timeout_s: float) -> None:
    """종료 전에 정지를 보내고, 동작 스레드가 멈춤을 확인하고 정지가 로봇 서버에 전해질 때까지 기다린다."""
    node._trip(safety.VOICE_STOP, "종료")
    end = time.monotonic() + timeout_s
    while (node.busy or getattr(node.arm, "stops", 0)) and time.monotonic() < end:      # stops: FetchArm이 아직 전하지 못한 정지
        executor.spin_once(timeout_sec=0.05)
    if node.busy or node.arm.fault:
        node.get_logger().error("정지를 확인하지 못했습니다. 로봇을 눈으로 확인하고 비상정지를 누르세요")


def main() -> None:
    # rclpy 기본 신호 처리는 Ctrl+C 때 ROS를 먼저 꺼서 정지 명령을 못 보낸다 (legacy에서 확인)
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    close_like_ctrl_c()
    boot = rclpy.create_node("robot_params")
    kind = boot.declare_parameter("arm", "mock").value
    root = Path(boot.declare_parameter("root", ".").value)
    store_kind = boot.declare_parameter("store", "file").value
    patient_id = boot.declare_parameter("patient_id", "").value
    people = boot.declare_parameter("watch_people", True).value
    boot.destroy_node()
    if kind not in ("mock", "real", "fetch", "fetch_real"):
        raise SystemExit("arm은 mock, real, fetch, fetch_real 중 하나")
    mode = "real" if kind.endswith("real") else "mock"
    cfg = load_config(config_path(root, "common.yaml"), config_path(root, f"{mode}.yaml"))
    if kind.startswith("fetch"):
        from .fetch_arm import FetchArm
        node = RobotNode(cfg, make_store(cfg, root, store_kind, patient_id), FetchArm(cfg["fetch_link"], mode), people)
    elif kind == "mock":
        node = RobotNode(cfg, make_store(cfg, root, store_kind, patient_id),
                         MockArm(cfg["mock"]["phase_s"], cfg["mock"]["start"]), people)
    else:
        store = None if store_kind == "file" else make_store(cfg, root, store_kind, patient_id)
        node = RobotNode(cfg, store, None, people)          # 팔은 노드의 정지 클라이언트가 있어야 만들 수 있다
        node.arm = _real_arm(cfg, node, root)
    node.start()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        a = cfg.get("arm", {})
        _shutdown(node, executor, a.get("start_wait_s", 0.5) + a.get("stop_timeout_s", 1.0) + 1.0)
    finally:
        rclpy.try_shutdown()
        node.listener.join(2.0)                     # 듣는 스레드가 도는 채로 끝나면 가끔 비정상 종료(-6)로 닫힌다


if __name__ == "__main__":
    main()
