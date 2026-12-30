"""manager 노드. 판단은 bedside_core.dialog에 두고 여기서는 ROS 메시지를 옮긴다. 로봇에 직접 명령하지 않는다."""
from __future__ import annotations

import json
import queue
import threading
import time
from pathlib import Path

import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import Bool, String

from bedside_core.config import config_path, load_config
from bedside_core.dialog import fsm
from bedside_core.dialog.commands import points_at, wants_closer, wants_table, wants_undo
from bedside_core.dialog.emergency_words import calls_nurse, compact, wants_help
from bedside_core.env import load_env
from bedside_core.llm.fake import FakeLLM
from bedside_core.scene.graph import Node as Thing
from bedside_core.store import make_store
from bedside_interfaces.action import Deliver, LookAt
from bedside_interfaces.msg import (DetectedObjects, Emergency, GazeRay, GazeTarget, NurseCall, PatientPrompt,
                                    RobotStatus, TaskStatus, Utterance)


class ManagerNode(Node):
    def __init__(self, cfg: dict, store, llm, remote_llm=None, direct: bool = False):
        """llm: 대화 중 규칙 해석. remote_llm: 대기 중 첫 말을 해석 (느리므로 다른 스레드). direct: fetch_link.direct의 물건은 "드릴까요?"도 묻지 않는다."""
        super().__init__("manager")
        self.cfg, self.store, self.remote = cfg, store, remote_llm
        self.replies: queue.Queue = queue.Queue()
        self.asked = 0                  # 늦게 온 이전 해석은 버린다
        self.things, self.things_at = [], float("-inf")      # 마지막으로 본 책상 (장면 그래프용)
        self.create_timer(0.05, self._take_reply)
        self.dialog = fsm.Dialog(llm, store, cfg["timeouts"]["confirm_answer_s"], time.monotonic,
                                 cfg["card_max_age_h"], cfg["objects_stale_s"], cfg["gaze"],
                                 cfg["gaze_ray"], cfg["timeouts"]["look_wait_s"],
                                 cfg["fetch_link"]["closer"]["items"], cfg["fetch_link"]["search"], cfg["desk_camera"],
                                 cfg["fetch_link"]["direct"], direct, cfg["fetch_link"]["fixed"],
                                 screen=cfg["command_screen"])
        self.pub_prompt = self.create_publisher(PatientPrompt, "patient_prompt", 10)
        # 간호사 화면(backend)이 잠깐 꺼져 있어도 다시 켜지면 받도록 최근 호출을 들고 있는다
        self.pub_call = self.create_publisher(NurseCall, "nurse_call", QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.pub_task = self.create_publisher(TaskStatus, "task_status", 10)
        self.sent_status = None
        self.create_timer(0.5, lambda: self._publish_status(always=True))   # 늦게 켠 화면, 죽은 manager 구분
        self.deliver = ActionClient(self, Deliver, "deliver")
        self.look = ActionClient(self, LookAt, "look_at")
        self.create_subscription(Utterance, "utterance", self._on_utterance, 10)
        self.create_subscription(Emergency, "emergency", self._on_emergency, 10)
        self.create_subscription(GazeTarget, "gaze_target", lambda m: self.dialog.on_gaze(m.label), 10)
        self.create_subscription(GazeRay, "gaze_ray", self._on_ray, 10)
        # 화면의 시선 켬/끔. 늦게 켜도 받는다. 받은 적이 없으면 켬
        self.create_subscription(Bool, "gaze_enabled", lambda m: self.dialog.on_gaze_enabled(m.data),
                                 QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.create_subscription(DetectedObjects, "detected_objects", self._on_objects, 10)
        self.create_subscription(DetectedObjects, "desk_objects", lambda m: self.dialog.on_desk({o.label: o.confidence for o in m.objects}), 10)
        self.create_subscription(RobotStatus, "robot_status", self._on_status, 10)
        self.create_subscription(String, "saved_tables", lambda m: self.dialog.on_tables(json.loads(m.data)), QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.create_timer(0.2, lambda: self._run(self.dialog.tick()))
        self.request_id = ""
        self.goal_no = 0                # 늦게 온 이전 목표의 결과는 버린다
        self.goal_handle = None
        self.cancel_wanted = False
        self.was_latched = False
        self.refused = ""               # robot이 알린 거부 이유

    def _on_utterance(self, m) -> None:
        self.request_id = m.request_id
        if self.remote and self.dialog.state == fsm.IDLE and not (wants_help(m.text) or "간호사" in compact(m.text) or calls_nurse(m.text)):
            self.asked += 1             # 새 요청이 오면 앞말의 늦은 해석은 버린다
            if points_at(m.text) or wants_table(m.text) or wants_undo(m.text) or wants_closer(m.text, self.store.items()):        # 규칙으로 아는 말은 LLM에 묻지 않는다
                self._run(self.dialog.on_utterance(m.request_id, m.text))
                return
            no, items = self.asked, self.store.items()
            seen = (self._seen(),) if getattr(self.remote, "uses_scene", False) else ()
            threading.Thread(target=lambda: self.replies.put(
                (no, m.request_id, m.text, self.remote.interpret(m.text, items, *seen))), daemon=True).start()
            return
        self._run(self.dialog.on_utterance(m.request_id, m.text))

    def _take_reply(self) -> None:
        while not self.replies.empty():
            no, request_id, text, intent = self.replies.get()
            if no == self.asked and self.dialog.state == fsm.IDLE:
                self.request_id = request_id
                self._run(self.dialog.on_advice(*intent) if text is None else self.dialog.on_utterance(request_id, text, intent))

    def _seen(self) -> list:
        """지금 책상의 물건들. 오래되었으면 없는 것으로 친다."""
        if time.monotonic() - self.things_at > self.cfg["objects_stale_s"]:
            return []
        items = self.store.items()
        return [Thing(o.id, o.label, items[o.label].names[0], (o.position.x, o.position.y, o.position.z), (o.size.x, o.size.y, o.size.z))
                for o in self.things if o.label in items]

    def _delivered(self, r) -> list:
        """전달 결과. 출발하지 못했고 장면을 보는 LLM이 있으면 다시 할지, 다른 물건을 물을지 고르게 한다 (말은 dialog가 하고, 승낙해야 움직인다)."""
        out = self.dialog.on_deliver_done(r.success, r.reason, r.handed)
        if self.dialog.trouble and getattr(self.remote, "uses_scene", False):
            self.asked += 1
            no, i, trouble, items, seen = self.asked, self.request_id, self.dialog.trouble, self.store.items(), self._seen()
            threading.Thread(target=lambda: self.replies.put((no, i, None, self.remote.advise(*trouble, items, seen))), daemon=True).start()
        return out

    def _on_emergency(self, m) -> None:
        self.asked += 1                 # 해석을 기다리던 요청은 버린다
        kind = "EMERGENCY" if m.kind == Emergency.EMERGENCY else "STOP"
        self._run(self.dialog.on_emergency(kind, m.event_id, m.text))

    def _on_objects(self, m) -> None:
        if m.header.frame_id == self.cfg["frames"]["base"]:
            self.things, self.things_at = m.objects, time.monotonic()
            self._run(self.dialog.on_objects([fsm.Obj(o.id, o.label, o.confidence, (o.position.x, o.position.y, o.position.z))
                                              for o in m.objects]))

    def _on_ray(self, m) -> None:
        if m.header.frame_id == self.cfg["frames"]["base"]:
            self.dialog.on_ray((m.origin.x, m.origin.y, m.origin.z), (m.direction.x, m.direction.y, m.direction.z))

    def _on_status(self, m) -> None:
        self._run(self.dialog.on_robot_phase(m.phase, bool(m.holding_object_id)))
        self.dialog.on_robot_latched(m.needs_release)
        if self.was_latched and not m.needs_release:
            self._run(self.dialog.on_released())
        self.dialog.on_undoable(m.undo_id, m.undo_name)
        self.was_latched, self.refused = m.needs_release, m.refused

    def _publish_status(self, always: bool = False) -> None:
        d = self.dialog
        now = (d.request_id, d.status)
        if not always and now == self.sent_status:
            return
        self.sent_status = now
        s = d.status
        m = TaskStatus(request_id=d.request_id, step=s.step, result=s.result, item=s.item, reason=s.reason)
        m.header.stamp = self.get_clock().now().to_msg()
        self.pub_task.publish(m)

    # ── 할 일 실행 ──
    def _run(self, actions: list) -> None:
        self._publish_status()
        for a in actions:
            if isinstance(a, fsm.Say):
                m = PatientPrompt(request_id=self.request_id, question=a.text, object_id=a.object_id)
                m.header.stamp = self.get_clock().now().to_msg()
                self.pub_prompt.publish(m)
            elif isinstance(a, fsm.CallNurse):
                m = NurseCall(call_id=a.call_id, request_id=self.request_id, urgent=a.urgent,
                              reason=a.reason, said=a.said)
                m.header.stamp = self.get_clock().now().to_msg()
                self.pub_call.publish(m)
            elif isinstance(a, fsm.Look):
                goal = LookAt.Goal(request_id=self.request_id, target_type=LookAt.Goal.PLACE, place=a.place)
                if a.ray:
                    goal.target_type, r = LookAt.Goal.GAZE, goal.ray
                    r.header.frame_id, r.confidence = self.cfg["frames"]["base"], 1.0
                    (r.origin.x, r.origin.y, r.origin.z), (r.direction.x, r.direction.y, r.direction.z) = a.ray
                self._send(self.look, goal, lambda r: self.dialog.on_look_done(r.success))
            elif isinstance(a, fsm.Deliver):
                goal = Deliver.Goal(request_id=a.request_id, object_id=a.object_id, label=a.label,
                                    destination=a.destination)
                self._send(self.deliver, goal, self._delivered)
            elif isinstance(a, fsm.Cancel):
                self.cancel_wanted = True
                if self.goal_handle is not None:
                    self.goal_handle.cancel_goal_async()

    def _later(self, seconds: float, do) -> None:
        def once() -> None:
            self.destroy_timer(timer)
            do()
        timer = self.create_timer(seconds, once)

    def _send(self, client, goal, done) -> None:
        self.goal_no += 1
        no, self.goal_handle, self.cancel_wanted = self.goal_no, None, False
        kind = Deliver if client is self.deliver else LookAt
        failed = lambda why: kind.Result(success=False, reason=why)      # noqa: E731

        def finish(result) -> None:
            if no == self.goal_no:
                self.goal_handle = None
                self._run(done(result))

        def accepted(future) -> None:
            handle = future.result()
            if not handle.accepted:
                self._later(self.cfg["timeouts"]["refused_wait_s"], lambda: finish(failed(self.refused or "거부됨")))
                return
            if no == self.goal_no:
                self.goal_handle = handle
                if self.cancel_wanted:
                    handle.cancel_goal_async()
            handle.get_result_async().add_done_callback(
                lambda f: finish(f.result().result))

        if not client.server_is_ready():
            finish(failed("robot이 없어요"))
            return
        client.send_goal_async(goal).add_done_callback(accepted)


def main() -> None:
    rclpy.init()
    boot = rclpy.create_node("manager_params")
    root = Path(boot.declare_parameter("root", ".").value)
    which = boot.declare_parameter("llm", "fake").value
    kind = boot.declare_parameter("store", "file").value
    patient_id = boot.declare_parameter("patient_id", "").value
    mode = boot.declare_parameter("mode", "mock").value
    direct = boot.declare_parameter("direct", False).value
    boot.destroy_node()
    if mode not in ("mock", "real"):
        raise SystemExit("mode는 mock 또는 real")
    cfg = load_config(config_path(root, "common.yaml"), config_path(root, f"{mode}.yaml"))
    store = make_store(cfg, root, kind, patient_id)
    remote = None
    if which == "gpt":
        load_env(root / ".env")
        from bedside_core.llm.chat import openai_llm
        from bedside_core.llm.scene_tools import scene_llm
        made = (cfg["llm"]["openai_model"], cfg["timeouts"]["llm_s"])
        log = rclpy.logging.get_logger("llm").warn
        remote = scene_llm(*made, cfg["scene"], log) if cfg["llm"]["openai_scene"] else openai_llm(*made, log)
    elif which == "claude":
        load_env(root / ".env")
        from bedside_core.llm.claude import claude_llm
        remote = claude_llm(cfg["llm"]["claude_model"], cfg["timeouts"]["llm_s"], rclpy.logging.get_logger("llm").warn)
    elif which != "fake":
        raise SystemExit("llm은 fake, claude, gpt 중 하나")
    try:
        rclpy.spin(ManagerNode(cfg, store, FakeLLM(), remote, direct))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
