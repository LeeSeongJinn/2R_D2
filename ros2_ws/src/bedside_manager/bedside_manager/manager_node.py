"""manager 노드. 판단은 bedside_core.dialog에 두고 여기서는 ROS 메시지를 옮긴다. 로봇에 직접 명령하지 않는다."""
from __future__ import annotations

import time
from pathlib import Path

import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node

from bedside_core.config import load_config
from bedside_core.dialog import fsm
from bedside_core.llm.fake import FakeLLM
from bedside_core.store.file_store import FileStore
from bedside_interfaces.action import Deliver, LookAt
from bedside_interfaces.msg import (DetectedObjects, Emergency, NurseCall, PatientPrompt, RobotStatus,
                                    Utterance)


class ManagerNode(Node):
    def __init__(self, cfg: dict, store, llm):
        super().__init__("manager")
        self.cfg = cfg
        self.dialog = fsm.Dialog(llm, store, cfg["timeouts"]["confirm_answer_s"], time.monotonic,
                                 cfg["card_max_age_h"], cfg["objects_stale_s"])
        self.pub_prompt = self.create_publisher(PatientPrompt, "patient_prompt", 10)
        self.pub_call = self.create_publisher(NurseCall, "nurse_call", 10)
        self.deliver = ActionClient(self, Deliver, "deliver")
        self.look = ActionClient(self, LookAt, "look_at")
        self.create_subscription(Utterance, "utterance", self._on_utterance, 10)
        self.create_subscription(Emergency, "emergency", self._on_emergency, 10)
        self.create_subscription(DetectedObjects, "detected_objects", self._on_objects, 10)
        self.create_subscription(RobotStatus, "robot_status", self._on_status, 10)
        self.create_timer(0.2, lambda: self._run(self.dialog.tick()))
        self.request_id = ""
        self.goal_no = 0                # 늦게 온 이전 목표의 결과는 버린다
        self.goal_handle = None
        self.cancel_wanted = False
        self.was_latched = False

    def _on_utterance(self, m) -> None:
        self.request_id = m.request_id
        self._run(self.dialog.on_utterance(m.request_id, m.text))

    def _on_emergency(self, m) -> None:
        kind = "EMERGENCY" if m.kind == Emergency.EMERGENCY else "STOP"
        self._run(self.dialog.on_emergency(kind, m.event_id, m.text))

    def _on_objects(self, m) -> None:
        if m.header.frame_id == self.cfg["frames"]["base"]:
            self.dialog.on_objects([fsm.Obj(o.id, o.label, o.confidence) for o in m.objects])

    def _on_status(self, m) -> None:
        if self.was_latched and not m.needs_release:
            self._run(self.dialog.on_released())
        self.was_latched = m.needs_release

    # ── 할 일 실행 ──
    def _run(self, actions: list) -> None:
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
                self._send(self.look, goal, lambda ok, why: self.dialog.on_look_done(ok))
            elif isinstance(a, fsm.Deliver):
                goal = Deliver.Goal(request_id=a.request_id, object_id=a.object_id, label=a.label,
                                    destination=a.destination)
                self._send(self.deliver, goal, self.dialog.on_deliver_done)
            elif isinstance(a, fsm.Cancel):
                self.cancel_wanted = True
                if self.goal_handle is not None:
                    self.goal_handle.cancel_goal_async()

    def _send(self, client, goal, done) -> None:
        self.goal_no += 1
        no, self.goal_handle, self.cancel_wanted = self.goal_no, None, False

        def finish(ok: bool, why: str) -> None:
            if no == self.goal_no:
                self.goal_handle = None
                self._run(done(ok, why))

        def accepted(future) -> None:
            handle = future.result()
            if not handle.accepted:
                finish(False, "거부됨")
                return
            if no == self.goal_no:
                self.goal_handle = handle
                if self.cancel_wanted:
                    handle.cancel_goal_async()
            handle.get_result_async().add_done_callback(
                lambda f: finish(f.result().result.success, f.result().result.reason))

        if not client.server_is_ready():
            finish(False, "robot이 없어요")
            return
        client.send_goal_async(goal).add_done_callback(accepted)


def main() -> None:
    rclpy.init()
    boot = rclpy.create_node("manager_params")
    root = Path(boot.declare_parameter("root", ".").value)
    boot.destroy_node()
    cfg = load_config(root / "config" / "common.yaml", root / "config" / "mock.yaml")
    m = cfg["mock"]
    store = FileStore(root / m["card"], root / m["items"], root / m["intakes"])
    try:
        rclpy.spin(ManagerNode(cfg, store, FakeLLM()))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
