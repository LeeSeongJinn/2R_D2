"""가짜 음성(글자 입력)·시선·카메라. mock 전용이라 ROS를 도메인 77, 이 PC 안으로 고정한다."""
from __future__ import annotations

import os
import sys
import threading
import uuid
from pathlib import Path

import rclpy
from rclpy.node import Node

from bedside_core.config import config_path, load_config
from bedside_core.dialog.emergency_words import EMERGENCY, classify
from bedside_interfaces.msg import (DetectedObject, DetectedObjects, Emergency, GazeRay, GazeTarget, Heartbeat, HumanState,
                                    NurseCall, PatientPrompt, RobotStatus, Utterance)


class FakeInputs(Node):
    def __init__(self, cfg: dict):
        super().__init__("fake_inputs")
        self.cfg = cfg
        self.voice_alive = self.declare_parameter("voice_alive", True).value
        self.human_valid = self.declare_parameter("human_valid", True).value
        objects = self.declare_parameter("objects", True).value     # perception 노드를 쓸 때는 false
        self.pubs = {t: self.create_publisher(t, n, 10) for t, n in (
            (Heartbeat, "heartbeat"), (HumanState, "human_state"),
            (Emergency, "emergency"), (Utterance, "utterance"), (GazeTarget, "gaze_target"),
            (GazeRay, "gaze_ray"))}
        self.ray_to = None                     # "시선 0.6 0.1"이면 테이블의 그 자리(m)를 보는 직선을 보낸다
        self.looking = None                    # "보기 water"를 친 뒤에만 보낸다 (실제 시선과 섞이지 않게)
        if objects:
            self.pubs[DetectedObjects] = self.create_publisher(DetectedObjects, "detected_objects", 10)
        self.create_timer(0.2, self._beat)
        if objects:
            self.create_timer(0.5, self._objects)
        self.last_status, self.still = None, cfg["fetch_link"]["phases"]["waiting"]
        self.create_subscription(PatientPrompt, "patient_prompt", lambda m: print(f"  로봇: {m.question}"), 10)
        self.create_subscription(
            NurseCall, "nurse_call",
            lambda m: print(f"  [간호사 호출{' 긴급' if m.urgent else ''}] {m.reason}"), 10)
        self.create_subscription(RobotStatus, "robot_status", self._status, 10)

    def _status(self, m) -> None:
        now = (m.state, m.phase, m.reason)
        if now != self.last_status:
            self.last_status = now
            name = {0: "대기", 1: "이동", 2: "정지", 3: "오류"}.get(m.state, "?")
            print(f"  [robot] {name} {m.phase} {m.reason}".rstrip())

    def _beat(self) -> None:
        if self.voice_alive:
            self.pubs[Heartbeat].publish(Heartbeat(source="voice"))
        self.pubs[Heartbeat].publish(Heartbeat(source="gaze"))
        self.pubs[HumanState].publish(HumanState(valid=bool(self.human_valid)))

        if self.looking:
            self.pubs[GazeTarget].publish(GazeTarget(label=self.looking))
        if self.ray_to:
            m, eye = GazeRay(confidence=1.0), (0.9, 0.0, 0.6)
            m.header.frame_id = self.cfg["frames"]["base"]
            m.origin.x, m.origin.y, m.origin.z = eye
            m.direction.x, m.direction.y, m.direction.z = [b - a for a, b in zip(eye, (*self.ray_to, 0.1))]
            self.pubs[GazeRay].publish(m)

    def _objects(self) -> None:
        m = DetectedObjects()
        m.header.stamp = self.get_clock().now().to_msg()
        m.header.frame_id = self.cfg["frames"]["base"]
        for o in self.cfg["mock"]["objects"]:
            d = DetectedObject(id=o["id"], label=o["label"], confidence=0.9)
            d.position.x, d.position.y, d.position.z = [float(v) for v in o["position"]]
            m.objects.append(d)
        self.pubs[DetectedObjects].publish(m)

    def say(self, text: str) -> None:
        if text.split()[:1] == ["보기"]:
            self.looking = text[2:].strip()
            if not self.looking:
                self.pubs[GazeTarget].publish(GazeTarget(label=""))
            return
        if text.split()[:1] == ["시선"]:
            try:
                self.ray_to = tuple(float(v) for v in text.split()[1:3])
            except ValueError:
                self.ray_to = ()
            if len(self.ray_to) != 2:
                self.ray_to = None
            return
        moving = bool(self.last_status) and self.last_status[0] == RobotStatus.MOVING and self.last_status[1] != self.still
        kind = classify(text, moving)                    # voice_node와 같은 규칙
        if kind:
            m = Emergency(kind=Emergency.EMERGENCY if kind == EMERGENCY else Emergency.STOP,
                          event_id=uuid.uuid4().hex, source="fake", text=text)
            self.pubs[Emergency].publish(m)
        elif text:
            self.pubs[Utterance].publish(Utterance(request_id=uuid.uuid4().hex, text=text, confidence=1.0))


def main() -> None:
    os.environ["ROS_DOMAIN_ID"] = os.environ.get("BEDSIDE_MOCK_DOMAIN", "77")   # 시험만 다른 값을 준다
    os.environ["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "LOCALHOST"
    rclpy.init()
    boot = rclpy.create_node("fake_inputs_params")
    root = Path(boot.declare_parameter("root", ".").value)
    boot.destroy_node()
    node = FakeInputs(load_config(config_path(root, "common.yaml"), config_path(root, "mock.yaml")))

    def read() -> None:
        for line in sys.stdin:
            node.say(line.strip())

    threading.Thread(target=read, daemon=True).start()
    print("글자로 말하세요 (예: 물 줘, 응, 멈춰, 아파, 되돌려줘). 시선은 '보기 water' 뒤에 '저거 줘', 그만 보기는 '보기'. Ctrl+C로 끝냅니다.")
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
