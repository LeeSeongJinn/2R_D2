"""음성 노드 대신 글자로 말한다. **실제 로봇에서는 여기서 친 "응"에 팔이 움직인다.** 비상정지 옆에서 쓴다.

voice_node를 끄고 (real.launch.py voice:=false), 저장소 최상위에서:
    python3 tools/robot/text_input.py

voice_node와 같은 것만 보낸다: 음성 생존 신호, 들은 말(utterance), 정지·긴급(emergency). 사람 감시나 시선 신호는 만들지 않는다.
말로 하는 "멈춰"는 듣지 못한다. 멈추려면 "멈춰"를 치고 Enter, 또는 비상정지. 이 프로그램이 꺼지면 로봇은 음성 끊김으로 선다.
"""
import sys
import threading
import uuid
from pathlib import Path

import rclpy

from bedside_core.config import config_path, load_config
from bedside_core.dialog.emergency_words import EMERGENCY, classify
from bedside_interfaces.msg import Emergency, Heartbeat, NurseCall, PatientPrompt, RobotStatus, Utterance


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    waiting = load_config(config_path(root, "common.yaml"))["fetch_link"]["phases"]["waiting"]
    rclpy.init()
    node = rclpy.create_node("text_input")
    beat = node.create_publisher(Heartbeat, "heartbeat", 10)
    said = node.create_publisher(Utterance, "utterance", 10)
    stop = node.create_publisher(Emergency, "emergency", 10)
    last = [None]

    def status(m) -> None:
        now = (m.state, m.phase, m.reason)
        if now != last[0]:
            last[0] = now
            name = {0: "대기", 1: "이동", 2: "정지", 3: "오류"}.get(m.state, "?")
            print(f"  [robot] {name} {m.phase} {m.reason}".rstrip(), flush=True)

    node.create_timer(0.2, lambda: beat.publish(Heartbeat(source="voice")))
    node.create_subscription(PatientPrompt, "patient_prompt", lambda m: print(f"  로봇: {m.question}", flush=True), 10)
    node.create_subscription(NurseCall, "nurse_call", lambda m: print(f"  [간호사 호출{' 긴급' if m.urgent else ''}] {m.reason}", flush=True), 10)
    node.create_subscription(RobotStatus, "robot_status", status, 10)

    def read() -> None:
        for line in sys.stdin:
            text = line.strip()
            if not text:
                continue
            moving = bool(last[0]) and last[0][0] == RobotStatus.MOVING and last[0][1] != waiting
            kind = classify(text, moving)                 # voice_node와 같은 규칙
            if kind:
                stop.publish(Emergency(kind=Emergency.EMERGENCY if kind == EMERGENCY else Emergency.STOP,
                                       event_id=uuid.uuid4().hex, source="text", text=text))
            else:
                said.publish(Utterance(request_id=uuid.uuid4().hex, text=text, confidence=1.0))

    threading.Thread(target=read, daemon=True).start()
    print("글자로 말하세요 (예: 저장한 테이블로 해 줘, 응, 아니, 멈춰). Ctrl+C로 끝냅니다.", flush=True)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
