"""화면 입력을 ROS로 보낸다. `--input`(모의)이나 `--touch`(실제)일 때만 만든다. 받는 쪽은 ros_bridge.py."""
from __future__ import annotations

import json
import threading
import uuid

from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import Bool, String

from bedside_interfaces.msg import Emergency, PatientPrompt, Utterance
from bedside_interfaces.srv import ReleaseStop


class Sender:
    def __init__(self, node):
        self.node = node
        self.pub = node.create_publisher(Utterance, "utterance", 10)
        self.pub_stop = node.create_publisher(Emergency, "emergency", 10)
        self.pub_say = node.create_publisher(PatientPrompt, "patient_prompt", 10)
        self.release_client = node.create_client(ReleaseStop, "release_stop")
        self.pub_gaze = node.create_publisher(Bool, "gaze_enabled", QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.pub_voice = node.create_publisher(String, "voice_setting", QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.voice(True, 100)             # 화면을 다시 켜면 음성도 소리도 켠다
        self.gaze(True)                   # 처음은 켬. 끈 채로 죽었던 것도 다시 켜진다

    def release(self, wait_s: float = 3.0) -> tuple:
        """정지 해제를 청한다. (풀렸나, 이유). 웹 요청의 스레드에서 부르고, 답은 node를 돌리는 스레드가 받는다."""
        if not self.release_client.service_is_ready():
            return False, "로봇 프로그램이 꺼져 있어요"
        self.node.get_logger().warn("화면에서: 정지 해제 요청")
        done = threading.Event()
        future = self.release_client.call_async(ReleaseStop.Request(released_by="screen"))
        future.add_done_callback(lambda _: done.set())
        if not done.wait(wait_s):
            return False, "로봇이 답하지 않아요"
        r = future.result()
        return r.success, r.reason

    def gaze(self, on: bool) -> None:
        self.pub_gaze.publish(Bool(data=on))

    def voice(self, listen: bool, volume: int) -> None:
        """음성 명령을 받을지와 로봇 말소리 크기 (voice_node.py). 꺼도 "멈춰"는 듣는다."""
        self.pub_voice.publish(String(data=json.dumps({"listen": listen, "volume": volume})))

    def say(self, text: str) -> None:
        """시선 안내를 로봇 목소리로 읽는다 (voice_node.py). "주세요"로 끝나면 voice가 대답을 묻는 말로 보므로 마침표를 붙인다."""
        text = text.rstrip()
        m = PatientPrompt(question=text + "." if text.endswith("주세요") else text)
        m.header.frame_id = "gaze"        # 질문이 아니다: 화면은 띄우지 않는다 (ros_bridge.py)
        self.pub_say.publish(m)

    def send(self, text: str) -> None:
        self.node.get_logger().info(f"화면에서: {text}")
        m = Utterance(request_id=uuid.uuid4().hex, text=text, confidence=1.0)
        m.header.frame_id = "screen"      # 말이 아니라 화면에서 고른 것 (통합 프로그램은 말로 한 것만 되묻는다)
        self.pub.publish(m)

    def stop(self) -> None:
        self.node.get_logger().warn("화면에서: 멈춤")
        m = Emergency(kind=Emergency.STOP, event_id=uuid.uuid4().hex, source="screen", text="화면 멈춤")
        m.header.stamp = self.node.get_clock().now().to_msg()
        self.pub_stop.publish(m)
