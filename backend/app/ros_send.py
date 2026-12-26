"""화면 입력을 ROS로 보낸다. `--input`(모의)이나 `--touch`(실제)일 때만 만든다. 받는 쪽은 ros_bridge.py."""
from __future__ import annotations

import uuid

from bedside_interfaces.msg import Emergency, Utterance


class Sender:
    def __init__(self, node):
        self.node = node
        self.pub = node.create_publisher(Utterance, "utterance", 10)
        self.pub_stop = node.create_publisher(Emergency, "emergency", 10)

    def send(self, text: str) -> None:
        self.node.get_logger().info(f"화면에서: {text}")
        self.pub.publish(Utterance(request_id=uuid.uuid4().hex, text=text, confidence=1.0))

    def stop(self) -> None:
        self.node.get_logger().warn("화면에서: 멈춤")
        m = Emergency(kind=Emergency.STOP, event_id=uuid.uuid4().hex, source="screen", text="화면 멈춤")
        m.header.stamp = self.node.get_clock().now().to_msg()
        self.pub_stop.publish(m)
