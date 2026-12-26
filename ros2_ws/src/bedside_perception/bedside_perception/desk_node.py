"""책상 카메라 노드: 물건이 있는지 → desk_objects. perception_node와 같은 프로그램에서 돈다 (모델을 한 번만 올린다).

자리(position)는 비워 둔다. manager만 받는다. robot은 받지 않으므로 이 결과로 팔이 갈 곳을 정하지 않는다.
영상이 끊기거나 멈추면 아무것도 보내지 않는다.
"""
from __future__ import annotations

import os
import time

from rclpy.node import Node

from bedside_core.env import load_env
from bedside_interfaces.msg import DetectedObject, DetectedObjects

from .desk_eye import DeskEye, Grabber, Seen, fetch

FRAME = "desk_camera"
TOKEN = "GAZE_CAM_TOKEN"
LOG_EVERY_S = 10.0


def load_token(env_file) -> None:
    """.env에 적힌 토큰을 먼저 쓴다. pm2는 켠 터미널의 환경을 물려받는데, 거기 남은 다른 값 때문에 401이 났다 (2026-12-26)."""
    given = os.environ.pop(TOKEN, "")
    load_env(env_file)
    os.environ.setdefault(TOKEN, given)


class WholePicture:
    """손목 카메라의 크기와 가릴 곳을 쓰지 않는다."""

    def __init__(self, detector):
        self.detector = detector

    def detect(self, bgr):
        return self.detector.detect(bgr, whole=True)


class DeskNode(Node):
    def __init__(self, desk: dict, labels: dict, detector, get=None):
        super().__init__("desk_eye")
        token = os.environ.get(TOKEN, "")
        self.grabber = Grabber(get or (lambda: fetch(desk["url"], token)), desk["every_s"])
        self.eye = DeskEye(self.grabber.take, WholePicture(detector), labels, Seen(desk["window_s"], desk["min_frames"]))
        self.pub = self.create_publisher(DetectedObjects, "desk_objects", 10)
        self.create_timer(desk["every_s"], self._tick)
        self.grabber.start()

    def _tick(self) -> None:
        try:
            ratios = self.eye.step(time.monotonic())
        except Exception as e:                  # 한 장이 잘못돼도 손목 카메라 쪽은 계속 돈다
            self.get_logger().warn(f"책상 영상 처리 실패: {e}", throttle_duration_sec=LOG_EVERY_S)
            return
        if ratios is None:
            self.get_logger().warn(f"책상 카메라를 못 봅니다: {self.grabber.why or self.eye.why or '새 영상이 없음'}", throttle_duration_sec=LOG_EVERY_S)
            return
        out = DetectedObjects(objects=[DetectedObject(label=k, confidence=float(v)) for k, v in sorted(ratios.items())])
        out.header.stamp, out.header.frame_id = self.get_clock().now().to_msg(), FRAME
        self.pub.publish(out)

    def destroy_node(self):
        self.grabber.alive = False
        return super().destroy_node()
