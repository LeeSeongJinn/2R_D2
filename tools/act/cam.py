"""손목 카메라 사진 받기. 로봇을 움직이지 않는다.

카메라 토픽(tools/robot/camera_topic.sh)이 켜져 있으면 그것을 받고, 아니면 카메라를 직접 연다. 카메라는 한 프로그램만 직접 열 수 있다.
둘 다 같은 모양이다: cam() → (BGR 사진, 찍힌 시각), cam.depth() → (깊이 m, (fx, fy, cx, cy)). 시각은 time.monotonic() 기준 초.
토픽으로 받을 때는 cam.read() → 같은 순간에 찍힌 (BGR 사진, 깊이 mm, 찍힌 시각)도 있다 (녹화용).
"""
from __future__ import annotations

import threading
import time

import numpy as np

FRESH_S = 0.5
TOPIC, DOMAIN = "/wrist_camera", 60


class NoTopic(RuntimeError):
    """카메라 토픽이 없다."""


# 압축 토픽만 받는다: 원본(848x480 30장, 약 480Mbps)은 100Mbps 유선망을 건너오지 못한다 (확인함: 2026-12-26, 원본 0.1장/초, 압축 30장/초)
COLOR = f"{TOPIC}/color/image_raw/compressed"
DEPTH = f"{TOPIC}/aligned_depth_to_color/image_raw/compressedDepth"


def decode_color(data) -> np.ndarray:
    import cv2
    bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("컬러 영상을 풀지 못했습니다")
    return bgr


def decode_depth(data, fmt: str) -> np.ndarray:
    """compressedDepth: 앞 12바이트는 설정, 뒤는 16비트 PNG (mm, 값 손실 없음)."""
    import cv2
    if not fmt.startswith("16UC1") or "rvl" in fmt:
        raise ValueError(f"깊이 영상 형식이 다릅니다: {fmt}")
    mm = cv2.imdecode(np.frombuffer(data, np.uint8)[12:], cv2.IMREAD_UNCHANGED)
    if mm is None or mm.dtype != np.uint16:
        raise ValueError(f"깊이 영상을 풀지 못했습니다: {fmt}")
    return mm


class TopicCamera:
    """켜져 있는 카메라 토픽을 받는다. 로봇 드라이버와 따로 연결한다."""

    def __init__(self, find_s: float = 2.0, wait_s: float = 4.0):
        import rclpy
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import qos_profile_sensor_data as qos
        from sensor_msgs.msg import CameraInfo, CompressedImage
        self.lock, self.last, self.d, self.k, self.run = threading.Lock(), (None, 0.0), (None, 0.0), None, True
        self.new, self.parts, self.both, self.given = threading.Condition(self.lock), {}, None, 0.0
        self.ctx = rclpy.Context()
        rclpy.init(context=self.ctx, domain_id=DOMAIN, signal_handler_options=rclpy.signals.SignalHandlerOptions.NO)
        self.node = rclpy.create_node("wrist_cam_reader", context=self.ctx)
        end = time.monotonic() + find_s
        while not self.node.count_publishers(COLOR):
            if time.monotonic() > end:
                self._shut()
                raise NoTopic("카메라 토픽이 없습니다")
            time.sleep(0.05)
        self.node.create_subscription(CompressedImage, COLOR, self._color, qos)
        self.node.create_subscription(CompressedImage, DEPTH, self._depth, qos)
        self.node.create_subscription(CameraInfo, f"{TOPIC}/color/camera_info", self._info, qos)
        self.ex = SingleThreadedExecutor(context=self.ctx)
        self.ex.add_node(self.node)
        self.th = threading.Thread(target=self._spin, daemon=True)
        self.th.start()
        end = time.monotonic() + wait_s
        while self.last[0] is None or self.d[0] is None or self.k is None:
            if time.monotonic() > end:
                self.close()
                raise RuntimeError("카메라 토픽은 켜져 있는데 사진이나 깊이가 오지 않습니다. camera_topic.sh를 다시 켜 보세요")
            time.sleep(0.02)

    def _spin(self) -> None:
        while self.run:
            self.ex.spin_once(timeout_sec=0.1)

    @staticmethod
    def _taken(m) -> float:
        return time.monotonic() - (time.time() - m.header.stamp.sec - m.header.stamp.nanosec * 1e-9)

    def _info(self, m) -> None:
        self.k = (m.k[0], m.k[4], m.k[2], m.k[5])

    def _color(self, m) -> None:
        got = decode_color(m.data), self._taken(m)
        with self.lock:
            self.last = got
            self._match(m, 0, *got)

    def _depth(self, m) -> None:
        mm, t = decode_depth(m.data, m.format), self._taken(m)
        got = mm * 0.001, t
        with self.lock:
            self.d = got
            self._match(m, 1, mm, t)

    def _match(self, m, k: int, a: np.ndarray, t: float) -> None:
        """사진과 깊이의 찍힌 시각이 같으면 한 짝으로 묶는다. lock을 쥐고 부른다."""
        s = (m.header.stamp.sec, m.header.stamp.nanosec)
        self.parts.setdefault(s, [None, None])[k] = a
        if all(x is not None for x in self.parts[s]):
            self.both, self.parts = (*self.parts[s], t), {q: v for q, v in self.parts.items() if q > s}
            self.new.notify_all()
        elif len(self.parts) > 10:
            self.parts.pop(min(self.parts))

    def read(self, wait_s: float = 1.0) -> tuple:
        """같은 순간에 찍힌 새 짝. 앞에 준 것은 다시 주지 않는다. 한 스레드에서만 부른다."""
        with self.new:
            if not self.new.wait_for(lambda: self.both is not None and self.both[2] > self.given, wait_s):
                raise RuntimeError("카메라 사진이 오지 않아요")
            self.given = self.both[2]
            return self.both

    def peek(self) -> tuple:
        """가장 새 짝. read()의 차례를 건드리지 않아, 녹화하는 동안 다른 곳에서도 부를 수 있다."""
        with self.lock:
            got = self.both
        if got is None or time.monotonic() - got[2] > FRESH_S:
            raise RuntimeError("카메라 사진이 오지 않아요")
        return got

    def __call__(self) -> tuple:
        with self.lock:
            return self.last

    def depth(self) -> tuple:
        with self.lock:
            (d, t), (img, _) = self.d, self.last
        if d is None or time.monotonic() - t > FRESH_S:
            raise RuntimeError("카메라 사진이 오지 않아요")
        if d.shape != img.shape[:2]:
            raise RuntimeError(f"깊이 {d.shape}와 사진 {img.shape[:2]} 크기가 다릅니다")
        return d, self.k

    def _shut(self) -> None:
        self.node.destroy_node()
        self.ctx.try_shutdown()

    def close(self) -> None:
        self.run = False
        self.th.join(2.0)
        self._shut()


def topic_camera():
    """토픽이 켜져 있으면 TopicCamera, 아니면 None. ROS가 없는 터미널에서도 None."""
    try:
        return TopicCamera()
    except (NoTopic, ImportError):
        return None
