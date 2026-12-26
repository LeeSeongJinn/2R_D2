"""책상 카메라 노드: 본 비율을 보내고, 영상이 끊기면 조용해진다."""
import os
import time

import numpy as np
import pytest

rclpy = pytest.importorskip("rclpy")
pytest.importorskip("bedside_interfaces")
cv2 = pytest.importorskip("cv2")
from rclpy.executors import SingleThreadedExecutor                       # noqa: E402

from bedside_interfaces.msg import DetectedObjects                       # noqa: E402
from bedside_perception.desk_node import DeskNode, load_token                        # noqa: E402

DESK = {"url": "x", "every_s": 0.05, "window_s": 0.5, "min_frames": 3}


class Detector:
    def detect(self, bgr, whole=False):
        assert whole and bgr.shape == (480, 640, 3)
        mask = np.zeros((480, 640), bool)
        mask[200:300, 200:300] = True
        return [("cup", 0.9, mask)]


@pytest.mark.parametrize("text, used", [("GAZE_CAM_TOKEN=right\n", "right"), ("", "x")])
def test_the_token_in_the_env_file_wins_over_one_left_in_the_terminal(tmp_path, monkeypatch, text, used):
    """2026-12-26: pm2가 물려받은 한 글자짜리 값 때문에 HTTP 401이 났다."""
    monkeypatch.setenv("GAZE_CAM_TOKEN", "x")
    (tmp_path / ".env").write_text(text)
    load_token(tmp_path / ".env")
    assert os.environ["GAZE_CAM_TOKEN"] == used


def test_publishes_what_it_sees_and_goes_quiet_when_the_stream_stops():
    rclpy.init()
    n, alive, got = [0], [True], []

    def get():
        if not alive[0]:
            raise OSError("끊김")
        n[0] += 1
        return cv2.imencode(".jpg", np.full((480, 640, 3), n[0] * 3 % 250, np.uint8))[1].tobytes()
    node, probe, exe = DeskNode(DESK, {"cup": "cup"}, Detector(), get), rclpy.create_node("probe"), SingleThreadedExecutor()
    probe.create_subscription(DetectedObjects, "desk_objects", got.append, 10)
    exe.add_node(node)
    exe.add_node(probe)

    def spin(s):
        end = time.monotonic() + s
        while time.monotonic() < end:
            exe.spin_once(timeout_sec=0.02)
    try:
        spin(2.0)
        assert got and [(o.label, o.confidence, o.id) for o in got[-1].objects] == [("cup", 1.0, "")]
        assert got[-1].header.frame_id == "desk_camera"        # 로봇 좌표가 아니다
        alive[0] = False
        spin(1.0)
        got.clear()
        spin(0.5)
        assert not got
    finally:
        exe.shutdown()
        node.destroy_node()
        probe.destroy_node()
        rclpy.shutdown()
